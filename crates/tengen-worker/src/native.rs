use anyhow::{bail, ensure, Context, Result};
use serde_json::{json, Value};
use sha2::{Digest, Sha256};
use std::{
    collections::HashMap,
    fmt,
    fs::File,
    io::Read,
    path::{Path, PathBuf},
    sync::Arc,
    time::Instant,
};
use tengen_infer::{Backend, DeviceInfo, Inference, Precision, UnsupportedNetwork};
use tengen_protocol::{TaskLease, TaskPayload};
use tengen_selfplay::{play, RegretPool, RootSample, Task};
use tokio::sync::{watch, Mutex};

use crate::driver::ProgressSample;

#[derive(Debug)]
pub struct Unsupported(String);

impl fmt::Display for Unsupported {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.0)
    }
}
impl std::error::Error for Unsupported {}

pub fn name(backend: Backend) -> &'static str {
    match backend {
        Backend::Cuda => "native-cuda",
    }
}

pub fn cuda_index(device: &str) -> Result<usize> {
    match device {
        "cuda" | "auto" => Ok(0),
        v if v.starts_with("cuda:") => v[5..].parse().context("Invalid CUDA device index"),
        _ => bail!("Expected auto, cuda, or cuda:<index>, found {device}"),
    }
}

pub fn detect(device: &str) -> Result<(Backend, usize, DeviceInfo)> {
    let index = cuda_index(device)?;
    Ok((
        Backend::Cuda,
        index,
        tengen_infer::probe(Backend::Cuda, index)?,
    ))
}

#[derive(Default)]
struct Session {
    model: Option<(String, String, Box<dyn Inference>)>,
    history: HashMap<String, History>,
}

#[derive(Default)]
struct History {
    epoch: i64,
    regrets: RegretPool,
    cost: Option<f64>,
    sequence: u64,
}

pub const GAME: &str = "xiangqi";

pub struct Native {
    backend: Backend,
    index: usize,
    session: Arc<Mutex<Session>>,
    pool: Arc<rayon::ThreadPool>,
    checker: SelfChecker,
}

/// Threads of the CPU self-check pool, separate from the two that feed the GPU.
const SELF_CHECK_THREADS: usize = 4;

type ReferenceLoader = dyn Fn(&Path, Precision) -> Result<Box<dyn Inference>> + Send + Sync;

/// CPU reference networks of the weights checked last. Consecutive shards of one round reuse them.
struct References {
    key: (String, String, Precision),
    high: Box<dyn Inference>,
    low: Option<Box<dyn Inference>>,
}

/// Checks played shards against CPU reference networks. It shares nothing with the GPU session, so the next
/// lease can play while the previous shard is checked.
#[derive(Clone)]
pub struct SelfChecker {
    references: Arc<std::sync::Mutex<Option<References>>>,
    pool: Arc<rayon::ThreadPool>,
    load: Arc<ReferenceLoader>,
}

/// A shard played on the GPU whose self-check has not run yet.
pub struct PlayedShard {
    /// Owns the hard link to the weights the check reloads and cites as evidence.
    _dir: tempfile::TempDir,
    weights: PathBuf,
    samples: Vec<RootSample>,
    precision: Precision,
    width: usize,
    depth: usize,
    logs: PathBuf,
    evidence: Value,
    arm: String,
    digest: String,
    result: Value,
    started: Instant,
}

impl SelfChecker {
    fn new(threads: usize, load: Arc<ReferenceLoader>) -> Result<Self> {
        Ok(Self {
            references: Default::default(),
            pool: Arc::new(rayon::ThreadPoolBuilder::new().num_threads(threads).build()?),
            load,
        })
    }

    /// Run the self-check of a played shard; returns the task result with `self_check_sec` and `wall_sec`.
    pub async fn check(&self, played: PlayedShard) -> Result<Value> {
        let this = self.clone();
        let metrics = crate::telemetry::TASK.try_with(Arc::clone).ok();
        let pool = self.pool.clone();
        tokio::task::spawn_blocking(move || {
            let work = || this.check_blocking(played);
            pool.install(move || match metrics {
                Some(m) => crate::telemetry::TASK.sync_scope(m, work),
                None => work(),
            })
        })
        .await?
    }

    fn check_blocking(&self, played: PlayedShard) -> Result<Value> {
        let key = (played.arm.clone(), played.digest.clone(), played.precision);
        let mut cached = self.references.lock().unwrap();
        if cached.as_ref().is_none_or(|r| r.key != key) {
            // Free the previous networks before loading the next ones.
            *cached = None;
            let _load = crate::telemetry::timer("load_model");
            let high = (self.load)(&played.weights, Precision::Float32)?;
            let low = match played.precision {
                Precision::Float32 => None,
                precision => Some((self.load)(&played.weights, precision)?),
            };
            *cached = Some(References { key, high, low });
        }
        let references = cached.as_mut().unwrap();
        let checking = Instant::now();
        let clock = crate::telemetry::timer("self_check");
        crate::native_check::check(
            &played.samples,
            &mut *references.high,
            references.low.as_mut().map(|m| &mut **m as &mut dyn Inference),
            played.precision,
            played.width,
            played.depth,
            &played.logs,
            &played.weights,
            played.evidence,
        )?;
        drop(clock);
        let self_check = checking.elapsed().as_secs_f64();
        crate::telemetry::measurements(&json!({"self_check": self_check}));
        let mut result = played.result;
        result["self_check_sec"] = json!(self_check);
        result["wall_sec"] = json!(played.started.elapsed().as_secs_f64());
        Ok(result)
    }
}

struct Recipe {
    width: usize,
    depth: usize,
    parallel: usize,
    full_evals: usize,
}

fn read_recipe(path: &Path, game: &str, arm: &str, overrides: &Value) -> Result<Recipe> {
    if game != GAME {
        return Err(Unsupported(format!(
            "Native actor does not support game={game}, arm={arm}"
        ))
        .into());
    }
    let mut file = File::open(path)?;
    let mut size = [0; 8];
    file.read_exact(&mut size)?;
    if size.starts_with(b"PK\x03\x04") || size.starts_with(b"\x80\x02\x8a\x0a") {
        return Err(
            Unsupported("Legacy PyTorch actor weights require the Python driver".into()).into(),
        );
    }
    let len = u64::from_le_bytes(size);
    ensure!(
        len <= 100_000_000 && len <= file.metadata()?.len() - 8,
        "Invalid safetensors header length"
    );
    let mut bytes = vec![0; len as usize];
    file.read_exact(&mut bytes)?;
    let header: Value = serde_json::from_slice(&bytes).context("Invalid safetensors header")?;
    let meta = &header["__metadata__"];
    ensure!(
        meta["format"] == "tengen-actor-1" && meta["arm"] == arm && meta["game"] == game,
        "Actor weight format, arm or game differs from lease"
    );
    let cfg: Value =
        serde_json::from_str(meta["config"].as_str().context("Missing actor config")?)?;
    let arch = cfg["arch"]
        .as_str()
        .context("Missing network architecture")?;
    ensure!(
        arch == "u_dw_ray",
        UnsupportedNetwork(format!("Unsupported actor architecture {arch}"))
    );
    let bins = cfg["value_bins"]
        .as_u64()
        .context("Missing network value_bins")?;
    ensure!(
        bins == 3,
        UnsupportedNetwork(format!(
            "Unsupported actor architecture {arch} with value_bins={bins}"
        ))
    );
    let expected = json!({ "replay_window_enabled":true, "p_full_mode":"uniform",
        "p_full_search":0.25,"n_evals_fast":1,"max_considered_actions":16,"c_visit":50.,"c_scale":1.,
        "use_proof_bounds":true,"use_dag":false,"intra_tree_policy":true,"intra_tree_min_visits":2,"intra_scale_mode":"prop",
        "tau_play_start":0.25,"tau_play_end":0.25,"fast_move_temp_early":0.,"fast_move_temp_end":0.,
        "promote_voluntary_end_fast":false,"train_fast_value_field":false,
        "balanced_opening_prob":0.35,"balanced_opening_candidates":8,"balanced_opening_draw_penalty":0.30,
        "balanced_opening_temp":0.15,"balanced_opening_eps":0.15,"random_opening_prob":0.15,
        "random_opening_max_plies":2,"rgsc_prob":0.15,"adaptive_loop_root_iters":null,"adaptive_loop_leaf_iters":null
    });
    for (key, val) in expected.as_object().unwrap() {
        if cfg.get(key) != Some(val) {
            return Err(
                Unsupported(format!("Unsupported self-play config {key}={}", cfg[key])).into(),
            );
        }
    }
    if let Some(map) = overrides.as_object() {
        for key in map.keys() {
            if !matches!(
                key.as_str(),
                "n_parallel_sp"
                    | "n_evals_full"
                    | "root_buf_cap"
                    | "lr_decay_rounds"
                    | "swa_scale"
                    | "publish_swa_actor"
                    | "compile_eval"
                    | "compile_train"
                    | "grad_checkpoint"
                    | "eval_mcts_evals"
                    | "eval_pairs"
            ) {
                return Err(Unsupported(format!("Unsupported Hub override {key}")).into());
            }
        }
    } else {
        ensure!(overrides.is_null(), "Invalid Hub config_overrides");
    }
    let integer = |v: &Value, k: &str| -> Result<usize> {
        let n = v
            .as_u64()
            .and_then(|n| usize::try_from(n).ok())
            .or_else(|| v.as_str().and_then(|s| s.parse().ok()))
            .filter(|&n| n > 0)
            .with_context(|| format!("Invalid positive integer {k}"))?;
        Ok(n)
    };
    let model_full_evals = cfg
        .get("n_evals_full")
        .map(|v| integer(v, "n_evals_full"))
        .transpose()?
        .unwrap_or(32);
    Ok(Recipe {
        width: integer(&cfg["d_model"], "d_model")?,
        depth: integer(&cfg["depth"], "depth")?,
        parallel: overrides
            .get("n_parallel_sp")
            .map(|v| integer(v, "n_parallel_sp"))
            .transpose()?
            .unwrap_or(256),
        full_evals: overrides
            .get("n_evals_full")
            .map(|v| integer(v, "n_evals_full"))
            .transpose()?
            .unwrap_or(model_full_evals),
    })
}

impl Native {
    pub fn new(backend: Backend, index: usize) -> Result<Self> {
        Ok(Self {
            backend,
            index,
            session: Default::default(),
            pool: Arc::new(rayon::ThreadPoolBuilder::new().num_threads(2).build()?),
            checker: SelfChecker::new(SELF_CHECK_THREADS, Arc::new(tengen_infer::reference))?,
        })
    }

    pub fn checker(&self) -> SelfChecker {
        self.checker.clone()
    }

    pub fn backend_name(&self) -> &'static str {
        name(self.backend)
    }

    pub async fn release_model(&self) {
        self.session.lock().await.model = None;
    }

    /// Play a self-play lease on the GPU and write its shard to `output`. The GPU session is released when this
    /// returns; the shard still needs `SelfChecker::check` before it may be uploaded.
    pub async fn play(
        &self,
        lease: &TaskLease,
        actor: &str,
        weights: &Path,
        output: &Path,
        work_dir: &Path,
        progress: &watch::Sender<ProgressSample>,
    ) -> Result<PlayedShard> {
        let actor = actor.to_owned();
        let lease = lease.clone();
        let logs = work_dir.join("logs");
        let (backend, index) = (self.backend, self.index);
        let pool = self.pool.clone();
        let mut session = self.session.clone().lock_owned().await;
        let progress = progress.clone();
        // Dropping the lease future closes this channel even while a GPU batch is in flight.
        let (active, cancel) = watch::channel(());
        let metrics = crate::telemetry::TASK.try_with(Arc::clone).ok();
        // The in-flight thread owns this directory until it finishes or observes cancellation.
        let dir = tempfile::Builder::new()
            .prefix(".native-")
            .tempdir_in(work_dir.join("leases"))?;
        let owned_weights = dir.path().join("actor");
        tokio::fs::hard_link(weights, &owned_weights).await?;
        let raw = dir.path().join("shard.npz");
        let played = tokio::task::spawn_blocking(move || {
            let work = || -> Result<_, anyhow::Error> {
                let played = session.play(
                    backend,
                    index,
                    &lease,
                    &actor,
                    &owned_weights,
                    &raw,
                    &progress,
                    &cancel,
                )?;
                // The session lock is released with `session` when this closure returns.
                Ok(PlayedShard {
                    _dir: dir,
                    weights: owned_weights,
                    samples: played.samples,
                    precision: played.precision,
                    width: played.width,
                    depth: played.depth,
                    logs,
                    evidence: played.evidence,
                    arm: played.arm,
                    digest: played.digest,
                    result: played.result,
                    started: played.started,
                })
            };
            pool.install(move || match metrics {
                Some(m) => crate::telemetry::TASK.sync_scope(m, work),
                None => work(),
            })
        })
        .await??;
        drop(active);
        tokio::fs::rename(played._dir.path().join("shard.npz"), output).await?;
        Ok(played)
    }
}

/// What the GPU session returns for a played shard.
struct Played {
    samples: Vec<RootSample>,
    precision: Precision,
    width: usize,
    depth: usize,
    evidence: Value,
    arm: String,
    digest: String,
    result: Value,
    started: Instant,
}

impl Session {
    #[allow(clippy::too_many_arguments)]
    fn play(
        &mut self,
        backend: Backend,
        index: usize,
        lease: &TaskLease,
        actor: &str,
        weights: &Path,
        raw: &Path,
        progress: &watch::Sender<ProgressSample>,
        cancel: &watch::Receiver<()>,
    ) -> Result<Played> {
        let TaskPayload::SelfPlayBatch {
            run,
            model_round,
            target_evals,
            model_download,
            config_overrides,
            shard_format,
        } = &lease.payload
        else {
            bail!("Expected self-play lease");
        };
        ensure!(cancel.has_changed().is_ok(), "Self-play lease cancelled");
        ensure!(
            tengen_protocol::SHARD_FORMATS.contains(shard_format),
            "Unsupported shard_format {shard_format}"
        );
        let started = Instant::now();
        let recipe = read_recipe(weights, &run.game, &run.arm, config_overrides)?;
        let digest = model_download
            .sha256
            .as_deref()
            .context("Missing actor digest")?;
        let load = crate::telemetry::timer("load_model");
        if let Some((arm, current, model)) = self.model.as_mut() {
            if arm != &run.arm {
                self.model = None;
            } else if current != digest {
                match model.load(weights) {
                    Ok(()) => *current = digest.to_owned(),
                    Err(e) if e.is::<tengen_infer::NetworkChanged>() => self.model = None,
                    Err(e) => {
                        self.model = None;
                        return Err(e);
                    }
                }
            }
        }
        if self.model.is_none() {
            let model = tengen_infer::open(backend, index, weights).map_err(|e| {
                let message = format!("Cannot initialize {}: {e:#}", name(backend));
                e.context(Unsupported(message))
            })?;
            self.model = Some((run.arm.clone(), digest.to_owned(), model));
        }
        drop(load);
        let history = self.history.entry(run.id.clone()).or_default();
        if history.epoch != run.epoch {
            *history = History {
                epoch: run.epoch,
                ..Default::default()
            };
        }
        let estimate = history.cost.or_else(|| {
            (run.total_games > 0).then(|| run.total_evals as f64 / run.total_games as f64)
        });
        let seq = history.sequence + 1;
        let model = &mut self.model.as_mut().unwrap().2;
        let key = format!("{}|{}|{}|{}", run.id, run.seed, model_round, lease.lease_id);
        let seed = u64::from_be_bytes(Sha256::digest(key.as_bytes())[..8].try_into().unwrap());
        let task = Task {
            actor,
            epoch: run.epoch,
            round: *model_round,
            seq,
            width: recipe.width,
            depth: recipe.depth,
            parallel: recipe.parallel,
            full_evals: recipe.full_evals,
            target: usize::try_from(*target_evals)?,
            estimated_cost: estimate,
            seed,
            root_outputs: *shard_format == 4,
        };
        let running = Instant::now();
        let mut last = None;
        let result = play(raw, &task, &mut **model, &mut history.regrets, |n, g| {
            ensure!(cancel.has_changed().is_ok(), "Self-play lease cancelled");
            if last.is_none_or(|t: Instant| t.elapsed().as_secs() >= 1) {
                let seconds = running.elapsed().as_secs_f64();
                crate::telemetry::measurements(&json!({"run":seconds}));
                let sps = n as f64 / seconds.max(1e-6);
                progress.send_replace(ProgressSample {
                    evals_done: n as u64,
                    games_done: g as u64,
                    sps,
                });
                last = Some(Instant::now());
            }
            Ok(())
        });
        let spent = running.elapsed().as_secs_f64();
        let shard = match result {
            Ok(shard) => shard,
            Err(e) => {
                crate::telemetry::measurements(&json!({"run":spent}));
                self.model = None;
                return Err(e);
            }
        };
        crate::telemetry::measurements(&json!({"run":spent - shard.publish_sec}));
        crate::telemetry::measurements(
            &json!({"inference":shard.inference_sec, "avg_inference_batch":shard.average_inference_batch}),
        );
        crate::telemetry::add("publish", shard.publish_sec);
        ensure!(cancel.has_changed().is_ok(), "Self-play lease cancelled");
        let precision = model.precision();
        let m = shard.meta;
        let evals = m["evals"].as_u64().unwrap();
        let games = m["n_trajs_added"].as_u64().unwrap();
        // Committed with the shard, so a lease played while this one is still checked gets the next sequence.
        history.cost = Some(evals as f64 / games as f64);
        history.sequence = seq;
        let elapsed = started.elapsed().as_secs_f64();
        progress.send_replace(ProgressSample {
            evals_done: evals,
            games_done: games,
            sps: evals as f64 / elapsed,
        });
        crate::telemetry::measurements(
            &json!({"evals":evals,"games":games,"rows":m["rows"],
                    "avg_game_length":shard.average_length,"avg_batch_size":shard.average_batch}),
        );
        let sig = json!({"game_name":run.game,"arch":"u_dw_ray","d_model":recipe.width,"depth":recipe.depth,
                    "continual":true,"tau_play":0.25,"n_evals_full":recipe.full_evals,"model_round":model_round});
        Ok(Played {
            samples: shard.samples,
            precision,
            width: recipe.width,
            depth: recipe.depth,
            evidence: json!({"lease_id":lease.lease_id,"run_id":run.id,
                    "round":model_round,"kind":"self_play_batch","game":run.game,"arm":run.arm,"model_artifact_sha256":digest}),
            arm: run.arm.clone(),
            digest: digest.to_owned(),
            result: json!({"model_rounds":[model_round],"evals_spent":evals,"games_count":games,"rows_count":m["rows"],
                    "signature_json":sig.to_string(),"shard_format":m["schema_version"]}),
            started,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[tokio::test]
    async fn releasing_the_actor_model_keeps_self_play_history() {
        let native = Native::new(Backend::Cuda, 0).unwrap();
        {
            let mut session = native.session.lock().await;
            session.model = Some((
                "XQ_b4c384".into(),
                "digest".into(),
                Box::new(tengen_infer::Uniform),
            ));
            session.history.insert(
                "run".into(),
                History {
                    epoch: 2,
                    cost: Some(500.0),
                    sequence: 3,
                    ..History::default()
                },
            );
        }

        native.release_model().await;

        let session = native.session.lock().await;
        assert!(session.model.is_none());
        let history = &session.history["run"];
        assert_eq!(
            (history.epoch, history.cost, history.sequence),
            (2, Some(500.0), 3)
        );
    }

    fn played(dir: &Path, digest: &str, precision: Precision) -> PlayedShard {
        let tmp = tempfile::tempdir_in(dir).unwrap();
        let weights = tmp.path().join("actor");
        std::fs::write(&weights, b"weights").unwrap();
        PlayedShard {
            _dir: tmp,
            weights,
            samples: vec![],
            precision,
            width: 64,
            depth: 2,
            logs: dir.join("logs"),
            evidence: json!({}),
            arm: "XQ_b4c384".into(),
            digest: digest.into(),
            result: json!({"model_rounds": [7], "evals_spent": 4096, "games_count": 3, "rows_count": 90, "signature_json": "{}"}),
            started: Instant::now(),
        }
    }

    #[tokio::test]
    async fn self_check_reuses_reference_networks_until_the_weights_change() {
        let loads = Arc::new(std::sync::Mutex::new(Vec::new()));
        let seen = Arc::clone(&loads);
        let checker = SelfChecker::new(
            SELF_CHECK_THREADS,
            Arc::new(move |_: &Path, precision: Precision| -> Result<Box<dyn Inference>> {
                seen.lock().unwrap().push(precision);
                Ok(Box::new(tengen_infer::Uniform))
            }),
        )
        .unwrap();
        let dir = tempfile::tempdir().unwrap();
        let metrics = crate::telemetry::new(None);
        let first = crate::telemetry::TASK
            .scope(metrics.clone(), checker.check(played(dir.path(), "d1", Precision::BFloat16)))
            .await
            .unwrap();
        assert_eq!(first["evals_spent"], 4096);
        assert!(first["self_check_sec"].as_f64().unwrap() >= 0.0);
        assert!(first["wall_sec"].as_f64().unwrap() >= first["self_check_sec"].as_f64().unwrap());
        let timings = crate::telemetry::snapshot(&metrics);
        assert!(timings["self_check"].as_f64().is_some(), "{timings}");
        assert_eq!(timings["self_check_outliers"], 0);
        checker.check(played(dir.path(), "d1", Precision::BFloat16)).await.unwrap();
        assert_eq!(*loads.lock().unwrap(), [Precision::Float32, Precision::BFloat16], "same weights: no reload");
        checker.check(played(dir.path(), "d2", Precision::BFloat16)).await.unwrap();
        checker.check(played(dir.path(), "d2", Precision::Float32)).await.unwrap();
        assert_eq!(
            *loads.lock().unwrap(),
            [Precision::Float32, Precision::BFloat16, Precision::Float32, Precision::BFloat16, Precision::Float32],
            "new weights or precision reload the references"
        );
        // The check runs on its own pool of SELF_CHECK_THREADS threads.
        assert_eq!(checker.pool.current_num_threads(), SELF_CHECK_THREADS);
    }

    #[tokio::test]
    async fn a_failed_reference_load_is_retried_with_the_next_shard() {
        let calls = Arc::new(std::sync::atomic::AtomicUsize::new(0));
        let count = Arc::clone(&calls);
        let checker = SelfChecker::new(
            1,
            Arc::new(move |_: &Path, _| -> Result<Box<dyn Inference>> {
                if count.fetch_add(1, std::sync::atomic::Ordering::SeqCst) == 0 {
                    anyhow::bail!("weights unreadable")
                }
                Ok(Box::new(tengen_infer::Uniform))
            }),
        )
        .unwrap();
        let dir = tempfile::tempdir().unwrap();
        let err = checker.check(played(dir.path(), "d1", Precision::Float32)).await.unwrap_err();
        assert!(err.to_string().contains("weights unreadable"));
        checker.check(played(dir.path(), "d1", Precision::Float32)).await.unwrap();
        assert_eq!(calls.load(std::sync::atomic::Ordering::SeqCst), 2);
    }

    #[test]
    fn read_recipe_uses_model_evals_full_unless_overridden() {
        let dir = tempfile::tempdir().unwrap();
        let weights = dir.path().join("model.safetensors");
        let cfg = json!({
            "arch": "u_dw_ray",
            "d_model": 384,
            "depth": 4,
            "value_bins": 3,
            "n_evals_full": 96,
            "replay_window_enabled": true,
            "p_full_mode": "uniform",
            "p_full_search": 0.25,
            "n_evals_fast": 1,
            "max_considered_actions": 16,
            "c_visit": 50.0,
            "c_scale": 1.0,
            "use_proof_bounds": true,
            "use_dag": false,
            "intra_tree_policy": true,
            "intra_tree_min_visits": 2,
            "intra_scale_mode": "prop",
            "tau_play_start": 0.25,
            "tau_play_end": 0.25,
            "fast_move_temp_early": 0.0,
            "fast_move_temp_end": 0.0,
            "promote_voluntary_end_fast": false,
            "train_fast_value_field": false,
            "balanced_opening_prob": 0.35,
            "balanced_opening_candidates": 8,
            "balanced_opening_draw_penalty": 0.30,
            "balanced_opening_temp": 0.15,
            "balanced_opening_eps": 0.15,
            "random_opening_prob": 0.15,
            "random_opening_max_plies": 2,
            "rgsc_prob": 0.15,
            "adaptive_loop_root_iters": null,
            "adaptive_loop_leaf_iters": null,
        });
        let header = serde_json::to_vec(&json!({
            "__metadata__": {
                "format": "tengen-actor-1",
                "game": "xiangqi",
                "arm": "XQ_b4c384",
                "config": cfg.to_string(),
            }
        }))
        .unwrap();
        let mut bytes = (header.len() as u64).to_le_bytes().to_vec();
        bytes.extend_from_slice(&header);
        std::fs::write(&weights, &bytes).unwrap();

        let auto_recipe = read_recipe(&weights, "xiangqi", "XQ_b4c384", &json!({})).unwrap();
        assert_eq!(auto_recipe.full_evals, 96);

        let pinned = read_recipe(&weights, "xiangqi", "XQ_b4c384", &json!({"n_evals_full": 128})).unwrap();
        assert_eq!(pinned.full_evals, 128);

        let with_swa_overrides = read_recipe(
            &weights,
            "xiangqi",
            "XQ_b4c384",
            &json!({"swa_scale": 24, "publish_swa_actor": "on"}),
        )
        .unwrap();
        assert_eq!(with_swa_overrides.full_evals, 96);

        let swa_header = serde_json::to_vec(&json!({
            "__metadata__": {
                "format": "tengen-actor-1",
                "game": "xiangqi",
                "arm": "XQ_b4c384",
                "weights_source": "swa",
                "swa_count": "24",
                "config": cfg.to_string(),
            }
        }))
        .unwrap();
        let mut swa_bytes = (swa_header.len() as u64).to_le_bytes().to_vec();
        swa_bytes.extend_from_slice(&swa_header);
        let swa_weights = dir.path().join("actor_swa.safetensors");
        std::fs::write(&swa_weights, &swa_bytes).unwrap();
        let swa_recipe = read_recipe(
            &swa_weights,
            "xiangqi",
            "XQ_b4c384",
            &json!({"swa_scale": 24, "publish_swa_actor": "on"}),
        )
        .unwrap();
        assert_eq!(swa_recipe.full_evals, 96);
    }
}
