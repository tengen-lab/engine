use anyhow::{bail, ensure, Context, Result};
use serde_json::{json, Value};
use sha2::{Digest, Sha256};
use std::{collections::HashMap, fmt, fs::File, io::Read, path::Path, sync::Arc, time::Instant};
use tengen_infer::{Backend, DeviceInfo, Inference, Precision};
use tengen_protocol::{TaskLease, TaskPayload};
use tengen_selfplay::{play, RegretPool, Task};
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
        Backend::OrtCuda => "ort-cuda",
        Backend::OrtWebGpu => "ort-webgpu",
    }
}

pub fn detect(device: &str) -> Result<(Backend, usize, DeviceInfo)> {
    let index = match device {
        "cuda" | "auto" => 0,
        v if v.starts_with("cuda:") => v[5..].parse().context("Invalid CUDA device index")?,
        _ => bail!("Native Xiangqi inference requires a GPU, device={device}"),
    };
    let mut reasons = vec![];
    for backend in [Backend::Cuda, Backend::OrtCuda, Backend::OrtWebGpu] {
        match tengen_infer::probe(backend, index) {
            Ok(info) => return Ok((backend, index, info)),
            Err(e) => reasons.push(format!("{}: {e:#}", name(backend))),
        }
    }
    bail!("{}", reasons.join(", "))
}

#[derive(Default)]
struct Session {
    model: Option<(String, String, Box<dyn Inference>)>,
    history: HashMap<String, (i64, RegretPool, f64, u64)>,
}

pub struct Native {
    backend: Backend,
    index: usize,
    session: Arc<Mutex<Session>>,
    pool: Arc<rayon::ThreadPool>,
}

struct Recipe {
    width: usize,
    depth: usize,
    parallel: usize,
    full_evals: usize,
}

fn read_recipe(path: &Path, game: &str, arm: &str, overrides: &Value) -> Result<Recipe> {
    if game != "xiangqi" || !matches!(arm, "XQ_b4c384" | "XQ_b6c512") {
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
    let expected = json!({
        "arch":"u_dw_ray", "value_bins":3, "replay_window_enabled":true, "p_full_mode":"uniform",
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
            .unwrap_or(32),
    })
}

impl Native {
    pub fn new(backend: Backend, index: usize) -> Result<Self> {
        Ok(Self {
            backend,
            index,
            session: Default::default(),
            pool: Arc::new(rayon::ThreadPoolBuilder::new().num_threads(2).build()?),
        })
    }

    pub async fn execute(
        &self,
        lease: &TaskLease,
        actor: &str,
        weights: &Path,
        output: &Path,
        work_dir: &Path,
        progress: &watch::Sender<ProgressSample>,
    ) -> Result<Value> {
        let actor = actor.to_owned();
        let lease = lease.clone();
        let weights = weights.to_owned();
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
        let raw = dir.path().join("shard.npz");
        let computed = tokio::task::spawn_blocking(move || {
            let work = || -> Result<_, anyhow::Error> {
                let result = session.play(
                    backend, index, &lease, &actor, &weights, &raw, &logs, &progress, &cancel,
                )?;
                Ok((dir, result))
            };
            pool.install(move || match metrics {
                Some(m) => crate::telemetry::TASK.sync_scope(m, work),
                None => work(),
            })
        })
        .await??;
        drop(active);
        tokio::fs::rename(computed.0.path().join("shard.npz"), output).await?;
        Ok(computed.1)
    }
}

impl Session {
    fn play(
        &mut self,
        backend: Backend,
        index: usize,
        lease: &TaskLease,
        actor: &str,
        weights: &Path,
        raw: &Path,
        logs: &Path,
        progress: &watch::Sender<ProgressSample>,
        cancel: &watch::Receiver<()>,
    ) -> Result<Value> {
        let TaskPayload::SelfPlayBatch {
            run,
            model_round,
            target_evals,
            model_download,
            config_overrides,
        } = &lease.payload
        else {
            bail!("Expected self-play lease");
        };
        let started = Instant::now();
        let recipe = read_recipe(weights, &run.game, &run.arm, config_overrides)?;
        let digest = model_download
            .sha256
            .as_deref()
            .context("Missing actor digest")?;
        let load = crate::telemetry::timer("load_model");
        if let Some((_, current, model)) = self.model.as_mut().filter(|(arm, _, _)| arm == &run.arm)
        {
            if current != digest {
                model.load(weights)?;
                *current = digest.to_owned();
            }
        } else {
            let model = tengen_infer::open(backend, index, weights)
                .map_err(|e| Unsupported(format!("Cannot initialize {}: {e:#}", name(backend))))?;
            self.model = Some((run.arm.clone(), digest.to_owned(), model));
        }
        drop(load);
        crate::telemetry::actor_backend(name(backend));
        let mut old = self.history.remove(&run.id).filter(|v| v.0 == run.epoch);
        let mut history = old
            .as_mut()
            .map(|v| std::mem::take(&mut v.1))
            .unwrap_or_default();
        let seq = old.as_ref().map_or(1, |v| v.3 + 1);
        let estimate = old.as_ref().map(|v| v.2).or_else(|| {
            (run.total_games > 0).then(|| run.total_evals as f64 / run.total_games as f64)
        });
        let model = &mut self.model.as_mut().unwrap().2;
        let key = format!("{}|{}|{}|{}", run.id, run.seed, model_round, lease.lease_id);
        let seed = u64::from_be_bytes(Sha256::digest(key.as_bytes())[..8].try_into().unwrap());
        let task = Task {
            actor: &actor,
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
        };
        let running = Instant::now();
        let mut last = None;
        let shard = play(raw, &task, &mut **model, &mut history, |n, g| {
            ensure!(cancel.has_changed().is_ok(), "Self-play lease cancelled");
            if last.is_none_or(|t: Instant| t.elapsed().as_secs() >= 1) {
                let sps = n as f64 / running.elapsed().as_secs_f64().max(1e-6);
                progress.send_replace(ProgressSample {
                    evals_done: n as u64,
                    games_done: g as u64,
                    sps,
                });
                last = Some(Instant::now());
            }
            Ok(())
        })?;
        crate::telemetry::add("run", running.elapsed().as_secs_f64() - shard.publish_sec);
        crate::telemetry::add("publish", shard.publish_sec);
        ensure!(cancel.has_changed().is_ok(), "Self-play lease cancelled");
        let load_reference = crate::telemetry::timer("load_model");
        let precision = model.precision();
        let mut high = tengen_infer::reference(weights, Precision::Float32)?;
        let mut low = if precision == Precision::Float32 {
            None
        } else {
            Some(tengen_infer::reference(weights, precision)?)
        };
        drop(load_reference);
        let checking = Instant::now();
        crate::native_check::check(
            &shard.samples,
            &mut *high,
            low.as_mut().map(|m| &mut **m as &mut dyn Inference),
            precision,
            recipe.width,
            recipe.depth,
            logs,
            weights,
            json!({"lease_id":lease.lease_id,"run_id":run.id,
                    "round":model_round,"kind":"self_play_batch","game":run.game,"arm":run.arm,"model_artifact_sha256":digest}),
        )?;
        let self_check = checking.elapsed().as_secs_f64();
        ensure!(cancel.has_changed().is_ok(), "Self-play lease cancelled");
        let m = shard.meta;
        let evals = m["evals"].as_u64().unwrap();
        let games = m["n_trajs_added"].as_u64().unwrap();
        self.history.insert(
            run.id.clone(),
            (run.epoch, history, evals as f64 / games as f64, seq),
        );
        let elapsed = started.elapsed().as_secs_f64();
        progress.send_replace(ProgressSample {
            evals_done: evals,
            games_done: games,
            sps: evals as f64 / elapsed,
        });
        crate::telemetry::measurements(
            &json!({"self_check":self_check,"evals":evals,"games":games,"rows":m["rows"],
                    "avg_game_length":shard.average_length,"avg_batch_size":shard.average_batch}),
        );
        let sig = json!({"game_name":run.game,"arch":"u_dw_ray","d_model":recipe.width,"depth":recipe.depth,
                    "continual":true,"tau_play":0.25,"n_evals_full":recipe.full_evals,"model_round":model_round});
        Ok(
            json!({"model_rounds":[model_round],"evals_spent":evals,"games_count":games,"rows_count":m["rows"],
                    "self_check_sec":self_check,"signature_json":sig.to_string(),"wall_sec":elapsed}),
        )
    }
}
