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
use tengen_protocol::{CompletionReport, TaskLease, TaskPayload};
use tengen_selfplay::{
    eval::{
        default_eval_budget, play_budget_probe, play_internal_eval, skips_external_with_pairs,
        BudgetProbeTask, EvalOpponentSpec, InternalEvalTask,
    },
    play, RegretPool, RootSample, Task,
};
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

/// Weights are in legacy PyTorch format rather than `tengen-actor-1` safetensors.
#[derive(Debug)]
pub struct LegacyWeights(String);

impl fmt::Display for LegacyWeights {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.0)
    }
}
impl std::error::Error for LegacyWeights {}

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
    model: Option<((String, String), String, Box<dyn Inference>)>,
    history: HashMap<String, History>,
}

#[derive(Default)]
struct History {
    epoch: i64,
    regrets: RegretPool,
    cost: Option<f64>,
    sequence: u64,
}

pub const GAMES: &[&str] = &["xiangqi", "gomoku15_multirule"];

pub fn supports_game(game: &str) -> bool {
    GAMES.contains(&game)
}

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
    key: (String, String, String, Precision),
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
    game: String,
    arm: String,
    digest: String,
    result: Value,
    started: Instant,
}

pub struct EvalOpponentFile {
    pub milestone: i64,
    pub sha256: String,
    pub pairs: Option<usize>,
    pub checkpoint_path: PathBuf,
}

struct CheckedEvalModel {
    weights: PathBuf,
    digest: String,
    samples: Vec<RootSample>,
    evidence: Value,
}

struct PlayedEval {
    /// Owns hard links to all weights checked by `SelfChecker::check_eval`, surviving lease dir cleanup on cancel.
    _dir: tempfile::TempDir,
    models: Vec<CheckedEvalModel>,
    precision: Precision,
    width: usize,
    depth: usize,
    logs: PathBuf,
    game: String,
    arm: String,
    milestone: i64,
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

    #[allow(clippy::too_many_arguments)]
    fn run_one_check(
        &self,
        game: &str,
        arm: &str,
        digest: &str,
        weights: &Path,
        samples: &[RootSample],
        precision: Precision,
        width: usize,
        depth: usize,
        logs: &Path,
        evidence: Value,
        total_outliers: &mut usize,
    ) -> Result<f64> {
        let key = (game.to_owned(), arm.to_owned(), digest.to_owned(), precision);
        let mut cached = self.references.lock().unwrap();
        if cached.as_ref().is_none_or(|r| r.key != key) {
            // Free the previous networks before loading the next ones.
            *cached = None;
            let _load = crate::telemetry::timer("load_model");
            let high = (self.load)(weights, Precision::Float32)?;
            let low = match precision {
                Precision::Float32 => None,
                precision => Some((self.load)(weights, precision)?),
            };
            *cached = Some(References { key, high, low });
        }
        let references = cached.as_mut().unwrap();
        let checking = Instant::now();
        let clock = crate::telemetry::timer("self_check");
        crate::native_check::check(
            samples,
            &mut *references.high,
            references.low.as_mut().map(|m| &mut **m as &mut dyn Inference),
            precision,
            width,
            depth,
            logs,
            weights,
            evidence,
            total_outliers,
        )?;
        drop(clock);
        Ok(checking.elapsed().as_secs_f64())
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
        let mut total_outliers = 0usize;
        let self_check = self.run_one_check(
            &played.game,
            &played.arm,
            &played.digest,
            &played.weights,
            &played.samples,
            played.precision,
            played.width,
            played.depth,
            &played.logs,
            played.evidence,
            &mut total_outliers,
        )?;
        crate::telemetry::measurements(&json!({"self_check": self_check}));
        let mut result = played.result;
        result["self_check_sec"] = json!(self_check);
        result["wall_sec"] = json!(played.started.elapsed().as_secs_f64());
        Ok(result)
    }

    async fn check_eval(
        &self,
        played: PlayedEval,
        cancel: watch::Receiver<()>,
    ) -> Result<CompletionReport> {
        let this = self.clone();
        let metrics = crate::telemetry::TASK.try_with(Arc::clone).ok();
        let pool = self.pool.clone();
        tokio::task::spawn_blocking(move || {
            let work = || -> Result<CompletionReport> {
                let _keep_weights = played._dir;
                let mut total_outliers = 0usize;
                let mut self_check = 0.0f64;
                for model in played.models {
                    ensure!(cancel.has_changed().is_ok(), "Eval lease cancelled");
                    if model.samples.is_empty() {
                        continue;
                    }
                    self_check += this.run_one_check(
                        &played.game,
                        &played.arm,
                        &model.digest,
                        &model.weights,
                        &model.samples,
                        played.precision,
                        played.width,
                        played.depth,
                        &played.logs,
                        model.evidence,
                        &mut total_outliers,
                    )?;
                }
                ensure!(cancel.has_changed().is_ok(), "Eval lease cancelled");
                crate::telemetry::measurements(&json!({
                    "self_check": self_check,
                    "self_check_outliers": total_outliers,
                }));
                Ok(CompletionReport::EvalDone {
                    self_check_sec: self_check,
                    milestone: played.milestone,
                    wall_sec: played.started.elapsed().as_secs_f64(),
                })
            };
            pool.install(move || match metrics {
                Some(m) => crate::telemetry::TASK.sync_scope(m, work),
                None => work(),
            })
        })
        .await?
    }
}

#[derive(Debug)]
struct Recipe {
    width: usize,
    depth: usize,
    parallel: usize,
    full_evals: usize,
    fast_evals: usize,
    max_considered_actions: usize,
}

#[derive(Debug)]
struct EvalRecipe {
    width: usize,
    depth: usize,
    our_evals: usize,
    max_considered_actions: usize,
}

fn read_actor_header(path: &Path, game: &str, arm: &str) -> Result<Value> {
    if !supports_game(game) {
        return Err(Unsupported(format!(
            "Native backend does not support game={game}, arm={arm}"
        ))
        .into());
    }
    let mut file = File::open(path)?;
    let mut size = [0; 8];
    file.read_exact(&mut size)?;
    if size.starts_with(b"PK\x03\x04") || size.starts_with(b"\x80\x02\x8a\x0a") {
        return Err(
            LegacyWeights("Legacy PyTorch actor weights require the Python driver".into()).into(),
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
    Ok(cfg)
}

fn parse_pos_int(v: &Value, k: &str) -> Result<usize> {
    v.as_u64()
        .and_then(|n| usize::try_from(n).ok())
        .or_else(|| v.as_str().and_then(|s| s.parse().ok()))
        .filter(|&n| n > 0)
        .with_context(|| format!("Invalid positive integer {k}"))
}

fn parse_i64_arg(v: &Value, k: &str) -> Result<i64> {
    v.as_i64()
        .or_else(|| v.as_str().and_then(|s| s.parse().ok()))
        .with_context(|| format!("Invalid integer config_overrides.{k}"))
}

fn parse_override_uint_min(v: &Value, k: &str, min: u64) -> Result<usize> {
    let n = v
        .as_u64()
        .filter(|&n| n >= min)
        .with_context(|| format!("config_overrides.{k} must be an integer >= {min}, got {v}"))?;
    Ok(usize::try_from(n)?)
}

/// Validates `config_overrides` identically to `scripts/run_hub_task.py:resolve_run_setup` and
/// `run_ladder` so native eval never silently accepts malformed overrides that Python would reject.
fn validate_eval_overrides(
    game: &str,
    overrides: &Value,
    allow_eval_budget: bool,
) -> Result<(usize, usize)> {
    let mut our_evals = default_eval_budget(game)?;
    let mut max_considered_actions = 16usize;
    if overrides.is_null() {
        return Ok((our_evals, max_considered_actions));
    }
    let map = overrides
        .as_object()
        .context("Invalid Hub config_overrides: expected object")?;
    for (key, val) in map {
        match key.as_str() {
            "n_parallel_sp" | "n_evals_full" | "root_buf_cap" | "lr_decay_rounds" => {
                let _ = parse_i64_arg(val, key)?;
            }
            "n_evals_fast" => {
                let _ = parse_override_uint_min(val, key, 1)?;
            }
            "max_considered_actions" => {
                max_considered_actions = parse_override_uint_min(val, key, 2)?;
            }
            "swa_scale" => {
                ensure!(
                    val.as_u64().is_some(),
                    "config_overrides.swa_scale must be a non-negative integer, got {val}"
                );
            }
            "publish_swa_actor" => {
                let mode = val.as_str().with_context(|| {
                    format!("config_overrides.publish_swa_actor must be 'on' or 'off', got {val}")
                })?;
                ensure!(
                    matches!(mode, "on" | "off"),
                    "config_overrides.publish_swa_actor must be 'on' or 'off', got {val}"
                );
                if mode == "on" {
                    let swa = map
                        .get("swa_scale")
                        .and_then(Value::as_u64)
                        .context("config_overrides.publish_swa_actor='on' requires swa_scale >= 1")?;
                    ensure!(
                        swa >= 1,
                        "config_overrides.publish_swa_actor='on' requires swa_scale >= 1"
                    );
                }
            }
            "compile_eval" | "compile_train" => {
                let mode = val.as_str().with_context(|| {
                    format!("Invalid config_overrides.{key}: expected string, got {val}")
                })?;
                ensure!(
                    matches!(mode, "on" | "off" | "default" | "reduce-overhead"),
                    "Invalid config_overrides.{key}: {mode:?}"
                );
            }
            "grad_checkpoint" => {
                let mode = val.as_str().with_context(|| {
                    format!("Invalid config_overrides.{key}: expected string, got {val}")
                })?;
                ensure!(
                    matches!(mode, "auto" | "on" | "off"),
                    "Invalid config_overrides.{key}: {mode:?}"
                );
            }
            "eval_mcts_evals" => {
                if allow_eval_budget {
                    let n = parse_i64_arg(val, "eval_mcts_evals")?;
                    ensure!(n >= 1, "eval_mcts_evals must be positive, got {n}");
                    our_evals = usize::try_from(n)?;
                }
            }
            "eval_pairs" => {}
            other => bail!("Unsupported config_overrides key {other}"),
        }
    }
    Ok((our_evals, max_considered_actions))
}

fn read_eval_recipe(
    path: &Path,
    game: &str,
    arm: &str,
    overrides: &Value,
    allow_eval_budget: bool,
) -> Result<EvalRecipe> {
    let cfg = read_actor_header(path, game, arm)?;
    for key in ["adaptive_loop_root_iters", "adaptive_loop_leaf_iters"] {
        if let Some(v) = cfg.get(key) {
            if !v.is_null() {
                return Err(Unsupported(format!("Unsupported eval config {key}={v}")).into());
            }
        }
    }
    let (our_evals, max_considered_actions) =
        validate_eval_overrides(game, overrides, allow_eval_budget)?;
    Ok(EvalRecipe {
        width: parse_pos_int(&cfg["d_model"], "d_model")?,
        depth: parse_pos_int(&cfg["depth"], "depth")?,
        our_evals,
        max_considered_actions,
    })
}

fn read_recipe(path: &Path, game: &str, arm: &str, overrides: &Value) -> Result<Recipe> {
    let cfg = read_actor_header(path, game, arm)?;
    let expected = json!({ "replay_window_enabled":true, "p_full_mode":"uniform",
        "p_full_search":0.25,"c_visit":50.,"c_scale":1.,
        "use_proof_bounds":true,"use_dag":false,"intra_tree_policy":true,"intra_tree_min_visits":2,"intra_scale_mode":"prop",
        "tau_play_start":0.25,"tau_play_end":0.25,"fast_move_temp_early":0.,"fast_move_temp_end":0.,
        "promote_voluntary_end_fast":false,"train_fast_value_field":false,
        "balanced_opening_candidates":8,"balanced_opening_draw_penalty":0.30,
        "balanced_opening_temp":0.15,"balanced_opening_eps":0.15,
        "rgsc_prob":0.15,"adaptive_loop_root_iters":null,"adaptive_loop_leaf_iters":null
    });
    for (key, val) in expected.as_object().unwrap() {
        if cfg.get(key) != Some(val) {
            return Err(
                Unsupported(format!("Unsupported self-play config {key}={}", cfg[key])).into(),
            );
        }
    }
    if cfg.get("fast_search_add_gumbel").is_some_and(|v| v != &json!(false)) {
        return Err(Unsupported(format!(
            "Unsupported self-play config fast_search_add_gumbel={}",
            cfg["fast_search_add_gumbel"]
        ))
        .into());
    }
    let opening_expected = match game {
        "xiangqi" => json!({
            "balanced_opening_prob": 0.35,
            "random_opening_prob": 0.15,
            "random_opening_max_plies": 2,
        }),
        "gomoku15_multirule" => json!({
            "balanced_opening_prob": 0.6,
            "random_opening_prob": 0.,
            "random_opening_max_plies": 4,
            "random_opening_box_margin": 3,
        }),
        other => {
            return Err(Unsupported(format!("Native backend does not support game={other}")).into());
        }
    };
    for (key, val) in opening_expected.as_object().unwrap() {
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
                    | "n_evals_fast"
                    | "max_considered_actions"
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
        fast_evals: overrides
            .get("n_evals_fast")
            .map(|v| parse_override_uint_min(v, "n_evals_fast", 1))
            .transpose()?
            .unwrap_or(1),
        max_considered_actions: overrides
            .get("max_considered_actions")
            .map(|v| parse_override_uint_min(v, "max_considered_actions", 2))
            .transpose()?
            .unwrap_or(16),
    })
}

impl Native {
    pub fn new(backend: Backend, index: usize) -> Result<Self> {
        let threads = std::thread::available_parallelism()
            .map(|n| n.get().saturating_sub(1).clamp(2, 8))
            .unwrap_or(4);
        Ok(Self {
            backend,
            index,
            session: Default::default(),
            pool: Arc::new(rayon::ThreadPoolBuilder::new().num_threads(threads).build()?),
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
                    game: played.game,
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

    /// Play a pure-internal Xiangqi milestone evaluation natively on the GPU, write `report_out`,
    /// and run the CPU device self-check on all sampled weights.
    #[allow(clippy::too_many_arguments)]
    pub async fn eval_milestone(
        &self,
        lease: &TaskLease,
        weights: &Path,
        opponents: &[EvalOpponentFile],
        report_out: &Path,
        work_dir: &Path,
        progress: &watch::Sender<ProgressSample>,
    ) -> Result<CompletionReport> {
        let lease = lease.clone();
        let dir = tempfile::Builder::new()
            .prefix(".native-eval-")
            .tempdir_in(work_dir.join("leases"))?;
        let owned_weights = dir.path().join("current");
        tokio::fs::hard_link(weights, &owned_weights).await?;
        let mut owned_opponents = Vec::with_capacity(opponents.len());
        for (i, o) in opponents.iter().enumerate() {
            let link = dir.path().join(format!("opponent-{i}"));
            tokio::fs::hard_link(&o.checkpoint_path, &link).await?;
            owned_opponents.push(EvalOpponentFile {
                milestone: o.milestone,
                sha256: o.sha256.clone(),
                pairs: o.pairs,
                checkpoint_path: link,
            });
        }
        let report_out = report_out.to_path_buf();
        let logs = work_dir.join("logs");
        let (backend, index) = (self.backend, self.index);
        let pool = self.pool.clone();
        let mut session = self.session.clone().lock_owned().await;
        let progress = progress.clone();
        // Dropping this future closes `active`, cancelling both GPU play and CPU self-check.
        let (active, cancel) = watch::channel(());
        let check_cancel = cancel.clone();
        let metrics = crate::telemetry::TASK.try_with(Arc::clone).ok();

        let played = tokio::task::spawn_blocking(move || {
            let work = || {
                session.eval_milestone(
                    backend,
                    index,
                    &lease,
                    dir,
                    &owned_weights,
                    &owned_opponents,
                    &report_out,
                    &logs,
                    &progress,
                    &cancel,
                )
            };
            pool.install(move || match metrics {
                Some(m) => crate::telemetry::TASK.sync_scope(m, work),
                None => work(),
            })
        })
        .await??;
        let done = self.checker.check_eval(played, check_cancel).await;
        drop(active);
        done
    }

    /// Play a horizontal budget probe (`to_evals` vs `from_evals`) natively on the GPU.
    pub async fn eval_budget_probe(
        &self,
        lease: &TaskLease,
        weights: &Path,
        progress: &watch::Sender<ProgressSample>,
    ) -> Result<CompletionReport> {
        let lease = lease.clone();
        let weights = weights.to_path_buf();
        let (backend, index) = (self.backend, self.index);
        let pool = self.pool.clone();
        let mut session = self.session.clone().lock_owned().await;
        let progress = progress.clone();
        let (active, cancel) = watch::channel(());
        let metrics = crate::telemetry::TASK.try_with(Arc::clone).ok();

        let report = tokio::task::spawn_blocking(move || {
            let mut work = || {
                session.eval_budget_probe(
                    backend,
                    index,
                    &lease,
                    &weights,
                    &progress,
                    &cancel,
                )
            };
            pool.install(move || match metrics {
                Some(m) => crate::telemetry::TASK.sync_scope(m, work),
                None => work(),
            })
        })
        .await??;
        drop(active);
        Ok(report)
    }
}

struct SlotGuard<'a>(&'a mut dyn Inference);
impl Drop for SlotGuard<'_> {
    fn drop(&mut self) {
        self.0.clear_slots();
    }
}

/// What the GPU session returns for a played shard.
struct Played {
    samples: Vec<RootSample>,
    precision: Precision,
    width: usize,
    depth: usize,
    evidence: Value,
    game: String,
    arm: String,
    digest: String,
    result: Value,
    started: Instant,
}

impl Session {
    fn ensure_primary(
        &mut self,
        backend: Backend,
        index: usize,
        game: &str,
        arm: &str,
        digest: &str,
        weights: &Path,
    ) -> Result<&mut Box<dyn Inference>> {
        let load = crate::telemetry::timer("load_model");
        if let Some(((cached_game, cached_arm), current, model)) = self.model.as_mut() {
            if cached_game != game || cached_arm != arm {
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
            self.model = Some(((game.to_owned(), arm.to_owned()), digest.to_owned(), model));
        }
        drop(load);
        Ok(&mut self.model.as_mut().unwrap().2)
    }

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
        self.ensure_primary(backend, index, &run.game, &run.arm, digest, weights)?;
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
            game: &run.game,
            actor,
            epoch: run.epoch,
            round: *model_round,
            seq,
            width: recipe.width,
            depth: recipe.depth,
            parallel: recipe.parallel,
            full_evals: recipe.full_evals,
            fast_evals: recipe.fast_evals,
            max_considered_actions: recipe.max_considered_actions,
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
            game: run.game.clone(),
            arm: run.arm.clone(),
            digest: digest.to_owned(),
            result: json!({"model_rounds":[model_round],"evals_spent":evals,"games_count":games,"rows_count":m["rows"],
                    "signature_json":sig.to_string(),"shard_format":m["schema_version"]}),
            started,
        })
    }

    #[allow(clippy::too_many_arguments)]
    fn eval_milestone(
        &mut self,
        backend: Backend,
        index: usize,
        lease: &TaskLease,
        dir: tempfile::TempDir,
        weights: &Path,
        opponents: &[EvalOpponentFile],
        report_out: &Path,
        logs: &Path,
        progress: &watch::Sender<ProgressSample>,
        cancel: &watch::Receiver<()>,
    ) -> Result<PlayedEval> {
        let TaskPayload::EvalMilestone {
            run,
            milestone,
            checkpoint_download,
            config_overrides,
            opponents: _,
        } = &lease.payload
        else {
            bail!("Expected EvalMilestone lease");
        };
        ensure!(cancel.has_changed().is_ok(), "Eval lease cancelled");
        if run.game != "xiangqi"
            || !skips_external_with_pairs(&run.game)
            || opponents.is_empty()
            || !opponents.iter().any(|o| o.pairs.is_some())
        {
            return Err(
                Unsupported("Native eval requires pure-internal Xiangqi ladder with opponent pairs".into())
                    .into(),
            );
        }
        let started = Instant::now();
        let recipe = read_eval_recipe(weights, &run.game, &run.arm, config_overrides, true)?;
        for opp in opponents {
            let _ = read_eval_recipe(&opp.checkpoint_path, &run.game, &run.arm, config_overrides, true)?;
        }
        let digest = checkpoint_download
            .sha256
            .as_deref()
            .context("Missing eval checkpoint digest")?;
        let model = self.ensure_primary(backend, index, &run.game, &run.arm, digest, weights)?;
        model.clear_slots();
        let guard = SlotGuard(&mut **model);

        let load_opps = crate::telemetry::timer("load_model");
        let mut specs = Vec::with_capacity(opponents.len());
        for opp in opponents {
            let slot = match guard.0.load_slot(&opp.checkpoint_path) {
                Ok(s) => s,
                Err(e) if e.is::<tengen_infer::NetworkChanged>() => {
                    return Err(Unsupported(format!(
                        "Opponent r{} has a different network spec than r{milestone}",
                        opp.milestone
                    ))
                    .into());
                }
                Err(e) if e.is::<tengen_infer::OutOfMemory>() => {
                    return Err(Unsupported(format!(
                        "Insufficient GPU memory for resident opponent r{}: {e}",
                        opp.milestone
                    ))
                    .into());
                }
                Err(e) => return Err(e),
            };
            specs.push(EvalOpponentSpec {
                milestone: opp.milestone,
                sha256: opp.sha256.clone(),
                pairs: opp.pairs,
                slot,
            });
        }
        drop(load_opps);

        let task = InternalEvalTask {
            run_id: &run.id,
            milestone: *milestone,
            our_evals: recipe.our_evals,
            max_considered_actions: recipe.max_considered_actions,
            opponents: &specs,
        };
        let running = Instant::now();
        let mut last = None;
        let eval_res = play_internal_eval(&task, guard.0, |evals, games| {
            ensure!(cancel.has_changed().is_ok(), "Eval lease cancelled");
            if last.is_none_or(|t: Instant| t.elapsed().as_secs() >= 1) {
                let seconds = running.elapsed().as_secs_f64();
                crate::telemetry::measurements(&json!({"run": seconds}));
                progress.send_replace(ProgressSample {
                    evals_done: evals as u64,
                    games_done: games as u64,
                    sps: evals as f64 / seconds.max(1e-6),
                });
                last = Some(Instant::now());
            }
            Ok(())
        });
        let precision = guard.0.precision();
        drop(guard);

        let spent = running.elapsed().as_secs_f64();
        let out = match eval_res {
            Ok(out) => out,
            Err(e) => {
                crate::telemetry::measurements(&json!({"run": spent}));
                self.model = None;
                return Err(e);
            }
        };
        ensure!(cancel.has_changed().is_ok(), "Eval lease cancelled");

        let publish_started = Instant::now();
        let tmp = report_out.with_extension("json.tmp");
        std::fs::write(&tmp, serde_json::to_vec(&out.report)?)?;
        std::fs::rename(&tmp, report_out)?;
        let publish_sec = publish_started.elapsed().as_secs_f64();

        progress.send_replace(ProgressSample {
            evals_done: out.total_evals as u64,
            games_done: out.total_games as u64,
            sps: out.total_evals as f64 / spent.max(1e-6),
        });
        crate::telemetry::measurements(&json!({
            "run": spent,
            "inference": out.inference_sec,
            "avg_inference_batch": out.average_inference_batch,
            "publish": publish_sec,
            "evals": out.total_evals,
            "games": out.total_games,
            "avg_game_length": out.avg_game_length,
        }));
        tracing::info!(
            milestone = *milestone,
            games = out.total_games,
            nn_rows = out.total_evals,
            avg_batch = format_args!("{:.1}", out.average_inference_batch),
            seconds = format_args!("{:.2}", spent),
            sps = format_args!("{:.1}", out.total_evals as f64 / spent.max(1e-6)),
            "Completed native internal Xiangqi evaluation"
        );

        // Check opponents first and current model last so SelfChecker keeps the latest model cached.
        let mut models = Vec::with_capacity(opponents.len() + 1);
        for (opp, samples) in opponents.iter().zip(out.opponent_samples) {
            models.push(CheckedEvalModel {
                weights: opp.checkpoint_path.clone(),
                digest: opp.sha256.clone(),
                samples,
                evidence: json!({
                    "lease_id": lease.lease_id,
                    "run_id": run.id,
                    "milestone": milestone,
                    "opponent_milestone": opp.milestone,
                    "kind": "eval_milestone",
                    "game": run.game,
                    "arm": run.arm,
                    "model_artifact_sha256": opp.sha256,
                }),
            });
        }
        models.push(CheckedEvalModel {
            weights: weights.to_path_buf(),
            digest: digest.to_owned(),
            samples: out.current_samples,
            evidence: json!({
                "lease_id": lease.lease_id,
                "run_id": run.id,
                "milestone": milestone,
                "kind": "eval_milestone",
                "game": run.game,
                "arm": run.arm,
                "model_artifact_sha256": digest,
            }),
        });

        Ok(PlayedEval {
            _dir: dir,
            models,
            precision,
            width: recipe.width,
            depth: recipe.depth,
            logs: logs.to_path_buf(),
            game: run.game.clone(),
            arm: run.arm.clone(),
            milestone: *milestone,
            started,
        })
    }

    fn eval_budget_probe(
        &mut self,
        backend: Backend,
        index: usize,
        lease: &TaskLease,
        weights: &Path,
        progress: &watch::Sender<ProgressSample>,
        cancel: &watch::Receiver<()>,
    ) -> Result<CompletionReport> {
        let TaskPayload::EvalBudgetProbe {
            run,
            probe_id: _,
            milestone: _,
            from_evals,
            to_evals,
            pairs,
            checkpoint_download,
            config_overrides,
        } = &lease.payload
        else {
            bail!("Expected EvalBudgetProbe lease");
        };
        ensure!(cancel.has_changed().is_ok(), "Budget probe lease cancelled");
        let started = Instant::now();
        let recipe = read_eval_recipe(weights, &run.game, &run.arm, config_overrides, false)?;
        let digest = checkpoint_download
            .sha256
            .as_deref()
            .context("Missing budget probe checkpoint digest")?;
        let model = self.ensure_primary(backend, index, &run.game, &run.arm, digest, weights)?;
        model.clear_slots();

        let task = BudgetProbeTask {
            game: &run.game,
            from_evals: usize::try_from(*from_evals).context("Invalid from_evals")?,
            to_evals: usize::try_from(*to_evals).context("Invalid to_evals")?,
            max_considered_actions: recipe.max_considered_actions,
            pairs: usize::try_from(*pairs).context("Invalid pairs")?,
        };
        let running = Instant::now();
        let mut last = None;
        let probe_res = play_budget_probe(&task, &mut **model, |evals, games| {
            ensure!(cancel.has_changed().is_ok(), "Budget probe lease cancelled");
            if last.is_none_or(|t: Instant| t.elapsed().as_secs() >= 1) {
                let seconds = running.elapsed().as_secs_f64();
                crate::telemetry::measurements(&json!({"run": seconds}));
                progress.send_replace(ProgressSample {
                    evals_done: evals as u64,
                    games_done: games as u64,
                    sps: evals as f64 / seconds.max(1e-6),
                });
                last = Some(Instant::now());
            }
            Ok(())
        });
        let spent = running.elapsed().as_secs_f64();
        let out = match probe_res {
            Ok(out) => out,
            Err(e) => {
                crate::telemetry::measurements(&json!({"run": spent}));
                self.model = None;
                return Err(e);
            }
        };
        ensure!(cancel.has_changed().is_ok(), "Budget probe lease cancelled");

        progress.send_replace(ProgressSample {
            evals_done: out.total_evals as u64,
            games_done: out.games as u64,
            sps: out.total_evals as f64 / spent.max(1e-6),
        });
        crate::telemetry::measurements(&json!({
            "run": spent,
            "inference": out.inference_sec,
            "avg_inference_batch": out.average_inference_batch,
            "evals": out.total_evals,
            "games": out.games,
        }));
        Ok(CompletionReport::BudgetProbeDone {
            games: u32::try_from(out.games)?,
            pairs: u32::try_from(out.pairs)?,
            wins: u32::try_from(out.wins)?,
            draws: u32::try_from(out.draws)?,
            losses: u32::try_from(out.losses)?,
            score: out.score,
            paired_se: out.paired_se,
            paired_lcb95: out.paired_lcb95,
            wilson_lcb95: out.wilson_lcb95,
            wall_sec: started.elapsed().as_secs_f64(),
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
                ("xiangqi".into(), "XQ_b4c384".into()),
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
            game: "xiangqi".into(),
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
        assert_eq!(
            (
                auto_recipe.full_evals,
                auto_recipe.fast_evals,
                auto_recipe.max_considered_actions
            ),
            (96, 1, 16)
        );

        let pinned = read_recipe(
            &weights,
            "xiangqi",
            "XQ_b4c384",
            &json!({"n_evals_full": 128, "n_evals_fast": 4, "max_considered_actions": 8}),
        )
        .unwrap();
        assert_eq!(
            (pinned.full_evals, pinned.fast_evals, pinned.max_considered_actions),
            (128, 4, 8)
        );

        // Removing overrides after a model was published with 8/4 must revert to 16/1, matching Python verifier.
        let mut published_8_4_cfg = cfg.clone();
        published_8_4_cfg["n_evals_fast"] = json!(4);
        published_8_4_cfg["max_considered_actions"] = json!(8);
        let weights_8_4 = dir.path().join("actor_8_4.safetensors");
        let h_8_4 = serde_json::to_vec(&json!({
            "__metadata__": {
                "format": "tengen-actor-1",
                "game": "xiangqi",
                "arm": "XQ_b4c384",
                "config": published_8_4_cfg.to_string(),
            }
        }))
        .unwrap();
        let mut b_8_4 = (h_8_4.len() as u64).to_le_bytes().to_vec();
        b_8_4.extend_from_slice(&h_8_4);
        std::fs::write(&weights_8_4, &b_8_4).unwrap();
        let reverted = read_recipe(&weights_8_4, "xiangqi", "XQ_b4c384", &json!({})).unwrap();
        assert_eq!(
            (reverted.full_evals, reverted.fast_evals, reverted.max_considered_actions),
            (96, 1, 16)
        );

        for bad in [
            json!({"n_evals_fast": 0}),
            json!({"n_evals_fast": -1}),
            json!({"n_evals_fast": 1.5}),
            json!({"n_evals_fast": "4"}),
            json!({"n_evals_fast": true}),
            json!({"max_considered_actions": 0}),
            json!({"max_considered_actions": 1}),
            json!({"max_considered_actions": "8"}),
            json!({"max_considered_actions": false}),
        ] {
            assert!(
                read_recipe(&weights, "xiangqi", "XQ_b4c384", &bad).is_err(),
                "expected rejection for {bad}"
            );
        }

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

    #[test]
    fn read_eval_recipe_accepts_minimal_header_and_rejects_legacy_pt() {
        let dir = tempfile::tempdir().unwrap();
        let weights = dir.path().join("eval.safetensors");
        // Note: omits self-play-only hyperparameters; eval recipe should still accept it.
        let cfg = json!({
            "arch": "u_dw_ray",
            "d_model": 512,
            "depth": 18,
            "value_bins": 3,
        });
        let header = serde_json::to_vec(&json!({
            "__metadata__": {
                "format": "tengen-actor-1",
                "game": "xiangqi",
                "arm": "XQ_b6c512",
                "config": cfg.to_string(),
            }
        }))
        .unwrap();
        let mut bytes = (header.len() as u64).to_le_bytes().to_vec();
        bytes.extend_from_slice(&header);
        std::fs::write(&weights, &bytes).unwrap();

        let default_r =
            read_eval_recipe(&weights, "xiangqi", "XQ_b6c512", &json!({}), true).unwrap();
        assert_eq!(
            (
                default_r.width,
                default_r.depth,
                default_r.our_evals,
                default_r.max_considered_actions
            ),
            (512, 18, 64, 16)
        );

        let custom_r = read_eval_recipe(
            &weights,
            "xiangqi",
            "XQ_b6c512",
            &json!({
                "eval_mcts_evals": 129,
                "swa_scale": 0,
                "compile_eval": "default",
                "n_evals_fast": 4,
                "max_considered_actions": 8
            }),
            true,
        )
        .unwrap();
        assert_eq!(custom_r.our_evals, 129);
        assert_eq!(custom_r.max_considered_actions, 8);

        // Budget probe ignores eval_mcts_evals as budget while still validating override schema.
        let probe_r = read_eval_recipe(
            &weights,
            "xiangqi",
            "XQ_b6c512",
            &json!({"eval_mcts_evals": 129, "swa_scale": 0, "max_considered_actions": 8, "n_evals_fast": 4}),
            false,
        )
        .unwrap();
        assert_eq!(probe_r.our_evals, 64);
        assert_eq!(probe_r.max_considered_actions, 8);

        // Invalid overrides must be rejected just like Python resolve_run_setup / run_ladder.
        for bad in [
            json!({"compile_eval": "typo"}),
            json!({"unknown_key": 1}),
            json!({"eval_mcts_evals": null}),
            json!({"eval_mcts_evals": 0}),
            json!({"publish_swa_actor": "on", "swa_scale": 0}),
            json!({"n_evals_fast": 0}),
            json!({"n_evals_fast": "4"}),
            json!({"n_evals_fast": true}),
            json!({"max_considered_actions": 1}),
            json!({"max_considered_actions": 0}),
            json!({"max_considered_actions": "8"}),
        ] {
            assert!(
                read_eval_recipe(&weights, "xiangqi", "XQ_b6c512", &bad, true).is_err(),
                "expected rejection for {bad}"
            );
        }

        assert!(
            read_eval_recipe(&weights, "go9", "GO9_b4c384", &json!({}), true)
                .unwrap_err()
                .is::<Unsupported>()
        );

        let legacy = dir.path().join("legacy.pt");
        std::fs::write(&legacy, b"PK\x03\x04not-safetensors").unwrap();
        assert!(
            read_eval_recipe(&legacy, "xiangqi", "XQ_b6c512", &json!({}), true)
                .unwrap_err()
                .is::<LegacyWeights>()
        );
    }

    #[tokio::test]
    async fn check_eval_checks_opponents_and_current_and_sums_outliers() {
        let loads = Arc::new(std::sync::Mutex::new(Vec::new()));
        let seen = Arc::clone(&loads);
        let checker = SelfChecker::new(
            2,
            Arc::new(move |path: &Path, precision: Precision| -> Result<Box<dyn Inference>> {
                seen.lock()
                    .unwrap()
                    .push((path.file_name().unwrap().to_string_lossy().into_owned(), precision));
                Ok(Box::new(tengen_infer::Uniform))
            }),
        )
        .unwrap();
        let dir = tempfile::tempdir().unwrap();
        let eval_dir = tempfile::tempdir_in(dir.path()).unwrap();
        let opp_path = eval_dir.path().join("opp.safetensors");
        let cur_path = eval_dir.path().join("cur.safetensors");
        std::fs::write(&opp_path, b"opp").unwrap();
        std::fs::write(&cur_path, b"cur").unwrap();
        let ok_sample = RootSample {
            tokens: vec![0],
            legal: vec![1, 1],
            tau: 1.0,
            log_pi: vec![-2f32.ln(); 2],
            value: 0.0,
            draw: 1.0 / 3.0,
        };
        let mut bad_sample = ok_sample.clone();
        bad_sample.value = 1.0;

        let played = PlayedEval {
            _dir: eval_dir,
            models: vec![
                CheckedEvalModel {
                    weights: opp_path.clone(),
                    digest: "opp_d".into(),
                    samples: vec![ok_sample.clone(), bad_sample.clone()],
                    evidence: json!({"opponent_milestone": 100}),
                },
                CheckedEvalModel {
                    weights: opp_path,
                    digest: "empty_d".into(),
                    samples: vec![],
                    evidence: json!({"opponent_milestone": 200}),
                },
                CheckedEvalModel {
                    weights: cur_path,
                    digest: "cur_d".into(),
                    samples: vec![ok_sample.clone(), bad_sample.clone()],
                    evidence: json!({"milestone": 300}),
                },
            ],
            precision: Precision::Float32,
            width: 512,
            depth: 18,
            logs: dir.path().join("logs"),
            game: "xiangqi".into(),
            arm: "XQ_b6c512".into(),
            milestone: 300,
            started: Instant::now(),
        };

        let (_active, cancel) = watch::channel(());
        let metrics = crate::telemetry::new(None);
        let report = crate::telemetry::TASK
            .scope(metrics.clone(), checker.check_eval(played, cancel))
            .await
            .unwrap();
        match report {
            CompletionReport::EvalDone {
                milestone,
                self_check_sec,
                wall_sec,
            } => {
                assert_eq!(milestone, 300);
                assert!(self_check_sec >= 0.0);
                assert!(wall_sec >= self_check_sec);
            }
            other => panic!("unexpected report: {other:?}"),
        }
        let timings = crate::telemetry::snapshot(&metrics);
        assert_eq!(timings["self_check_outliers"], 2);
        assert_eq!(
            *loads.lock().unwrap(),
            vec![
                ("opp.safetensors".to_owned(), Precision::Float32),
                ("cur.safetensors".to_owned(), Precision::Float32),
            ]
        );

        // Failing on the second model (1 outlier + 2 outliers) must record cumulative 3 outliers.
        let fail_dir = tempfile::tempdir_in(dir.path()).unwrap();
        let p1 = fail_dir.path().join("m1.safetensors");
        let p2 = fail_dir.path().join("m2.safetensors");
        std::fs::write(&p1, b"m1").unwrap();
        std::fs::write(&p2, b"m2").unwrap();
        std::fs::create_dir_all(dir.path().join("logs")).unwrap();
        let failing = PlayedEval {
            _dir: fail_dir,
            models: vec![
                CheckedEvalModel {
                    weights: p1,
                    digest: "m1".into(),
                    samples: vec![ok_sample.clone(), bad_sample.clone()],
                    evidence: json!({}),
                },
                CheckedEvalModel {
                    weights: p2,
                    digest: "m2".into(),
                    samples: vec![bad_sample.clone(), bad_sample.clone()],
                    evidence: json!({}),
                },
            ],
            precision: Precision::Float32,
            width: 512,
            depth: 18,
            logs: dir.path().join("logs"),
            game: "xiangqi".into(),
            arm: "XQ_b6c512".into(),
            milestone: 300,
            started: Instant::now(),
        };
        let (_a2, c2) = watch::channel(());
        let fail_metrics = crate::telemetry::new(None);
        let err = crate::telemetry::TASK
            .scope(fail_metrics.clone(), checker.check_eval(failing, c2))
            .await
            .unwrap_err();
        assert!(err.to_string().starts_with("device_self_check_failed"));
        assert_eq!(crate::telemetry::snapshot(&fail_metrics)["self_check_outliers"], 3);

        // Dropping the cancel sender stops check_eval before loading models.
        let cancel_dir = tempfile::tempdir_in(dir.path()).unwrap();
        let p3 = cancel_dir.path().join("m3.safetensors");
        std::fs::write(&p3, b"m3").unwrap();
        let cancelled = PlayedEval {
            _dir: cancel_dir,
            models: vec![CheckedEvalModel {
                weights: p3,
                digest: "m3".into(),
                samples: vec![ok_sample],
                evidence: json!({}),
            }],
            precision: Precision::Float32,
            width: 512,
            depth: 18,
            logs: dir.path().join("logs"),
            game: "xiangqi".into(),
            arm: "XQ_b6c512".into(),
            milestone: 300,
            started: Instant::now(),
        };
        let (a3, c3) = watch::channel(());
        drop(a3);
        let err = checker.check_eval(cancelled, c3).await.unwrap_err();
        assert!(err.to_string().contains("cancelled"), "{err}");
    }

    #[test]
    fn gomoku15_multirule_recipes_and_game_support() {
        assert!(supports_game("xiangqi"));
        assert!(supports_game("gomoku15_multirule"));
        assert!(!supports_game("go9"));

        let dir = tempfile::tempdir().unwrap();
        let write_header = |name: &str, game: &str, arm: &str, cfg: &Value| {
            let path = dir.path().join(name);
            let header = serde_json::to_vec(&json!({
                "__metadata__": {
                    "format": "tengen-actor-1",
                    "game": game,
                    "arm": arm,
                    "config": cfg.to_string(),
                }
            }))
            .unwrap();
            let mut bytes = (header.len() as u64).to_le_bytes().to_vec();
            bytes.extend_from_slice(&header);
            std::fs::write(&path, &bytes).unwrap();
            path
        };

        let mut cfg = json!({
            "arch": "u_dw_ray",
            "d_model": 320,
            "depth": 9,
            "value_bins": 3,
            "n_evals_full": 32,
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
            "balanced_opening_prob": 0.6,
            "balanced_opening_candidates": 8,
            "balanced_opening_draw_penalty": 0.30,
            "balanced_opening_temp": 0.15,
            "balanced_opening_eps": 0.15,
            "random_opening_prob": 0.0,
            "random_opening_max_plies": 4,
            "random_opening_box_margin": 3,
            "rgsc_prob": 0.15,
            "adaptive_loop_root_iters": null,
            "adaptive_loop_leaf_iters": null,
        });
        let ok_path = write_header("gm.safetensors", "gomoku15_multirule", "GM15_b3c320", &cfg);
        let recipe = read_recipe(&ok_path, "gomoku15_multirule", "GM15_b3c320", &json!({})).unwrap();
        assert_eq!(
            (recipe.width, recipe.depth, recipe.full_evals, recipe.parallel),
            (320, 9, 32, 256)
        );

        let eval_r =
            read_eval_recipe(&ok_path, "gomoku15_multirule", "GM15_b3c320", &json!({}), false)
                .unwrap();
        assert_eq!((eval_r.width, eval_r.depth, eval_r.our_evals), (320, 9, 64));

        // Wrong box margin must be rejected as Unsupported.
        cfg["random_opening_box_margin"] = json!(0);
        let bad_margin = write_header("gm_bad.safetensors", "gomoku15_multirule", "GM15_b3c320", &cfg);
        assert!(
            read_recipe(&bad_margin, "gomoku15_multirule", "GM15_b3c320", &json!({}))
                .unwrap_err()
                .is::<Unsupported>()
        );
    }
}
