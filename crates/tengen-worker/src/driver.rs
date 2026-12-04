use anyhow::{anyhow, Context, Result};
use futures_util::{stream, StreamExt, TryStreamExt};
use reqwest::Client;
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use std::future::Future;
use std::path::{Path, PathBuf};
use std::collections::HashMap;
use tokio::sync::Mutex;
use tengen_protocol::{LiveSession, VerifyModel};
use crate::executor::Executor;
use crate::resume_uploader::{stage_resume_file, ResumeUploadJob, ResumeUploader};
use tengen_games::{find_game_descriptor, GameKind, GameState};
use tengen_protocol::{ArtifactKind, CompletionReport, EvalOpponent, SampleGameRecord, EvalOutcome, RejectReason, ShardOutcome, ShardVerdict, ShardInput, TaskLease, TaskPayload};
use tokio::sync::watch;

use crate::artifacts::{download_model,unpack,download_resume,Corrupt};
use crate::cache::{ensure_downloaded, upload_artifact, ChecksumMismatch};
use crate::engines::EnginePaths;
use tengen_selfplay::npy_npz::{write_npz_file, NpyArray};

const MAX_SHARD_DOWNLOAD_CONCURRENCY: usize = 6;
const MAX_VERIFY_MODEL_DOWNLOAD_CONCURRENCY: usize = 4;

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct ProgressSample {
    pub evals_done: u64,
    pub games_done: u64,
    pub sps: f64,
}

async fn download_eval_opponents(
    client: &Client,
    hub_url: &str,
    cache_dir: &Path,
    dir: &Path,
    opponents: &[EvalOpponent],
) -> Result<Vec<Value>> {
    let mut inputs = Vec::with_capacity(opponents.len());
    for (index, opponent) in opponents.iter().enumerate() {
        let artifact = &opponent.checkpoint_download;
        let digest = artifact.sha256.as_deref().context("Missing eval opponent fingerprint")?;
        let path = dir.join(format!("opponent-{index}.pt"));
        download_model(client, hub_url, cache_dir, artifact, &path).await?;
        let mut input = json!({"milestone":opponent.milestone, "sha256":digest, "checkpoint_path":path});
        if let Some(pairs) = opponent.pairs {
            input["pairs"] = json!(pairs);
        }
        inputs.push(input);
    }
    Ok(inputs)
}

/// Download one shard; `false` when its content is not what its producer declared. One bad shard must not fail the
/// learn task: the Hub would offer the same shards again and the run would never advance.
async fn download_shard(
    client: &Client,
    hub_url: &str,
    cache_dir: &Path,
    shard: &ShardInput,
    dest: &Path,
    raw_limit: u64,
) -> Result<bool> {
    if !shard.sha256.as_deref().is_some_and(|s| s.len()==64 && s.bytes().all(|b|b.is_ascii_hexdigit())) || !shard.size_bytes.is_some_and(|n| n <= crate::artifacts::SHARD_WIRE_LIMIT) {
        return Ok(false);
    }
    let wire = dest.with_added_extension("zst");
    match ensure_downloaded(client, hub_url, cache_dir, &shard.url, shard.sha256.as_deref(), shard.size_bytes, &wire).await {
        Ok((_, size)) if Some(size) == shard.size_bytes => match unpack(&wire,dest,ArtifactKind::Shard,raw_limit).await {
            Ok(()) => Ok(true),
            Err(e) if e.is::<Corrupt>() => Ok(false),
            Err(e) => Err(e),
        },
        Ok(_) => Ok(false),
        Err(err) if (err.is::<ChecksumMismatch>() || err.is::<Corrupt>()) => {
            tracing::warn!(shard_id = %shard.shard_id, error = %err, "Rejecting shard");
            Ok(false)
        }
        Err(err) => Err(err),
    }
}

fn corrupt_shard(sh: &ShardInput) -> ShardVerdict {
    ShardVerdict { max_numeric_ratio: None, shard_id: sh.shard_id.clone(), outcome: ShardOutcome::Rejected, reason_code: Some(RejectReason::Corrupt), games_skipped: 0,
        reason: Some("Shard bytes do not match the declared file".into()), log_e: None,
        evals_verified: 0, games_verified: 0, outcomes: Vec::new() }
}

async fn download_shards_concurrent(
    client: &Client,
    hub_url: &str,
    cache_dir: &Path,
    shards_dir: &Path,
    shards: &[ShardInput],
    limits: &[u64],
) -> Result<Vec<(PathBuf, bool)>> {
    anyhow::ensure!(
        shards.len() == limits.len(),
        "Shard limit count ({}) differs from shard count ({})",
        limits.len(),
        shards.len()
    );
    stream::iter(0..shards.len())
        .map(|idx| async move {
            let sh = &shards[idx];
            let limit = limits[idx];
            let p = shards_dir.join(format!("{idx:04}_{}.npz", sh.shard_id));
            let intact = download_shard(client, hub_url, cache_dir, sh, &p, limit).await?;
            Ok::<_, anyhow::Error>((p, intact))
        })
        .buffered(MAX_SHARD_DOWNLOAD_CONCURRENCY)
        .try_collect()
        .await
}

async fn download_verify_models_concurrent(
    client: &Client,
    hub_url: &str,
    cache_dir: &Path,
    input_dir: &Path,
    verify_models: &[VerifyModel],
) -> Result<Vec<Value>> {
    stream::iter(0..verify_models.len())
        .map(|idx| async move {
            let model = &verify_models[idx];
            let path = input_dir.join(format!("verify_{idx:04}_round_{}.pt", model.round));
            let artifact = tengen_protocol::ArtifactDownload {
                url: model.url.clone(),
                sha256: Some(model.sha256.clone()),
                size_bytes: Some(model.size_bytes),
                filename: model.filename.clone(),
            };
            download_model(client, hub_url, cache_dir, &artifact, &path).await?;
            Ok::<_, anyhow::Error>(json!({
                "round": model.round,
                "path": path,
                "sha256": model.sha256,
            }))
        })
        .buffered(MAX_VERIFY_MODEL_DOWNLOAD_CONCURRENCY)
        .try_collect()
        .await
}

pub trait RuntimeDriver: Send + Sync {
    fn driver_name(&self) -> &'static str;

    fn execute_selfplay(
        &self,
        work_dir: &Path,
        client: &Client,
        hub_url: &str,
        api_token: &str,
        cache_dir: &Path,
        lease: &TaskLease,
        progress: &watch::Sender<ProgressSample>,
    ) -> impl Future<Output = Result<CompletionReport>> + Send;

    fn execute_eval(
        &self,
        work_dir: &Path,
        client: &Client,
        hub_url: &str,
        api_token: &str,
        cache_dir: &Path,
        lease: &TaskLease,
        progress: &watch::Sender<ProgressSample>,
    ) -> impl Future<Output = Result<CompletionReport>> + Send;

    fn execute_learn(
        &self,
        work_dir: &Path,
        client: &Client,
        hub_url: &str,
        api_token: &str,
        cache_dir: &Path,
        lease: &TaskLease,
        progress: &watch::Sender<ProgressSample>,
    ) -> impl Future<Output = Result<CompletionReport>> + Send;

    fn execute_lease(
        &self,
        work_dir: &Path,
        client: &Client,
        hub_url: &str,
        api_token: &str,
        cache_dir: &Path,
        lease: &TaskLease,
        progress: &watch::Sender<ProgressSample>,
    ) -> impl Future<Output = Result<CompletionReport>> + Send {
        async move {
            match &lease.payload {
                TaskPayload::Import {..} => Err(anyhow!("Use tengen import to supply the source checkpoint")),
                TaskPayload::SelfPlayBatch { .. } => {
                    self.execute_selfplay(
                        work_dir, client, hub_url, api_token, cache_dir, lease, progress,
                    )
                    .await
                }
                TaskPayload::EvalMilestone { .. } | TaskPayload::VerifyEval { .. } => {
                    self.execute_eval(
                        work_dir, client, hub_url, api_token, cache_dir, lease, progress,
                    )
                    .await
                }
                TaskPayload::LearnRound { .. } => {
                    self.execute_learn(
                        work_dir, client, hub_url, api_token, cache_dir, lease, progress,
                    )
                    .await
                }
            }
        }
    }
}

pub enum AnyDriver {
    Network(NetworkDriver),
    RustRollout(RustRolloutDriver),
}

impl AnyDriver {
    fn resume_uploader(&self) -> &ResumeUploader {
        match self {
            Self::Network(d) => &d.resume_uploader,
            Self::RustRollout(d) => &d.resume_uploader,
        }
    }
    pub async fn commit_staged_resume(&self, lease_id: &str) {
        self.resume_uploader().commit_staged(lease_id).await;
    }
    pub async fn discard_staged_resume(&self, lease_id: &str) {
        self.resume_uploader().discard_staged(lease_id).await;
    }
    pub async fn flush_pending_uploads(&self) {
        self.resume_uploader().flush().await;
    }
    pub async fn abort_pending_uploads(&self) {
        self.resume_uploader().abort().await;
    }
    pub fn is_session_saved(&self, run_id: &str, epoch: i64, round: i64) -> bool {
        self.resume_uploader().is_session_saved(run_id, epoch, round)
    }
    pub fn has_pending_uploads(&self) -> bool {
        self.resume_uploader().has_pending_uploads()
    }
    pub fn has_pending_for_missing_session(&self, live: &[LiveSession]) -> bool {
        self.resume_uploader().has_pending_for_missing_session(live)
    }
    pub async fn live_sessions(&self) -> Vec<LiveSession> {
        match self {
            Self::Network(d) => d.executor.sessions().await,
            Self::RustRollout(d)=>d.sessions.lock().await.values().cloned().collect(),
        }
    }
    pub async fn discard_learning_session(&self, run: &tengen_protocol::RunSummary) {
        match self {
            Self::Network(d) => {
                if d.executor.sessions().await.iter().any(|s| s.run_id == run.id) {
                    let (progress, _) = watch::channel(ProgressSample::default());
                    let task = json!({"kind":"discard_learning_session", "run":run, "device":"cpu"});
                    if let Err(e) = d.invoke_python_runner(task, &progress).await {
                        tracing::warn!(error=%e,"Cannot confirm session removal; stopping executor");
                        d.executor.stop().await;
                    }
                }
            }
            Self::RustRollout(d) => { d.sessions.lock().await.remove(&run.id); }
        }
    }
}

impl RuntimeDriver for AnyDriver {
    fn driver_name(&self) -> &'static str {
        match self {
            AnyDriver::Network(d) => d.driver_name(),
            AnyDriver::RustRollout(d) => d.driver_name(),
        }
    }

    async fn execute_selfplay(
        &self,
        work_dir: &Path,
        client: &Client,
        hub_url: &str,
        api_token: &str,
        cache_dir: &Path,
        lease: &TaskLease,
        progress: &watch::Sender<ProgressSample>,
    ) -> Result<CompletionReport> {
        match self {
            AnyDriver::Network(d) => {
                d.execute_selfplay(
                    work_dir, client, hub_url, api_token, cache_dir, lease, progress,
                )
                .await
            }
            AnyDriver::RustRollout(d) => {
                d.execute_selfplay(
                    work_dir, client, hub_url, api_token, cache_dir, lease, progress,
                )
                .await
            }
        }
    }

    async fn execute_eval(
        &self,
        work_dir: &Path,
        client: &Client,
        hub_url: &str,
        api_token: &str,
        cache_dir: &Path,
        lease: &TaskLease,
        progress: &watch::Sender<ProgressSample>,
    ) -> Result<CompletionReport> {
        match self {
            AnyDriver::Network(d) => {
                d.execute_eval(
                    work_dir, client, hub_url, api_token, cache_dir, lease, progress,
                )
                .await
            }
            AnyDriver::RustRollout(d) => {
                d.execute_eval(
                    work_dir, client, hub_url, api_token, cache_dir, lease, progress,
                )
                .await
            }
        }
    }

    async fn execute_learn(
        &self,
        work_dir: &Path,
        client: &Client,
        hub_url: &str,
        api_token: &str,
        cache_dir: &Path,
        lease: &TaskLease,
        progress: &watch::Sender<ProgressSample>,
    ) -> Result<CompletionReport> {
        match self {
            AnyDriver::Network(d) => {
                d.execute_learn(
                    work_dir, client, hub_url, api_token, cache_dir, lease, progress,
                )
                .await
            }
            AnyDriver::RustRollout(d) => {
                d.execute_learn(
                    work_dir, client, hub_url, api_token, cache_dir, lease, progress,
                )
                .await
            }
        }
    }
}

pub struct NetworkDriver {
    pub native: Option<crate::native::Native>,
    pub auto: bool,
    pub executor: Executor,
    pub python_bin: String,
    pub engines: EnginePaths,
    pub engine_dir: Option<PathBuf>,
    pub device: String,
    pub node_id: String,
    pub resume_uploader: ResumeUploader,
}

impl NetworkDriver {
    pub fn resolve_engine_dir(explicit: Option<&Path>) -> Result<PathBuf> {
        if let Some(dir) = explicit {
            if dir.join("scripts/run_hub_task.py").exists() {
                return Ok(dir.to_path_buf());
            }
            return Err(anyhow!(
                "Provided --engine-dir {} does not contain scripts/run_hub_task.py",
                dir.display()
            ));
        }
        if let Ok(env_dir) = std::env::var("TENGEN_ENGINE_DIR") {
            let p = PathBuf::from(env_dir);
            if p.join("scripts/run_hub_task.py").exists() {
                return Ok(p);
            }
        }
        if let Ok(cwd) = std::env::current_dir() {
            for ancestor in cwd.ancestors() {
                if ancestor.join("scripts/run_hub_task.py").exists() {
                    return Ok(ancestor.to_path_buf());
                }
            }
        }
        if let Ok(exe) = std::env::current_exe() {
            for ancestor in exe.ancestors() {
                if ancestor.join("scripts/run_hub_task.py").exists() {
                    return Ok(ancestor.to_path_buf());
                }
            }
        }
        Err(anyhow!(
            "Could not locate scripts/run_hub_task.py. Pass --engine-dir <path> or use --driver rust-rollout."
        ))
    }

    pub(crate) async fn invoke_python_runner(&self,task_spec:Value,progress:&watch::Sender<ProgressSample>) -> Result<Value> {
        crate::telemetry::actor_backend("pytorch");
        let engine = self.engine_dir.as_deref().context("This task needs a Python engine. Run tengen setup --with-learner or provide --engine-dir")?;
        self.executor.invoke(&self.python_bin,engine,&self.engines,task_spec,progress).await
    }

}

impl RuntimeDriver for NetworkDriver {
    fn driver_name(&self) -> &'static str {
        "pytorch"
    }

    async fn execute_selfplay(
        &self,
        work_dir: &Path,
        client: &Client,
        hub_url: &str,
        api_token: &str,
        cache_dir: &Path,
        lease: &TaskLease,
        progress: &watch::Sender<ProgressSample>,
    ) -> Result<CompletionReport> {
        let TaskPayload::SelfPlayBatch {
            run,
            model_round,
            target_evals,
            model_download,
            config_overrides,
        } = &lease.payload
        else {
            return Err(anyhow!("Expected SelfPlayBatch payload"));
        };

        let lease_dir = work_dir.join("leases").join(&lease.lease_id);
        let input_dir = lease_dir.join("inputs");
        let output_dir = lease_dir.join("outputs");
        tokio::fs::create_dir_all(&output_dir).await?;

        crate::telemetry::actor_backend(self.native.as_ref().map_or("pytorch", crate::native::Native::backend_name));
        let model_path = input_dir.join(&model_download.filename);
        download_model(client,hub_url,cache_dir,model_download,&model_path).await?;

        let shard_out = output_dir.join("shard.npz");
        let spec = json!({
            "kind": "self_play_batch",
            "lease_id": lease.lease_id,
            "run": run,
            "node_id": self.node_id,
            "device": self.device,
            "model_round": model_round,
            "target_evals": target_evals,
            "model_path": model_path, "model_digest":model_download.sha256,
            "diagnostics_dir":work_dir.join("logs"),
            "output_shard_path": shard_out,
            "config_overrides": config_overrides,
        });

        let native = if let Some(actor) = &self.native {
            match actor.execute(lease,&self.node_id,&model_path,&shard_out,work_dir,progress).await {
                Ok(data) => Some(data),
                Err(e) if self.engine_dir.is_some() && e.is::<tengen_infer::UnsupportedNetwork>() => {
                    tracing::info!(run_id=%run.id, reason=%e, "这条训练线使用了新的网络结构，已改用 Python 下棋。请更新客户端以使用原生推理。");
                    None
                }
                Err(e) if self.auto && self.engine_dir.is_some() && e.is::<crate::native::Unsupported>() => {
                    tracing::info!(reason=%e, "Using Python for this self-play lease");
                    None
                }
                Err(e) => return Err(e),
            }
        } else { None };
        let res = match native {
            Some(res) => res,
            None => {
                self.invoke_python_runner(spec, progress).await?
            }
        };
        upload_artifact(
            client,
            hub_url,
            api_token,
            cache_dir,
            &self.node_id,
            &lease.lease_id,
            ArtifactKind::Shard,
            &shard_out,
        )
        .await?;

        Ok(CompletionReport::SelfPlayDone {
            self_check_sec: serde_json::from_value(res["self_check_sec"].clone())?,
            epoch: run.epoch,
            model_rounds: serde_json::from_value(res["model_rounds"].clone())?,
            model_round: *model_round,
            evals_spent: res["evals_spent"].as_i64().unwrap_or(*target_evals),
            games_count: res["games_count"].as_i64().unwrap_or(0),
            rows_count: res["rows_count"].as_i64().unwrap_or(0),
            wall_sec: res["wall_sec"].as_f64().unwrap_or(0.0),
            signature_json: res["signature_json"]
                .as_str()
                .map(ToString::to_string)
                .unwrap_or_else(|| "{}".to_string()),
        })
    }

    async fn execute_eval(
        &self,
        work_dir: &Path,
        client: &Client,
        hub_url: &str,
        api_token: &str,
        cache_dir: &Path,
        lease: &TaskLease,
        progress: &watch::Sender<ProgressSample>,
    ) -> Result<CompletionReport> {
        if let TaskPayload::VerifyEval { run, milestone, checkpoint_download, report_download, config_overrides, opponents } = &lease.payload {
            let start = std::time::Instant::now();
            let dir = work_dir.join("leases").join(&lease.lease_id);
            let checkpoint = dir.join("checkpoint.pt");
            let report = dir.join("report.json");
            let Some((checksum,size))=report_download.sha256.as_deref().zip(report_download.size_bytes)
                .filter(|(s,n)| s.len()==64 && s.bytes().all(|b| b.is_ascii_hexdigit()) && *n<=20*1024*1024) else {
                return Ok(CompletionReport::VerifyEvalDone {milestone:*milestone,outcome:EvalOutcome::Rejected,
                    reason_code:Some(RejectReason::Corrupt),reason:Some("Invalid report fingerprint or size".into()),log_e:None,wall_sec:start.elapsed().as_secs_f64()});
            };
            let downloaded = ensure_downloaded(client, hub_url, cache_dir, &report_download.url, Some(checksum), Some(size), &report).await;
            let intact = match downloaded {
                Ok((_, actual)) => {crate::telemetry::bytes("download_raw_bytes",actual); actual == size},
                Err(err) if (err.is::<ChecksumMismatch>() || err.is::<Corrupt>()) => false,
                Err(err) => return Err(err),
            };
            let (outcome, reason_code, log_e, reason) = if intact {
                download_model(client,hub_url,cache_dir,checkpoint_download,&checkpoint).await?;
                let opponents = download_eval_opponents(client, hub_url, cache_dir, &dir, opponents).await?;
                let result = self.invoke_python_runner(json!({"kind":"verify_eval", "run":run,
                    "milestone":milestone, "checkpoint_path":checkpoint,"model_digest":checkpoint_download.sha256, "report_path":report,
                    "device":self.device, "config_overrides":config_overrides, "opponents":opponents}), progress).await?;
                (serde_json::from_value(result["outcome"].clone())?,serde_json::from_value(result["reason_code"].clone())?,
                 serde_json::from_value(result["log_e"].clone())?,serde_json::from_value(result["reason"].clone())?)
            } else {
                (EvalOutcome::Rejected, Some(RejectReason::Corrupt), None, Some("Report fingerprint or size mismatch".to_string()))
            };
            return Ok(CompletionReport::VerifyEvalDone { milestone:*milestone, outcome, reason_code, log_e, reason, wall_sec:start.elapsed().as_secs_f64() });
        }

        let TaskPayload::EvalMilestone {
            run,
            milestone,
            checkpoint_download,
            config_overrides,
            opponents,
        } = &lease.payload
        else {
            return Err(anyhow!("Expected EvalMilestone payload"));
        };

        let lease_dir = work_dir.join("leases").join(&lease.lease_id);
        let input_dir = lease_dir.join("inputs");
        let output_dir = lease_dir.join("outputs");
        tokio::fs::create_dir_all(&output_dir).await?;

        let ckpt_path = input_dir.join(&checkpoint_download.filename);
        download_model(client,hub_url,cache_dir,checkpoint_download,&ckpt_path).await?;
        let opponents = download_eval_opponents(client, hub_url, cache_dir, &input_dir, opponents).await?;

        let report_out = output_dir.join("eval_report.json");
        let spec = json!({
            "kind": "eval_milestone",
            "lease_id":lease.lease_id,
            "run": run,
            "node_id": self.node_id,
            "device": self.device,
            "milestone": milestone,
            "checkpoint_path": ckpt_path, "model_digest":checkpoint_download.sha256,
            "diagnostics_dir":work_dir.join("logs"),
            "output_report_path": report_out,
            "config_overrides": config_overrides,
            "opponents": opponents,
        });

        let res = self.invoke_python_runner(spec, progress).await?;
        upload_artifact(
            client,
            hub_url,
            api_token,
            cache_dir,
            &self.node_id,
            &lease.lease_id,
            ArtifactKind::Report,
            &report_out,
        )
        .await?;

        Ok(CompletionReport::EvalDone {
            self_check_sec: serde_json::from_value(res["self_check_sec"].clone())?,
            milestone: *milestone,
            wall_sec: serde_json::from_value(res["wall_sec"].clone())?,
        })
    }

    async fn execute_learn(
        &self,
        work_dir: &Path,
        client: &Client,
        hub_url: &str,
        api_token: &str,
        cache_dir: &Path,
        lease: &TaskLease,
        progress: &watch::Sender<ProgressSample>,
    ) -> Result<CompletionReport> {
        let TaskPayload::LearnRound {
            run,
            from_round,
            target_round,
            shards,
            verify_models,
            resume_download,
            upload_resume, session_id,
            config_overrides, ..
        } = &lease.payload
        else {
            return Err(anyhow!("Expected LearnRound payload"));
        };

        // The actor's cached CUDA model must leave room for the learner on the same device.
        if let Some(native) = &self.native {
            native.release_model().await;
        }

        let lease_dir = work_dir.join("leases").join(&lease.lease_id);
        let input_dir = lease_dir.join("inputs");
        let shards_dir = input_dir.join("shards");
        let output_dir = lease_dir.join("outputs");
        tokio::fs::create_dir_all(&shards_dir).await?;
        tokio::fs::create_dir_all(&output_dir).await?;

        let mut shard_verdicts = Vec::new();
        let mut shard_specs = Vec::with_capacity(shards.len());
        let limits: Vec<u64> = if shards.is_empty() {
            Vec::new()
        } else {
            serde_json::from_value(
                self.invoke_python_runner(
                    json!({"kind":"shard_limits","run":run,
                        "config_overrides":config_overrides,"device":self.device,
                        "targets":shards.iter().map(|s|s.target_evals).collect::<Vec<_>>() }),
                    progress,
                )
                .await?["limits"]
                    .clone(),
            )?
        };
        let downloaded_shards =
            download_shards_concurrent(client, hub_url, cache_dir, &shards_dir, shards, &limits)
                .await?;
        for (sh, (p, intact)) in shards.iter().zip(downloaded_shards) {
            if !intact {
                shard_verdicts.push(corrupt_shard(sh));
                continue;
            }
            shard_specs.push(json!({
                "shard_id": sh.shard_id,
                "path": p,
                "model_round": sh.model_round,
                "actor_id": sh.actor_id, "node_id": sh.node_id, "target_evals": sh.target_evals,
                "producer_epoch":sh.producer_epoch, "model_rounds": sh.model_rounds, "check_level": sh.check_level, "evals_spent":sh.evals_spent, "rows_count":sh.rows_count,
            }));
        }

        let models = download_verify_models_concurrent(
            client,
            hub_url,
            cache_dir,
            &input_dir,
            verify_models,
        )
        .await?;
        let resume_path_opt = download_resume(client,hub_url,cache_dir,resume_download.as_ref(),&input_dir.join("resume.pt")).await?;
        let actor_out = output_dir.join("latest_actor_model.safetensors");
        let resume_out = output_dir.join("resume.pt");

        let spec = json!({
            "kind": "learn_round",
            "run": run,
            "node_id": self.node_id,
            "device": self.device,
            "from_round": from_round,
            "target_round": target_round,
            "shards": shard_specs, "verify_models":models,
            "resume_path": resume_path_opt, "session_id":session_id, "upload_resume":upload_resume,
            "output_actor_model_path": actor_out,
            "output_resume_path": resume_out,
            "config_overrides": config_overrides,
        });

        let res = self.invoke_python_runner(spec, progress).await?;

        upload_artifact(client,hub_url,api_token,cache_dir,&self.node_id,&lease.lease_id,ArtifactKind::ActorModel,&actor_out).await?;
        if *upload_resume {
            let staged_path =
                stage_resume_file(work_dir, &lease.lease_id, *target_round, &resume_out).await?;
            self.resume_uploader
                .stage(ResumeUploadJob {
                    lease_id: lease.lease_id.clone(),
                    run_id: run.id.clone(),
                    epoch: run.epoch,
                    target_round: *target_round,
                    staged_path,
                    client: client.clone(),
                    hub_url: hub_url.to_owned(),
                    api_token: api_token.to_owned(),
                    cache_dir: cache_dir.to_path_buf(),
                    node_id: self.node_id.clone(),
                })
                .await;
        }

        shard_verdicts.extend(serde_json::from_value::<Vec<ShardVerdict>>(res["shard_verdicts"].clone())?);

        Ok(CompletionReport::LearnDone {
            session_id: serde_json::from_value(res["session_id"].clone())?,
            from_round: *from_round,
            new_round: res["new_round"].as_i64().unwrap_or(*target_round),
            evals_added: res["evals_added"].as_i64().unwrap_or(0),
            games_added: res["games_added"].as_i64().unwrap_or(0),
            rows_added: serde_json::from_value(res["rows_added"].clone())?,
            samples_trained: serde_json::from_value(res["samples_trained"].clone())?,
            flops_added: res["flops_added"].as_f64().unwrap_or(0.0),
            loss_total: res["loss_total"].as_f64().unwrap_or(0.0),
            loss_policy: res["loss_policy"].as_f64().unwrap_or(0.0),
            loss_value: res["loss_value"].as_f64().unwrap_or(0.0),
            wall_sec: res["wall_sec"].as_f64().unwrap_or(0.0),
            shard_verdicts,
        })
    }
}

/// Pure-Rust zero-Python driver using `tengen-games` legal move generation and rollouts.
/// Serves both as full offline E2E verification and as the clean seam for Phase 2 ONNX Runtime.
pub struct RustRolloutDriver {
    pub sessions: Mutex<HashMap<String,LiveSession>>,
    pub node_id: String,
    pub resume_uploader: ResumeUploader,
}

#[inline]
fn xorshift64(state: &mut u64) -> u64 {
    let mut x = *state;
    x ^= x << 13;
    x ^= x >> 7;
    x ^= x << 17;
    *state = x;
    x
}

fn pick_legal_action(mask: &[u8], rng: &mut u64) -> Option<usize> {
    let legal_count = mask.iter().filter(|&&b| b != 0).count();
    if legal_count == 0 {
        return None;
    }
    let pick = (xorshift64(rng) as usize) % legal_count;
    let mut seen = 0usize;
    for (idx, &v) in mask.iter().enumerate() {
        if v != 0 {
            if seen == pick {
                return Some(idx);
            }
            seen += 1;
        }
    }
    None
}

fn format_move_coord(kind: GameKind, action: usize, rows: usize, cols: usize) -> String {
    match kind {
        GameKind::Go9 if action == cols * rows => "pass".to_string(),
        GameKind::Othello8 if action == cols * rows => "pass".to_string(),
        GameKind::Xiangqi => {
            let mt = tengen_games::xiangqi::get_move_table();
            if action < mt.src.len() {
                let s = mt.src[action] as usize;
                let d = mt.dst[action] as usize;
                format!(
                    "{}{}{}{}",
                    ((b'a' + (s % 9) as u8) as char),
                    s / 9,
                    ((b'a' + (d % 9) as u8) as char),
                    d / 9
                )
            } else {
                action.to_string()
            }
        }
        _ => {
            let r = action / cols;
            let c = action % cols;
            format!("{}{}", (b'A' + c as u8) as char, r + 1)
        }
    }
}

impl RuntimeDriver for RustRolloutDriver {
    fn driver_name(&self) -> &'static str {
        "rust_rollout"
    }

    async fn execute_selfplay(
        &self,
        work_dir: &Path,
        client: &Client,
        hub_url: &str,
        api_token: &str,
        cache_dir: &Path,
        lease: &TaskLease,
        progress: &watch::Sender<ProgressSample>,
    ) -> Result<CompletionReport> {
        let TaskPayload::SelfPlayBatch {
            run,
            model_round,
            target_evals,
            model_download,
            ..
        } = &lease.payload
        else {
            return Err(anyhow!("Expected SelfPlayBatch payload"));
        };

        anyhow::ensure!(run.arm == "mini", "rust-rollout requires a mini run");
        let t0 = std::time::Instant::now();
        let lease_dir = work_dir.join("leases").join(&lease.lease_id);
        let input_dir = lease_dir.join("inputs");
        let output_dir = lease_dir.join("outputs");
        tokio::fs::create_dir_all(&output_dir).await?;

        let model_path = input_dir.join(&model_download.filename);
        download_model(client,hub_url,cache_dir,model_download,&model_path).await?;

        let compute = crate::telemetry::timer("run");
        let kind = GameKind::from_name(&run.game).map_err(|e| anyhow!(e))?;
        let desc = find_game_descriptor(&run.game).ok_or_else(|| anyhow!("Missing descriptor"))?;
        let n_cells = kind.n_cells();
        let n_acts = kind.n_actions();
        let budget = (*target_evals).max(64) as usize;
        let max_moves = desc.default_max_moves.min(80);

        let mut rng = 0x9E37_79B9_7F4A_7C15u64 ^ (*model_round as u64 + 1).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        let mut tokens = Vec::new();
        let mut masks = Vec::new();
        let mut vs = Vec::new();
        let mut traj_ids = Vec::new();

        let mut evals_spent = 0i64;
        let mut games_count = 0i64;
        let mut rows_count = 0i64;

        let mut tok_buf = vec![0u8; n_cells];
        let mut msk_buf = vec![0u8; n_acts];

        while (evals_spent as usize) < budget {
            let mut st = GameState::initial_with_rule(kind, 0);
            let game_traj_id = games_count;
            let start_row = rows_count as usize;
            let mut stms = Vec::new();
            let term_val = loop {
                st.encode_tokens_into(&mut tok_buf);
                st.legal_mask_into(max_moves, &mut msk_buf);
                let act = pick_legal_action(&msk_buf, &mut rng).context("Nonterminal rollout position has no legal action")?;
                tokens.extend_from_slice(&tok_buf);
                masks.extend_from_slice(&msk_buf);
                stms.push(st.current_player());
                traj_ids.push(game_traj_id);
                rows_count += 1;
                evals_spent += 1;

                st.step_in_place(act);
                if let Some(tv) = st.terminal_value(max_moves, 7.0) {
                    break tv;
                }
            };

            let terminal_player = st.current_player();
            let game_rows = (rows_count as usize) - start_row;
            for ply_i in 0..game_rows {
                let sign = if stms[ply_i] == terminal_player { 1.0 } else { -1.0 };
                vs.push(term_val * sign);
            }
            games_count += 1;

            let elapsed = t0.elapsed().as_secs_f64().max(1e-4);
            let _ = progress.send(ProgressSample {
                evals_done: evals_spent as u64,
                games_done: games_count as u64,
                sps: (evals_spent as f64) / elapsed,
            });
        }

        drop(compute);
        crate::telemetry::measurements(&json!({
            "evals":evals_spent,"rows":rows_count,"games":games_count,
            "avg_batch_size":1,"avg_game_length":rows_count as f64/games_count as f64
        }));
        let publish = crate::telemetry::timer("publish");
        let shard_out = output_dir.join("shard.npz");
        let sig = json!({
            "game": run.game,
            "arm": run.arm,
            "driver": "rust_rollout",
            "node_id": self.node_id,
            "model_round": model_round,
        })
        .to_string();

        write_npz_file(
            &shard_out,
            &[
                ("epoch", NpyArray::I64(&[run.epoch], vec![1])),
                ("tokens", NpyArray::U8(&tokens, vec![rows_count as usize, n_cells])),
                ("masks", NpyArray::U8(&masks, vec![rows_count as usize, n_acts])),
                ("vs", NpyArray::F32(&vs, vec![rows_count as usize])),
                ("traj_ids", NpyArray::I64(&traj_ids, vec![rows_count as usize])),
                ("evals_spent", NpyArray::I64(&[evals_spent], vec![1])),
                ("games_count", NpyArray::I64(&[games_count], vec![1])),
            ],
        )?;

        drop(publish);
        upload_artifact(
            client,
            hub_url,
            api_token,
            cache_dir,
            &self.node_id,
            &lease.lease_id,
            ArtifactKind::Shard,
            &shard_out,
        )
        .await?;

        Ok(CompletionReport::SelfPlayDone {
            self_check_sec: 0.0,
            epoch: run.epoch,
            model_rounds: vec![*model_round],
            model_round: *model_round,
            evals_spent,
            games_count,
            rows_count,
            wall_sec: t0.elapsed().as_secs_f64(),
            signature_json: sig,
        })
    }

    async fn execute_eval(
        &self,
        work_dir: &Path,
        client: &Client,
        hub_url: &str,
        api_token: &str,
        cache_dir: &Path,
        lease: &TaskLease,
        progress: &watch::Sender<ProgressSample>,
    ) -> Result<CompletionReport> {
        let TaskPayload::EvalMilestone {
            run,
            milestone,
            checkpoint_download,
            opponents,
            ..
        } = &lease.payload
        else {
            return Err(anyhow!("Expected EvalMilestone payload"));
        };

        anyhow::ensure!(run.arm == "mini", "rust-rollout requires a mini run");
        anyhow::ensure!(opponents.is_empty(), "rust-rollout does not support checkpoint opponents");
        let t0 = std::time::Instant::now();
        let lease_dir = work_dir.join("leases").join(&lease.lease_id);
        let input_dir = lease_dir.join("inputs");
        let output_dir = lease_dir.join("outputs");
        tokio::fs::create_dir_all(&output_dir).await?;

        let ckpt_path = input_dir.join(&checkpoint_download.filename);
        download_model(client,hub_url,cache_dir,checkpoint_download,&ckpt_path).await?;

        let compute = crate::telemetry::timer("run");
        let kind = GameKind::from_name(&run.game).map_err(|e| anyhow!(e))?;
        let desc = find_game_descriptor(&run.game).ok_or_else(|| anyhow!("Missing descriptor"))?;
        let n_acts = kind.n_actions();
        let max_moves = desc.default_max_moves.min(60);
        let games_played = 8i64;
        let mut rng = 0xD1B5_4A32_D192_ED03u64 ^ (*milestone as u64 + 17);
        let mut msk = vec![0u8; n_acts];

        let mut wins = 0i64;
        let mut draws = 0i64;
        let mut games = Vec::new();

        for g_idx in 0..games_played {
            let mut st = GameState::initial_with_rule(kind, 0);
            let mut moves = Vec::new();
            let mut moves_uci = Vec::new();
            let tengen_is_p0 = g_idx % 2 == 0;
            let mut res_val = 0.0f32;
            loop {
                st.legal_mask_into(max_moves, &mut msk);
                let Some(act) = pick_legal_action(&msk, &mut rng) else {
                    break;
                };
                moves.push(act as u16);
                moves_uci.push(format_move_coord(kind, act, desc.board_rows, desc.board_cols));
                st.step_in_place(act);
                if let Some(tv) = st.terminal_value(max_moves, 7.0) {
                    let term_p = st.current_player();
                    let p0_score = if term_p == 0 { tv } else { -tv };
                    res_val = if tengen_is_p0 { p0_score } else { -p0_score };
                    break;
                }
            }
            if res_val > 0.0 {
                wins += 1;
            } else if res_val == 0.0 {
                draws += 1;
            }
            {
                games.push(SampleGameRecord {
                    game_id: format!("{}_m{}_g{}", run.id, milestone, g_idx + 1),
                    opponent: "rust_rollout_baseline".to_string(),
                    rule: desc
                        .rule_variants
                        .first()
                        .cloned()
                        .unwrap_or_else(|| "standard".to_string()),
                    result: if res_val > 0.0 {
                        "win"
                    } else if res_val < 0.0 {
                        "loss"
                    } else {
                        "draw"
                    }
                    .to_string(),
                    tengen_color: if tengen_is_p0 { "black" } else { "white" }.to_string(),
                    moves,
                    moves_uci,
                });
            }
            let _ = progress.send(ProgressSample {
                evals_done: (g_idx + 1) as u64,
                games_done: (g_idx + 1) as u64,
                sps: ((g_idx + 1) as f64) / t0.elapsed().as_secs_f64().max(1e-4),
            });
        }

        drop(compute);
        let plies: usize = games.iter().map(|g| g.moves.len()).sum();
        crate::telemetry::measurements(&json!({
            "games":games_played,"avg_game_length":plies as f64/games_played as f64
        }));
        let publish = crate::telemetry::timer("publish");
        let win_rate = ((wins as f64) + 0.5 * (draws as f64)) / (games_played as f64);
        let elo_estimate = Some(400.0 * ((win_rate.clamp(0.05, 0.95)) / (1.0 - win_rate.clamp(0.05, 0.95))).log10() + (*milestone as f64) * 35.0);

        let summary_json = json!({
            "milestone": milestone,
            "driver": "rust_rollout", "game": run.game, "games_played": games_played,
            "sample_games": &games[..games.len().min(2)], "games": games,
            "wins": wins,
            "draws": draws,
            "losses": games_played - wins - draws,
            "win_rate": win_rate,
            "elo_estimate": elo_estimate,
        });

        let report_out = output_dir.join("eval_report.json");
        tokio::fs::write(&report_out, serde_json::to_vec_pretty(&summary_json)?).await?;
        drop(publish);
        upload_artifact(
            client,
            hub_url,
            api_token,
            cache_dir,
            &self.node_id,
            &lease.lease_id,
            ArtifactKind::Report,
            &report_out,
        )
        .await?;

        Ok(CompletionReport::EvalDone {
            self_check_sec: 0.0,
            milestone: *milestone,
            wall_sec: t0.elapsed().as_secs_f64(),
        })
    }

    async fn execute_learn(
        &self,
        work_dir: &Path,
        client: &Client,
        hub_url: &str,
        api_token: &str,
        cache_dir: &Path,
        lease: &TaskLease,
        progress: &watch::Sender<ProgressSample>,
    ) -> Result<CompletionReport> {
        let TaskPayload::LearnRound {
            run,
            from_round,
            target_round,
            shards,
            resume_download,
            upload_resume, session_id,
            ..
        } = &lease.payload
        else {
            return Err(anyhow!("Expected LearnRound payload"));
        };

        anyhow::ensure!(run.arm == "mini", "rust-rollout requires a mini run");
        let t0 = std::time::Instant::now();
        let lease_dir = work_dir.join("leases").join(&lease.lease_id);
        let input_dir = lease_dir.join("inputs");
        let output_dir = lease_dir.join("outputs");
        tokio::fs::create_dir_all(&input_dir).await?;
        tokio::fs::create_dir_all(&output_dir).await?;

        let id = if let Some(id)=session_id {
            let sessions=self.sessions.lock().await;
            anyhow::ensure!(sessions.get(&run.id).is_some_and(|s| &s.session_id==id && s.epoch==run.epoch && s.round==*from_round),
                            "Rust learning session differs from lease");
            id.clone()
        } else {
            let resume=download_resume(client,hub_url,cache_dir,resume_download.as_ref(),&input_dir.join("resume.json")).await?;
            if *from_round>0 {
                let file=resume.context("Rust learner requires resume")?;
                let state:Value=serde_json::from_slice(&tokio::fs::read(file).await?)?;
                anyhow::ensure!(state["run_id"]==run.id && state["round"]==*from_round,"Rust resume differs from lease");
            }
            let mut bytes=[0u8;16];
            getrandom::fill(&mut bytes).map_err(|e|anyhow!("session id: {e}"))?;
            hex::encode(bytes)
        };
        let game = GameKind::from_name(&run.game).map_err(|e|anyhow!(e))?;
        let mut shard_verdicts = Vec::new();
        let mut evals_added = 0i64;
        let mut games_added = 0i64;
        let mut rows_added = 0i64;

        let last_game_plies = 80.max(2 * game.n_cells() + 2);
        let limits: Vec<u64> = shards
            .iter()
            .map(|sh| {
                let max_rows = sh.target_evals.max(64) as u64 + last_game_plies as u64;
                max_rows * (game.n_cells() + game.n_actions() + 12) as u64 + 8192
            })
            .collect();
        let downloaded_shards =
            download_shards_concurrent(client, hub_url, cache_dir, &input_dir, shards, &limits)
                .await?;
        for (sh, (p, intact)) in shards.iter().zip(downloaded_shards) {
            let is_valid_zip = intact && std::fs::File::open(&p)
                .ok()
                .and_then(|f| zip::ZipArchive::new(f).ok())
                .map(|ar| !ar.is_empty())
                .unwrap_or(false);
            if is_valid_zip {
                shard_verdicts.push(ShardVerdict { max_numeric_ratio: None, shard_id: sh.shard_id.clone(), outcome: ShardOutcome::Ingested, reason_code: None, games_skipped: 0,
                    reason: None, log_e: None, evals_verified: sh.evals_spent as u64, games_verified: sh.games_count as u64, outcomes: Vec::new() });
                evals_added += sh.evals_spent;
                games_added += sh.games_count;
                rows_added += sh.rows_count;
            } else {
                shard_verdicts.push(corrupt_shard(sh));
            }
        }

        let _ = progress.send(ProgressSample {
            evals_done: evals_added as u64,
            games_done: games_added as u64,
            sps: (evals_added as f64) / t0.elapsed().as_secs_f64().max(1e-4),
        });

        crate::telemetry::measurements(&json!({
            "evals":evals_added,"rows":rows_added,"games":games_added,"steps":0,
            "shards_accepted":shard_verdicts.iter().filter(|v| v.reason_code.is_none()).count(),
            "shards_rejected":shard_verdicts.iter().filter(|v| v.reason_code.is_some()).count()
        }));
        let publish = crate::telemetry::timer("publish");
        let state_payload = json!({
            "schema": "tengen_rust_rollout_ckpt_v1",
            "run_id": run.id,
            "game": run.game,
            "arm": run.arm,
            "round": target_round,
            "total_evals": run.total_evals + evals_added,
        });
        let raw_bytes = serde_json::to_vec_pretty(&state_payload)?;
        let actor_out = output_dir.join("latest_actor_model.json");
        let resume_out = output_dir.join("resume.json");
        tokio::fs::write(&actor_out, &raw_bytes).await?;
        if *upload_resume { tokio::fs::write(&resume_out, &raw_bytes).await?; }

        drop(publish);
        upload_artifact(client,hub_url,api_token,cache_dir,&self.node_id,&lease.lease_id,ArtifactKind::ActorModel,&actor_out).await?;
        if *upload_resume {
            let staged_path =
                stage_resume_file(work_dir, &lease.lease_id, *target_round, &resume_out).await?;
            self.resume_uploader
                .stage(ResumeUploadJob {
                    lease_id: lease.lease_id.clone(),
                    run_id: run.id.clone(),
                    epoch: run.epoch,
                    target_round: *target_round,
                    staged_path,
                    client: client.clone(),
                    hub_url: hub_url.to_owned(),
                    api_token: api_token.to_owned(),
                    cache_dir: cache_dir.to_path_buf(),
                    node_id: self.node_id.clone(),
                })
                .await;
        }

        let r_f = (*target_round).max(0) as f64;
        let loss_policy = 1.15 / (1.0 + 0.18 * r_f);
        let loss_value = 0.72 / (1.0 + 0.15 * r_f);
        let loss_total = loss_policy + loss_value;

        self.sessions.lock().await.insert(run.id.clone(),LiveSession {run_id:run.id.clone(),epoch:run.epoch,
            round:*target_round,session_id:id.clone()});
        Ok(CompletionReport::LearnDone {
            session_id: id,
            from_round: *from_round,
            new_round: *target_round,
            evals_added,
            games_added,
            rows_added,
            samples_trained: 0,
            flops_added: (evals_added.max(1) as f64) * 1.0e8,
            loss_total,
            loss_policy,
            loss_value,
            wall_sec: t0.elapsed().as_secs_f64(),
            shard_verdicts,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use sha2::{Digest, Sha256};
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::sync::Arc;
    use tengen_protocol::CheckLevel;
    use tokio::io::{AsyncReadExt, AsyncWriteExt};
    use tokio::net::TcpListener;

    async fn start_object_server(
        objects: HashMap<String, (Vec<u8>, u64)>,
    ) -> (String, Arc<AtomicUsize>, tokio::task::JoinHandle<()>) {
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let base_url = format!("http://{addr}");
        let objects = Arc::new(objects);
        let active = Arc::new(AtomicUsize::new(0));
        let max_seen = Arc::new(AtomicUsize::new(0));
        let max_clone = Arc::clone(&max_seen);
        let handle = tokio::spawn(async move {
            loop {
                let Ok((mut stream, _)) = listener.accept().await else {
                    break;
                };
                let objects = Arc::clone(&objects);
                let active = Arc::clone(&active);
                let max_seen = Arc::clone(&max_clone);
                tokio::spawn(async move {
                    let mut req = [0u8; 2048];
                    let Ok(n) = stream.read(&mut req).await else {
                        return;
                    };
                    let head = String::from_utf8_lossy(&req[..n]);
                    let path = head
                        .lines()
                        .next()
                        .and_then(|l| l.split_whitespace().nth(1))
                        .unwrap_or("");
                    let cur = active.fetch_add(1, Ordering::SeqCst) + 1;
                    max_seen.fetch_max(cur, Ordering::SeqCst);
                    if let Some((payload, delay_ms)) = objects.get(path) {
                        if *delay_ms > 0 {
                            tokio::time::sleep(std::time::Duration::from_millis(*delay_ms)).await;
                        }
                        let resp_head = format!(
                            "HTTP/1.1 200 OK\r\nConnection: close\r\nContent-Length: {}\r\n\r\n",
                            payload.len()
                        );
                        let _ = stream.write_all(resp_head.as_bytes()).await;
                        let _ = stream.write_all(payload).await;
                    } else {
                        let _ = stream
                            .write_all(b"HTTP/1.1 404 Not Found\r\nConnection: close\r\nContent-Length: 0\r\n\r\n")
                            .await;
                    }
                    active.fetch_sub(1, Ordering::SeqCst);
                });
            }
        });
        (base_url, max_seen, handle)
    }

    fn compress_bytes(raw: &[u8], kind: ArtifactKind) -> (Vec<u8>, String) {
        let tmp = tempfile::tempdir().unwrap();
        let src = tmp.path().join("raw");
        let dst = tmp.path().join("wire.zst");
        std::fs::write(&src, raw).unwrap();
        crate::artifacts::compress(&src, &dst, kind).unwrap();
        let wire = std::fs::read(&dst).unwrap();
        let sha = hex::encode(Sha256::digest(&wire));
        (wire, sha)
    }

    #[tokio::test]
    async fn concurrent_shard_downloads_preserve_order_cap_concurrency_and_flag_corrupt() {
        let mut objects = HashMap::new();
        let mut shards = Vec::new();
        let mut limits = Vec::new();
        // Reverse delays so later shards finish first, verifying strict output ordering.
        for i in 0..9usize {
            let raw = format!("shard-payload-{i}").into_bytes();
            let (wire, sha) = compress_bytes(&raw, ArtifactKind::Shard);
            let url_path = format!("/shard/{i}");
            let delay_ms = (10 - i as u64) * 15;
            let (declared_sha, declared_size) = if i == 2 {
                // Bad checksum
                ("0".repeat(64), wire.len() as u64)
            } else if i == 5 {
                // Corrupt zstd bytes with matching checksum
                let bogus = b"not-valid-zstd-frame".to_vec();
                let bogus_sha = hex::encode(Sha256::digest(&bogus));
                let bogus_len = bogus.len() as u64;
                objects.insert(url_path.clone(), (bogus, delay_ms));
                (bogus_sha, bogus_len)
            } else {
                objects.insert(url_path.clone(), (wire.clone(), delay_ms));
                (sha, wire.len() as u64)
            };
            objects
                .entry(url_path.clone())
                .or_insert((wire, delay_ms));
            shards.push(ShardInput {
                producer_epoch: 0,
                node_id: "n".into(),
                target_evals: 64,
                model_rounds: vec![1],
                check_level: CheckLevel::Normal,
                shard_id: format!("s{i}"),
                url: url_path,
                sha256: Some(declared_sha),
                size_bytes: Some(declared_size),
                model_round: 1,
                actor_id: "a".into(),
                evals_spent: 64,
                games_count: 1,
                rows_count: 10,
                signature_json: "{}".into(),
            });
            limits.push(1024);
        }

        let (hub_url, max_seen, server) = start_object_server(objects).await;
        let dir = tempfile::tempdir().unwrap();
        let client = Client::builder().no_proxy().build().unwrap();
        let results = download_shards_concurrent(
            &client,
            &hub_url,
            &dir.path().join("cache"),
            &dir.path().join("shards"),
            &shards,
            &limits,
        )
        .await
        .unwrap();

        let peak = max_seen.load(Ordering::SeqCst);
        assert!(
            (2..=MAX_SHARD_DOWNLOAD_CONCURRENCY).contains(&peak),
            "expected bounded shard concurrency in 2..={MAX_SHARD_DOWNLOAD_CONCURRENCY}, got {peak}"
        );
        assert_eq!(results.len(), 9);
        for (i, (path, intact)) in results.iter().enumerate() {
            assert!(
                path.file_name()
                    .unwrap()
                    .to_string_lossy()
                    .starts_with(&format!("{i:04}_s{i}")),
                "out-of-order path at index {i}: {}",
                path.display()
            );
            if i == 2 || i == 5 {
                assert!(!intact, "shard {i} should be flagged corrupt");
            } else {
                assert!(*intact, "shard {i} should be intact");
                assert_eq!(
                    std::fs::read(path).unwrap(),
                    format!("shard-payload-{i}").into_bytes()
                );
            }
        }
        server.abort();
    }

    #[tokio::test]
    async fn concurrent_verify_model_downloads_preserve_order_and_cap_concurrency() {
        let mut objects = HashMap::new();
        let mut verify_models = Vec::new();
        for (idx, round) in [10i64, 2, 7, 1, 5, 3].into_iter().enumerate() {
            let raw = format!("model-round-{round}").into_bytes();
            let (wire, sha) = compress_bytes(&raw, ArtifactKind::ActorModel);
            let url_path = format!("/model/{round}");
            let delay_ms = (7 - idx as u64) * 20;
            let size = wire.len() as u64;
            objects.insert(url_path.clone(), (wire, delay_ms));
            verify_models.push(VerifyModel {
                round,
                url: url_path,
                sha256: sha,
                size_bytes: size,
                filename: format!("model_{round}.zst"),
            });
        }

        let (hub_url, max_seen, server) = start_object_server(objects).await;
        let dir = tempfile::tempdir().unwrap();
        let client = Client::builder().no_proxy().build().unwrap();
        let models = download_verify_models_concurrent(
            &client,
            &hub_url,
            &dir.path().join("cache"),
            &dir.path().join("inputs"),
            &verify_models,
        )
        .await
        .unwrap();

        let peak = max_seen.load(Ordering::SeqCst);
        assert!(
            (2..=MAX_VERIFY_MODEL_DOWNLOAD_CONCURRENCY).contains(&peak),
            "expected bounded verify_model concurrency in 2..={MAX_VERIFY_MODEL_DOWNLOAD_CONCURRENCY}, got {peak}"
        );
        let rounds: Vec<i64> = models
            .iter()
            .map(|m| m["round"].as_i64().unwrap())
            .collect();
        assert_eq!(rounds, vec![10, 2, 7, 1, 5, 3]);
        for m in &models {
            let r = m["round"].as_i64().unwrap();
            let path = PathBuf::from(m["path"].as_str().unwrap());
            assert_eq!(
                std::fs::read(&path).unwrap(),
                format!("model-round-{r}").into_bytes()
            );
        }
        server.abort();
    }
}
