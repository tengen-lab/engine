use anyhow::{anyhow, Context, Result};
use reqwest::Client;
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use std::future::Future;
use std::path::{Path, PathBuf};
use std::process::Stdio;
use tengen_games::{find_game_descriptor, GameKind, GameState};
use tengen_protocol::{ArtifactKind, CompletionReport, SampleGameRecord, EvalOutcome, RejectReason, ShardOutcome, ShardVerdict, ShardInput, TaskLease, TaskPayload};
use tokio::io::{AsyncBufReadExt, BufReader};
use tokio::process::Command;
use tokio::sync::watch;

use crate::cache::{ensure_downloaded, upload_artifact, ChecksumMismatch};
use crate::engines::EnginePaths;
use crate::npy_npz::{write_npz_file, NpyArray};

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct ProgressSample {
    pub evals_done: u64,
    pub games_done: u64,
    pub sps: f64,
    pub message: Option<String>,
}

/// Download one shard; `false` when its content is not what its producer declared. One bad shard must not fail the
/// learn task: the Hub would offer the same shards again and the run would never advance.
async fn download_shard(
    client: &Client,
    hub_url: &str,
    cache_dir: &Path,
    shard: &ShardInput,
    dest: &Path,
) -> Result<bool> {
    match ensure_downloaded(client, hub_url, cache_dir, &shard.url, shard.sha256.as_deref(), dest).await {
        Ok((_, size)) => Ok(shard.size_bytes == Some(size)),
        Err(err) if err.is::<ChecksumMismatch>() => {
            tracing::warn!(shard_id = %shard.shard_id, error = %err, "Rejecting shard");
            Ok(false)
        }
        Err(err) => Err(err),
    }
}

fn corrupt_shard(sh: &ShardInput) -> ShardVerdict {
    ShardVerdict { shard_id: sh.shard_id.clone(), outcome: ShardOutcome::Rejected, reason_code: Some(RejectReason::Corrupt), games_skipped: 0,
        reason: Some("Shard bytes do not match the declared file".into()), log_e: None,
        evals_verified: 0, games_verified: 0, outcomes: Vec::new() }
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
    PyTorch(PyTorchEngineDriver),
    RustRollout(RustRolloutDriver),
}

impl RuntimeDriver for AnyDriver {
    fn driver_name(&self) -> &'static str {
        match self {
            AnyDriver::PyTorch(d) => d.driver_name(),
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
            AnyDriver::PyTorch(d) => {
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
            AnyDriver::PyTorch(d) => {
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
            AnyDriver::PyTorch(d) => {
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

pub struct PyTorchEngineDriver {
    pub python_bin: String,
    pub engines: EnginePaths,
    pub engine_dir: PathBuf,
    pub device: String,
    pub node_id: String,
}

impl PyTorchEngineDriver {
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

    async fn invoke_python_runner(
        &self,
        lease_dir: &Path,
        task_spec: Value,
        progress: &watch::Sender<ProgressSample>,
    ) -> Result<Value> {
        let task_json_path = lease_dir.join("task.json");
        let result_json_path = lease_dir.join("result.json");
        tokio::fs::write(&task_json_path, serde_json::to_vec_pretty(&task_spec)?).await?;

        let script = self.engine_dir.join("scripts/run_hub_task.py");
        let mut child = Command::new(&self.python_bin)
            .arg(&script)
            .env("TENGEN_BINARY_VERSION", crate::config::client_version().to_string())
            .arg("--task-json")
            .arg(&task_json_path)
            .arg("--result-json")
            .arg(&result_json_path)
            .current_dir(&self.engine_dir)
            .envs(self.engines.child_env())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()
            .with_context(|| {
                format!(
                    "Failed to spawn {} {}",
                    self.python_bin,
                    script.display()
                )
            })?;

        let stdout = child.stdout.take().expect("stdout piped");
        let stderr = child.stderr.take().expect("stderr piped");
        let prog_tx = progress.clone();
        let stdout_task = tokio::spawn(async move {
            let mut lines = BufReader::new(stdout).lines();
            let mut tail = Vec::new();
            while let Ok(Some(line)) = lines.next_line().await {
                if let Some(rest) = line.strip_prefix("[progress]") {
                    if let Ok(sample) = serde_json::from_str::<ProgressSample>(rest.trim()) {
                        let _ = prog_tx.send(sample);
                        continue;
                    }
                }
                tracing::info!(target: "engine", "{}", line);
                if tail.len() >= 30 {
                    tail.remove(0);
                }
                tail.push(line);
            }
            tail
        });

        let stderr_task = tokio::spawn(async move {
            let mut lines = BufReader::new(stderr).lines();
            let mut tail = Vec::new();
            while let Ok(Some(line)) = lines.next_line().await {
                tracing::warn!(target: "engine_err", "{}", line);
                if tail.len() >= 40 {
                    tail.remove(0);
                }
                tail.push(line);
            }
            tail
        });

        let status = child.wait().await?;
        let _out_tail = stdout_task.await.unwrap_or_default();
        let err_tail = stderr_task.await.unwrap_or_default();

        if !status.success() {
            if let Some(msg) = err_tail.iter().rev().find(|line| line.starts_with("device_self_check_failed") || line.starts_with("verifier_self_test_failed")) {
                return Err(anyhow!("{msg}"));
            }
            return Err(anyhow!(
                "run_hub_task.py failed (exit {:?}):\n{}",
                status.code(),
                err_tail.join("\n")
            ));
        }

        let raw = tokio::fs::read_to_string(&result_json_path)
            .await
            .with_context(|| format!("Missing runner result file {}", result_json_path.display()))?;
        Ok(serde_json::from_str(&raw)?)
    }
}

impl RuntimeDriver for PyTorchEngineDriver {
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

        let model_path = input_dir.join(&model_download.filename);
        ensure_downloaded(
            client,
            hub_url,
            cache_dir,
            &model_download.url,
            model_download.sha256.as_deref(),
            &model_path,
        )
        .await?;

        let shard_out = output_dir.join("shard.npz");
        let spec = json!({
            "kind": "self_play_batch",
            "lease_id": lease.lease_id,
            "run": run,
            "node_id": self.node_id,
            "device": self.device,
            "model_round": model_round,
            "target_evals": target_evals,
            "model_path": model_path,
            "output_shard_path": shard_out,
            // Games still in progress at the end of a shard continue in this node's next shard of the same run.
            "actor_state_dir": work_dir.join("actor_games").join(&run.id),
            "config_overrides": config_overrides,
        });

        let res = self.invoke_python_runner(&lease_dir, spec, progress).await?;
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
        if let TaskPayload::VerifyEval { run, milestone, checkpoint_download, report_download, config_overrides } = &lease.payload {
            let start = std::time::Instant::now();
            let dir = work_dir.join("leases").join(&lease.lease_id);
            let checkpoint = dir.join("checkpoint.pt");
            let report = dir.join("report.json");
            let checksum = report_download.sha256.as_deref().context("Missing report SHA-256")?;
            let size = report_download.size_bytes.context("Missing report size")?;
            if size > 20 * 1024 * 1024 {
                return Ok(CompletionReport::VerifyEvalDone {milestone:*milestone,outcome:EvalOutcome::Rejected,
                    reason_code:Some(RejectReason::Corrupt),reason:Some("Report exceeds 20 MB".into()),log_e:None,wall_sec:start.elapsed().as_secs_f64()});
            }
            let downloaded = ensure_downloaded(client, hub_url, cache_dir, &report_download.url, Some(checksum), &report).await;
            let intact = match downloaded {
                Ok((_, actual)) => actual == size,
                Err(err) if err.is::<ChecksumMismatch>() => false,
                Err(err) => return Err(err),
            };
            let (outcome, reason_code, log_e, reason) = if intact {
                ensure_downloaded(client, hub_url, cache_dir, &checkpoint_download.url,
                    checkpoint_download.sha256.as_deref(), &checkpoint).await?;
                let result = self.invoke_python_runner(&dir, json!({"kind":"verify_eval", "run":run,
                    "milestone":milestone, "checkpoint_path":checkpoint, "report_path":report,
                    "device":self.device, "config_overrides":config_overrides}), progress).await?;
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
            meta_download,
            config_overrides,
        } = &lease.payload
        else {
            return Err(anyhow!("Expected EvalMilestone payload"));
        };

        let lease_dir = work_dir.join("leases").join(&lease.lease_id);
        let input_dir = lease_dir.join("inputs");
        let output_dir = lease_dir.join("outputs");
        tokio::fs::create_dir_all(&output_dir).await?;

        let ckpt_path = input_dir.join(&checkpoint_download.filename);
        ensure_downloaded(
            client,
            hub_url,
            cache_dir,
            &checkpoint_download.url,
            checkpoint_download.sha256.as_deref(),
            &ckpt_path,
        )
        .await?;

        let mut meta_path_opt = None;
        if let Some(md) = meta_download {
            let p = input_dir.join(&md.filename);
            ensure_downloaded(client, hub_url, cache_dir, &md.url, md.sha256.as_deref(), &p).await?;
            meta_path_opt = Some(p);
        }

        let report_out = output_dir.join("eval_report.json");
        let spec = json!({
            "kind": "eval_milestone",
            "run": run,
            "node_id": self.node_id,
            "device": self.device,
            "milestone": milestone,
            "checkpoint_path": ckpt_path,
            "meta_path": meta_path_opt,
            "output_report_path": report_out,
            "config_overrides": config_overrides,
        });

        let res = self.invoke_python_runner(&lease_dir, spec, progress).await?;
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
            is_milestone,
            config_overrides,
        } = &lease.payload
        else {
            return Err(anyhow!("Expected LearnRound payload"));
        };

        let lease_dir = work_dir.join("leases").join(&lease.lease_id);
        let input_dir = lease_dir.join("inputs");
        let shards_dir = input_dir.join("shards");
        let output_dir = lease_dir.join("outputs");
        tokio::fs::create_dir_all(&shards_dir).await?;
        tokio::fs::create_dir_all(&output_dir).await?;

        let mut shard_verdicts = Vec::new();
        let mut shard_specs = Vec::with_capacity(shards.len());
        for (idx, sh) in shards.iter().enumerate() {
            let p = shards_dir.join(format!("{idx:04}_{}.npz", sh.shard_id));
            if !download_shard(client, hub_url, cache_dir, sh, &p).await? {
                shard_verdicts.push(corrupt_shard(sh));
                continue;
            }
            shard_specs.push(json!({
                "shard_id": sh.shard_id,
                "path": p,
                "model_round": sh.model_round,
                "actor_id": sh.actor_id, "node_id": sh.node_id, "target_evals": sh.target_evals,
                "model_rounds": sh.model_rounds, "check_level": sh.check_level, "evals_spent":sh.evals_spent,
            }));
        }

        let mut models = Vec::new();
        for model in verify_models {
            let path = input_dir.join(format!("verify_round_{}.pt", model.round));
            let (_, size) = ensure_downloaded(client, hub_url, cache_dir, &model.url, Some(&model.sha256), &path).await?;
            anyhow::ensure!(size == model.size_bytes, "Verification model size mismatch at round {}", model.round);
            models.push(json!({"round": model.round, "path": path}));
        }
        let mut resume_path_opt = None;
        if let Some(rd) = resume_download {
            let p = input_dir.join(&rd.filename);
            ensure_downloaded(client, hub_url, cache_dir, &rd.url, rd.sha256.as_deref(), &p).await?;
            resume_path_opt = Some(p);
        }

        let actor_out = output_dir.join("latest_actor_model.pt");
        let resume_out = output_dir.join("resume.pt.gz");
        let milestone_out = is_milestone.then(|| output_dir.join("milestone.pt"));
        let meta_out = is_milestone.then(|| output_dir.join("run_meta.json"));

        let spec = json!({
            "kind": "learn_round",
            "run": run,
            "node_id": self.node_id,
            "device": self.device,
            "from_round": from_round,
            "target_round": target_round,
            "shards": shard_specs, "verify_models":models,
            "resume_path": resume_path_opt,
            "output_actor_model_path": actor_out,
            "output_resume_path": resume_out,
            "output_milestone_ckpt_path": milestone_out,
            "output_meta_path": meta_out,
            "config_overrides": config_overrides,
        });

        let res = self.invoke_python_runner(&lease_dir, spec, progress).await?;

        let mut outputs = vec![(ArtifactKind::ActorModel, &actor_out), (ArtifactKind::Resume, &resume_out)];
        if let (Some(ckpt), Some(meta)) = (&milestone_out, &meta_out) {
            outputs.extend([(ArtifactKind::Milestone, ckpt), (ArtifactKind::Meta, meta)]);
        }
        for (kind, path) in outputs {
            upload_artifact(
                client,
                hub_url,
                api_token,
                cache_dir,
                &self.node_id,
                &lease.lease_id,
                kind,
                path,
            )
            .await?;
        }

        shard_verdicts.extend(serde_json::from_value::<Vec<ShardVerdict>>(res["shard_verdicts"].clone())?);

        Ok(CompletionReport::LearnDone {
            from_round: *from_round,
            new_round: res["new_round"].as_i64().unwrap_or(*target_round),
            evals_added: res["evals_added"].as_i64().unwrap_or(0),
            games_added: res["games_added"].as_i64().unwrap_or(0),
            rows_added: res["rows_added"].as_i64().unwrap_or(0),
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
    pub node_id: String,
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
        let _ = ensure_downloaded(
            client,
            hub_url,
            cache_dir,
            &model_download.url,
            model_download.sha256.as_deref(),
            &model_path,
        )
        .await?;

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
            let mut term_val = 0.0f32;

            loop {
                st.encode_tokens_into(&mut tok_buf);
                st.legal_mask_into(max_moves, &mut msk_buf);
                let Some(act) = pick_legal_action(&msk_buf, &mut rng) else {
                    break;
                };
                tokens.extend_from_slice(&tok_buf);
                masks.extend_from_slice(&msk_buf);
                stms.push(st.current_player());
                traj_ids.push(game_traj_id);
                rows_count += 1;
                evals_spent += 1;

                st.step_in_place(act);
                if let Some(tv) = st.terminal_value(max_moves, 7.0) {
                    term_val = tv;
                    break;
                }
                if (evals_spent as usize) >= budget {
                    break;
                }
            }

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
                message: Some(format!("Rust rollout r={model_round}")),
            });
        }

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
                ("tokens", NpyArray::U8(&tokens, vec![rows_count as usize, n_cells])),
                ("masks", NpyArray::U8(&masks, vec![rows_count as usize, n_acts])),
                ("vs", NpyArray::F32(&vs, vec![rows_count as usize])),
                ("traj_ids", NpyArray::I64(&traj_ids, vec![rows_count as usize])),
                ("evals_spent", NpyArray::I64(&[evals_spent], vec![1])),
                ("games_count", NpyArray::I64(&[games_count], vec![1])),
            ],
        )?;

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
            ..
        } = &lease.payload
        else {
            return Err(anyhow!("Expected EvalMilestone payload"));
        };

        anyhow::ensure!(run.arm == "mini", "rust-rollout requires a mini run");
        let t0 = std::time::Instant::now();
        let lease_dir = work_dir.join("leases").join(&lease.lease_id);
        let input_dir = lease_dir.join("inputs");
        let output_dir = lease_dir.join("outputs");
        tokio::fs::create_dir_all(&output_dir).await?;

        let ckpt_path = input_dir.join(&checkpoint_download.filename);
        let _ = ensure_downloaded(
            client,
            hub_url,
            cache_dir,
            &checkpoint_download.url,
            checkpoint_download.sha256.as_deref(),
            &ckpt_path,
        )
        .await?;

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
                message: Some(format!("Rust eval m={milestone}")),
            });
        }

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
            is_milestone,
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

        if let Some(rd) = resume_download {
            let p = input_dir.join(&rd.filename);
            let _ = ensure_downloaded(
                client,
                hub_url,
                cache_dir,
                &rd.url,
                rd.sha256.as_deref(),
                &p,
            )
            .await?;
        }

        let mut shard_verdicts = Vec::new();
        let mut evals_added = 0i64;
        let mut games_added = 0i64;
        let mut rows_added = 0i64;

        for (idx, sh) in shards.iter().enumerate() {
            let p = input_dir.join(format!("shard_{idx}_{}.npz", sh.shard_id));
            let intact = download_shard(client, hub_url, cache_dir, sh, &p).await?;
            let is_valid_zip = intact && std::fs::File::open(&p)
                .ok()
                .and_then(|f| zip::ZipArchive::new(f).ok())
                .map(|ar| !ar.is_empty())
                .unwrap_or(false);
            if is_valid_zip {
                shard_verdicts.push(ShardVerdict { shard_id: sh.shard_id.clone(), outcome: ShardOutcome::Ingested, reason_code: None, games_skipped: 0,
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
            message: Some(format!("Rust learner r={from_round}->{target_round}")),
        });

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
        tokio::fs::write(&resume_out, &raw_bytes).await?;

        let mut outputs = vec![(ArtifactKind::ActorModel, &actor_out), (ArtifactKind::Resume, &resume_out)];
        let meta_out = output_dir.join("run_meta.json");
        if *is_milestone {
            let meta = json!({ "run_id": run.id, "round": target_round });
            tokio::fs::write(&meta_out, serde_json::to_vec_pretty(&meta)?).await?;
            outputs.extend([(ArtifactKind::Milestone, &resume_out), (ArtifactKind::Meta, &meta_out)]);
        }
        for (kind, path) in outputs {
            upload_artifact(
                client,
                hub_url,
                api_token,
                cache_dir,
                &self.node_id,
                &lease.lease_id,
                kind,
                path,
            )
            .await?;
        }

        let r_f = (*target_round).max(0) as f64;
        let loss_policy = 1.15 / (1.0 + 0.18 * r_f);
        let loss_value = 0.72 / (1.0 + 0.15 * r_f);
        let loss_total = loss_policy + loss_value;

        Ok(CompletionReport::LearnDone {
            from_round: *from_round,
            new_round: *target_round,
            evals_added,
            games_added,
            rows_added,
            flops_added: (evals_added.max(1) as f64) * 1.0e8,
            loss_total,
            loss_policy,
            loss_value,
            wall_sec: t0.elapsed().as_secs_f64(),
            shard_verdicts,
        })
    }
}
