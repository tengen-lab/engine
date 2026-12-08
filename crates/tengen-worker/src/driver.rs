use anyhow::{anyhow, Context, Result};
use futures_util::{stream, StreamExt, TryStreamExt};
use reqwest::Client;
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use std::future::Future;
use std::path::{Path, PathBuf};
use std::collections::{HashMap, HashSet};
use tokio::sync::{watch, Mutex};
use tengen_protocol::{DeltaBaseHint, LiveSession, RunSummary, TaskPrefetchRequest, TaskPrefetchResponse, VerifyModel};
use crate::executor::Executor;
use crate::pipeline::HubCtx;
use crate::resume_uploader::{stage_resume_file, ResumeUploadJob, ResumeUploader};
use tengen_games::{find_game_descriptor, GameKind, GameState};
use tengen_protocol::{ActorModelDelivery, ArtifactKind, CompletionReport, EvalOpponent, SampleGameRecord, EvalOutcome, RejectReason, ShardOutcome, ShardVerdict, ShardInput, TaskLease, TaskPayload};

use crate::artifacts::{
    download_model, download_replay_chunk, download_resume, unpack, Corrupt, MODEL_LIMIT,
    SHARD_WIRE_LIMIT,
};
use crate::cache::{ensure_downloaded, pack_actor_model, upload_artifact, ChecksumMismatch, PackedModel, RegisteredModel};
use crate::engines::EnginePaths;
use tengen_selfplay::npy_npz::{write_npz_file, NpyArray};

const MAX_SHARD_DOWNLOAD_CONCURRENCY: usize = 6;
const MAX_VERIFY_MODEL_DOWNLOAD_CONCURRENCY: usize = 4;
const MAX_REPLAY_CHUNK_DOWNLOAD_CONCURRENCY: usize = 4;
/// Matches MAX_PREFETCHED_SHARDS in scripts/run_hub_task.py, which keeps this many prepared shards.
const MAX_PREFETCH_SHARDS_PER_ROUND: usize = 24;
const PREFETCH_POLL_INTERVAL: std::time::Duration = std::time::Duration::from_secs(8);
const ACTOR_PREFETCH_MIN_ELAPSED_SECS: u64 = 15;
const ACTOR_PREFETCH_FALLBACK_DELAY_SECS: u64 = 35;
const PREFETCH_STALE_SECS: u64 = 600;

pub(crate) fn complete_shard_raw_limit(
    target_evals: i64,
    parallel: u64,
    plies: u64,
    search: u64,
    n_actions: u64,
) -> u64 {
    let target = target_evals.max(0) as u128;
    let parallel = parallel as u128;
    let plies = plies as u128;
    let search = search as u128;
    let n_actions = n_actions as u128;

    let games = target.saturating_add(parallel);
    let steps = target.saturating_add(parallel.saturating_mul(plies));
    let moves = games.saturating_mul(plies);
    let capped_steps = steps.min(65_536);

    let meta_bytes = (4096u128.saturating_add(parallel.saturating_mul(32))).saturating_add(1024);
    let games_bytes = games.saturating_mul(11).saturating_add(1024);
    let moves_bytes = moves.saturating_mul(2).saturating_add(1024);
    let rounds_bytes = moves.saturating_mul(8).saturating_add(1024);
    let steps_bytes = steps.saturating_mul(30).saturating_add(1024);
    let edges_bytes = (2u128.saturating_mul(search).saturating_mul(steps))
        .saturating_mul(14)
        .saturating_add(1024);
    let root_q_bytes = (search.saturating_mul(steps))
        .saturating_mul(4)
        .saturating_add(1024);
    let policies_bytes = (2u128.saturating_mul(n_actions).saturating_mul(capped_steps))
        .saturating_mul(8)
        .saturating_add(1024);
    // Optional `root_outputs`: value, draw and the legal log-policy of every full-search root.
    let root_outputs_bytes = (n_actions.saturating_add(2).saturating_mul(capped_steps))
        .saturating_mul(4)
        .saturating_add(1024);

    meta_bytes
        .saturating_add(games_bytes)
        .saturating_add(moves_bytes)
        .saturating_add(rounds_bytes)
        .saturating_add(steps_bytes)
        .saturating_add(edges_bytes)
        .saturating_add(root_q_bytes)
        .saturating_add(policies_bytes)
        .saturating_add(root_outputs_bytes)
        .saturating_add(256 * 9 + 22)
        .min(u64::MAX as u128) as u64
}

struct AbortOnDrop(tokio::task::JoinHandle<()>);

impl Drop for AbortOnDrop {
    fn drop(&mut self) {
        self.0.abort();
    }
}

async fn prepare_prefetch_dir(prefetch_dir: &Path, seen_shards: &HashSet<String>) {
    let _ = tokio::fs::remove_dir_all(prefetch_dir.join("wire")).await;
    let _ = tokio::fs::remove_dir_all(prefetch_dir.join("staging")).await;
    let ready = prefetch_dir.join("ready");
    let _ = tokio::fs::create_dir_all(&ready).await;
    if let Ok(mut rd) = tokio::fs::read_dir(&ready).await {
        let cutoff = std::time::SystemTime::now()
            .checked_sub(std::time::Duration::from_secs(PREFETCH_STALE_SECS));
        while let Ok(Some(entry)) = rd.next_entry().await {
            let path = entry.path();
            let stem = path
                .file_stem()
                .and_then(|s| s.to_str())
                .map(str::to_ascii_lowercase)
                .unwrap_or_default();
            let ext = path.extension().and_then(|e| e.to_str()).unwrap_or_default();
            let already_leased = seen_shards.contains(&stem);
            let orphan_npz = ext == "npz" && !ready.join(format!("{stem}.json")).exists();
            let stale = entry
                .metadata()
                .await
                .ok()
                .and_then(|m| m.modified().ok())
                .zip(cutoff)
                .is_some_and(|(m, c)| m < c);
            if already_leased || orphan_npz || stale {
                let _ = tokio::fs::remove_file(&path).await;
            }
        }
    }
    // Weights unpacked for background checks of exempt shards (see spawn_learn_prefetch).
    if let Ok(mut rd) = tokio::fs::read_dir(prefetch_dir.join("models")).await {
        let cutoff = std::time::SystemTime::now()
            .checked_sub(std::time::Duration::from_secs(PREFETCH_STALE_SECS));
        while let Ok(Some(entry)) = rd.next_entry().await {
            let stale = entry
                .metadata()
                .await
                .ok()
                .and_then(|m| m.modified().ok())
                .zip(cutoff)
                .is_some_and(|(m, c)| m < c);
            if stale {
                let _ = tokio::fs::remove_file(entry.path()).await;
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn spawn_learn_prefetch(
    client: Client,
    hub_url: String,
    api_token: String,
    node_id: String,
    lease_id: String,
    cache_dir: PathBuf,
    prefetch_dir: PathBuf,
    mut seen_shards: HashSet<String>,
    mut seen_models: HashSet<String>,
    mut known_models: HashMap<String, PathBuf>,
    mut train_rx: watch::Receiver<Option<Value>>,
    poll_interval: std::time::Duration,
) -> AbortOnDrop {
    AbortOnDrop(tokio::spawn(async move {
        // Polls until the round ends (the guard is dropped) or enough shards are staged.
        let info = match train_rx.wait_for(Option::is_some).await {
            Ok(info) => info.clone().unwrap_or_default(),
            Err(_) => return,
        };
        let (Some(parallel), Some(plies), Some(search), Some(n_actions)) = (
            info["parallel"].as_u64(),
            info["plies"].as_u64(),
            info["search"].as_u64(),
            info["n_actions"].as_u64(),
        ) else {
            return;
        };
        let url = format!(
            "{}/api/v1/tasks/{lease_id}/prefetch",
            hub_url.trim_end_matches('/')
        );
        let wire_dir = prefetch_dir.join("wire");
        let staging_dir = prefetch_dir.join("staging");
        let ready_dir = prefetch_dir.join("ready");
        let models_dir = prefetch_dir.join("models");
        if tokio::fs::create_dir_all(&wire_dir).await.is_err()
            || tokio::fs::create_dir_all(&staging_dir).await.is_err()
            || tokio::fs::create_dir_all(&ready_dir).await.is_err()
            || tokio::fs::create_dir_all(&models_dir).await.is_err()
        {
            return;
        }
        let mut staged_count = 0usize;
        let mut first = true;
        while staged_count < MAX_PREFETCH_SHARDS_PER_ROUND {
            if !first {
                tokio::time::sleep(poll_interval).await;
            }
            first = false;
            // A failed poll is retried at the next interval; the prefetch is only an optimization.
            let Ok(resp) = client
                .post(&url)
                .bearer_auth(&api_token)
                .timeout(std::time::Duration::from_secs(10))
                .json(&TaskPrefetchRequest {
                    node_id: node_id.clone(),
                })
                .send()
                .await
            else {
                continue;
            };
            if !resp.status().is_success() {
                continue;
            }
            let Ok(payload) = resp.json::<TaskPrefetchResponse>().await else {
                continue;
            };
            // An exempt shard is checked against its producer's root outputs while this round trains, which needs
            // the weights it was played with on disk; other weights are only warmed in the download cache.
            let background_rounds: HashSet<i64> = payload
                .shards
                .iter()
                // Only a format-4 shard carries the producer outputs a background check needs weights for.
                .filter(|s| s.verification_exempt() && s.shard_format == Some(4))
                .map(|s| s.model_round)
                .collect();
            let mut round_models: HashMap<i64, (String, PathBuf)> = HashMap::new();
            for model in &payload.verify_models {
                let sha = model.sha256.to_ascii_lowercase();
                if background_rounds.contains(&model.round)
                    && sha.len() == 64
                    && sha.bytes().all(|b| b.is_ascii_hexdigit())
                    && model.size_bytes <= MODEL_LIMIT
                {
                    if !known_models.contains_key(&sha) {
                        let path = models_dir.join(format!("model_{sha}.pt"));
                        let artifact = tengen_protocol::ArtifactDownload {
                            url: model.url.clone(),
                            sha256: Some(model.sha256.clone()),
                            size_bytes: Some(model.size_bytes),
                            filename: model.filename.clone(),
                            delta_base: model.delta_base.clone().map(Box::new),
                        };
                        if download_model(&client, &hub_url, &cache_dir, &artifact, &path).await.is_ok() {
                            seen_models.insert(sha.clone());
                            known_models.insert(sha.clone(), path);
                        }
                    }
                    if let Some(path) = known_models.get(&sha) {
                        round_models.insert(model.round, (sha, path.clone()));
                    }
                    continue;
                }
                if let Some(base) = &model.delta_base {
                    if let (Some(bsha), Some(bsize)) = (base.sha256.as_deref(), base.size_bytes) {
                        if bsha.len() == 64
                            && bsha.bytes().all(|b| b.is_ascii_hexdigit())
                            && bsize <= MODEL_LIMIT
                            && seen_models.insert(bsha.to_ascii_lowercase())
                        {
                            let tmp_base = wire_dir.join(format!("model_base_{bsha}.zst"));
                            let _ = ensure_downloaded(
                                &client,
                                &hub_url,
                                &cache_dir,
                                &base.url,
                                Some(bsha),
                                Some(bsize),
                                &tmp_base,
                            )
                            .await;
                            let _ = tokio::fs::remove_file(&tmp_base).await;
                        }
                    }
                }
                if model.sha256.len() == 64
                    && model.sha256.bytes().all(|b| b.is_ascii_hexdigit())
                    && model.size_bytes <= MODEL_LIMIT
                    && seen_models.insert(model.sha256.to_ascii_lowercase())
                {
                    let tmp_wire = wire_dir.join(format!("model_{}.zst", model.sha256));
                    let _ = ensure_downloaded(
                        &client,
                        &hub_url,
                        &cache_dir,
                        &model.url,
                        Some(&model.sha256),
                        Some(model.size_bytes),
                        &tmp_wire,
                    )
                    .await;
                    let _ = tokio::fs::remove_file(&tmp_wire).await;
                }
            }
            let mut batch = Vec::new();
            for sh in payload.shards {
                if staged_count + batch.len() >= MAX_PREFETCH_SHARDS_PER_ROUND {
                    break;
                }
                let Some(sha) = sh
                    .sha256
                    .as_deref()
                    .filter(|s| s.len() == 64 && s.bytes().all(|b| b.is_ascii_hexdigit()))
                    .map(str::to_ascii_lowercase)
                else {
                    continue;
                };
                if !sh.size_bytes.is_some_and(|n| n <= SHARD_WIRE_LIMIT) {
                    continue;
                }
                if seen_shards.insert(sha.clone()) {
                    batch.push((sh, sha));
                }
            }
            staged_count += batch.len();
            stream::iter(batch)
                .for_each_concurrent(4, |(sh, sha)| {
                    let client = &client;
                    let hub_url = hub_url.as_str();
                    let cache_dir = cache_dir.as_path();
                    let wire_dir = wire_dir.as_path();
                    let staging_dir = staging_dir.as_path();
                    let ready_dir = ready_dir.as_path();
                    let model = round_models
                        .get(&sh.model_round)
                        .filter(|_| sh.verification_exempt() && sh.shard_format == Some(4));
                    async move {
                        let wire_fp = wire_dir.join(format!("{sha}.zst"));
                        let dl = ensure_downloaded(
                            client,
                            hub_url,
                            cache_dir,
                            &sh.url,
                            Some(&sha),
                            sh.size_bytes,
                            &wire_fp,
                        )
                        .await;
                        let Ok((_, got_size)) = dl else {
                            let _ = tokio::fs::remove_file(&wire_fp).await;
                            return;
                        };
                        if Some(got_size) != sh.size_bytes {
                            let _ = tokio::fs::remove_file(&wire_fp).await;
                            return;
                        }
                        let ov_search = sh
                            .config_overrides
                            .get("n_evals_full")
                            .and_then(|v| {
                                v.as_u64()
                                    .or_else(|| v.as_str().and_then(|s| s.parse().ok()))
                            })
                            .unwrap_or(0);
                        let raw_limit = complete_shard_raw_limit(
                            sh.target_evals,
                            parallel,
                            plies,
                            search.max(ov_search),
                            n_actions,
                        );
                        let staging_npz = staging_dir.join(format!("{sha}.npz"));
                        let unpacked =
                            unpack(&wire_fp, &staging_npz, ArtifactKind::Shard, raw_limit).await;
                        let _ = tokio::fs::remove_file(&wire_fp).await;
                        if unpacked.is_err() {
                            let _ = tokio::fs::remove_file(&staging_npz).await;
                            return;
                        }
                        let ready_npz = ready_dir.join(format!("{sha}.npz"));
                        if tokio::fs::rename(&staging_npz, &ready_npz).await.is_err() {
                            let _ = tokio::fs::remove_file(&staging_npz).await;
                            return;
                        }
                        let staging_meta = staging_dir.join(format!("{sha}.json"));
                        let meta_bytes = serde_json::to_vec(&json!({
                            "sha256": sha,
                            "target_evals": sh.target_evals,
                            "config_overrides": sh.config_overrides,
                            "verification": sh.verification,
                            "shard_format": sh.shard_format,
                            "audit": sh.audit,
                            "check_level": sh.check_level,
                            "model_round": sh.model_round,
                            "model_sha256": model.map(|m| &m.0),
                            "model_path": model.map(|m| &m.1),
                        }))
                        .unwrap_or_default();
                        if tokio::fs::write(&staging_meta, meta_bytes).await.is_ok() {
                            let _ = tokio::fs::rename(
                                &staging_meta,
                                ready_dir.join(format!("{sha}.json")),
                            )
                            .await;
                        }
                        let _ = tokio::fs::remove_file(&staging_meta).await;
                    }
                })
                .await;
        }
    }))
}

/// One-shot actor model prefetch triggered near the midpoint (~55% evals or 35s) of a self-play
/// batch so it warms local cache before the next lease while keeping Hub D1 reads to a single call.
#[allow(clippy::too_many_arguments)]
fn spawn_actor_prefetch(
    client: Client,
    hub_url: String,
    api_token: String,
    node_id: String,
    lease_id: String,
    current_model_round: i64,
    target_evals: i64,
    mut progress_rx: watch::Receiver<ProgressSample>,
    cache_dir: PathBuf,
    work_dir: PathBuf,
) -> AbortOnDrop {
    AbortOnDrop(tokio::spawn(async move {
        // Skip prefetch on short (<15s) shards where a new round is unlikely to be ready yet.
        tokio::time::sleep(std::time::Duration::from_secs(ACTOR_PREFETCH_MIN_ELAPSED_SECS)).await;
        let trigger_evals = ((target_evals.max(0) as u64).saturating_mul(55) / 100).max(1);
        let remaining_fallback = ACTOR_PREFETCH_FALLBACK_DELAY_SECS.saturating_sub(ACTOR_PREFETCH_MIN_ELAPSED_SECS);
        let fallback_sleep = tokio::time::sleep(std::time::Duration::from_secs(remaining_fallback));
        tokio::pin!(fallback_sleep);
        loop {
            if progress_rx.borrow().evals_done >= trigger_evals {
                break;
            }
            tokio::select! {
                _ = &mut fallback_sleep => break,
                changed = progress_rx.changed() => {
                    if changed.is_err() {
                        return;
                    }
                }
            }
        }

        let url = format!(
            "{}/api/v1/tasks/{lease_id}/prefetch",
            hub_url.trim_end_matches('/')
        );
        let req_body = TaskPrefetchRequest { node_id };
        let Ok(resp) = client
            .post(&url)
            .bearer_auth(&api_token)
            .json(&req_body)
            .timeout(std::time::Duration::from_secs(10))
            .send()
            .await
        else {
            return;
        };
        if !resp.status().is_success() {
            return;
        }
        let Ok(payload) = resp.json::<TaskPrefetchResponse>().await else {
            return;
        };
        let Some(m) = payload.actor_model else {
            return;
        };
        let sha = m.sha256.to_ascii_lowercase();
        if m.round <= current_model_round
            || sha.len() != 64
            || !sha.bytes().all(|b| b.is_ascii_hexdigit())
            || m.size_bytes > MODEL_LIMIT
        {
            return;
        }
        let wire_dir = work_dir.join("actor_prefetch");
        let _ = tokio::fs::create_dir_all(&wire_dir).await;
        if let Some(base) = &m.delta_base {
            if let (Some(bsha), Some(bsize)) = (base.sha256.as_deref(), base.size_bytes) {
                if bsha.len() == 64
                    && bsha.bytes().all(|b| b.is_ascii_hexdigit())
                    && bsize <= MODEL_LIMIT
                {
                    let tmp_base = wire_dir.join(format!("actor_base_{}.zst", &bsha[..12]));
                    let _ = ensure_downloaded(
                        &client,
                        &hub_url,
                        &cache_dir,
                        &base.url,
                        Some(bsha),
                        Some(bsize),
                        &tmp_base,
                    )
                    .await;
                    let _ = tokio::fs::remove_file(&tmp_base).await;
                }
            }
        }
        let tmp = wire_dir.join(format!("actor_r{}_{}.zst", m.round, &sha[..12]));
        if ensure_downloaded(
            &client,
            &hub_url,
            &cache_dir,
            &m.url,
            Some(&sha),
            Some(m.size_bytes),
            &tmp,
        )
        .await
        .is_ok()
        {
            tracing::info!(
                round = m.round,
                size_bytes = m.size_bytes,
                delta = m.delta_base.is_some(),
                "Prefetched next actor model into cache during self-play"
            );
        }
        let _ = tokio::fs::remove_file(&tmp).await;
    }))
}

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
) -> Result<Vec<crate::native::EvalOpponentFile>> {
    let mut inputs = Vec::with_capacity(opponents.len());
    for (index, opponent) in opponents.iter().enumerate() {
        let artifact = &opponent.checkpoint_download;
        let digest = artifact.sha256.as_deref().context("Missing eval opponent fingerprint")?;
        let path = dir.join(format!("opponent-{index}.pt"));
        download_model(client, hub_url, cache_dir, artifact, &path).await?;
        inputs.push(crate::native::EvalOpponentFile {
            milestone: opponent.milestone,
            sha256: digest.to_owned(),
            pairs: opponent.pairs.and_then(|p| usize::try_from(p).ok()),
            checkpoint_path: path,
        });
    }
    Ok(inputs)
}

fn eval_opponents_json(opponents: &[crate::native::EvalOpponentFile]) -> Vec<Value> {
    opponents
        .iter()
        .map(|opponent| {
            let mut input = json!({
                "milestone": opponent.milestone,
                "sha256": opponent.sha256,
                "checkpoint_path": opponent.checkpoint_path,
            });
            if let Some(pairs) = opponent.pairs {
                input["pairs"] = json!(pairs);
            }
            input
        })
        .collect()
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

/// The Python view of a downloaded shard: its Hub lease entry plus the local path.
fn shard_spec(sh: &ShardInput, path: &Path) -> Value {
    json!({
        "shard_id": sh.shard_id,
        "path": path,
        "sha256": sh.sha256,
        "model_round": sh.model_round,
        "actor_id": sh.actor_id,
        "node_id": sh.node_id,
        "target_evals": sh.target_evals,
        "config_overrides": sh.config_overrides,
        "producer_epoch": sh.producer_epoch,
        "model_rounds": sh.model_rounds,
        "check_level": sh.check_level,
        "evals_spent": sh.evals_spent,
        "rows_count": sh.rows_count,
        "audit": sh.audit,
        "verification": sh.verification,
        "shard_format": sh.shard_format,
    })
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
                delta_base: model.delta_base.clone().map(Box::new),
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

struct PendingResume {
    work_dir: PathBuf,
    run_id: String,
    epoch: i64,
    target_round: i64,
    resume_out: PathBuf,
    replay_chunks_dir: Option<PathBuf>,
    replay_chunk_ids: Vec<String>,
}

/// A learning round whose training is done. What is left (`deliver`: actor upload and resume staging) needs no
/// Python, so it may run in the background while the session trains the next round.
pub(crate) struct TrainedRound {
    report: CompletionReport,
    hub: HubCtx,
    cache_dir: PathBuf,
    lease_id: String,
    actor_out: PathBuf,
    delta_base: Option<DeltaBaseHint>,
    resume: Option<PendingResume>,
    uploader: ResumeUploader,
}

impl TrainedRound {
    /// Pack the actor model: compression overlaps the previous round's upload. Declaring it waits until that round
    /// is published, because the Hub checks the delta base then.
    pub async fn pack(self) -> Result<PackedRound> {
        let model = pack_actor_model(&self.cache_dir, &self.actor_out, self.delta_base.as_ref()).await?;
        Ok(PackedRound { round: self, model })
    }
}

/// A trained round whose actor model is packed.
pub(crate) struct PackedRound {
    round: TrainedRound,
    model: PackedModel,
}

impl PackedRound {
    pub fn hub(&self) -> &HubCtx {
        &self.round.hub
    }

    /// The round's report; `deferred`: committed now, the model published after `/complete`.
    pub fn report(&self, deferred: bool) -> CompletionReport {
        let mut report = self.round.report.clone();
        if let CompletionReport::LearnDone { actor_model, .. } = &mut report {
            *actor_model = deferred.then_some(ActorModelDelivery::Deferred);
        }
        report
    }

    /// Declare the actor model to the Hub and stage the resume, which is uploaded once the model is published.
    pub async fn declare(&mut self) -> Result<RegisteredModel> {
        let r = &self.round;
        let model = self.model.declare(&r.hub.client, &r.hub.hub_url, &r.hub.api_token, &r.cache_dir, &r.hub.node_id, &r.lease_id).await?;
        if let Some(resume) = self.round.resume.take() {
            let r = &self.round;
            let staged_path = stage_resume_file(&resume.work_dir, &r.lease_id, resume.target_round, &resume.resume_out).await?;
            r.uploader
                .stage(ResumeUploadJob {
                    lease_id: r.lease_id.clone(),
                    run_id: resume.run_id,
                    epoch: resume.epoch,
                    target_round: resume.target_round,
                    staged_path,
                    replay_chunks_dir: resume.replay_chunks_dir,
                    replay_chunk_ids: resume.replay_chunk_ids,
                    client: r.hub.client.clone(),
                    hub_url: r.hub.hub_url.clone(),
                    api_token: r.hub.api_token.clone(),
                    cache_dir: r.cache_dir.clone(),
                    node_id: r.hub.node_id.clone(),
                })
                .await;
        }
        Ok(model)
    }
}

#[cfg(test)]
impl TrainedRound {
    pub(crate) fn for_test(
        hub: HubCtx,
        cache_dir: &Path,
        lease: &TaskLease,
        actor_out: PathBuf,
        delta_base: Option<DeltaBaseHint>,
        uploader: ResumeUploader,
    ) -> Self {
        let TaskPayload::LearnRound { from_round, target_round, session_id, .. } = &lease.payload else {
            panic!("learn lease expected");
        };
        Self {
            report: CompletionReport::LearnDone {
                session_id: session_id.clone().unwrap_or_default(),
                from_round: *from_round,
                new_round: *target_round,
                evals_added: 0,
                games_added: 0,
                rows_added: 0,
                samples_trained: 0,
                flops_added: 0.0,
                loss_total: 0.0,
                loss_policy: 0.0,
                loss_value: 0.0,
                wall_sec: 0.0,
                shard_verdicts: vec![],
                actor_model: None,
            },
            hub,
            cache_dir: cache_dir.to_path_buf(),
            lease_id: lease.lease_id.clone(),
            actor_out,
            delta_base,
            resume: None,
            uploader,
        }
    }
}

/// A native self-play shard that left the GPU. Its CPU self-check, upload and report (`deliver`) may run in the
/// background while the GPU plays the next lease.
pub(crate) struct PlayedBatch {
    played: crate::native::PlayedShard,
    checker: crate::native::SelfChecker,
    hub: HubCtx,
    cache_dir: PathBuf,
    lease_id: String,
    shard_out: PathBuf,
    epoch: i64,
    model_round: i64,
    target_evals: i64,
}

impl PlayedBatch {
    pub async fn deliver(self) -> Result<CompletionReport> {
        let res = self.checker.check(self.played).await?;
        upload_artifact(
            &self.hub.client,
            &self.hub.hub_url,
            &self.hub.api_token,
            &self.cache_dir,
            &self.hub.node_id,
            &self.lease_id,
            ArtifactKind::Shard,
            &self.shard_out,
        )
        .await?;
        selfplay_report(self.epoch, self.model_round, self.target_evals, &res)
    }
}

pub(crate) enum SelfPlayStage {
    /// Played natively; the self-check and upload are still to do.
    Played(Box<PlayedBatch>),
    Done(CompletionReport),
}

fn selfplay_report(epoch: i64, model_round: i64, target_evals: i64, res: &Value) -> Result<CompletionReport> {
    Ok(CompletionReport::SelfPlayDone {
        self_check_sec: serde_json::from_value(res["self_check_sec"].clone())?,
        epoch,
        model_rounds: serde_json::from_value(res["model_rounds"].clone())?,
        model_round,
        evals_spent: res["evals_spent"].as_i64().unwrap_or(target_evals),
        games_count: res["games_count"].as_i64().unwrap_or(0),
        rows_count: res["rows_count"].as_i64().unwrap_or(0),
        wall_sec: res["wall_sec"].as_f64().unwrap_or(0.0),
        signature_json: res["signature_json"]
            .as_str()
            .map(ToString::to_string)
            .unwrap_or_else(|| "{}".to_string()),
        // The PyTorch actor writes schema 3 and does not say so; the native actor reports what it wrote.
        shard_format: res["shard_format"]
            .as_u64()
            .and_then(|f| u32::try_from(f).ok())
            .unwrap_or(tengen_protocol::DEFAULT_SHARD_FORMAT),
    })
}

/// Downloaded inputs of a shard-verifying task: Python specs of the intact shards, corrupt verdicts for the rest.
struct ShardInputs {
    models: Vec<Value>,
    specs: Vec<Value>,
    verdicts: Vec<ShardVerdict>,
}

pub(crate) trait RuntimeDriver: Send + Sync {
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

    #[allow(clippy::too_many_arguments)]
    fn execute_budget_probe(
        &self,
        _work_dir: &Path,
        _client: &Client,
        _hub_url: &str,
        _api_token: &str,
        _cache_dir: &Path,
        _lease: &TaskLease,
        _progress: &watch::Sender<ProgressSample>,
    ) -> impl Future<Output = Result<CompletionReport>> + Send {
        async { Err(anyhow!("eval_budget_probe requires Python driver")) }
    }

    /// Download and train a learning round.
    #[allow(clippy::too_many_arguments)]
    fn train_learn(
        &self,
        work_dir: &Path,
        client: &Client,
        hub_url: &str,
        api_token: &str,
        cache_dir: &Path,
        lease: &TaskLease,
        progress: &watch::Sender<ProgressSample>,
    ) -> impl Future<Output = Result<TrainedRound>> + Send;

    #[allow(clippy::too_many_arguments)]
    fn execute_verify_shards(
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
                    let trained = self
                        .train_learn(work_dir, client, hub_url, api_token, cache_dir, lease, progress)
                        .await?;
                    let mut packed = trained.pack().await?;
                    let hub = packed.hub().clone();
                    packed.declare().await?.upload(&hub.client, &hub.hub_url, &hub.api_token).await?;
                    Ok(packed.report(false))
                }
                TaskPayload::VerifyShards { .. } => {
                    self.execute_verify_shards(
                        work_dir, client, hub_url, api_token, cache_dir, lease, progress,
                    )
                    .await
                }
                TaskPayload::EvalBudgetProbe { .. } => {
                    self.execute_budget_probe(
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
    pub(crate) fn resume_uploader(&self) -> &ResumeUploader {
        match self {
            Self::Network(d) => &d.resume_uploader,
            Self::RustRollout(d) => &d.resume_uploader,
        }
    }
    /// Run a self-play lease up to its native self-check, which the caller may finish in the background.
    #[allow(clippy::too_many_arguments)]
    pub(crate) async fn stage_selfplay(
        &self,
        work_dir: &Path,
        client: &Client,
        hub_url: &str,
        api_token: &str,
        cache_dir: &Path,
        lease: &TaskLease,
        progress: &watch::Sender<ProgressSample>,
    ) -> Result<SelfPlayStage> {
        match self {
            Self::Network(d) => {
                d.stage_selfplay(work_dir, client, hub_url, api_token, cache_dir, lease, progress)
                    .await
            }
            Self::RustRollout(d) => Ok(SelfPlayStage::Done(
                d.execute_selfplay(work_dir, client, hub_url, api_token, cache_dir, lease, progress)
                    .await?,
            )),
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
        self.discard_learning_session_by_id(&run.id, None).await;
    }
    /// Drop the resident session of `run_id`; with `epoch`, only a session of that epoch.
    pub async fn discard_learning_session_by_id(&self, run_id: &str, epoch: Option<i64>) {
        let matches = |s: &LiveSession| s.run_id == run_id && epoch.is_none_or(|e| s.epoch == e);
        match self {
            Self::Network(d) => {
                if d.executor.sessions().await.iter().any(matches) {
                    let (progress, _) = watch::channel(ProgressSample::default());
                    let task = json!({"kind":"discard_learning_session", "run":{"id": run_id}, "device":"cpu"});
                    match d.invoke_python_runner(task, &progress).await {
                        Ok(res) => {
                            if res.get("restart_recommended").and_then(|v| v.as_bool()) == Some(true)
                                && d.executor.sessions().await.is_empty()
                            {
                                tracing::info!(
                                    run_id = %run_id,
                                    "Stopping idle Python executor to fully reclaim CUDA graph memory after session release"
                                );
                                d.executor.stop().await;
                            }
                        }
                        Err(e) => {
                            tracing::warn!(run_id=%run_id, error=%e,"Cannot confirm session removal; stopping executor");
                            d.executor.stop().await;
                        }
                    }
                }
            }
            Self::RustRollout(d) => { d.sessions.lock().await.retain(|_, s| !matches(s)); }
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

    async fn execute_budget_probe(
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
                d.execute_budget_probe(
                    work_dir, client, hub_url, api_token, cache_dir, lease, progress,
                )
                .await
            }
            AnyDriver::RustRollout(d) => {
                d.execute_budget_probe(
                    work_dir, client, hub_url, api_token, cache_dir, lease, progress,
                )
                .await
            }
        }
    }

    async fn train_learn(
        &self,
        work_dir: &Path,
        client: &Client,
        hub_url: &str,
        api_token: &str,
        cache_dir: &Path,
        lease: &TaskLease,
        progress: &watch::Sender<ProgressSample>,
    ) -> Result<TrainedRound> {
        match self {
            AnyDriver::Network(d) => {
                d.train_learn(work_dir, client, hub_url, api_token, cache_dir, lease, progress)
                    .await
            }
            AnyDriver::RustRollout(d) => {
                d.train_learn(work_dir, client, hub_url, api_token, cache_dir, lease, progress)
                    .await
            }
        }
    }

    async fn execute_verify_shards(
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
                d.execute_verify_shards(work_dir, client, hub_url, api_token, cache_dir, lease, progress)
                    .await
            }
            AnyDriver::RustRollout(d) => {
                d.execute_verify_shards(work_dir, client, hub_url, api_token, cache_dir, lease, progress)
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
        self.invoke_python_runner_with_train_hook(task_spec, progress, None).await
    }

    pub(crate) async fn invoke_python_runner_with_train_hook(
        &self,
        task_spec: Value,
        progress: &watch::Sender<ProgressSample>,
        on_train_started: Option<watch::Sender<Option<Value>>>,
    ) -> Result<Value> {
        crate::telemetry::actor_backend("pytorch");
        let engine = self.engine_dir.as_deref().context("This task needs a Python engine. Run tengen setup --with-learner or provide --engine-dir")?;
        self.executor
            .invoke(&self.python_bin, engine, &self.engines, task_spec, progress, on_train_started)
            .await
    }

    #[allow(clippy::too_many_arguments)]
    async fn stage_selfplay(
        &self,
        work_dir: &Path,
        client: &Client,
        hub_url: &str,
        api_token: &str,
        cache_dir: &Path,
        lease: &TaskLease,
        progress: &watch::Sender<ProgressSample>,
    ) -> Result<SelfPlayStage> {
        // The PyTorch actor always writes a plain schema-3 shard: `root_outputs` is optional for the producer.
        let TaskPayload::SelfPlayBatch {
            run,
            model_round,
            target_evals,
            model_download,
            config_overrides,
            shard_format: _,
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
        let _actor_prefetch = spawn_actor_prefetch(
            client.clone(),
            hub_url.to_owned(),
            api_token.to_owned(),
            self.node_id.clone(),
            lease.lease_id.clone(),
            *model_round,
            *target_evals,
            progress.subscribe(),
            cache_dir.to_path_buf(),
            lease_dir.clone(),
        );

        let shard_out = output_dir.join("shard.npz");
        if let Some(actor) = &self.native {
            match actor.play(lease,&self.node_id,&model_path,&shard_out,work_dir,progress).await {
                Ok(played) => {
                    return Ok(SelfPlayStage::Played(Box::new(PlayedBatch {
                        played,
                        checker: actor.checker(),
                        hub: HubCtx {
                            client: client.clone(),
                            hub_url: hub_url.to_owned(),
                            api_token: api_token.to_owned(),
                            node_id: self.node_id.clone(),
                        },
                        cache_dir: cache_dir.to_path_buf(),
                        lease_id: lease.lease_id.clone(),
                        shard_out,
                        epoch: run.epoch,
                        model_round: *model_round,
                        target_evals: *target_evals,
                    })));
                }
                Err(e) if self.engine_dir.is_some() && e.is::<tengen_infer::UnsupportedNetwork>() => {
                    tracing::info!(run_id=%run.id, reason=%e, "这条训练线使用了新的网络结构，已改用 Python 下棋。请更新客户端以使用原生推理。");
                }
                Err(e) if self.auto && self.engine_dir.is_some() && (e.is::<crate::native::Unsupported>() || e.is::<crate::native::LegacyWeights>()) => {
                    tracing::info!(reason=%e, "Using Python for this self-play lease");
                }
                Err(e) => return Err(e),
            }
        }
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
        let res = self.invoke_python_runner(spec, progress).await?;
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
        Ok(SelfPlayStage::Done(selfplay_report(run.epoch, *model_round, *target_evals, &res)?))
    }

    /// Download the verification models and shards of a learning or audit task.
    #[allow(clippy::too_many_arguments)]
    async fn fetch_shard_inputs(
        &self,
        client: &Client,
        hub_url: &str,
        cache_dir: &Path,
        input_dir: &Path,
        run: &RunSummary,
        config_overrides: &Value,
        shards: &[ShardInput],
        verify_models: &[VerifyModel],
        progress: &watch::Sender<ProgressSample>,
    ) -> Result<ShardInputs> {
        let shards_dir = input_dir.join("shards");
        tokio::fs::create_dir_all(&shards_dir).await?;
        let models =
            download_verify_models_concurrent(client, hub_url, cache_dir, input_dir, verify_models).await?;
        let limits: Vec<u64> = if shards.is_empty() {
            Vec::new()
        } else {
            serde_json::from_value(
                self.invoke_python_runner(
                    json!({"kind":"shard_limits","run":run,
                        "config_overrides":config_overrides,"device":self.device,
                        "shard_overrides":shards.iter().map(|s| &s.config_overrides).collect::<Vec<_>>(),
                        "shard_rounds":shards.iter().map(|s| s.model_round).collect::<Vec<_>>(),
                        "verify_models":&models,
                        "targets":shards.iter().map(|s|s.target_evals).collect::<Vec<_>>() }),
                    progress,
                )
                .await?["limits"]
                    .clone(),
            )?
        };
        let downloaded =
            download_shards_concurrent(client, hub_url, cache_dir, &shards_dir, shards, &limits).await?;
        let mut inputs = ShardInputs { models, specs: Vec::new(), verdicts: Vec::new() };
        for (sh, (p, intact)) in shards.iter().zip(downloaded) {
            if intact {
                inputs.specs.push(shard_spec(sh, &p));
            } else {
                inputs.verdicts.push(corrupt_shard(sh));
            }
        }
        Ok(inputs)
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
        match self
            .stage_selfplay(work_dir, client, hub_url, api_token, cache_dir, lease, progress)
            .await?
        {
            SelfPlayStage::Played(played) => played.deliver().await,
            SelfPlayStage::Done(report) => Ok(report),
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
                if let Some(native) = &self.native {
                    native.release_model().await;
                }
                let result = self.invoke_python_runner(json!({"kind":"verify_eval", "run":run,
                    "milestone":milestone, "checkpoint_path":checkpoint,"model_digest":checkpoint_download.sha256, "report_path":report,
                    "device":self.device, "config_overrides":config_overrides, "opponents":eval_opponents_json(&opponents)}), progress).await?;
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
        let native_internal_xiangqi = run.game == "xiangqi"
            && crate::native::supports_game(&run.game)
            && !opponents.is_empty()
            && opponents.iter().any(|o| o.pairs.is_some())
            && tengen_selfplay::eval::skips_external_with_pairs(&run.game);
        if native_internal_xiangqi {
            if let Some(native) = &self.native {
                crate::telemetry::actor_backend(native.backend_name());
                match native
                    .eval_milestone(lease, &ckpt_path, &opponents, &report_out, work_dir, progress)
                    .await
                {
                    Ok(done) => {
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
                        return Ok(done);
                    }
                    Err(e)
                        if self.engine_dir.is_some()
                            && (e.is::<tengen_infer::UnsupportedNetwork>()
                                || e.is::<crate::native::LegacyWeights>()) =>
                    {
                        tracing::info!(run_id = %run.id, reason = %e, "Using Python for this evaluation: incompatible native weights");
                        native.release_model().await;
                        crate::telemetry::actor_backend("pytorch");
                    }
                    Err(e) if self.auto && self.engine_dir.is_some() && e.is::<crate::native::Unsupported>() => {
                        tracing::info!(reason = %e, "Using Python for this evaluation lease");
                        native.release_model().await;
                        crate::telemetry::actor_backend("pytorch");
                    }
                    Err(e) => return Err(e),
                }
            }
        } else if let Some(native) = &self.native {
            native.release_model().await;
        }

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
            "opponents": eval_opponents_json(&opponents),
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

    async fn execute_budget_probe(
        &self,
        work_dir: &Path,
        client: &Client,
        hub_url: &str,
        _api_token: &str,
        cache_dir: &Path,
        lease: &TaskLease,
        progress: &watch::Sender<ProgressSample>,
    ) -> Result<CompletionReport> {
        let TaskPayload::EvalBudgetProbe {
            run,
            probe_id,
            milestone,
            from_evals,
            to_evals,
            pairs,
            checkpoint_download,
            config_overrides,
        } = &lease.payload
        else {
            return Err(anyhow!("Expected EvalBudgetProbe payload"));
        };

        let lease_dir = work_dir.join("leases").join(&lease.lease_id);
        let input_dir = lease_dir.join("inputs");
        tokio::fs::create_dir_all(&input_dir).await?;
        let ckpt_path = input_dir.join(&checkpoint_download.filename);
        download_model(client, hub_url, cache_dir, checkpoint_download, &ckpt_path).await?;

        if crate::native::supports_game(&run.game) {
            if let Some(native) = &self.native {
                crate::telemetry::actor_backend(native.backend_name());
                match native.eval_budget_probe(lease, &ckpt_path, progress).await {
                    Ok(done) => return Ok(done),
                    Err(e)
                        if self.engine_dir.is_some()
                            && (e.is::<tengen_infer::UnsupportedNetwork>()
                                || e.is::<crate::native::LegacyWeights>()) =>
                    {
                        tracing::info!(run_id = %run.id, reason = %e, "Using Python for this budget probe: incompatible native weights");
                        native.release_model().await;
                        crate::telemetry::actor_backend("pytorch");
                    }
                    Err(e) if self.auto && self.engine_dir.is_some() && e.is::<crate::native::Unsupported>() => {
                        tracing::info!(reason = %e, "Using Python for this budget probe lease");
                        native.release_model().await;
                        crate::telemetry::actor_backend("pytorch");
                    }
                    Err(e) => return Err(e),
                }
            }
        } else if let Some(native) = &self.native {
            native.release_model().await;
        }

        let spec = json!({
            "kind": "eval_budget_probe",
            "lease_id": lease.lease_id,
            "run": run,
            "node_id": self.node_id,
            "device": self.device,
            "probe_id": probe_id,
            "milestone": milestone,
            "from_evals": from_evals,
            "to_evals": to_evals,
            "pairs": pairs,
            "checkpoint_path": ckpt_path,
            "model_digest": checkpoint_download.sha256,
            "config_overrides": config_overrides,
        });
        let res = self.invoke_python_runner(spec, progress).await?;
        Ok(CompletionReport::BudgetProbeDone {
            games: serde_json::from_value(res["games"].clone())?,
            pairs: serde_json::from_value(res["pairs"].clone())?,
            wins: serde_json::from_value(res["wins"].clone())?,
            draws: serde_json::from_value(res["draws"].clone())?,
            losses: serde_json::from_value(res["losses"].clone())?,
            score: serde_json::from_value(res["score"].clone())?,
            paired_se: serde_json::from_value(res["paired_se"].clone())?,
            paired_lcb95: serde_json::from_value(res["paired_lcb95"].clone())?,
            wilson_lcb95: serde_json::from_value(res["wilson_lcb95"].clone())?,
            wall_sec: serde_json::from_value(res["wall_sec"].clone())?,
        })
    }

    async fn train_learn(
        &self,
        work_dir: &Path,
        client: &Client,
        hub_url: &str,
        api_token: &str,
        cache_dir: &Path,
        lease: &TaskLease,
        progress: &watch::Sender<ProgressSample>,
    ) -> Result<TrainedRound> {
        let TaskPayload::LearnRound {
            run,
            from_round,
            target_round,
            shards,
            verify_models,
            resume_download,
            resume_replay_chunks,
            chunked_resume,
            delta_base,
            upload_resume, session_id,
            config_overrides,
            sample_credit_from_session, ..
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
        let output_dir = lease_dir.join("outputs");
        tokio::fs::create_dir_all(&output_dir).await?;

        let fetched = self
            .fetch_shard_inputs(client, hub_url, cache_dir, &input_dir, run, config_overrides, shards, verify_models, progress)
            .await?;
        let mut shard_verdicts = fetched.verdicts;
        let resume_path_opt = download_resume(client,hub_url,cache_dir,resume_download.as_ref(),&input_dir.join("resume.pt")).await?;
        let use_chunked_resume = *chunked_resume || !resume_replay_chunks.is_empty();
        let replay_chunks_dir = if use_chunked_resume {
            let dir = work_dir.join("replay_chunks").join(&run.id);
            tokio::fs::create_dir_all(&dir).await?;
            Some(dir)
        } else {
            None
        };
        let downloaded_replay_chunks: Vec<Value> = if resume_replay_chunks.is_empty() {
            Vec::new()
        } else {
            let chunk_in_dir = input_dir.join("replay_chunks");
            tokio::fs::create_dir_all(&chunk_in_dir).await?;
            let items: Vec<(usize, tengen_protocol::ArtifactDownload)> =
                resume_replay_chunks.iter().cloned().enumerate().collect();
            let results: Vec<(String, PathBuf)> = stream::iter(items)
                .map(|(idx, ch)| {
                    let out = chunk_in_dir.join(format!("chunk_{idx:03}.rc"));
                    let client = client.clone();
                    let hub = hub_url.to_owned();
                    let cache = cache_dir.to_path_buf();
                    async move {
                        download_replay_chunk(&client, &hub, &cache, &ch, &out).await
                    }
                })
                .buffered(MAX_REPLAY_CHUNK_DOWNLOAD_CONCURRENCY)
                .try_collect()
                .await?;
            results
                .into_iter()
                .map(|(wire_sha, path)| json!({ "wire_sha256": wire_sha, "path": path }))
                .collect()
        };
        let actor_out = output_dir.join("latest_actor_model.safetensors");
        let resume_out = output_dir.join("resume.pt");

        let prefetch_dir = work_dir.join("prefetch").join(&run.id);
        let seen_shards: HashSet<String> = shards
            .iter()
            .filter_map(|s| s.sha256.as_deref().map(str::to_ascii_lowercase))
            .collect();
        let seen_models: HashSet<String> = verify_models
            .iter()
            .map(|m| m.sha256.to_ascii_lowercase())
            .collect();
        // This lease's verification weights, already unpacked, serve background checks of prefetched shards too.
        let known_models: HashMap<String, PathBuf> = fetched
            .models
            .iter()
            .filter_map(|m| Some((m["sha256"].as_str()?.to_ascii_lowercase(), PathBuf::from(m["path"].as_str()?))))
            .collect();
        prepare_prefetch_dir(&prefetch_dir, &seen_shards).await;

        let spec = json!({
            "kind": "learn_round",
            "run": run,
            "node_id": self.node_id,
            "device": self.device,
            "from_round": from_round,
            "target_round": target_round,
            "shards": fetched.specs, "verify_models":fetched.models,
            "prefetch_ready_dir": prefetch_dir.join("ready"),
            "resume_path": resume_path_opt,
            "resume_replay_chunks": downloaded_replay_chunks,
            "replay_chunks_dir": replay_chunks_dir,
            "session_id":session_id, "upload_resume":upload_resume,
            "sample_credit_from_session": sample_credit_from_session,
            "output_actor_model_path": actor_out,
            "output_resume_path": resume_out,
            "config_overrides": config_overrides,
        });

        let (train_tx, train_rx) = watch::channel(None);
        let mut prefetch_guard = spawn_learn_prefetch(
            client.clone(),
            hub_url.to_owned(),
            api_token.to_owned(),
            self.node_id.clone(),
            lease.lease_id.clone(),
            cache_dir.to_path_buf(),
            prefetch_dir,
            seen_shards,
            seen_models,
            known_models,
            train_rx,
            PREFETCH_POLL_INTERVAL,
        );
        let learn_res = self
            .invoke_python_runner_with_train_hook(spec, progress, Some(train_tx))
            .await;
        prefetch_guard.0.abort();
        let _ = (&mut prefetch_guard.0).await;
        let res = learn_res?;

        if let Some(loaded) = res.get("loaded_replay_chunks").and_then(|v| v.as_array()) {
            let pairs: Vec<(String, String)> = loaded
                .iter()
                .filter_map(|item| {
                    let id = item.get("id")?.as_str()?.to_string();
                    let wire = item.get("wire_sha256")?.as_str()?.to_string();
                    Some((id, wire))
                })
                .collect();
            if !pairs.is_empty() {
                self.resume_uploader
                    .register_committed_chunks(&run.id, run.epoch, pairs);
            }
        }

        let resume = upload_resume.then(|| {
            let replay_chunk_ids: Vec<String> = if use_chunked_resume {
                res.get("resume_replay_chunk_ids")
                    .and_then(|v| v.as_array())
                    .map(|arr| {
                        arr.iter()
                            .filter_map(|v| v.as_str().map(ToString::to_string))
                            .collect()
                    })
                    .unwrap_or_default()
            } else {
                Vec::new()
            };
            PendingResume {
                work_dir: work_dir.to_path_buf(),
                run_id: run.id.clone(),
                epoch: run.epoch,
                target_round: *target_round,
                resume_out,
                replay_chunks_dir: replay_chunks_dir.filter(|_| !replay_chunk_ids.is_empty()),
                replay_chunk_ids,
            }
        });

        shard_verdicts.extend(serde_json::from_value::<Vec<ShardVerdict>>(res["shard_verdicts"].clone())?);

        let report = CompletionReport::LearnDone {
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
            actor_model: None,
        };
        Ok(TrainedRound {
            report,
            hub: HubCtx {
                client: client.clone(),
                hub_url: hub_url.to_owned(),
                api_token: api_token.to_owned(),
                node_id: self.node_id.clone(),
            },
            cache_dir: cache_dir.to_path_buf(),
            lease_id: lease.lease_id.clone(),
            actor_out,
            delta_base: delta_base.clone(),
            resume,
            uploader: self.resume_uploader.clone(),
        })
    }

    async fn execute_verify_shards(
        &self,
        work_dir: &Path,
        client: &Client,
        hub_url: &str,
        _api_token: &str,
        cache_dir: &Path,
        lease: &TaskLease,
        progress: &watch::Sender<ProgressSample>,
    ) -> Result<CompletionReport> {
        let TaskPayload::VerifyShards { run, shards, verify_models, config_overrides } = &lease.payload else {
            return Err(anyhow!("Expected VerifyShards payload"));
        };
        let started = std::time::Instant::now();
        let input_dir = work_dir.join("leases").join(&lease.lease_id).join("inputs");
        let fetched = self
            .fetch_shard_inputs(client, hub_url, cache_dir, &input_dir, run, config_overrides, shards, verify_models, progress)
            .await?;
        let mut shard_verdicts = fetched.verdicts;
        let mut self_check_sec = 0.0;
        if !fetched.specs.is_empty() {
            let res = self
                .invoke_python_runner(
                    json!({"kind": "verify_shards", "run": run, "device": self.device, "shards": fetched.specs,
                        "verify_models": fetched.models, "config_overrides": config_overrides}),
                    progress,
                )
                .await?;
            self_check_sec = serde_json::from_value(res["self_check_sec"].clone())?;
            shard_verdicts.extend(serde_json::from_value::<Vec<ShardVerdict>>(res["shard_verdicts"].clone())?);
        }
        Ok(CompletionReport::VerifyShardsDone {
            epoch: run.epoch,
            self_check_sec,
            wall_sec: started.elapsed().as_secs_f64(),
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
        let _actor_prefetch = spawn_actor_prefetch(
            client.clone(),
            hub_url.to_owned(),
            api_token.to_owned(),
            self.node_id.clone(),
            lease.lease_id.clone(),
            *model_round,
            *target_evals,
            progress.subscribe(),
            cache_dir.to_path_buf(),
            lease_dir.clone(),
        );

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
            shard_format: tengen_protocol::DEFAULT_SHARD_FORMAT,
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

    async fn execute_verify_shards(
        &self,
        _work_dir: &Path,
        _client: &Client,
        _hub_url: &str,
        _api_token: &str,
        _cache_dir: &Path,
        _lease: &TaskLease,
        _progress: &watch::Sender<ProgressSample>,
    ) -> Result<CompletionReport> {
        Err(anyhow!("Shard audits need the PyTorch driver"))
    }

    async fn train_learn(
        &self,
        work_dir: &Path,
        client: &Client,
        hub_url: &str,
        api_token: &str,
        cache_dir: &Path,
        lease: &TaskLease,
        progress: &watch::Sender<ProgressSample>,
    ) -> Result<TrainedRound> {
        let TaskPayload::LearnRound {
            run,
            from_round,
            target_round,
            shards,
            resume_download,
            delta_base,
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

        let r_f = (*target_round).max(0) as f64;
        let loss_policy = 1.15 / (1.0 + 0.18 * r_f);
        let loss_value = 0.72 / (1.0 + 0.15 * r_f);
        let loss_total = loss_policy + loss_value;

        self.sessions.lock().await.insert(run.id.clone(),LiveSession {run_id:run.id.clone(),epoch:run.epoch,
            round:*target_round,session_id:id.clone()});
        let report = CompletionReport::LearnDone {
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
            actor_model: None,
        };
        Ok(TrainedRound {
            report,
            hub: HubCtx {
                client: client.clone(),
                hub_url: hub_url.to_owned(),
                api_token: api_token.to_owned(),
                node_id: self.node_id.clone(),
            },
            cache_dir: cache_dir.to_path_buf(),
            lease_id: lease.lease_id.clone(),
            actor_out,
            delta_base: delta_base.clone(),
            resume: upload_resume.then(|| PendingResume {
                work_dir: work_dir.to_path_buf(),
                run_id: run.id.clone(),
                epoch: run.epoch,
                target_round: *target_round,
                resume_out,
                replay_chunks_dir: None,
                replay_chunk_ids: Vec::new(),
            }),
            uploader: self.resume_uploader.clone(),
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use sha2::{Digest, Sha256};
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::sync::Arc;
    use std::time::Duration;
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
                audit: (i % 2 == 1).then(|| ShardInput::AUDIT_DEFERRED.to_string()),
                verification: (i % 3 == 1).then(|| ShardInput::VERIFICATION_EXEMPT.to_string()),
                shard_format: (i % 3 == 1).then_some(4),
                rows_count: 10,
                signature_json: "{}".into(),
                config_overrides: json!({}),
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
                assert_eq!(corrupt_shard(&shards[i]).reason_code.map(|r| format!("{r:?}")), Some("Corrupt".into()));
            } else {
                assert!(*intact, "shard {i} should be intact");
                assert_eq!(
                    std::fs::read(path).unwrap(),
                    format!("shard-payload-{i}").into_bytes()
                );
            }
            // Python sees the Hub's audit decision for every shard it verifies.
            let spec = shard_spec(&shards[i], path);
            assert_eq!(spec["path"], json!(path));
            assert_eq!(spec["shard_id"], json!(format!("s{i}")));
            assert_eq!(spec["audit"], if i % 2 == 1 { json!("deferred") } else { Value::Null });
            assert_eq!(spec["verification"], if i % 3 == 1 { json!("exempt") } else { Value::Null });
            assert_eq!(spec["shard_format"], if i % 3 == 1 { json!(4) } else { Value::Null });
        }
        server.abort();
    }

    fn prefetch_shard(id: &str, sha: &str, size: usize) -> Value {
        json!({
            "producer_epoch": 0, "node_id": "n1", "target_evals": 64, "model_rounds": [1],
            "check_level": "normal", "shard_id": id, "url": format!("/blob/{id}"),
            "sha256": sha, "size_bytes": size, "model_round": 1,
            "actor_id": "n1", "evals_spent": 64, "games_count": 1, "rows_count": 10,
            "signature_json": "{}"
        })
    }

    #[tokio::test]
    async fn learn_prefetch_keeps_polling_through_failures_until_cancelled() {
        use crate::mock_hub::{MockHub, Reply};
        let (a_wire, a_sha) = compress_bytes(b"first-shard", ArtifactKind::Shard);
        let (b_wire, b_sha) = compress_bytes(b"second-shard", ArtifactKind::Shard);
        let polls = Arc::new(AtomicUsize::new(0));
        let counter = Arc::clone(&polls);
        let (a, b) = (prefetch_shard("a", &a_sha, a_wire.len()), prefetch_shard("b", &b_sha, b_wire.len()));
        let server = MockHub::start(move |r| match r.path.as_str() {
            "/api/v1/tasks/L/prefetch" => match counter.fetch_add(1, Ordering::SeqCst) {
                0 => Reply::json(json!({"shards": [a], "verify_models": []})),
                1 => Reply::status(503),
                2 => Reply::json(json!({"shards": [a, b], "verify_models": []})),
                _ => Reply::json(json!({"shards": [], "verify_models": []})),
            },
            "/blob/a" => Reply { status: 200, body: a_wire.clone(), delay: Duration::ZERO },
            "/blob/b" => Reply { status: 200, body: b_wire.clone(), delay: Duration::ZERO },
            _ => Reply::status(404),
        })
        .await;
        let dir = tempfile::tempdir().unwrap();
        let prefetch_dir = dir.path().join("prefetch");
        prepare_prefetch_dir(&prefetch_dir, &HashSet::new()).await;
        let (train_tx, train_rx) = watch::channel(None);
        let guard = spawn_learn_prefetch(
            Client::builder().no_proxy().build().unwrap(),
            server.url.clone(),
            "tok".into(),
            "node_1".into(),
            "L".into(),
            dir.path().join("cache"),
            prefetch_dir.clone(),
            HashSet::new(),
            HashSet::new(),
            HashMap::new(),
            train_rx,
            Duration::from_millis(50),
        );
        tokio::time::sleep(Duration::from_millis(150)).await;
        assert_eq!(polls.load(Ordering::SeqCst), 0, "nothing is polled before training starts");
        train_tx.send_replace(Some(json!({"parallel": 4, "plies": 40, "search": 8, "n_actions": 81})));
        let ready_b = prefetch_dir.join("ready").join(format!("{b_sha}.json"));
        let deadline = std::time::Instant::now() + Duration::from_secs(5);
        while !ready_b.exists() && std::time::Instant::now() < deadline {
            tokio::time::sleep(Duration::from_millis(20)).await;
        }
        assert!(ready_b.exists(), "a shard published after a failed poll is still prefetched");
        assert!(prefetch_dir.join("ready").join(format!("{a_sha}.npz")).exists());
        tokio::time::sleep(Duration::from_millis(200)).await;
        let before_cancel = polls.load(Ordering::SeqCst);
        assert!(before_cancel >= 5, "keeps polling every interval: {before_cancel}");
        assert_eq!(server.calls("/blob/a").len(), 1, "a shard already staged is not fetched again");
        drop(guard);
        tokio::time::sleep(Duration::from_millis(200)).await;
        assert!(polls.load(Ordering::SeqCst) <= before_cancel + 1, "dropping the guard stops polling");
    }

    #[tokio::test]
    async fn learn_prefetch_stops_polling_at_the_shard_cap() {
        use crate::mock_hub::{MockHub, Reply};
        let many: Vec<Value> = (0..MAX_PREFETCH_SHARDS_PER_ROUND + 6)
            .map(|i| prefetch_shard(&format!("s{i}"), &format!("{i:064x}"), 100))
            .collect();
        let server = MockHub::start(move |r| {
            if r.path.ends_with("/prefetch") {
                Reply::json(json!({"shards": many, "verify_models": []}))
            } else {
                Reply::status(404)
            }
        })
        .await;
        let dir = tempfile::tempdir().unwrap();
        let (_train_tx, train_rx) = watch::channel(Some(json!({"parallel": 4, "plies": 40, "search": 8, "n_actions": 81})));
        let _guard = spawn_learn_prefetch(
            Client::builder().no_proxy().build().unwrap(),
            server.url.clone(),
            "tok".into(),
            "node_1".into(),
            "L".into(),
            dir.path().join("cache"),
            dir.path().join("prefetch"),
            HashSet::new(),
            HashSet::new(),
            HashMap::new(),
            train_rx,
            Duration::from_millis(30),
        );
        tokio::time::sleep(Duration::from_millis(600)).await;
        assert_eq!(server.calls("/prefetch").len(), 1);
        let fetched = server.requests().iter().filter(|r| r.path.starts_with("/blob/")).count();
        assert_eq!(fetched, MAX_PREFETCH_SHARDS_PER_ROUND, "at most the cap is fetched per round");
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
                delta_base: None,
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

    #[test]
    fn complete_shard_raw_limit_matches_python_schema_formula() {
        // Formula in minimax_flow/shard_records.py::limits(..., complete=True) + 256*9 + 22 (eight schema-3
        // members and the optional root_outputs):
        let py_ref = |target: u64, parallel: u64, plies: u64, search: u64, n_actions: u64| -> u64 {
            let games = target + parallel;
            let steps = target + parallel * plies;
            let moves = games * plies;
            let capped = steps.min(65_536);
            let meta = (4096 + parallel * 32) + 1024;
            let g_b = games * 11 + 1024;
            let m_b = moves * 2 + 1024;
            let r_b = moves * 8 + 1024;
            let s_b = steps * 30 + 1024;
            let e_b = 2 * search * steps * 14 + 1024;
            let q_b = search * steps * 4 + 1024;
            let p_b = 2 * n_actions * capped * 8 + 1024;
            let o_b = (2 + n_actions) * capped * 4 + 1024;
            meta + g_b + m_b + r_b + s_b + e_b + q_b + p_b + o_b + 256 * 9 + 22
        };
        for &(target, parallel, plies, search, n_actions) in &[
            (64u64, 16, 400, 64, 2062),
            (250_000, 128, 400, 64, 2062),
            (500_000, 256, 225, 64, 225),
        ] {
            assert_eq!(
                complete_shard_raw_limit(target as i64, parallel, plies, search, n_actions),
                py_ref(target, parallel, plies, search, n_actions)
            );
        }
        // Negative target clamps safely to 0 without overflow.
        assert_eq!(
            complete_shard_raw_limit(-5, 16, 400, 64, 2062),
            py_ref(0, 16, 400, 64, 2062)
        );
    }

    #[tokio::test]
    async fn learn_prefetch_stages_ready_shards_and_warms_cache_ignoring_seen_and_corrupt() {
        let (seen_wire, seen_sha) = compress_bytes(b"already-leased-shard", ArtifactKind::Shard);
        let (fresh_wire, fresh_sha) = compress_bytes(b"next-round-shard-npz-bytes", ArtifactKind::Shard);
        let (model_wire, model_sha) = compress_bytes(b"next-round-model-bytes", ArtifactKind::ActorModel);
        let bogus = b"corrupt-zstd-frame".to_vec();
        let bogus_sha = hex::encode(Sha256::digest(&bogus));

        let prefetch_json = serde_json::to_vec(&json!({
            "shards": [
                {
                    "producer_epoch": 0, "node_id": "n1", "target_evals": 64, "model_rounds": [1],
                    "check_level": "normal", "shard_id": "s_seen", "url": "/blob/seen",
                    "sha256": seen_sha, "size_bytes": seen_wire.len(), "model_round": 1,
                    "actor_id": "n1", "evals_spent": 64, "games_count": 1, "rows_count": 10,
                    "signature_json": "{}"
                },
                {
                    "producer_epoch": 0, "node_id": "n1", "target_evals": 64, "model_rounds": [1],
                    "check_level": "normal", "shard_id": "s_fresh", "url": "/blob/fresh",
                    "sha256": fresh_sha, "size_bytes": fresh_wire.len(), "model_round": 1,
                    "actor_id": "n1", "evals_spent": 64, "games_count": 1, "rows_count": 10,
                    "signature_json": "{}"
                },
                {
                    "producer_epoch": 0, "node_id": "n2", "target_evals": 64, "model_rounds": [1],
                    "check_level": "normal", "shard_id": "s_corrupt", "url": "/blob/corrupt",
                    "sha256": bogus_sha, "size_bytes": bogus.len(), "model_round": 1,
                    "actor_id": "n2", "evals_spent": 64, "games_count": 1, "rows_count": 10,
                    "signature_json": "{}"
                }
            ],
            "verify_models": [
                {
                    "round": 1, "url": "/blob/model1", "sha256": model_sha,
                    "size_bytes": model_wire.len(), "filename": "model_r1.pt"
                }
            ]
        }))
        .unwrap();

        let mut objects = HashMap::new();
        objects.insert("/api/v1/tasks/lease_test/prefetch".to_string(), (prefetch_json, 0));
        objects.insert("/blob/fresh".to_string(), (fresh_wire.clone(), 0));
        objects.insert("/blob/corrupt".to_string(), (bogus, 0));
        objects.insert("/blob/model1".to_string(), (model_wire.clone(), 0));
        // Deliberately omit /blob/seen: if prefetch tries to download seen_sha, it would fail!

        let (hub_url, _, server) = start_object_server(objects).await;
        let dir = tempfile::tempdir().unwrap();
        let cache_dir = dir.path().join("cache");
        let prefetch_dir = dir.path().join("prefetch");
        let mut seen_shards = HashSet::new();
        seen_shards.insert(seen_sha.clone());
        prepare_prefetch_dir(&prefetch_dir, &seen_shards).await;

        let client = Client::builder().no_proxy().build().unwrap();
        let (train_tx, train_rx) = watch::channel(None);

        let mut handle = spawn_learn_prefetch(
            client,
            hub_url,
            "tok".into(),
            "node_1".into(),
            "lease_test".into(),
            cache_dir.clone(),
            prefetch_dir.clone(),
            seen_shards,
            HashSet::new(),
            HashMap::new(),
            train_rx,
            PREFETCH_POLL_INTERVAL,
        );
        train_tx.send_replace(Some(json!({"parallel": 4, "plies": 40, "search": 8, "n_actions": 81})));

        // Wait until ready/<fresh_sha>.json appears (before the 8s second poll).
        let ready_json = prefetch_dir.join("ready").join(format!("{fresh_sha}.json"));
        let ready_npz = prefetch_dir.join("ready").join(format!("{fresh_sha}.npz"));
        let deadline = tokio::time::Instant::now() + std::time::Duration::from_secs(5);
        while !ready_json.exists() && tokio::time::Instant::now() < deadline {
            tokio::time::sleep(std::time::Duration::from_millis(20)).await;
        }
        handle.0.abort();
        let _ = (&mut handle.0).await;
        server.abort();

        assert!(ready_json.is_file(), "expected prefetched json metadata");
        assert_eq!(
            std::fs::read(&ready_npz).unwrap(),
            b"next-round-shard-npz-bytes"
        );
        assert!(
            !prefetch_dir
                .join("ready")
                .join(format!("{bogus_sha}.npz"))
                .exists(),
            "corrupt shard must not be staged as ready"
        );
        assert!(
            cache_dir
                .join("shared_blobs")
                .join(&fresh_sha[..2])
                .join(&fresh_sha)
                .is_file(),
            "expected prefetched shard wire cached in shared_blobs"
        );
        assert!(
            cache_dir
                .join("shared_blobs")
                .join(&model_sha[..2])
                .join(&model_sha)
                .is_file(),
            "expected prefetched verify_model wire cached in shared_blobs"
        );

        // Next round leases fresh_sha: prepare_prefetch_dir must prune ready/<fresh_sha>.* and orphan .npz!
        std::fs::write(prefetch_dir.join("ready").join("orphan123.npz"), b"half").unwrap();
        let mut next_seen = HashSet::new();
        next_seen.insert(fresh_sha.clone());
        prepare_prefetch_dir(&prefetch_dir, &next_seen).await;
        assert!(!ready_json.exists(), "leased shard json must be cleaned from ready");
        assert!(!ready_npz.exists(), "leased shard npz must be cleaned from ready");
        assert!(
            !prefetch_dir.join("ready").join("orphan123.npz").exists(),
            "orphan npz without json must be cleaned"
        );
    }

    #[tokio::test]
    async fn learn_prefetch_unpacks_weights_and_policy_for_exempt_shards_only() {
        use crate::mock_hub::{MockHub, Reply};
        let (exempt_wire, exempt_sha) = compress_bytes(b"exempt-shard", ArtifactKind::Shard);
        let (full_wire, full_sha) = compress_bytes(b"full-shard", ArtifactKind::Shard);
        let (model_wire, model_sha) = compress_bytes(b"round-one-weights", ArtifactKind::ActorModel);
        let mut exempt = prefetch_shard("e", &exempt_sha, exempt_wire.len());
        exempt["verification"] = json!("exempt");
        exempt["audit"] = json!("deferred");
        exempt["shard_format"] = json!(4);
        // Exempt but format 3: no producer outputs to check, so its weights are not fetched for it.
        let mut full = prefetch_shard("f", &full_sha, full_wire.len());
        full["verification"] = json!("exempt");
        full["model_round"] = json!(2);
        full["model_rounds"] = json!([2]);
        let model = json!({"round": 1, "url": "/blob/model", "sha256": model_sha, "size_bytes": model_wire.len(),
            "filename": "model_r1.pt"});
        let (model2_wire, model2_sha) = compress_bytes(b"round-two-weights", ArtifactKind::ActorModel);
        let model2 = json!({"round": 2, "url": "/blob/model2", "sha256": model2_sha, "size_bytes": model2_wire.len(),
            "filename": "model_r2.pt"});
        let server = MockHub::start(move |r| match r.path.as_str() {
            "/api/v1/tasks/L/prefetch" => Reply::json(json!({"shards": [exempt, full], "verify_models": [model, model2]})),
            "/blob/e" => Reply { status: 200, body: exempt_wire.clone(), delay: Duration::ZERO },
            "/blob/f" => Reply { status: 200, body: full_wire.clone(), delay: Duration::ZERO },
            "/blob/model" => Reply { status: 200, body: model_wire.clone(), delay: Duration::ZERO },
            _ => Reply::status(404),
        })
        .await;
        let dir = tempfile::tempdir().unwrap();
        let prefetch_dir = dir.path().join("prefetch");
        prepare_prefetch_dir(&prefetch_dir, &HashSet::new()).await;
        let (_train_tx, train_rx) =
            watch::channel(Some(json!({"parallel": 4, "plies": 40, "search": 8, "n_actions": 81})));
        let _guard = spawn_learn_prefetch(
            Client::builder().no_proxy().build().unwrap(),
            server.url.clone(),
            "tok".into(),
            "node_1".into(),
            "L".into(),
            dir.path().join("cache"),
            prefetch_dir.clone(),
            HashSet::new(),
            HashSet::new(),
            HashMap::new(),
            train_rx,
            Duration::from_millis(50),
        );
        let ready = prefetch_dir.join("ready");
        let deadline = std::time::Instant::now() + Duration::from_secs(5);
        while !(ready.join(format!("{exempt_sha}.json")).exists() && ready.join(format!("{full_sha}.json")).exists())
            && std::time::Instant::now() < deadline
        {
            tokio::time::sleep(Duration::from_millis(20)).await;
        }
        let read = |sha: &str| -> Value {
            serde_json::from_slice(&std::fs::read(ready.join(format!("{sha}.json"))).unwrap()).unwrap()
        };
        let e = read(&exempt_sha);
        assert_eq!((e["verification"].clone(), e["audit"].clone()), (json!("exempt"), json!("deferred")));
        assert_eq!((e["model_round"].clone(), e["model_sha256"].clone()), (json!(1), json!(model_sha)));
        let path = PathBuf::from(e["model_path"].as_str().unwrap());
        assert_eq!(std::fs::read(&path).unwrap(), b"round-one-weights", "unpacked weights for the background check");
        assert_eq!(e["shard_format"], json!(4));
        let f = read(&full_sha);
        assert_eq!(f["verification"], json!("exempt"));
        assert_eq!((f["model_path"].clone(), f["model_sha256"].clone()), (Value::Null, Value::Null));
        assert!(!prefetch_dir.join("models").join(format!("model_{model2_sha}.pt")).exists());
        assert_eq!(server.calls("/blob/model").len(), 1);
    }

    #[tokio::test]
    async fn dropping_learn_prefetch_guard_aborts_inflight_download() {
        let (fresh_wire, fresh_sha) = compress_bytes(b"slow-next-shard", ArtifactKind::Shard);
        let prefetch_json = serde_json::to_vec(&json!({
            "shards": [{
                "producer_epoch": 0, "node_id": "n1", "target_evals": 64, "model_rounds": [1],
                "check_level": "normal", "shard_id": "s_slow", "url": "/blob/slow",
                "sha256": fresh_sha, "size_bytes": fresh_wire.len(), "model_round": 1,
                "actor_id": "n1", "evals_spent": 64, "games_count": 1, "rows_count": 10,
                "signature_json": "{}"
            }],
            "verify_models": []
        }))
        .unwrap();

        let mut objects = HashMap::new();
        objects.insert("/api/v1/tasks/lease_cancel/prefetch".to_string(), (prefetch_json, 0));
        objects.insert("/blob/slow".to_string(), (fresh_wire, 400));

        let (hub_url, _, server) = start_object_server(objects).await;
        let dir = tempfile::tempdir().unwrap();
        let cache_dir = dir.path().join("cache");
        let prefetch_dir = dir.path().join("prefetch");
        prepare_prefetch_dir(&prefetch_dir, &HashSet::new()).await;

        let client = Client::builder().no_proxy().build().unwrap();
        let (train_tx, train_rx) = watch::channel(None);
        let guard = spawn_learn_prefetch(
            client,
            hub_url,
            "tok".into(),
            "node_1".into(),
            "lease_cancel".into(),
            cache_dir.clone(),
            prefetch_dir.clone(),
            HashSet::new(),
            HashSet::new(),
            HashMap::new(),
            train_rx,
            PREFETCH_POLL_INTERVAL,
        );
        train_tx.send_replace(Some(json!({"parallel": 4, "plies": 40, "search": 8, "n_actions": 81})));
        tokio::time::sleep(std::time::Duration::from_millis(80)).await;
        // Simulate run_leased_task cancelling execute_learn by dropping the guard.
        drop(guard);
        tokio::time::sleep(std::time::Duration::from_millis(500)).await;
        server.abort();

        assert!(
            !prefetch_dir
                .join("ready")
                .join(format!("{fresh_sha}.json"))
                .exists(),
            "aborted prefetch must not finish writing ready shard after drop"
        );
        assert!(
            !cache_dir
                .join("shared_blobs")
                .join(&fresh_sha[..2])
                .join(&fresh_sha)
                .exists(),
            "aborted prefetch must not populate cache after drop"
        );
    }

    #[tokio::test]
    async fn any_driver_forwards_execute_budget_probe_to_network_driver() {
        let dir = tempfile::tempdir().unwrap();
        let client = Client::builder().no_proxy().build().unwrap();
        let driver = AnyDriver::Network(NetworkDriver {
            native: None,
            auto: false,
            executor: Executor::default(),
            python_bin: "python3".to_string(),
            engines: EnginePaths::default(),
            engine_dir: Some(dir.path().to_path_buf()),
            device: "cpu".to_string(),
            node_id: "node_probe_test".to_string(),
            resume_uploader: ResumeUploader::new(),
        });
        let lease = TaskLease {
            lease_id: "lease_probe_fwd".to_string(),
            run_id: "r1".to_string(),
            expires_at: "2099-01-01T00:00:00Z".to_string(),
            heartbeat_interval_sec: 30,
            payload: TaskPayload::VerifyShards {
                run: tengen_protocol::RunSummary {
                    epoch: 0,
                    id: "r1".to_string(),
                    title: "r1".to_string(),
                    game: "xiangqi".to_string(),
                    arm: "b3c320".to_string(),
                    seed: 17,
                    status: "active".to_string(),
                    current_round: 32,
                    target_rounds: 0,
                    samples_per_round: 65536,
                    reuse: 4,
                    sample_credit: 0,
                    milestone_interval: 16,
                    max_model_lag_rounds: 8,
                    total_evals: 0,
                    total_games: 0,
                    total_rows: 0,
                },
                shards: vec![],
                verify_models: vec![],
                config_overrides: serde_json::json!({}),
            },
        };
        let (tx, _rx) = watch::channel(ProgressSample::default());
        let err = driver
            .execute_budget_probe(
                dir.path(),
                &client,
                "http://127.0.0.1:1",
                "tok",
                dir.path(),
                &lease,
                &tx,
            )
            .await
            .unwrap_err()
            .to_string();
        assert!(
            err.contains("Expected EvalBudgetProbe payload"),
            "AnyDriver::Network must forward execute_budget_probe instead of hitting trait default, got: {err}"
        );
    }
}
