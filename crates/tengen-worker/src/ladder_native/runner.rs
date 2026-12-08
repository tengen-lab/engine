//! Stateless distributed public ladder runner driven by Hub leases, `InferPool`, and crash-safe
//! `PendingUploadQueue` JSONL persistence (wire-compatible with `scripts/public_ladder.py`).

use super::infer_pool::{
    reuse_budget_mode_label, InferPool, LadderSearchParams, NativeNetworkPlayer,
    PoolStatsSnapshot,
};
use super::packs::{
    default_ladder_cache_dir, load_engines, load_openings_124, FileLock, LadderPlayerMeta,
};
use super::uci::{play_game, EngineDevice, EnginePool, EngineSpec, LadderPlayer};
use crate::artifacts::{unpack, MODEL_LIMIT};
use crate::config::WorkerConfig;
use anyhow::{anyhow, ensure, Context, Result};
use chrono::Utc;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::collections::{BTreeSet, HashMap, HashSet, VecDeque};
use std::fs::{self, File, OpenOptions};
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::time::{Duration, Instant, SystemTime};
use tengen_games::SearchOptions;
use tengen_protocol::ArtifactKind;
use tokio::sync::watch;
use tokio::task::JoinSet;

const GAME: &str = "xiangqi";
const UPLOAD_GAMES: usize = 40;
const CKPT_POLL_SECS: u64 = 300;
const RENEW_SECS: u64 = 300;
/// Log an `InferPool` telemetry summary after this many completed checkpoint (network) games.
const POOL_STATS_LOG_GAMES: u64 = 200;

#[derive(Debug, Clone)]
pub struct NativeLadderConfig {
    pub config_path: PathBuf,
    pub device_index: Option<usize>,
    pub gpu_engine_cuda_visible: Option<String>,
    pub cpu_workers: usize,
    pub gpu_workers: usize,
    pub gpu_engine_workers: usize,
    pub evals: Vec<u32>,
    pub engines_root: Option<PathBuf>,
    pub engines_cache: Option<PathBuf>,
    pub out_dir: Option<PathBuf>,
    pub only_engines: Option<String>,
    pub max_games: Option<u64>,
    pub max_lease_batch: usize,
    pub lease_ttl_sec: u64,
    pub idle_poll_seconds: u64,
    pub idle_fill: bool,
    pub symmetry_cache: bool,
    /// Checkpoint search controls (defaults reproduce the Hub-identical Wave 1 ladder search).
    pub search: LadderSearchParams,
}

#[derive(Debug)]
struct HubHttpError {
    status: u16,
    message: String,
}

impl std::fmt::Display for HubHttpError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{}", self.message)
    }
}

impl std::error::Error for HubHttpError {}

impl HubHttpError {
    fn is_auth_error(&self) -> bool {
        matches!(self.status, 401 | 403 | 426)
    }
    fn is_record_validation_error(&self) -> bool {
        matches!(self.status, 400 | 409)
    }
}

#[derive(Debug, Clone, Deserialize)]
struct CheckpointsReply {
    #[serde(default)]
    archived: Vec<String>,
    #[serde(default)]
    checkpoints: Vec<CheckpointOffer>,
}

#[derive(Debug, Clone, Deserialize)]
struct CheckpointOffer {
    run_id: String,
    title: String,
    arm: String,
    milestone: u64,
    sha256: String,
    download: String,
    #[serde(default)]
    evals: Option<Vec<u32>>,
}

#[derive(Debug, Clone, Deserialize)]
struct LeaseReply {
    #[serde(default)]
    leases: Vec<LeaseItem>,
    #[serde(default)]
    checkpoints: Vec<CheckpointOffer>,
    #[serde(default)]
    archived: Vec<String>,
}

#[derive(Debug, Clone, Deserialize)]
struct LeaseItem {
    lease_id: String,
    first: String,
    second: String,
    opening: usize,
}

#[derive(Debug, Clone)]
struct ActiveCheckpoint {
    run_id: String,
    title: String,
    arm: String,
    milestone: u64,
    sha256: String,
    evals: Vec<u32>,
    zst_name: String,
    unpacked_path: PathBuf,
}

impl ActiveCheckpoint {
    fn players(&self) -> Vec<LadderPlayerMeta> {
        self.evals
            .iter()
            .map(|&ev| LadderPlayerMeta {
                id: format!("{}:r{}@e{ev}", self.run_id, self.milestone),
                engine: self.run_id.clone(),
                name: self.title.clone(),
                version: self.milestone.to_string(),
                search_limit: format!("evals {ev}"),
                run_id: Some(self.run_id.clone()),
                milestone: Some(self.milestone),
                details: serde_json::json!({ "method": self.arm }),
            })
            .collect()
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct GameRecord {
    red: String,
    black: String,
    opening: usize,
    red_score: f64,
    end: String,
    moves: Vec<String>,
    actions: Vec<u16>,
    red_ms: f64,
    black_ms: f64,
    at: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    conditions: Option<serde_json::Value>,
}

impl GameRecord {
    fn key(&self) -> (String, String, usize) {
        (self.red.clone(), self.black.clone(), self.opening)
    }
}

struct HubLadderClient {
    client: reqwest::Client,
    base_url: String,
    token: String,
    node_id: String,
}

impl HubLadderClient {
    fn new(client: reqwest::Client, cfg: &WorkerConfig) -> Result<Self> {
        let base_url = cfg.hub_url.trim_end_matches('/').to_string();
        ensure!(!base_url.is_empty(), "Missing hub_url in worker config");
        ensure!(
            !cfg.api_token.trim().is_empty(),
            "Missing api_token in worker config"
        );
        let node_id = cfg
            .node_id
            .clone()
            .filter(|s| !s.trim().is_empty())
            .unwrap_or_else(|| "tengen-native-ladder".into());
        Ok(Self {
            client,
            base_url,
            token: cfg.api_token.clone(),
            node_id,
        })
    }

    async fn call_json<T: for<'de> Deserialize<'de>>(
        &self,
        path: &str,
        body: Option<&serde_json::Value>,
    ) -> Result<T> {
        let url = format!("{}/api/v1/ladder-runner/{path}", self.base_url);
        let req = match body {
            Some(b) => self.client.post(&url).json(b),
            None => self.client.get(&url),
        };
        let resp = req
            .bearer_auth(&self.token)
            .header("user-agent", "tengen-ladder/2-native")
            .timeout(Duration::from_secs(60))
            .send()
            .await
            .with_context(|| format!("HTTP request failed: {path}"))?;
        let status = resp.status();
        let text = resp.text().await.unwrap_or_default();
        if !status.is_success() {
            let snippet: String = text.chars().take(300).collect();
            return Err(anyhow::Error::new(HubHttpError {
                status: status.as_u16(),
                message: format!("{path}: HTTP {} {snippet}", status.as_u16()),
            }));
        }
        serde_json::from_str(&text)
            .with_context(|| format!("Failed to parse JSON response from {path}"))
    }

    async fn checkpoints(&self) -> Result<CheckpointsReply> {
        self.call_json(&format!("checkpoints/{GAME}"), None).await
    }

    #[allow(clippy::too_many_arguments)]
    async fn lease(
        &self,
        count: usize,
        max_openings: usize,
        available_engines: &[String],
        allow_networks: bool,
        evals: Option<&[u32]>,
        players: Option<&[LadderPlayerMeta]>,
        lease_ttl_sec: u64,
        idle_fill: bool,
    ) -> Result<LeaseReply> {
        let mut body = serde_json::json!({
            "game": GAME,
            "node_id": self.node_id,
            "count": count,
            "max_openings": max_openings,
            "available_engines": available_engines,
            "allow_networks": allow_networks,
            "lease_ttl_sec": lease_ttl_sec,
        });
        if let Some(ev) = evals {
            body["evals"] = serde_json::json!(ev);
        }
        if let Some(pl) = players {
            if !pl.is_empty() {
                body["players"] = serde_json::to_value(pl)?;
            }
        }
        if idle_fill {
            body["idle_fill"] = serde_json::json!(true);
        }
        self.call_json("lease", Some(&body)).await
    }

    async fn renew_leases(&self, lease_ids: &[String], lease_ttl_sec: u64) -> Result<()> {
        let body = serde_json::json!({
            "node_id": self.node_id,
            "lease_ids": lease_ids,
            "lease_ttl_sec": lease_ttl_sec,
        });
        let _: serde_json::Value = self.call_json("lease/renew", Some(&body)).await?;
        Ok(())
    }

    async fn release_leases(&self, lease_ids: &[String]) -> Result<()> {
        for chunk in lease_ids.chunks(64) {
            let body = serde_json::json!({
                "node_id": self.node_id,
                "lease_ids": chunk,
            });
            match self
                .call_json::<serde_json::Value>("lease/release", Some(&body))
                .await
            {
                Ok(_) => {}
                Err(err)
                    if err
                        .downcast_ref::<HubHttpError>()
                        .is_some_and(|e| e.status == 404) =>
                {
                    return Ok(());
                }
                Err(err) => return Err(err),
            }
        }
        Ok(())
    }

    async fn upload_batch(
        &self,
        records: &[GameRecord],
        players: &[LadderPlayerMeta],
        conditions: &serde_json::Value,
    ) -> Result<()> {
        let mut names = HashSet::new();
        for r in records {
            names.insert(r.red.as_str());
            names.insert(r.black.as_str());
        }
        let filtered_players: Vec<&LadderPlayerMeta> = players
            .iter()
            .filter(|p| names.contains(p.id.as_str()))
            .collect();
        let games: Vec<serde_json::Value> = records
            .iter()
            .map(|r| {
                serde_json::json!({
                    "first": r.red,
                    "second": r.black,
                    "opening": r.opening,
                    "first_score": r.red_score,
                    "ending": r.end,
                    "moves": r.actions,
                    "first_ms": r.red_ms,
                    "second_ms": r.black_ms,
                    "played_at": r.at,
                })
            })
            .collect();
        let body = serde_json::json!({
            "game": GAME,
            "conditions": conditions,
            "ignore_conflicts": true,
            "players": filtered_players,
            "games": games,
        });
        let _: serde_json::Value = self.call_json("results", Some(&body)).await?;
        Ok(())
    }
}

fn safe_node_slug(node_id: &str) -> String {
    let mut out = String::with_capacity(node_id.len().min(64));
    for ch in node_id.chars() {
        if ch.is_ascii_alphanumeric() || matches!(ch, '.' | '_' | '-') {
            out.push(ch);
        } else {
            out.push('_');
        }
    }
    let trimmed = out.trim_matches(|c| matches!(c, '.' | '_' | '-'));
    let s = if trimmed.is_empty() { "node" } else { trimmed };
    s.chars().take(64).collect()
}

fn read_jsonl_tolerant(path: &Path) -> (Vec<GameRecord>, bool) {
    let Ok(raw) = fs::read_to_string(path) else {
        return (Vec::new(), false);
    };
    let mut out = Vec::new();
    let mut had_corrupt = !raw.is_empty() && !raw.ends_with('\n');
    for line in raw.lines() {
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        match serde_json::from_str::<GameRecord>(trimmed) {
            Ok(rec) => out.push(rec),
            Err(_) => had_corrupt = true,
        }
    }
    (out, had_corrupt)
}

struct PendingUploadQueue {
    path: PathBuf,
    lock_path: PathBuf,
    dead_letter_path: PathBuf,
    records: Vec<GameRecord>,
}

impl PendingUploadQueue {
    fn open(cache_dir: &Path, node_id: &str) -> Self {
        let slug = safe_node_slug(node_id);
        let path = cache_dir.join(format!("pending_upload_{slug}.jsonl"));
        let lock_path = cache_dir.join(format!("pending_upload_{slug}.jsonl.lock"));
        let dead_letter_path = cache_dir.join(format!("dead_letter_{slug}.jsonl"));
        let (records, _) = read_jsonl_tolerant(&path);
        Self {
            path,
            lock_path,
            dead_letter_path,
            records,
        }
    }

    fn rewrite(&self) -> Result<()> {
        if let Some(p) = self.path.parent() {
            fs::create_dir_all(p)?;
        }
        let tmp = self.path.with_file_name(format!(
            ".{}.{}.tmp",
            self.path.file_name().and_then(|s| s.to_str()).unwrap_or("pending"),
            std::process::id()
        ));
        {
            let mut f = File::create(&tmp)?;
            for rec in &self.records {
                writeln!(f, "{}", serde_json::to_string(rec)?)?;
            }
            f.sync_all()?;
        }
        fs::rename(&tmp, &self.path)?;
        Ok(())
    }

    fn quarantine(&self, rec: &GameRecord, reason: &str) {
        if let Some(p) = self.dead_letter_path.parent() {
            let _ = fs::create_dir_all(p);
        }
        if let Ok(mut f) = OpenOptions::new()
            .create(true)
            .append(true)
            .open(&self.dead_letter_path)
        {
            let entry = serde_json::json!({ "reason": reason, "record": rec });
            let _ = writeln!(f, "{entry}");
            let _ = f.sync_all();
        }
        tracing::warn!(
            red = %rec.red,
            black = %rec.black,
            opening = rec.opening,
            reason,
            "Quarantined rejected ladder game"
        );
    }

    fn append(&mut self, items: &[GameRecord]) -> Result<()> {
        if items.is_empty() {
            return Ok(());
        }
        let _lock = FileLock::acquire(&self.lock_path)?;
        let (mut disk, had_corrupt) = read_jsonl_tolerant(&self.path);
        let mut seen: HashSet<(String, String, usize)> = disk.iter().map(|r| r.key()).collect();
        let mut fresh = Vec::new();
        for r in items {
            if seen.insert(r.key()) {
                fresh.push(r.clone());
            }
        }
        disk.extend(fresh.iter().cloned());
        self.records = disk;
        if had_corrupt {
            self.rewrite()?;
        } else if !fresh.is_empty() {
            if let Some(p) = self.path.parent() {
                fs::create_dir_all(p)?;
            }
            let mut f = OpenOptions::new()
                .create(true)
                .append(true)
                .open(&self.path)?;
            for rec in &fresh {
                writeln!(f, "{}", serde_json::to_string(rec)?)?;
            }
            f.sync_all()?;
        }
        Ok(())
    }

    fn drop_batch(&mut self, batch: &[GameRecord]) -> Result<()> {
        let _lock = FileLock::acquire(&self.lock_path)?;
        let confirmed: HashSet<(String, String, usize)> = batch.iter().map(|r| r.key()).collect();
        let (disk, _) = read_jsonl_tolerant(&self.path);
        self.records = disk
            .into_iter()
            .filter(|r| !confirmed.contains(&r.key()))
            .collect();
        self.rewrite()
    }

    fn upload_with_isolation<'a>(
        &'a mut self,
        hub: &'a HubLadderClient,
        batch: Vec<GameRecord>,
        players: &'a [LadderPlayerMeta],
        conditions: &'a serde_json::Value,
        allow_single_quarantine: bool,
    ) -> std::pin::Pin<Box<dyn std::future::Future<Output = Result<(usize, bool)>> + Send + 'a>> {
        Box::pin(async move {
            match hub.upload_batch(&batch, players, conditions).await {
                Ok(()) => {
                    self.drop_batch(&batch)?;
                    Ok((batch.len(), true))
                }
                Err(err) => {
                    let Some(http) = err.downcast_ref::<HubHttpError>() else {
                        return Err(err);
                    };
                    if http.is_auth_error() || !http.is_record_validation_error() {
                        return Err(err);
                    }
                    if batch.len() == 1 {
                        if allow_single_quarantine || http.status == 400 {
                            self.quarantine(&batch[0], &http.message);
                            self.drop_batch(&batch)?;
                            return Ok((0, false));
                        }
                        return Err(err);
                    }
                    let mid = batch.len() / 2;
                    let left = batch[..mid].to_vec();
                    let right = batch[mid..].to_vec();
                    let mut left_err = None;
                    let mut right_err = None;
                    let mut left_ok = false;
                    let mut right_ok = false;
                    let mut total = 0usize;

                    match hub.upload_batch(&left, players, conditions).await {
                        Ok(()) => {
                            self.drop_batch(&left)?;
                            total += left.len();
                            left_ok = true;
                        }
                        Err(e) => {
                            if e.downcast_ref::<HubHttpError>()
                                .is_none_or(|h| h.is_auth_error() || !h.is_record_validation_error())
                            {
                                return Err(e);
                            }
                            left_err = Some(e);
                        }
                    }
                    match hub.upload_batch(&right, players, conditions).await {
                        Ok(()) => {
                            self.drop_batch(&right)?;
                            total += right.len();
                            right_ok = true;
                        }
                        Err(e) => {
                            if e.downcast_ref::<HubHttpError>()
                                .is_none_or(|h| h.is_auth_error() || !h.is_record_validation_error())
                            {
                                return Err(e);
                            }
                            right_err = Some(e);
                        }
                    }
                    if !left_ok && !right_ok {
                        return Err(left_err.or(right_err).unwrap_or(err));
                    }
                    if left_err.is_some() {
                        let (s, _) = self
                            .upload_with_isolation(hub, left, players, conditions, true)
                            .await?;
                        total += s;
                    }
                    if right_err.is_some() {
                        let (s, _) = self
                            .upload_with_isolation(hub, right, players, conditions, true)
                            .await?;
                        total += s;
                    }
                    Ok((total, true))
                }
            }
        })
    }

    async fn flush(
        &mut self,
        hub: &HubLadderClient,
        players: &[LadderPlayerMeta],
        fallback_conditions: &serde_json::Value,
    ) -> Result<usize> {
        let mut sent = 0usize;
        loop {
            let (disk, _) = read_jsonl_tolerant(&self.path);
            self.records = disk;
            if self.records.is_empty() {
                return Ok(sent);
            }
            let batch_cond = self.records[0]
                .conditions
                .clone()
                .unwrap_or_else(|| fallback_conditions.clone());
            let batch: Vec<GameRecord> = self
                .records
                .iter()
                .filter(|r| r.conditions.as_ref().unwrap_or(fallback_conditions) == &batch_cond)
                .take(UPLOAD_GAMES)
                .cloned()
                .collect();
            let (added, _) = self
                .upload_with_isolation(hub, batch, players, &batch_cond, false)
                .await?;
            sent += added;
        }
    }
}

fn checkpoint_key(player_id: &str) -> &str {
    player_id.rsplit_once('@').map(|(k, _)| k).unwrap_or(player_id)
}

fn checkpoint_evals(player_id: &str) -> Result<usize> {
    let (_, tag) = player_id
        .rsplit_once('@')
        .ok_or_else(|| anyhow!("Unexpected checkpoint player id {player_id:?}"))?;
    let rest = tag
        .strip_prefix('e')
        .ok_or_else(|| anyhow!("Unexpected checkpoint evals tag in {player_id:?}"))?;
    let v: usize = rest
        .parse()
        .with_context(|| format!("Invalid evals in {player_id:?}"))?;
    ensure!(v >= 1, "evals must be >= 1 in {player_id:?}");
    Ok(v)
}

fn offer_evals(offer: &CheckpointOffer, fallback: &[u32]) -> Result<Vec<u32>> {
    match &offer.evals {
        None => Ok(fallback.to_vec()),
        Some(raw) => {
            ensure!(
                !raw.is_empty() && raw.iter().all(|&e| e >= 1),
                "Invalid evals {:?} for {} r{}",
                raw,
                offer.run_id,
                offer.milestone
            );
            let mut out = Vec::new();
            for &e in raw {
                if !out.contains(&e) {
                    out.push(e);
                }
            }
            Ok(out)
        }
    }
}

async fn sync_checkpoints(
    client: &reqwest::Client,
    cache_dir: &Path,
    offers: &[CheckpointOffer],
    fallback_evals: &[u32],
    pool: &Arc<InferPool>,
    active: &mut HashMap<String, ActiveCheckpoint>,
    unusable: &mut HashSet<String>,
    in_use_keys: &HashSet<String>,
) {
    let ckpt_dir = cache_dir.join("checkpoints");
    let unpacked_dir = ckpt_dir.join("unpacked");
    let _ = fs::create_dir_all(&unpacked_dir);

    let mut keep_zst = HashSet::new();
    let mut keep_unpacked = HashSet::new();
    let mut advertised_keys = HashSet::new();

    for k in in_use_keys {
        if let Some(c) = active.get(k) {
            keep_zst.insert(c.zst_name.clone());
            if let Some(name) = c.unpacked_path.file_name().and_then(|s| s.to_str()) {
                keep_unpacked.insert(name.to_string());
            }
        }
    }

    for offer in offers {
        let sha = offer.sha256.to_ascii_lowercase();
        let sha12: String = sha.chars().take(12).collect();
        let key = format!("{}:r{}", offer.run_id, offer.milestone);
        advertised_keys.insert(key.clone());

        let zst_name = format!("{}_r{}_{}.pt.zst", offer.run_id, offer.milestone, sha12);
        let zst_path = ckpt_dir.join(&zst_name);
        let unpacked_name = format!("{}_r{}_{}.safetensors", offer.run_id, offer.milestone, sha12);
        let unpacked_path = unpacked_dir.join(&unpacked_name);
        keep_zst.insert(zst_name.clone());
        keep_unpacked.insert(unpacked_name.clone());

        if unusable.contains(&sha) {
            continue;
        }
        let evals = match offer_evals(offer, fallback_evals) {
            Ok(v) => v,
            Err(err) => {
                tracing::warn!(ckpt = %key, error = %err, "Invalid offer evals");
                continue;
            }
        };
        if let Some(existing) = active.get_mut(&key) {
            if existing.sha256 == sha && unpacked_path.is_file() {
                if existing.evals != evals {
                    tracing::info!(ckpt = %key, old = ?existing.evals, new = ?evals, "Updated ladder checkpoint eval tiers");
                    existing.evals = evals;
                }
                continue;
            }
        }

        // Download .pt.zst if missing or hash mismatch.
        let need_download = match fs::read(&zst_path) {
            Ok(bytes) => hex::encode(Sha256::digest(&bytes)) != sha,
            Err(_) => true,
        };
        if need_download {
            let tmp = zst_path.with_file_name(format!(".{}.{}.tmp", zst_name, std::process::id()));
            let dl_res: Result<()> = async {
                let resp = client
                    .get(&offer.download)
                    .timeout(Duration::from_secs(120))
                    .send()
                    .await?
                    .error_for_status()?;
                let blob = resp.bytes().await?;
                let got = hex::encode(Sha256::digest(&blob));
                ensure!(got == sha, "{key} sha256 mismatch ({got} != {sha})");
                fs::write(&tmp, &blob)?;
                fs::rename(&tmp, &zst_path)?;
                Ok(())
            }
            .await;
            if let Err(err) = dl_res {
                let _ = fs::remove_file(&tmp);
                tracing::warn!(ckpt = %key, error = %err, "Failed to fetch ladder checkpoint");
                continue;
            }
        }

        // Unpack .pt.zst -> .safetensors using a PID-unique staging file so sibling processes never collide.
        if !unpacked_path.is_file() {
            let stage_unpacked = unpacked_dir.join(format!(
                ".{}.{}.stage",
                unpacked_name,
                std::process::id()
            ));
            match unpack(&zst_path, &stage_unpacked, ArtifactKind::ActorModel, MODEL_LIMIT).await {
                Ok(()) => {
                    if !unpacked_path.is_file() {
                        if let Err(err) = fs::rename(&stage_unpacked, &unpacked_path) {
                            let _ = fs::remove_file(&stage_unpacked);
                            if !unpacked_path.is_file() {
                                tracing::warn!(ckpt = %key, error = %err, "Failed to publish unpacked ladder checkpoint");
                                continue;
                            }
                        }
                    } else {
                        let _ = fs::remove_file(&stage_unpacked);
                    }
                }
                Err(err) => {
                    let _ = fs::remove_file(&stage_unpacked);
                    if !unpacked_path.is_file() {
                        tracing::warn!(ckpt = %key, error = %err, "Failed to unpack ladder checkpoint");
                        unusable.insert(sha);
                        let _ = fs::remove_file(&zst_path);
                        continue;
                    }
                }
            }
        }

        // Register & validate on CUDA device.
        let pool_clone = Arc::clone(pool);
        let key_clone = key.clone();
        let path_clone = unpacked_path.clone();
        let reg = tokio::task::spawn_blocking(move || {
            pool_clone.register_checkpoint(key_clone, path_clone)
        })
        .await;
        match reg {
            Ok(Ok(())) => {
                tracing::info!(
                    ckpt = %key,
                    arm = %offer.arm,
                    evals = ?evals,
                    "Loaded native-cuda public ladder checkpoint"
                );
                active.insert(
                    key,
                    ActiveCheckpoint {
                        run_id: offer.run_id.clone(),
                        title: offer.title.clone(),
                        arm: offer.arm.clone(),
                        milestone: offer.milestone,
                        sha256: sha,
                        evals,
                        zst_name,
                        unpacked_path,
                    },
                );
            }
            Ok(Err(err)) => {
                tracing::warn!(ckpt = %key, error = %err, "Checkpoint unusable on native-cuda");
                unusable.insert(sha);
                let _ = fs::remove_file(&unpacked_path);
            }
            Err(err) => {
                tracing::warn!(ckpt = %key, error = %err, "Join error registering checkpoint");
            }
        }
    }

    // Drop superseded checkpoints no longer referenced by running jobs.
    active.retain(|k, _| advertised_keys.contains(k) || in_use_keys.contains(k));

    // Prune stale checkpoint files older than 1 hour.
    let now = SystemTime::now();
    for (dir, keep) in [(&ckpt_dir, &keep_zst), (&unpacked_dir, &keep_unpacked)] {
        if let Ok(rd) = fs::read_dir(dir) {
            for entry in rd.flatten() {
                let p = entry.path();
                if !p.is_file() {
                    continue;
                }
                let Some(name) = p.file_name().and_then(|s| s.to_str()) else {
                    continue;
                };
                if keep.contains(name) {
                    continue;
                }
                let age = entry
                    .metadata()
                    .ok()
                    .and_then(|m| m.modified().ok())
                    .and_then(|t| now.duration_since(t).ok())
                    .unwrap_or_default();
                if age >= Duration::from_secs(3600) {
                    let _ = fs::remove_file(&p);
                }
            }
        }
    }
}

#[derive(Debug, Clone)]
struct LeasedGroup {
    pair: (String, String),
    opening_id: usize,
    sides: Vec<(String, String)>,
    lease_ids: Vec<String>,
}

fn group_leases(leases: Vec<LeaseItem>) -> Vec<LeasedGroup> {
    let mut order: Vec<((String, String), usize)> = Vec::new();
    let mut map: HashMap<((String, String), usize), (Vec<(String, String)>, Vec<String>)> =
        HashMap::new();
    for item in leases {
        let pair = if item.first < item.second {
            (item.first.clone(), item.second.clone())
        } else {
            (item.second.clone(), item.first.clone())
        };
        let key = (pair, item.opening);
        if !map.contains_key(&key) {
            order.push(key.clone());
        }
        let entry = map.entry(key).or_default();
        entry.0.push((item.first, item.second));
        entry.1.push(item.lease_id);
    }
    order
        .into_iter()
        .map(|k| {
            let (sides, lease_ids) = map.remove(&k).unwrap();
            LeasedGroup {
                pair: k.0,
                opening_id: k.1,
                sides,
                lease_ids,
            }
        })
        .collect()
}

fn open_player(
    player_id: &str,
    engine_pool: &EnginePool,
    pool: Option<&Arc<InferPool>>,
    search: SearchOptions,
) -> Result<Box<dyn LadderPlayer>> {
    if engine_pool.contains(player_id) {
        return Ok(Box::new(engine_pool.checkout(player_id)?));
    }
    let pool = pool.ok_or_else(|| anyhow!("No GPU pool available for network player {player_id}"))?;
    let ckpt = checkpoint_key(player_id).to_string();
    let evals = checkpoint_evals(player_id)?;
    Ok(Box::new(NativeNetworkPlayer::with_search_options(
        Arc::clone(pool),
        ckpt,
        evals,
        true,
        search,
    )))
}

fn play_leased_group_blocking(
    group: LeasedGroup,
    opening: Vec<String>,
    engine_pool: Arc<EnginePool>,
    pool: Option<Arc<InferPool>>,
    search: SearchOptions,
    conditions: serde_json::Value,
    abort: Arc<AtomicBool>,
) -> (LeasedGroup, Vec<GameRecord>, Option<String>) {
    let mut out = Vec::with_capacity(group.sides.len());
    let run_res: Result<()> = (|| {
        let (mut a, mut b): (Box<dyn LadderPlayer>, Box<dyn LadderPlayer>) =
            if engine_pool.contains(&group.pair.0) && engine_pool.contains(&group.pair.1) {
                let (pa, pb) = engine_pool.checkout_pair(&group.pair.0, &group.pair.1)?;
                (Box::new(pa), Box::new(pb))
            } else {
                (
                    open_player(&group.pair.0, &engine_pool, pool.as_ref(), search)?,
                    open_player(&group.pair.1, &engine_pool, pool.as_ref(), search)?,
                )
            };
        for (red_name, black_name) in &group.sides {
            if abort.load(Ordering::Relaxed) {
                return Err(anyhow!("Ladder game aborted"));
            }
            let outcome = if red_name == &group.pair.0 {
                play_game(a.as_mut(), b.as_mut(), &opening)?
            } else {
                play_game(b.as_mut(), a.as_mut(), &opening)?
            };
            out.push(GameRecord {
                red: red_name.clone(),
                black: black_name.clone(),
                opening: group.opening_id,
                red_score: outcome.red_score,
                end: outcome.end,
                moves: outcome.moves,
                actions: outcome.actions,
                red_ms: outcome.red_ms,
                black_ms: outcome.black_ms,
                at: Utc::now().format("%Y-%m-%dT%H:%M:%SZ").to_string(),
                conditions: Some(conditions.clone()),
            });
        }
        Ok(())
    })();
    let err = run_res.err().map(|e| format!("{e:#}"));
    (group, out, err)
}

fn split_engine_names(
    engine_players: &[LadderPlayerMeta],
    specs: &HashMap<String, EngineSpec>,
) -> (Vec<String>, Vec<String>) {
    let mut cpu = BTreeSet::new();
    let mut gpu = BTreeSet::new();
    for p in engine_players {
        let Some(spec) = specs.get(&p.id) else {
            continue;
        };
        match spec.device {
            EngineDevice::Cpu => {
                cpu.insert(p.engine.clone());
            }
            EngineDevice::Gpu => {
                gpu.insert(p.engine.clone());
            }
        }
    }
    (cpu.into_iter().collect(), gpu.into_iter().collect())
}

fn select_lease_engines(
    cpu_engines: &[String],
    gpu_engines: &[String],
    allow_net: bool,
    cpu_workers: usize,
    cpu_room: usize,
    gpu_eng_room: usize,
) -> Vec<String> {
    let mut out = Vec::new();
    if allow_net {
        if cpu_workers > 0 {
            out.extend(cpu_engines.iter().cloned());
        }
        if gpu_eng_room > 0 {
            out.extend(gpu_engines.iter().cloned());
        }
    } else {
        if cpu_room > 0 {
            out.extend(cpu_engines.iter().cloned());
        }
        if gpu_eng_room > 0 {
            out.extend(gpu_engines.iter().cloned());
        }
    }
    out
}

fn compute_lease_want_count(
    allow_net: bool,
    max_lease_batch: usize,
    remaining_games: usize,
    effective_gpu_workers: usize,
    active_ckpts_empty: bool,
    net_in_flight: usize,
    cpu_room: usize,
    gpu_eng_room: usize,
    lease_engines_empty: bool,
) -> Option<usize> {
    let cap = max_lease_batch.min(remaining_games.div_ceil(2).max(1));
    if allow_net {
        if effective_gpu_workers == 0
            || active_ckpts_empty
            || net_in_flight >= effective_gpu_workers
        {
            return None;
        }
        Some(cap.min(effective_gpu_workers - net_in_flight))
    } else {
        let ext_room = cpu_room.saturating_add(gpu_eng_room);
        if ext_room == 0 || lease_engines_empty {
            return None;
        }
        Some(cap.min(ext_room))
    }
}

pub fn detect_cpu_name() -> String {
    if let Ok(raw) = fs::read_to_string("/proc/cpuinfo") {
        for line in raw.lines() {
            if line.starts_with("model name") {
                if let Some((_, rhs)) = line.split_once(':') {
                    let cleaned = rhs
                        .replace("(R)", "")
                        .replace("(TM)", "")
                        .split('@')
                        .next()
                        .unwrap_or("")
                        .replace("CPU", "");
                    let joined = cleaned.split_whitespace().collect::<Vec<_>>().join(" ");
                    if !joined.is_empty() {
                        return joined.chars().take(80).collect();
                    }
                }
            }
        }
    }
    std::env::consts::ARCH.to_string()
}

fn log_pool_stats(
    reason: &str,
    net_games: u64,
    window: &PoolStatsSnapshot,
    total: &PoolStatsSnapshot,
) {
    tracing::info!(
        reason,
        net_games,
        window_cache_hit_rate = format!("{:.3}", window.cache_hit_rate()),
        window_avg_gpu_batch = format!("{:.1}", window.avg_gpu_batch()),
        window_avg_gpu_batch_us = format!("{:.0}", window.avg_gpu_batch_us()),
        window_gpu_batches = window.gpu_batches,
        window_gpu_rows = window.gpu_rows,
        window_dedup_hits = window.dedup_hits,
        window_coalesce_wait_ms = window.coalesce_wait_us / 1000,
        window_gpu_busy_ms = window.gpu_busy_us / 1000,
        total_cache_hit_rate = format!("{:.3}", total.cache_hit_rate()),
        total_avg_gpu_batch = format!("{:.1}", total.avg_gpu_batch()),
        total_gpu_batches = total.gpu_batches,
        "Native ladder InferPool stats"
    );
}

pub async fn run_native_ladder(
    cfg: NativeLadderConfig,
    mut stop_rx: watch::Receiver<bool>,
    abort: Arc<AtomicBool>,
) -> Result<u64> {
    ensure!(
        (1..=16).contains(&cfg.max_lease_batch),
        "max_lease_batch must be 1..=16"
    );
    ensure!(
        (60..=14400).contains(&cfg.lease_ttl_sec),
        "lease_ttl_sec must be 60..=14400"
    );
    ensure!(
        cfg.cpu_workers > 0 || cfg.gpu_workers > 0 || cfg.gpu_engine_workers > 0,
        "At least one CPU or GPU ladder worker must be enabled"
    );
    cfg.search.validate()?;
    let search_opts = cfg.search.search_options();

    let worker_cfg = WorkerConfig::load_or_init(&cfg.config_path, None)?;
    let http = reqwest::Client::builder()
        .pool_max_idle_per_host(8)
        .build()?;
    let hub = HubLadderClient::new(http.clone(), &worker_cfg)?;

    let has_cuda = cfg.device_index.is_some();
    let effective_gpu_engine_workers = if has_cuda { cfg.gpu_engine_workers } else { 0 };
    let loaded = load_engines(
        &http,
        cfg.engines_root.as_deref(),
        cfg.engines_cache.as_deref(),
        cfg.only_engines.as_deref(),
        has_cuda,
    )
    .await?;
    let mut specs_map = loaded.specs;
    if let Some(cvd) = &cfg.gpu_engine_cuda_visible {
        for spec in specs_map.values_mut() {
            if spec.device == EngineDevice::Gpu {
                spec.cuda_visible_devices = Some(cvd.clone());
            }
        }
    }
    let specs = Arc::new(specs_map);
    let engine_players = loaded.players;
    let engine_pool = Arc::new(EnginePool::try_new(&specs, Arc::clone(&abort))?);

    let is_cpu_eng = |pid: &str| specs.get(pid).is_some_and(|s| s.device == EngineDevice::Cpu);
    let is_gpu_eng = |pid: &str| specs.get(pid).is_some_and(|s| s.device == EngineDevice::Gpu);
    let uses_gpu_eng = |pair: &(String, String)| is_gpu_eng(&pair.0) || is_gpu_eng(&pair.1);
    let is_cpu_only_pair = |pair: &(String, String)| is_cpu_eng(&pair.0) && is_cpu_eng(&pair.1);

    let (cpu_engine_names, gpu_engine_names) = split_engine_names(&engine_players, &specs);
    let has_cpu_engines = cfg.cpu_workers > 0 && !cpu_engine_names.is_empty();
    let has_gpu_engines = effective_gpu_engine_workers > 0 && !gpu_engine_names.is_empty();

    let pool = match (cfg.gpu_workers > 0, cfg.device_index) {
        (true, Some(dev_idx)) => Some(InferPool::open_cuda(dev_idx, Arc::clone(&abort))?),
        _ => None,
    };
    let effective_gpu_workers = if pool.is_some() { cfg.gpu_workers } else { 0 };
    let gpu_name: Option<String> = pool
        .as_ref()
        .map(|p| p.device_info().name.chars().take(80).collect())
        .or_else(|| {
            cfg.device_index.and_then(|idx| {
                tengen_infer::probe(tengen_infer::Backend::Cuda, idx)
                    .ok()
                    .map(|d| d.name.chars().take(80).collect())
            })
        });

    let openings = Arc::new(load_openings_124());
    let cache_dir = cfg.out_dir.clone().unwrap_or_else(default_ladder_cache_dir);
    fs::create_dir_all(&cache_dir)?;

    let cpu_label = detect_cpu_name();
    let build_conditions = |pool_ref: Option<&Arc<InferPool>>| -> serde_json::Value {
        let prec = pool_ref
            .map(|p| p.precision_name())
            .unwrap_or_else(|| "fp16".into());
        serde_json::json!({
            "cpu": cpu_label,
            "gpu": gpu_name,
            "threads": 1,
            "hash_mb": 64,
            "openings": openings.len(),
            "precision": prec,
            "symmetry_cache": cfg.symmetry_cache,
            "reuse_budget_mode": reuse_budget_mode_label(cfg.search.reuse_budget_mode),
            "smart_pruning_factor": cfg.search.smart_pruning_factor,
            "max_leaves_per_wave": cfg.search.max_leaves_per_wave,
        })
    };

    tracing::info!(
        node_id = %hub.node_id,
        gpu = ?gpu_name,
        gpu_workers = effective_gpu_workers,
        gpu_engine_workers = effective_gpu_engine_workers,
        cpu_workers = cfg.cpu_workers,
        engines = cpu_engine_names.len() + if has_gpu_engines { gpu_engine_names.len() } else { 0 },
        idle_fill = cfg.idle_fill,
        reuse_budget_mode = reuse_budget_mode_label(cfg.search.reuse_budget_mode),
        smart_pruning_factor = cfg.search.smart_pruning_factor,
        max_leaves_per_wave = cfg.search.max_leaves_per_wave,
        "Starting native-cuda public ladder runner"
    );
    let mut net_games_finished = 0u64;
    let mut net_games_at_last_log = 0u64;
    let mut stats_at_last_log = PoolStatsSnapshot::default();

    let mut queue = PendingUploadQueue::open(&cache_dir, &hub.node_id);
    let mut active_ckpts: HashMap<String, ActiveCheckpoint> = HashMap::new();
    let mut unusable_ckpts: HashSet<String> = HashSet::new();
    let mut registered_ids: HashSet<String> = HashSet::new();
    let mut held_lease_ids: HashSet<String> = HashSet::new();

    let mut active_jobs: JoinSet<(u64, LeasedGroup, Vec<GameRecord>, Option<String>)> =
        JoinSet::new();
    let mut job_meta: HashMap<u64, LeasedGroup> = HashMap::new();
    let mut next_job_id = 1u64;
    let mut queued_cpu: VecDeque<LeasedGroup> = VecDeque::new();
    let mut queued_gpu_engine: VecDeque<LeasedGroup> = VecDeque::new();

    let max_games = cfg.max_games.unwrap_or(u64::MAX);
    let mut started_games = 0u64;
    let mut finished_games = 0u64;
    let mut failed_in_a_row = 0usize;
    let mut net_failed_in_a_row = 0usize;
    let max_pool_workers = (cfg.cpu_workers
        + effective_gpu_workers.max(if has_gpu_engines { effective_gpu_engine_workers } else { 0 }))
    .max(1);

    let renew_interval = Duration::from_secs(RENEW_SECS.min((cfg.lease_ttl_sec / 3).max(30)));
    let mut next_renew = Instant::now() + renew_interval;
    let mut next_ckpt_poll = Instant::now();
    let mut next_lease_after = Instant::now();

    let all_known_players = |active: &HashMap<String, ActiveCheckpoint>| -> Vec<LadderPlayerMeta> {
        let mut out = engine_players.clone();
        for c in active.values() {
            out.extend(c.players());
        }
        out
    };

    let slot_counts = |meta: &HashMap<u64, LeasedGroup>| -> (usize, usize, usize, usize) {
        let mut active_gpu = 0usize;
        let mut active_gpu_eng = 0usize;
        let mut active_mixed = 0usize;
        let mut active_cpu_only = 0usize;
        for g in meta.values() {
            if uses_gpu_eng(&g.pair) {
                active_gpu_eng += 1;
            }
            if is_cpu_only_pair(&g.pair) {
                active_cpu_only += 1;
            } else {
                active_gpu += 1;
                if is_cpu_eng(&g.pair.0) || is_cpu_eng(&g.pair.1) {
                    active_mixed += 1;
                }
            }
        }
        let cpu_budget = if cfg.cpu_workers > 0 {
            cfg.cpu_workers.saturating_sub(active_mixed / 2).max(1)
        } else {
            0
        };
        (active_gpu, active_gpu_eng, active_cpu_only, cpu_budget)
    };

    // Flush any pending games left from a prior crash.
    if !queue.records.is_empty() {
        let cond = build_conditions(pool.as_ref());
        let known = all_known_players(&active_ckpts);
        if let Err(err) = queue.flush(&hub, &known, &cond).await {
            if err.downcast_ref::<HubHttpError>().is_some_and(|e| e.is_auth_error()) {
                return Err(err);
            }
            tracing::warn!(error = %err, "Initial pending ladder upload flush failed; will retry");
        }
    }

    let mut loop_error: Option<anyhow::Error> = None;

    loop {
        if abort.load(Ordering::Relaxed) {
            break;
        }
        let stopping = *stop_rx.borrow();
        let now = Instant::now();

        if !job_meta.is_empty() && now >= next_renew {
            let ids: Vec<String> = held_lease_ids.iter().cloned().collect();
            for chunk in ids.chunks(32) {
                if let Err(err) = hub.renew_leases(chunk, cfg.lease_ttl_sec).await {
                    if err.downcast_ref::<HubHttpError>().is_some_and(|e| e.is_auth_error()) {
                        loop_error = Some(err);
                        break;
                    }
                    tracing::warn!(error = %err, "Ladder lease renew failed");
                }
            }
            if loop_error.is_some() {
                break;
            }
            next_renew = Instant::now() + renew_interval;
        }

        if !stopping && effective_gpu_workers > 0 && now >= next_ckpt_poll {
            if let Some(pool_ref) = &pool {
                match hub.checkpoints().await {
                    Ok(reply) => {
                        let _ = reply.archived;
                        let in_use: HashSet<String> = job_meta
                            .values()
                            .chain(queued_gpu_engine.iter())
                            .flat_map(|g| [&g.pair.0, &g.pair.1])
                            .filter(|pid| !specs.contains_key(*pid))
                            .map(|pid| checkpoint_key(pid).to_string())
                            .collect();
                        sync_checkpoints(
                            &http,
                            &cache_dir,
                            &reply.checkpoints,
                            &cfg.evals,
                            pool_ref,
                            &mut active_ckpts,
                            &mut unusable_ckpts,
                            &in_use,
                        )
                        .await;
                    }
                    Err(err) => {
                        if err.downcast_ref::<HubHttpError>().is_some_and(|e| e.is_auth_error()) {
                            loop_error = Some(err);
                            break;
                        }
                        tracing::warn!(error = %err, "Ladder checkpoint poll failed");
                    }
                }
            }
            next_ckpt_poll = Instant::now() + Duration::from_secs(CKPT_POLL_SECS);
        }

        // Drain locally queued CPU-only and GPU-engine leased groups up to current capacity.
        while !stopping {
            let (_, _, active_cpu_only, cpu_budget) = slot_counts(&job_meta);
            if active_cpu_only >= cpu_budget {
                break;
            }
            let Some(group) = queued_cpu.pop_front() else {
                break;
            };
            let jid = next_job_id;
            next_job_id += 1;
            let op = openings[group.opening_id].clone();
            let ep = Arc::clone(&engine_pool);
            let pl = pool.clone();
            let ab = Arc::clone(&abort);
            let cond = build_conditions(pl.as_ref());
            job_meta.insert(jid, group.clone());
            active_jobs.spawn_blocking(move || {
                let (g, recs, err) =
                    play_leased_group_blocking(group, op, ep, pl, search_opts, cond, ab);
                (jid, g, recs, err)
            });
        }
        while !stopping {
            let (_, active_gpu_eng, _, _) = slot_counts(&job_meta);
            if active_gpu_eng >= effective_gpu_engine_workers {
                break;
            }
            let Some(group) = queued_gpu_engine.pop_front() else {
                break;
            };
            let jid = next_job_id;
            next_job_id += 1;
            let op = openings[group.opening_id].clone();
            let ep = Arc::clone(&engine_pool);
            let pl = pool.clone();
            let ab = Arc::clone(&abort);
            let cond = build_conditions(pl.as_ref());
            job_meta.insert(jid, group.clone());
            active_jobs.spawn_blocking(move || {
                let (g, recs, err) =
                    play_leased_group_blocking(group, op, ep, pl, search_opts, cond, ab);
                (jid, g, recs, err)
            });
        }

        // Lease new work if capacity available.
        if !stopping && started_games < max_games && Instant::now() >= next_lease_after {
            let mut leased_any = false;
            let mut attempted_lease = false;
            for allow_net in [true, false] {
                if *stop_rx.borrow() || started_games >= max_games {
                    break;
                }
                let (active_gpu, active_gpu_eng, active_cpu_only, cpu_budget) =
                    slot_counts(&job_meta);
                let remaining = (max_games - started_games) as usize;
                let cpu_room = if has_cpu_engines {
                    cpu_budget.saturating_sub(active_cpu_only + queued_cpu.len())
                } else {
                    0
                };
                let gpu_eng_room = if has_gpu_engines {
                    effective_gpu_engine_workers
                        .saturating_sub(active_gpu_eng + queued_gpu_engine.len())
                } else {
                    0
                };
                let lease_engines = select_lease_engines(
                    &cpu_engine_names,
                    &gpu_engine_names,
                    allow_net,
                    cfg.cpu_workers,
                    cpu_room,
                    gpu_eng_room,
                );
                let queued_net = queued_gpu_engine
                    .iter()
                    .filter(|g| !specs.contains_key(&g.pair.0) || !specs.contains_key(&g.pair.1))
                    .count();
                let net_in_flight = active_gpu + queued_net;
                let Some(want_count) = compute_lease_want_count(
                    allow_net,
                    cfg.max_lease_batch,
                    remaining,
                    effective_gpu_workers,
                    active_ckpts.is_empty(),
                    net_in_flight,
                    cpu_room,
                    gpu_eng_room,
                    lease_engines.is_empty(),
                ) else {
                    continue;
                };

                attempted_lease = true;
                let known = all_known_players(&active_ckpts);
                let pending_defs: Vec<LadderPlayerMeta> = known
                    .iter()
                    .filter(|p| !registered_ids.contains(&p.id))
                    .cloned()
                    .collect();
                let net_evals: Vec<u32> = if allow_net {
                    let mut evs: BTreeSet<u32> = BTreeSet::new();
                    for c in active_ckpts.values() {
                        for &e in &c.evals {
                            evs.insert(e);
                        }
                    }
                    evs.into_iter().collect()
                } else {
                    Vec::new()
                };

                let reply = match hub
                    .lease(
                        want_count,
                        openings.len(),
                        &lease_engines,
                        allow_net,
                        if allow_net { Some(&net_evals) } else { None },
                        if pending_defs.is_empty() {
                            None
                        } else {
                            Some(&pending_defs)
                        },
                        cfg.lease_ttl_sec,
                        cfg.idle_fill,
                    )
                    .await
                {
                    Ok(r) => r,
                    Err(err) => {
                        if err.downcast_ref::<HubHttpError>().is_some_and(|e| e.is_auth_error()) {
                            loop_error = Some(err);
                            break;
                        }
                        tracing::warn!(error = %err, "Hub ladder lease failed; backing off");
                        next_lease_after =
                            Instant::now() + Duration::from_secs(cfg.idle_poll_seconds.clamp(5, 30));
                        break;
                    }
                };
                for p in &pending_defs {
                    registered_ids.insert(p.id.clone());
                }
                let _ = reply.archived;
                if let Some(pool_ref) = &pool {
                    if !reply.checkpoints.is_empty() {
                        let in_use: HashSet<String> = job_meta
                            .values()
                            .chain(queued_gpu_engine.iter())
                            .flat_map(|g| [&g.pair.0, &g.pair.1])
                            .filter(|pid| !specs.contains_key(*pid))
                            .map(|pid| checkpoint_key(pid).to_string())
                            .collect();
                        sync_checkpoints(
                            &http,
                            &cache_dir,
                            &reply.checkpoints,
                            &cfg.evals,
                            pool_ref,
                            &mut active_ckpts,
                            &mut unusable_ckpts,
                            &in_use,
                        )
                        .await;
                    }
                }

                let mut ready_ids: HashSet<String> = specs
                    .iter()
                    .filter_map(|(id, spec)| {
                        let enabled = match spec.device {
                            EngineDevice::Cpu => cfg.cpu_workers > 0,
                            EngineDevice::Gpu => effective_gpu_engine_workers > 0,
                        };
                        enabled.then(|| id.clone())
                    })
                    .collect();
                for c in active_ckpts.values() {
                    for p in c.players() {
                        ready_ids.insert(p.id);
                    }
                }

                let groups = group_leases(reply.leases);
                let mut rejected_ids = Vec::new();
                for mut g in groups {
                    let rem = (max_games - started_games) as usize;
                    if rem == 0
                        || g.opening_id >= openings.len()
                        || !ready_ids.contains(&g.pair.0)
                        || !ready_ids.contains(&g.pair.1)
                    {
                        rejected_ids.extend(g.lease_ids);
                        continue;
                    }
                    let (_, cur_gpu_eng, cur_cpu, cur_budget) = slot_counts(&job_meta);
                    let gpu_eng_saturated = uses_gpu_eng(&g.pair)
                        && cur_gpu_eng + queued_gpu_engine.len() >= effective_gpu_engine_workers;
                    if gpu_eng_saturated {
                        rejected_ids.extend(g.lease_ids);
                        continue;
                    }
                    if g.sides.len() > rem {
                        rejected_ids.extend(g.lease_ids.drain(rem..));
                        g.sides.truncate(rem);
                    }
                    for lid in &g.lease_ids {
                        held_lease_ids.insert(lid.clone());
                    }
                    leased_any = true;
                    started_games += g.sides.len() as u64;
                    if uses_gpu_eng(&g.pair) && cur_gpu_eng >= effective_gpu_engine_workers {
                        queued_gpu_engine.push_back(g);
                    } else if is_cpu_only_pair(&g.pair) && cur_cpu >= cur_budget {
                        queued_cpu.push_back(g);
                    } else {
                        let jid = next_job_id;
                        next_job_id += 1;
                        let op = openings[g.opening_id].clone();
                        let ep = Arc::clone(&engine_pool);
                        let pl = pool.clone();
                        let ab = Arc::clone(&abort);
                        let cond = build_conditions(pl.as_ref());
                        job_meta.insert(jid, g.clone());
                        active_jobs.spawn_blocking(move || {
                            let (grp, recs, err) = play_leased_group_blocking(
                                g,
                                op,
                                ep,
                                pl,
                                search_opts,
                                cond,
                                ab,
                            );
                            (jid, grp, recs, err)
                        });
                    }
                }
                if !rejected_ids.is_empty() {
                    let _ = hub.release_leases(&rejected_ids).await;
                    for lid in &rejected_ids {
                        held_lease_ids.remove(lid);
                    }
                }
            }
            if loop_error.is_some() {
                break;
            }
            if !leased_any
                && job_meta.is_empty()
                && queued_cpu.is_empty()
                && queued_gpu_engine.is_empty()
            {
                if cfg.idle_poll_seconds == 0 {
                    break;
                }
                let backoff = if attempted_lease {
                    cfg.idle_poll_seconds
                } else {
                    cfg.idle_poll_seconds.min(15)
                };
                next_lease_after = Instant::now() + Duration::from_secs(backoff);
            }
        }

        if job_meta.is_empty() {
            if !queue.records.is_empty() {
                let cond = build_conditions(pool.as_ref());
                let known = all_known_players(&active_ckpts);
                if let Err(err) = queue.flush(&hub, &known, &cond).await {
                    if err.downcast_ref::<HubHttpError>().is_some_and(|e| e.is_auth_error()) {
                        loop_error = Some(err);
                        break;
                    }
                    tracing::warn!(error = %err, "Pending upload flush failed");
                }
            }
            if *stop_rx.borrow() || started_games >= max_games || cfg.idle_poll_seconds == 0 {
                break;
            }
            let wait_dur = next_lease_after
                .saturating_duration_since(Instant::now())
                .clamp(Duration::from_millis(500), Duration::from_secs(cfg.idle_poll_seconds));
            tokio::select! {
                _ = tokio::time::sleep(wait_dur) => {}
                _ = stop_rx.changed() => {}
            }
            continue;
        }

        // Wait for the next completed game group or periodic renew tick / stop signal.
        let tick = Duration::from_secs(30).min(renew_interval);
        let wait_stop = async {
            if stopping {
                std::future::pending::<()>().await;
            } else {
                let _ = stop_rx.changed().await;
            }
        };
        let done = tokio::select! {
            res = active_jobs.join_next() => res,
            _ = tokio::time::sleep(tick) => None,
            _ = wait_stop => None,
        };

        let Some(join_res) = done else {
            continue;
        };

        let mut batch_finished = Vec::new();
        match join_res {
            Ok((jid, group, recs, err)) => {
                job_meta.remove(&jid);
                let played: HashSet<(&str, &str)> = recs
                    .iter()
                    .map(|r| (r.red.as_str(), r.black.as_str()))
                    .collect();
                let mut unplayed_lids = Vec::new();
                for ((r, b), lid) in group.sides.iter().zip(&group.lease_ids) {
                    if played.contains(&(r.as_str(), b.as_str())) {
                        held_lease_ids.remove(lid);
                    } else {
                        unplayed_lids.push(lid.clone());
                    }
                }
                if !unplayed_lids.is_empty() {
                    if let Err(rel_err) = hub.release_leases(&unplayed_lids).await {
                        tracing::warn!(error = %rel_err, "Failed to release unplayed failed ladder lease");
                    } else {
                        for lid in &unplayed_lids {
                            held_lease_ids.remove(lid);
                        }
                    }
                }
                for rec in &recs {
                    finished_games += 1;
                    tracing::info!(
                        "{} - {} {} {} {} plies {}/{} ms",
                        rec.red,
                        rec.black,
                        rec.red_score,
                        rec.end,
                        rec.moves.len(),
                        rec.red_ms,
                        rec.black_ms
                    );
                }
                let n_recs = recs.len() as u64;
                batch_finished.extend(recs);

                let is_net_pair =
                    !specs.contains_key(&group.pair.0) || !specs.contains_key(&group.pair.1);
                if is_net_pair {
                    net_games_finished += n_recs;
                    if let Some(p) = &pool {
                        if net_games_finished - net_games_at_last_log >= POOL_STATS_LOG_GAMES {
                            let now_stats = p.stats();
                            log_pool_stats(
                                "periodic",
                                net_games_finished,
                                &now_stats.since(&stats_at_last_log),
                                &now_stats,
                            );
                            stats_at_last_log = now_stats;
                            net_games_at_last_log = net_games_finished;
                        }
                    }
                }
                if let Some(err_msg) = err {
                    failed_in_a_row += 1;
                    if is_net_pair {
                        net_failed_in_a_row += 1;
                    }
                    tracing::warn!(
                        a = %group.pair.0,
                        b = %group.pair.1,
                        opening = group.opening_id,
                        error = %err_msg,
                        "Ladder pair failed"
                    );
                } else {
                    failed_in_a_row = 0;
                    if is_net_pair {
                        net_failed_in_a_row = 0;
                    }
                }

                if failed_in_a_row >= 3 * max_pool_workers
                    || (effective_gpu_workers > 0
                        && net_failed_in_a_row >= 3 * effective_gpu_workers)
                {
                    let _ = queue.append(&batch_finished);
                    let cond = build_conditions(pool.as_ref());
                    let known = all_known_players(&active_ckpts);
                    let _ = queue.flush(&hub, &known, &cond).await;
                    loop_error = Some(anyhow!(
                        "Watchdog triggered: too many consecutive ladder game failures"
                    ));
                    break;
                }
            }
            Err(join_err) => {
                failed_in_a_row += 1;
                tracing::warn!(error = %join_err, "Ladder game task panicked");
            }
        }

        if !batch_finished.is_empty() {
            if let Err(err) = queue.append(&batch_finished) {
                tracing::warn!(error = %err, "Failed to persist finished ladder games");
            }
            let cond = build_conditions(pool.as_ref());
            let known = all_known_players(&active_ckpts);
            if let Err(err) = queue.flush(&hub, &known, &cond).await {
                if err.downcast_ref::<HubHttpError>().is_some_and(|e| e.is_auth_error()) {
                    loop_error = Some(err);
                    break;
                }
                tracing::warn!(error = %err, "Pending ladder upload flush failed; will retry");
            }
        }
    }

    // On fatal error or hard abort, signal blocking game threads & GPU thread to stop immediately
    // so child engines and CUDA VRAM are guaranteed released before returning.
    if loop_error.is_some() || abort.load(Ordering::Relaxed) {
        abort.store(true, Ordering::Release);
        engine_pool.shutdown();
        if let Some(p) = &pool {
            p.shutdown();
        }
    }
    while let Some(res) = active_jobs.join_next().await {
        if let Ok((jid, group, recs, _)) = res {
            job_meta.remove(&jid);
            let played: HashSet<(&str, &str)> = recs
                .iter()
                .map(|r| (r.red.as_str(), r.black.as_str()))
                .collect();
            for ((r, b), lid) in group.sides.iter().zip(&group.lease_ids) {
                if played.contains(&(r.as_str(), b.as_str())) {
                    held_lease_ids.remove(lid);
                }
            }
            finished_games += recs.len() as u64;
            let _ = queue.append(&recs);
        }
    }

    if !queue.records.is_empty() {
        let cond = build_conditions(pool.as_ref());
        let known = all_known_players(&active_ckpts);
        if let Err(err) = queue.flush(&hub, &known, &cond).await {
            tracing::warn!(error = %err, "Final pending ladder upload flush failed");
        }
    }

    let remaining_lids: Vec<String> = held_lease_ids.into_iter().collect();
    if !remaining_lids.is_empty() {
        if let Err(err) = hub.release_leases(&remaining_lids).await {
            tracing::warn!(error = %err, "Final ladder lease release failed");
        }
    }

    engine_pool.shutdown();
    if let Some(p) = pool {
        p.shutdown();
        let total = p.stats();
        log_pool_stats(
            "shutdown",
            net_games_finished,
            &total.since(&stats_at_last_log),
            &total,
        );
    }

    if let Some(err) = loop_error {
        return Err(err);
    }
    Ok(finished_games)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_select_lease_engines_excludes_saturated_gpu_engines() {
        let cpu = vec!["pikafish-20260906".to_string()];
        let gpu = vec!["px0-295".to_string()];
        assert_eq!(
            select_lease_engines(&cpu, &gpu, true, 6, 4, 0),
            vec!["pikafish-20260906".to_string()]
        );
        assert_eq!(
            select_lease_engines(&cpu, &gpu, false, 6, 4, 0),
            vec!["pikafish-20260906".to_string()]
        );
        assert!(select_lease_engines(&cpu, &gpu, false, 6, 0, 0).is_empty());
        assert_eq!(
            select_lease_engines(&cpu, &gpu, false, 6, 0, 1),
            vec!["px0-295".to_string()]
        );
        assert_eq!(
            select_lease_engines(&cpu, &gpu, true, 6, 4, 1),
            vec!["pikafish-20260906".to_string(), "px0-295".to_string()]
        );
    }

    #[test]
    fn test_compute_lease_want_count_allows_network_only_leases_with_no_external_engines() {
        assert_eq!(
            compute_lease_want_count(true, 4, 10, 8, false, 0, 0, 0, true),
            Some(4)
        );
        assert_eq!(
            compute_lease_want_count(true, 4, 10, 8, false, 8, 0, 0, false),
            None
        );
        assert_eq!(
            compute_lease_want_count(false, 4, 10, 8, false, 0, 2, 0, true),
            None
        );
        assert_eq!(
            compute_lease_want_count(false, 4, 10, 8, false, 0, 0, 1, false),
            Some(1)
        );
    }

    #[test]
    fn test_pending_upload_queue_partitions_batches_by_recorded_conditions() {
        let dir = tempfile::tempdir().unwrap();
        let mut q = PendingUploadQueue::open(dir.path(), "test-node");
        let cond_a = serde_json::json!({"reuse_budget_mode": "total-nodes", "smart_pruning_factor": 1.33});
        let cond_b = serde_json::json!({"reuse_budget_mode": "new-evals", "smart_pruning_factor": 0.0});
        let mk = |name: &str, op: usize, cond: Option<serde_json::Value>| GameRecord {
            red: name.into(),
            black: "opp".into(),
            opening: op,
            red_score: 1.0,
            end: "checkmate".into(),
            moves: vec!["b2e2".into()],
            actions: vec![1],
            red_ms: 10.0,
            black_ms: 10.0,
            at: "2026-12-08T00:00:00Z".into(),
            conditions: cond,
        };
        q.append(&[
            mk("g1", 0, Some(cond_a.clone())),
            mk("g2", 1, Some(cond_b.clone())),
            mk("g3", 2, None),
        ])
        .unwrap();
        let reopened = PendingUploadQueue::open(dir.path(), "test-node");
        assert_eq!(reopened.records.len(), 3);
        let batch0_cond = reopened.records[0]
            .conditions
            .clone()
            .unwrap_or_else(|| cond_b.clone());
        assert_eq!(batch0_cond, cond_a);
        let batch0: Vec<_> = reopened
            .records
            .iter()
            .filter(|r| r.conditions.as_ref().unwrap_or(&cond_b) == &batch0_cond)
            .collect();
        assert_eq!(batch0.len(), 1);
        assert_eq!(batch0[0].red, "g1");
    }
}
