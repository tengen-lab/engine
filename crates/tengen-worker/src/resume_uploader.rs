use anyhow::{anyhow, Result};
use reqwest::Client;
use std::collections::{HashMap, VecDeque};
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};
use std::time::Duration;
use tengen_protocol::{ArtifactKind, ResumeCommitRequest};
use tokio::sync::watch;

use crate::connection::{self, Failure};

pub const PENDING_RESUMES_DIR: &str = "pending_resumes";

#[derive(Clone, Debug)]
pub struct ResumeUploadJob {
    pub lease_id: String,
    pub run_id: String,
    pub epoch: i64,
    pub target_round: i64,
    pub staged_path: PathBuf,
    pub replay_chunks_dir: Option<PathBuf>,
    pub replay_chunk_ids: Vec<String>,
    pub client: Client,
    pub hub_url: String,
    pub api_token: String,
    pub cache_dir: PathBuf,
    pub node_id: String,
}

struct ActiveJob {
    run_id: String,
    staged_path: PathBuf,
    replay_chunk_ids: Vec<String>,
}

#[derive(Default)]
struct UploaderState {
    staged: HashMap<String, ResumeUploadJob>,
    queue_order: VecDeque<String>,
    queued_by_run: HashMap<String, ResumeUploadJob>,
    active: Option<ActiveJob>,
    saved_rounds: HashMap<String, (i64, i64)>,
    /// Maps `(run_id, epoch, raw_chunk_id)` -> compressed `.zst` wire SHA-256 already committed on Hub.
    committed_chunks: HashMap<(String, i64, String), String>,
    worker_running: bool,
    worker_handle: Option<tokio::task::JoinHandle<()>>,
    generation: u64,
}

struct UploaderInner {
    state: Mutex<UploaderState>,
    busy_tx: watch::Sender<bool>,
}

/// Single-lane background uploader for deferred `resume.pt` checkpoints.
///
/// Guarantees at most one compression/upload/commit in flight at a time, supersedes queued
/// entries for the same `run_id` so only the newest `(epoch, target_round)` is uploaded,
/// cleans up all staged `.pt`/`.pt.zst` files on every outcome, and tracks rounds actually
/// committed to the Hub via `POST /api/v1/tasks/{lease_id}/resume`.
#[derive(Clone)]
pub struct ResumeUploader {
    inner: Arc<UploaderInner>,
}

impl Default for ResumeUploader {
    fn default() -> Self {
        Self::new()
    }
}

impl ResumeUploader {
    pub fn new() -> Self {
        let (busy_tx, _) = watch::channel(false);
        Self {
            inner: Arc::new(UploaderInner {
                state: Mutex::new(UploaderState::default()),
                busy_tx,
            }),
        }
    }

    /// Seed chunk wire digests already committed on the Hub (e.g., downloaded on cold start).
    pub fn register_committed_chunks(
        &self,
        run_id: &str,
        epoch: i64,
        pairs: Vec<(String, String)>,
    ) {
        let mut st = self.inner.state.lock().unwrap();
        for (chunk_id, wire_sha256) in pairs {
            st.committed_chunks.insert(
                (run_id.to_string(), epoch, chunk_id),
                wire_sha256.to_ascii_lowercase(),
            );
        }
    }

    /// Record a staged resume file produced by `execute_learn`, waiting for `/complete` to succeed.
    pub async fn stage(&self, job: ResumeUploadJob) {
        let replaced = {
            let mut st = self.inner.state.lock().unwrap();
            st.staged.insert(job.lease_id.clone(), job)
        };
        if let Some(old) = replaced {
            remove_file_quiet(&old.staged_path).await;
        }
    }

    /// Move a previously staged resume for `lease_id` into the background upload queue after `/complete`.
    pub async fn commit_staged(&self, lease_id: &str) {
        let staged = {
            let mut st = self.inner.state.lock().unwrap();
            st.staged.remove(lease_id)
        };
        if let Some(job) = staged {
            self.enqueue(job).await;
        }
    }

    /// Discard and delete any staged resume for a lease that did not complete cleanly.
    pub async fn discard_staged(&self, lease_id: &str) {
        let staged = {
            let mut st = self.inner.state.lock().unwrap();
            st.staged.remove(lease_id)
        };
        if let Some(job) = staged {
            remove_file_quiet(&job.staged_path).await;
        }
    }

    /// Enqueue a resume upload job, superseding any unstarted queued job for the same `run_id`.
    pub async fn enqueue(&self, job: ResumeUploadJob) {
        let mut to_delete: Option<(String, String, i64, PathBuf, i64, Vec<PathBuf>)> = None;
        {
            let mut st = self.inner.state.lock().unwrap();
            let new_key = (job.epoch, job.target_round);
            if let Some(existing) = st.queued_by_run.get(&job.run_id) {
                let old_key = (existing.epoch, existing.target_round);
                if new_key >= old_key {
                    let old = st
                        .queued_by_run
                        .insert(job.run_id.clone(), job)
                        .expect("existing queued job must be present");
                    let orphan_chunks = collect_unreferenced_job_chunks(
                        &st,
                        &old.run_id,
                        old.replay_chunks_dir.as_deref(),
                        &old.replay_chunk_ids,
                    );
                    to_delete = Some((
                        old.run_id,
                        old.lease_id,
                        old.target_round,
                        old.staged_path,
                        new_key.1,
                        orphan_chunks,
                    ));
                } else {
                    let orphan_chunks = collect_unreferenced_job_chunks(
                        &st,
                        &job.run_id,
                        job.replay_chunks_dir.as_deref(),
                        &job.replay_chunk_ids,
                    );
                    to_delete = Some((
                        job.run_id,
                        job.lease_id,
                        job.target_round,
                        job.staged_path,
                        old_key.1,
                        orphan_chunks,
                    ));
                }
            } else {
                let run_id = job.run_id.clone();
                st.queued_by_run.insert(run_id.clone(), job);
                st.queue_order.push_back(run_id);
            }

            if !st.worker_running && !st.queued_by_run.is_empty() {
                st.worker_running = true;
                st.generation = st.generation.wrapping_add(1);
                let generation = st.generation;
                let inner = Arc::clone(&self.inner);
                st.worker_handle = Some(tokio::spawn(run_upload_worker(inner, generation)));
            }
            if st.worker_running || !st.queued_by_run.is_empty() || st.active.is_some() {
                self.inner.busy_tx.send_replace(true);
            }
        }

        if let Some((run_id, dropped_lease, dropped_round, path, kept_round, orphan_chunks)) = to_delete {
            tracing::info!(
                run_id = %run_id,
                dropped_lease_id = %dropped_lease,
                dropped_round,
                kept_round,
                orphan_chunks = orphan_chunks.len(),
                "Superseded queued resume upload; removing obsolete staged file"
            );
            remove_file_quiet(&path).await;
            for chunk_path in orphan_chunks {
                remove_file_quiet(&chunk_path).await;
            }
        }
    }

    /// Wait until all active and queued background resume uploads have finished.
    pub async fn flush(&self) {
        let mut rx = self.inner.busy_tx.subscribe();
        if !*rx.borrow_and_update() {
            return;
        }
        tracing::info!("Waiting for pending background resume uploads to finish");
        let _ = rx.wait_for(|&busy| !busy).await;
    }

    /// Cancel any in-flight background upload, drop all staged/queued entries, remove all
    /// associated `.pt` and `.pt.zst` files, and unblock any `flush()` waiters.
    pub async fn abort(&self) {
        let (handle, paths_to_clean) = {
            let mut st = self.inner.state.lock().unwrap();
            st.generation = st.generation.wrapping_add(1);
            let handle = st.worker_handle.take();
            let mut paths = Vec::new();
            if let Some(active) = st.active.take() {
                paths.push(active.staged_path);
            }
            for (_, job) in st.staged.drain() {
                paths.push(job.staged_path);
            }
            for (_, job) in st.queued_by_run.drain() {
                paths.push(job.staged_path);
            }
            st.queue_order.clear();
            st.worker_running = false;
            (handle, paths)
        };

        if let Some(handle) = handle {
            handle.abort();
            let _ = handle.await;
        }

        for path in paths_to_clean {
            let wire = path.with_added_extension("zst");
            remove_file_quiet(&path).await;
            remove_file_quiet(&wire).await;
        }

        let is_idle = {
            let st = self.inner.state.lock().unwrap();
            !st.worker_running && st.active.is_none() && st.queued_by_run.is_empty()
        };
        if is_idle {
            self.inner.busy_tx.send_replace(false);
        }
    }

    /// True iff `(epoch, round)` for `run_id` has been committed via `POST /resume`
    /// and there is no newer queued, active, or staged resume for the same run.
    pub fn is_session_saved(&self, run_id: &str, epoch: i64, round: i64) -> bool {
        let st = self.inner.state.lock().unwrap();
        st.saved_rounds.get(run_id) == Some(&(epoch, round))
            && !st.queued_by_run.contains_key(run_id)
            && st.active.as_ref().is_none_or(|a| a.run_id != run_id)
            && !st.staged.values().any(|j| j.run_id == run_id)
    }

    /// True if a background resume upload worker is running or any resume job is active/queued.
    pub fn has_pending_uploads(&self) -> bool {
        let st = self.inner.state.lock().unwrap();
        st.worker_running || st.active.is_some() || !st.queued_by_run.is_empty()
    }

    /// True if any active or queued resume upload belongs to a `run_id` missing from `live`.
    pub fn has_pending_for_missing_session(
        &self,
        live: &[tengen_protocol::LiveSession],
    ) -> bool {
        let st = self.inner.state.lock().unwrap();
        let is_missing = |run_id: &str| !live.iter().any(|s| s.run_id == run_id);
        st.active.as_ref().is_some_and(|a| is_missing(&a.run_id))
            || st.queued_by_run.keys().any(|run_id| is_missing(run_id))
    }
}

/// Remove stale staged resume files left behind by a previous crash.
pub async fn clean_pending_resumes(work_dir: &Path) {
    let dir = work_dir.join(PENDING_RESUMES_DIR);
    if let Err(e) = tokio::fs::remove_dir_all(&dir).await {
        if e.kind() != std::io::ErrorKind::NotFound {
            tracing::warn!(
                error = %e,
                path = %dir.display(),
                "Cannot clean stale pending_resumes directory"
            );
        }
    }
}

/// Atomically move `resume_out` out of the lease directory into `work_dir/pending_resumes/{lease_id}_r{target_round}.pt`.
/// Falls back to copy + atomic rename + remove when crossing filesystems.
pub async fn stage_resume_file(
    work_dir: &Path,
    lease_id: &str,
    target_round: i64,
    src_path: &Path,
) -> Result<PathBuf> {
    let dir = work_dir.join(PENDING_RESUMES_DIR);
    tokio::fs::create_dir_all(&dir).await?;
    let dst = dir.join(format!("{lease_id}_r{target_round}.pt"));
    match tokio::fs::rename(src_path, &dst).await {
        Ok(()) => Ok(dst),
        Err(rename_err) => {
            let tmp = dst.with_added_extension("staging");
            if let Err(copy_err) = tokio::fs::copy(src_path, &tmp).await {
                let _ = tokio::fs::remove_file(&tmp).await;
                return Err(anyhow!(
                    "Failed to stage resume {} -> {} (rename: {rename_err}; copy: {copy_err})",
                    src_path.display(),
                    dst.display()
                ));
            }
            if let Err(finish_err) = tokio::fs::rename(&tmp, &dst).await {
                let _ = tokio::fs::remove_file(&tmp).await;
                return Err(finish_err.into());
            }
            let _ = tokio::fs::remove_file(src_path).await;
            Ok(dst)
        }
    }
}

struct WorkerExitGuard {
    inner: Arc<UploaderInner>,
    generation: u64,
}

impl Drop for WorkerExitGuard {
    fn drop(&mut self) {
        if let Ok(mut st) = self.inner.state.lock() {
            if st.generation == self.generation && st.worker_running {
                st.active = None;
                st.worker_running = false;
                st.worker_handle = None;
                self.inner.busy_tx.send_replace(false);
            }
        }
    }
}

async fn run_upload_worker(inner: Arc<UploaderInner>, generation: u64) {
    let _guard = WorkerExitGuard {
        inner: Arc::clone(&inner),
        generation,
    };
    loop {
        let job = {
            let mut st = inner.state.lock().unwrap();
            if st.generation != generation {
                break;
            }
            st.active = None;
            let mut next = None;
            while let Some(run_id) = st.queue_order.pop_front() {
                if let Some(job) = st.queued_by_run.remove(&run_id) {
                    st.active = Some(ActiveJob {
                        run_id: job.run_id.clone(),
                        staged_path: job.staged_path.clone(),
                        replay_chunk_ids: job.replay_chunk_ids.clone(),
                    });
                    next = Some(job);
                    break;
                }
            }
            if next.is_none() {
                st.worker_running = false;
                st.worker_handle = None;
                inner.busy_tx.send_replace(false);
            }
            next
        };
        let Some(job) = job else {
            break;
        };

        let committed = process_resume_job(&inner, &job).await;
        let prune_targets: Vec<PathBuf> = if let Some(committed_pairs) = committed {
            let mut st = inner.state.lock().unwrap();
            if st.generation != generation {
                break;
            }
            for (chunk_id, wire_sha) in committed_pairs {
                st.committed_chunks
                    .insert((job.run_id.clone(), job.epoch, chunk_id), wire_sha);
            }
            let key = (job.epoch, job.target_round);
            let newer_queued = st
                .queued_by_run
                .get(&job.run_id)
                .is_some_and(|q| (q.epoch, q.target_round) > key);
            if !newer_queued {
                let should_update = st
                    .saved_rounds
                    .get(&job.run_id)
                    .is_none_or(|&prev| key >= prev);
                if should_update {
                    st.saved_rounds.insert(job.run_id.clone(), key);
                }
                if let Some(dir) = &job.replay_chunks_dir {
                    let keep_all: std::collections::HashSet<String> = job
                        .replay_chunk_ids
                        .iter()
                        .cloned()
                        .chain(
                            st.staged
                                .values()
                                .filter(|s| s.run_id == job.run_id)
                                .flat_map(|s| s.replay_chunk_ids.iter().cloned()),
                        )
                        .collect();
                    // Only prune previously committed chunks for this run that are no longer referenced,
                    // so a freshly written chunk for a newer round can never be deleted by an older save.
                    let mut obsolete_keys = Vec::new();
                    let mut obsolete_paths = Vec::new();
                    for key_entry @ (r, _ep, cid) in st.committed_chunks.keys() {
                        if r == &job.run_id && !keep_all.contains(cid) {
                            obsolete_keys.push(key_entry.clone());
                            obsolete_paths.push(dir.join(format!("{cid}.rc")));
                        }
                    }
                    for k in obsolete_keys {
                        st.committed_chunks.remove(&k);
                    }
                    obsolete_paths
                } else {
                    Vec::new()
                }
            } else {
                Vec::new()
            }
        } else {
            let st = inner.state.lock().unwrap();
            if st.generation != generation {
                break;
            }
            collect_unreferenced_job_chunks(
                &st,
                &job.run_id,
                job.replay_chunks_dir.as_deref(),
                &job.replay_chunk_ids,
            )
        };
        for path in prune_targets {
            remove_file_quiet(&path).await;
        }
    }
}

fn collect_unreferenced_job_chunks(
    st: &UploaderState,
    dropped_run_id: &str,
    dropped_dir: Option<&Path>,
    dropped_chunk_ids: &[String],
) -> Vec<PathBuf> {
    let Some(dir) = dropped_dir else {
        return Vec::new();
    };
    if dropped_chunk_ids.is_empty() {
        return Vec::new();
    }
    let mut keep = std::collections::HashSet::new();
    for (r, _ep, cid) in st.committed_chunks.keys() {
        if r == dropped_run_id {
            keep.insert(cid.as_str());
        }
    }
    if let Some(a) = &st.active {
        if a.run_id == dropped_run_id {
            for cid in &a.replay_chunk_ids {
                keep.insert(cid.as_str());
            }
        }
    }
    for s in st.staged.values() {
        if s.run_id == dropped_run_id {
            for cid in &s.replay_chunk_ids {
                keep.insert(cid.as_str());
            }
        }
    }
    for q in st.queued_by_run.values() {
        if q.run_id == dropped_run_id {
            for cid in &q.replay_chunk_ids {
                keep.insert(cid.as_str());
            }
        }
    }
    dropped_chunk_ids
        .iter()
        .filter(|cid| !keep.contains(cid.as_str()))
        .map(|cid| dir.join(format!("{cid}.rc")))
        .collect()
}

async fn process_resume_job(
    inner: &Arc<UploaderInner>,
    job: &ResumeUploadJob,
) -> Option<Vec<(String, String)>> {
    let wire_path = job.staged_path.with_added_extension("zst");
    let result = execute_resume_upload(inner, job).await;
    remove_file_quiet(&job.staged_path).await;
    remove_file_quiet(&wire_path).await;

    match result {
        Ok(pairs) => {
            tracing::info!(
                lease_id = %job.lease_id,
                run_id = %job.run_id,
                epoch = job.epoch,
                round = job.target_round,
                chunks = pairs.len(),
                "Committed deferred resume upload"
            );
            Some(pairs)
        }
        Err(e) if connection::is_conflict(&e) => {
            tracing::info!(
                lease_id = %job.lease_id,
                run_id = %job.run_id,
                epoch = job.epoch,
                round = job.target_round,
                reason = %e,
                "Discarded stale or superseded resume upload (HTTP 409)"
            );
            None
        }
        Err(e) => {
            tracing::warn!(
                lease_id = %job.lease_id,
                run_id = %job.run_id,
                epoch = job.epoch,
                round = job.target_round,
                error = %e,
                "Background resume upload failed"
            );
            None
        }
    }
}

async fn execute_resume_upload(
    inner: &Arc<UploaderInner>,
    job: &ResumeUploadJob,
) -> Result<Vec<(String, String)>> {
    let wire_path = crate::artifacts::pack(&job.staged_path, ArtifactKind::Resume).await?;
    // Release the uncompressed checkpoint early while uploading the compressed stream.
    remove_file_quiet(&job.staged_path).await;
    crate::cache::upload_wire(
        &job.client,
        &job.hub_url,
        &job.api_token,
        &job.cache_dir,
        &job.node_id,
        &job.lease_id,
        ArtifactKind::Resume,
        &wire_path,
    )
    .await?;
    remove_file_quiet(&wire_path).await;

    for attempt in 0..2usize {
        let mut chunk_wire_shas = Vec::with_capacity(job.replay_chunk_ids.len());
        let mut chunk_pairs = Vec::with_capacity(job.replay_chunk_ids.len());
        for chunk_id in &job.replay_chunk_ids {
            let existing = if attempt == 0 {
                let st = inner.state.lock().unwrap();
                st.committed_chunks
                    .get(&(job.run_id.clone(), job.epoch, chunk_id.clone()))
                    .cloned()
            } else {
                None
            };
            let wire_sha = if let Some(sha) = existing {
                sha
            } else {
                let chunks_dir = job
                    .replay_chunks_dir
                    .as_ref()
                    .ok_or_else(|| anyhow!("Missing replay_chunks_dir for uncommitted chunk {chunk_id}"))?;
                let raw_chunk = chunks_dir.join(format!("{chunk_id}.rc"));
                let wire_chunk = crate::artifacts::pack(&raw_chunk, ArtifactKind::ReplayChunk).await?;
                let upload_res = crate::cache::upload_wire(
                    &job.client,
                    &job.hub_url,
                    &job.api_token,
                    &job.cache_dir,
                    &job.node_id,
                    &job.lease_id,
                    ArtifactKind::ReplayChunk,
                    &wire_chunk,
                )
                .await;
                remove_file_quiet(&wire_chunk).await;
                upload_res?
            };
            chunk_wire_shas.push(wire_sha.clone());
            chunk_pairs.push((chunk_id.clone(), wire_sha));
        }

        match commit_resume(
            &job.client,
            &job.hub_url,
            &job.api_token,
            &job.lease_id,
            &job.node_id,
            chunk_wire_shas,
        )
        .await
        {
            Ok(()) => return Ok(chunk_pairs),
            Err(err)
                if attempt == 0
                    && !job.replay_chunk_ids.is_empty()
                    && (err.to_string().contains("missing_artifact")
                        || err.to_string().contains("invalid_replay_chunks")) =>
            {
                tracing::warn!(
                    run_id = %job.run_id,
                    epoch = job.epoch,
                    error = %err,
                    "Hub rejected cached replay_chunks on commit; invalidating local cache and re-uploading chunks"
                );
                let mut st = inner.state.lock().unwrap();
                st.committed_chunks
                    .retain(|(r, ep, _), _| !(r == &job.run_id && *ep == job.epoch));
            }
            Err(err) => return Err(err),
        }
    }
    unreachable!()
}

async fn commit_resume(
    client: &Client,
    hub_url: &str,
    api_token: &str,
    lease_id: &str,
    node_id: &str,
    replay_chunks: Vec<String>,
) -> Result<()> {
    let url = format!(
        "{}/api/v1/tasks/{lease_id}/resume",
        hub_url.trim_end_matches('/')
    );
    let body = ResumeCommitRequest {
        node_id: node_id.to_owned(),
        replay_chunks,
    };
    connection::retry(|| async {
        let resp = connection::send_checked(
            client.post(&url).bearer_auth(api_token).json(&body),
            true,
        )
        .await?;
        let bytes = resp
            .bytes()
            .await
            .map_err(|e| Failure::Retry(e.without_url().into(), Duration::ZERO))?;
        if !bytes.is_empty() {
            let value: serde_json::Value = serde_json::from_slice(&bytes).map_err(|e| {
                if e.is_eof() {
                    Failure::Retry(e.into(), Duration::ZERO)
                } else {
                    Failure::Stop(e.into())
                }
            })?;
            if value.get("ok").and_then(|v| v.as_bool()) == Some(false) {
                return Err(Failure::Stop(anyhow!(
                    "Hub rejected resume commit for lease {lease_id}: {value}"
                )));
            }
        }
        Ok(())
    })
    .await
}

async fn remove_file_quiet(path: &Path) {
    if let Err(e) = tokio::fs::remove_file(path).await {
        if e.kind() != std::io::ErrorKind::NotFound {
            tracing::warn!(
                error = %e,
                path = %path.display(),
                "Failed to remove temporary resume file"
            );
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicUsize, Ordering};
    use tokio::io::{AsyncReadExt, AsyncWriteExt};
    use tokio::net::TcpListener;
    use tokio::sync::Notify;

    struct MockHubState {
        puts: Mutex<Vec<String>>,
        commits: Mutex<Vec<(String, String)>>,
        active_uploads: AtomicUsize,
        max_concurrent_uploads: AtomicUsize,
        conflict_leases: Mutex<Vec<String>>,
        gate_lease: Mutex<Option<String>>,
        gate_reached: Notify,
        gate_release: Notify,
    }

    async fn spawn_mock_hub(state: Arc<MockHubState>) -> (String, tokio::task::JoinHandle<()>) {
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let base_url = format!("http://{addr}");
        let base_for_server = base_url.clone();
        let handle = tokio::spawn(async move {
            loop {
                let Ok((mut stream, _)) = listener.accept().await else {
                    break;
                };
                let st = Arc::clone(&state);
                let base = base_for_server.clone();
                tokio::spawn(async move {
                    let mut buf = Vec::new();
                    let mut tmp = [0u8; 4096];
                    let header_end;
                    loop {
                        let n = match stream.read(&mut tmp).await {
                            Ok(0) | Err(_) => return,
                            Ok(n) => n,
                        };
                        buf.extend_from_slice(&tmp[..n]);
                        if let Some(pos) = buf.windows(4).position(|w| w == b"\r\n\r\n") {
                            header_end = pos + 4;
                            break;
                        }
                    }
                    let headers_str = String::from_utf8_lossy(&buf[..header_end]).to_string();
                    let mut lines = headers_str.lines();
                    let first_line = lines.next().unwrap_or("");
                    let mut parts = first_line.split_whitespace();
                    let method = parts.next().unwrap_or("");
                    let path = parts.next().unwrap_or("");
                    let content_len: usize = lines
                        .find_map(|l| {
                            let (k, v) = l.split_once(':')?;
                            k.eq_ignore_ascii_case("content-length")
                                .then(|| v.trim().parse().ok())
                                .flatten()
                        })
                        .unwrap_or(0);
                    while buf.len() < header_end + content_len {
                        let n = match stream.read(&mut tmp).await {
                            Ok(0) | Err(_) => return,
                            Ok(n) => n,
                        };
                        buf.extend_from_slice(&tmp[..n]);
                    }
                    let body = &buf[header_end..header_end + content_len];

                    let (status, resp_body) = if method == "POST" && path.ends_with("/uploads") {
                        let lease_id = path.split('/').nth(4).unwrap_or("").to_string();
                        if st.conflict_leases.lock().unwrap().contains(&lease_id)
                            && lease_id.contains("upload409")
                        {
                            (
                                "409 Conflict",
                                r#"{"error":"lease_not_active"}"#.to_string(),
                            )
                        } else {
                            let req: serde_json::Value = serde_json::from_slice(body).unwrap();
                            let size = req["size_bytes"].as_u64().unwrap();
                            let grant = serde_json::json!({
                                "url": format!("{base}/objects/{lease_id}"),
                                "headers": {"Content-Length": size.to_string()},
                                "expires_in": 60
                            });
                            ("200 OK", grant.to_string())
                        }
                    } else if method == "PUT" && path.starts_with("/objects/") {
                        let lease_id = path.trim_start_matches("/objects/").to_string();
                        let cur = st.active_uploads.fetch_add(1, Ordering::SeqCst) + 1;
                        st.max_concurrent_uploads.fetch_max(cur, Ordering::SeqCst);
                        let should_gate = st.gate_lease.lock().unwrap().as_deref() == Some(&lease_id);
                        if should_gate {
                            st.gate_reached.notify_one();
                            st.gate_release.notified().await;
                        }
                        st.puts.lock().unwrap().push(lease_id);
                        st.active_uploads.fetch_sub(1, Ordering::SeqCst);
                        ("200 OK", r#"{"ok":true}"#.to_string())
                    } else if method == "POST" && path.ends_with("/resume") {
                        let lease_id = path.split('/').nth(4).unwrap_or("").to_string();
                        if st.conflict_leases.lock().unwrap().contains(&lease_id) {
                            (
                                "409 Conflict",
                                r#"{"error":"stale_resume_round"}"#.to_string(),
                            )
                        } else {
                            let req: ResumeCommitRequest = serde_json::from_slice(body).unwrap();
                            st.commits.lock().unwrap().push((lease_id, req.node_id));
                            ("200 OK", r#"{"ok":true}"#.to_string())
                        }
                    } else {
                        ("404 Not Found", r#"{"error":"not_found"}"#.to_string())
                    };

                    let resp = format!(
                        "HTTP/1.1 {status}\r\nConnection: close\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{}",
                        resp_body.len(),
                        resp_body
                    );
                    let _ = stream.write_all(resp.as_bytes()).await;
                });
            }
        });
        (base_url, handle)
    }

    fn make_job(
        work_dir: &Path,
        cache_dir: &Path,
        hub_url: &str,
        client: &Client,
        lease_id: &str,
        run_id: &str,
        epoch: i64,
        round: i64,
    ) -> ResumeUploadJob {
        let lease_out = work_dir.join("leases").join(lease_id).join("resume.pt");
        std::fs::create_dir_all(lease_out.parent().unwrap()).unwrap();
        std::fs::write(&lease_out, format!("resume-data-{lease_id}-r{round}")).unwrap();
        let staged = work_dir
            .join(PENDING_RESUMES_DIR)
            .join(format!("{lease_id}_r{round}.pt"));
        std::fs::create_dir_all(staged.parent().unwrap()).unwrap();
        std::fs::rename(&lease_out, &staged).unwrap();
        ResumeUploadJob {
            lease_id: lease_id.to_string(),
            run_id: run_id.to_string(),
            epoch,
            target_round: round,
            staged_path: staged,
            replay_chunks_dir: None,
            replay_chunk_ids: Vec::new(),
            client: client.clone(),
            hub_url: hub_url.to_string(),
            api_token: "tok".to_string(),
            cache_dir: cache_dir.to_path_buf(),
            node_id: "node_1".to_string(),
        }
    }

    #[tokio::test]
    async fn supersedes_queued_same_run_is_single_lane_and_cleans_files() {
        let dir = tempfile::tempdir().unwrap();
        let work_dir = dir.path().join("work");
        let cache_dir = dir.path().join("cache");
        let state = Arc::new(MockHubState {
            puts: Mutex::new(Vec::new()),
            commits: Mutex::new(Vec::new()),
            active_uploads: AtomicUsize::new(0),
            max_concurrent_uploads: AtomicUsize::new(0),
            conflict_leases: Mutex::new(Vec::new()),
            gate_lease: Mutex::new(Some("lease_r1".into())),
            gate_reached: Notify::new(),
            gate_release: Notify::new(),
        });
        let (hub_url, server) = spawn_mock_hub(Arc::clone(&state)).await;
        let client = Client::builder().no_proxy().build().unwrap();
        let uploader = ResumeUploader::new();

        let j1 = make_job(&work_dir, &cache_dir, &hub_url, &client, "lease_r1", "runA", 0, 1);
        let j2 = make_job(&work_dir, &cache_dir, &hub_url, &client, "lease_r8", "runA", 0, 8);
        let j3 = make_job(&work_dir, &cache_dir, &hub_url, &client, "lease_r16", "runA", 0, 16);
        let j2_path = j2.staged_path.clone();

        uploader.enqueue(j1).await;
        // Wait until lease_r1 is actively uploading inside PUT.
        state.gate_reached.notified().await;
        assert!(!uploader.is_session_saved("runA", 0, 1));

        // While lease_r1 is active, enqueue r8 then r16 for the same run: r8 must be superseded & deleted.
        uploader.enqueue(j2).await;
        assert!(j2_path.exists());
        uploader.enqueue(j3).await;
        assert!(!j2_path.exists(), "superseded staged file must be removed immediately");

        // Release lease_r1 and flush the queue.
        state.gate_release.notify_one();
        uploader.flush().await;

        assert_eq!(state.max_concurrent_uploads.load(Ordering::SeqCst), 1);
        assert_eq!(*state.puts.lock().unwrap(), vec!["lease_r1", "lease_r16"]);
        assert_eq!(
            *state.commits.lock().unwrap(),
            vec![
                ("lease_r1".to_string(), "node_1".to_string()),
                ("lease_r16".to_string(), "node_1".to_string()),
            ]
        );
        assert!(uploader.is_session_saved("runA", 0, 16));
        assert!(!uploader.is_session_saved("runA", 0, 1));

        let remaining: Vec<_> = std::fs::read_dir(work_dir.join(PENDING_RESUMES_DIR))
            .unwrap()
            .collect();
        assert!(remaining.is_empty(), "pending_resumes must be empty after flush");
        server.abort();
    }

    #[tokio::test]
    async fn conflict_409_is_discarded_cleanly_without_marking_saved() {
        let dir = tempfile::tempdir().unwrap();
        let work_dir = dir.path().join("work");
        let cache_dir = dir.path().join("cache");
        let state = Arc::new(MockHubState {
            puts: Mutex::new(Vec::new()),
            commits: Mutex::new(Vec::new()),
            active_uploads: AtomicUsize::new(0),
            max_concurrent_uploads: AtomicUsize::new(0),
            conflict_leases: Mutex::new(vec![
                "lease_upload409".into(),
                "lease_commit409".into(),
            ]),
            gate_lease: Mutex::new(None),
            gate_reached: Notify::new(),
            gate_release: Notify::new(),
        });
        let (hub_url, server) = spawn_mock_hub(Arc::clone(&state)).await;
        let client = Client::builder().no_proxy().build().unwrap();
        let uploader = ResumeUploader::new();

        uploader
            .enqueue(make_job(
                &work_dir,
                &cache_dir,
                &hub_url,
                &client,
                "lease_upload409",
                "runB",
                0,
                5,
            ))
            .await;
        uploader.flush().await;
        assert!(!uploader.is_session_saved("runB", 0, 5));

        uploader
            .enqueue(make_job(
                &work_dir,
                &cache_dir,
                &hub_url,
                &client,
                "lease_commit409",
                "runB",
                0,
                6,
            ))
            .await;
        uploader.flush().await;
        assert!(!uploader.is_session_saved("runB", 0, 6));

        // Subsequent normal job on the same uploader still succeeds.
        uploader
            .enqueue(make_job(
                &work_dir,
                &cache_dir,
                &hub_url,
                &client,
                "lease_ok",
                "runB",
                1,
                2,
            ))
            .await;
        uploader.flush().await;
        assert!(uploader.is_session_saved("runB", 1, 2));

        let remaining: Vec<_> = std::fs::read_dir(work_dir.join(PENDING_RESUMES_DIR))
            .unwrap()
            .collect();
        assert!(remaining.is_empty());
        server.abort();
    }

    #[tokio::test]
    async fn stage_resume_file_and_clean_pending_resumes_work() {
        let dir = tempfile::tempdir().unwrap();
        let work_dir = dir.path().join("work");
        let src = work_dir.join("leases/l1/outputs/resume.pt");
        tokio::fs::create_dir_all(src.parent().unwrap()).await.unwrap();
        tokio::fs::write(&src, b"checkpoint bytes").await.unwrap();

        let staged = stage_resume_file(&work_dir, "l1", 12, &src).await.unwrap();
        assert_eq!(staged, work_dir.join("pending_resumes/l1_r12.pt"));
        assert!(!src.exists());
        assert_eq!(tokio::fs::read(&staged).await.unwrap(), b"checkpoint bytes");

        clean_pending_resumes(&work_dir).await;
        assert!(!work_dir.join(PENDING_RESUMES_DIR).exists());
    }

    #[tokio::test]
    async fn abort_cancels_infinite_503_retry_unblocks_flush_and_cleans_all_files() {
        let dir = tempfile::tempdir().unwrap();
        let work_dir = dir.path().join("work");
        let cache_dir = dir.path().join("cache");

        // Server always replies HTTP 503 to /uploads so connection::retry loops forever unless aborted.
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let hub_url = format!("http://{}", listener.local_addr().unwrap());
        let first_503_sent = Arc::new(Notify::new());
        let first_503_clone = Arc::clone(&first_503_sent);
        let server = tokio::spawn(async move {
            let mut notified = false;
            loop {
                let Ok((mut stream, _)) = listener.accept().await else {
                    break;
                };
                let notify = if !notified {
                    notified = true;
                    Some(Arc::clone(&first_503_clone))
                } else {
                    None
                };
                tokio::spawn(async move {
                    let mut buf = [0u8; 4096];
                    let _ = stream.read(&mut buf).await;
                    let resp = "HTTP/1.1 503 Service Unavailable\r\nRetry-After: 60\r\nConnection: close\r\nContent-Length: 0\r\n\r\n";
                    let _ = stream.write_all(resp.as_bytes()).await;
                    if let Some(n) = notify {
                        n.notify_one();
                    }
                });
            }
        });

        let client = Client::builder().no_proxy().build().unwrap();
        let uploader = ResumeUploader::new();

        let active_job = make_job(
            &work_dir,
            &cache_dir,
            &hub_url,
            &client,
            "lease_503_active",
            "run_retry",
            0,
            1,
        );
        let queued_job = make_job(
            &work_dir,
            &cache_dir,
            &hub_url,
            &client,
            "lease_503_queued",
            "run_retry",
            0,
            2,
        );
        let staged_job = make_job(
            &work_dir,
            &cache_dir,
            &hub_url,
            &client,
            "lease_503_staged",
            "run_other",
            0,
            3,
        );
        let active_wire = active_job.staged_path.with_added_extension("zst");

        uploader.enqueue(active_job).await;
        // Wait until the active job has packed its .pt.zst and entered the 503 retry loop.
        first_503_sent.notified().await;
        assert!(active_wire.exists(), "packed .pt.zst should exist during retry");

        // Also place a queued job and a staged job to verify abort cleans every state.
        uploader.enqueue(queued_job).await;
        uploader.stage(staged_job).await;

        // Start a concurrent flush() waiter that would otherwise hang forever in the 503 retry loop.
        let flush_uploader = uploader.clone();
        let flush_task = tokio::spawn(async move {
            flush_uploader.flush().await;
        });
        tokio::task::yield_now().await;
        assert!(!flush_task.is_finished(), "flush must still be waiting before abort");

        tokio::time::timeout(Duration::from_secs(3), uploader.abort())
            .await
            .expect("abort must cancel infinite retry immediately");
        tokio::time::timeout(Duration::from_secs(3), flush_task)
            .await
            .expect("flush must unblock immediately after abort")
            .unwrap();

        assert!(!uploader.is_session_saved("run_retry", 0, 1));
        assert!(!uploader.is_session_saved("run_retry", 0, 2));
        let remaining: Vec<_> = std::fs::read_dir(work_dir.join(PENDING_RESUMES_DIR))
            .unwrap()
            .collect();
        assert!(
            remaining.is_empty(),
            "pending_resumes must have no leftover .pt or .pt.zst files after abort: {remaining:?}"
        );
        server.abort();
    }

    #[tokio::test]
    async fn has_pending_uploads_and_missing_session_reflect_active_and_queued_jobs() {
        let dir = tempfile::tempdir().unwrap();
        let work_dir = dir.path().join("work");
        let cache_dir = dir.path().join("cache");
        let state = Arc::new(MockHubState {
            puts: Mutex::new(Vec::new()),
            commits: Mutex::new(Vec::new()),
            active_uploads: AtomicUsize::new(0),
            max_concurrent_uploads: AtomicUsize::new(0),
            conflict_leases: Mutex::new(Vec::new()),
            gate_lease: Mutex::new(Some("lease_a1".into())),
            gate_reached: Notify::new(),
            gate_release: Notify::new(),
        });
        let (hub_url, server) = spawn_mock_hub(Arc::clone(&state)).await;
        let client = Client::builder().no_proxy().build().unwrap();
        let uploader = ResumeUploader::new();

        let live_a = vec![tengen_protocol::LiveSession {
            run_id: "runA".into(),
            epoch: 0,
            round: 1,
            session_id: "sessA".into(),
        }];
        let live_ab = vec![
            live_a[0].clone(),
            tengen_protocol::LiveSession {
                run_id: "runB".into(),
                epoch: 0,
                round: 2,
                session_id: "sessB".into(),
            },
        ];

        assert!(!uploader.has_pending_uploads());
        assert!(!uploader.has_pending_for_missing_session(&[]));

        // Staged-only jobs are not yet pending uploads.
        let staged_only =
            make_job(&work_dir, &cache_dir, &hub_url, &client, "lease_staged", "runC", 0, 1);
        uploader.stage(staged_only).await;
        assert!(!uploader.has_pending_uploads());
        assert!(!uploader.has_pending_for_missing_session(&[]));

        let j_a = make_job(&work_dir, &cache_dir, &hub_url, &client, "lease_a1", "runA", 0, 1);
        let j_b = make_job(&work_dir, &cache_dir, &hub_url, &client, "lease_b2", "runB", 0, 2);

        uploader.enqueue(j_a).await;
        state.gate_reached.notified().await;
        assert!(uploader.has_pending_uploads());
        assert!(!uploader.has_pending_for_missing_session(&live_a));
        assert!(uploader.has_pending_for_missing_session(&[]));

        // Enqueue a second run while runA is active: live_a alone misses runB, live_ab covers both.
        uploader.enqueue(j_b).await;
        assert!(uploader.has_pending_uploads());
        assert!(uploader.has_pending_for_missing_session(&live_a));
        assert!(!uploader.has_pending_for_missing_session(&live_ab));

        state.gate_release.notify_one();
        uploader.flush().await;
        assert!(!uploader.has_pending_uploads());
        assert!(!uploader.has_pending_for_missing_session(&[]));

        uploader.discard_staged("lease_staged").await;
        server.abort();
    }

    #[tokio::test]
    async fn incremental_replay_chunks_upload_only_new_chunks_and_prune_evicted_local_files() {
        let dir = tempfile::tempdir().unwrap();
        let work_dir = dir.path().join("work");
        let cache_dir = dir.path().join("cache");
        let chunks_dir = work_dir.join("replay_chunks").join("runInc");
        std::fs::create_dir_all(&chunks_dir).unwrap();

        let c1_id = "11".repeat(32);
        let c2_id = "22".repeat(32);
        let c3_id = "33".repeat(32);
        std::fs::write(chunks_dir.join(format!("{c1_id}.rc")), b"chunk-1-rows-0-256k").unwrap();
        std::fs::write(chunks_dir.join(format!("{c2_id}.rc")), b"chunk-2-rows-256k-512k").unwrap();

        let state = Arc::new(MockHubState {
            puts: Mutex::new(Vec::new()),
            commits: Mutex::new(Vec::new()),
            active_uploads: AtomicUsize::new(0),
            max_concurrent_uploads: AtomicUsize::new(0),
            conflict_leases: Mutex::new(Vec::new()),
            gate_lease: Mutex::new(None),
            gate_reached: Notify::new(),
            gate_release: Notify::new(),
        });
        let (hub_url, server) = spawn_mock_hub(Arc::clone(&state)).await;
        let client = Client::builder().no_proxy().build().unwrap();
        let uploader = ResumeUploader::new();

        // Save 1: uploads c1 + c2 + resume = 3 PUTs.
        let mut j1 = make_job(&work_dir, &cache_dir, &hub_url, &client, "lease_inc_1", "runInc", 0, 16);
        j1.replay_chunks_dir = Some(chunks_dir.clone());
        j1.replay_chunk_ids = vec![c1_id.clone(), c2_id.clone()];
        uploader.enqueue(j1).await;
        uploader.flush().await;
        assert_eq!(state.puts.lock().unwrap().len(), 3);
        assert_eq!(
            state.commits.lock().unwrap().as_slice(),
            &[("lease_inc_1".to_string(), "node_1".to_string())]
        );

        // Save 2: reuses c2 (already committed on Hub!), uploads only c3 + resume = 2 additional PUTs (5 total),
        // and prunes evicted local c1.rc.
        std::fs::write(chunks_dir.join(format!("{c3_id}.rc")), b"chunk-3-rows-512k-768k").unwrap();
        let mut j2 = make_job(&work_dir, &cache_dir, &hub_url, &client, "lease_inc_2", "runInc", 0, 32);
        j2.replay_chunks_dir = Some(chunks_dir.clone());
        j2.replay_chunk_ids = vec![c2_id.clone(), c3_id.clone()];
        uploader.enqueue(j2).await;
        uploader.flush().await;

        assert_eq!(
            state.puts.lock().unwrap().len(),
            5,
            "reused chunk c2 must NOT be re-uploaded on save 2"
        );
        assert_eq!(
            state.commits.lock().unwrap().as_slice(),
            &[
                ("lease_inc_1".to_string(), "node_1".to_string()),
                ("lease_inc_2".to_string(), "node_1".to_string()),
            ]
        );
        // Wait briefly for the spawned local cleanup task to remove c1.rc.
        for _ in 0..20 {
            if !chunks_dir.join(format!("{c1_id}.rc")).exists() {
                break;
            }
            tokio::time::sleep(Duration::from_millis(20)).await;
        }
        assert!(!chunks_dir.join(format!("{c1_id}.rc")).exists(), "evicted local chunk must be pruned");
        assert!(chunks_dir.join(format!("{c2_id}.rc")).exists(), "active chunk c2 must stay");
        assert!(chunks_dir.join(format!("{c3_id}.rc")).exists(), "active chunk c3 must stay");
        server.abort();
    }
}
