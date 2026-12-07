use anyhow::{anyhow, Context, Result};
use futures_util::StreamExt;
use reqwest::Client;
use sha2::{Digest, Sha256};
use std::path::{Path, PathBuf};
use std::time::Duration;
use tengen_protocol::{ArtifactKind, DeltaBaseHint, UploadGrant, UploadRequest};
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio_util::io::ReaderStream;

use crate::config::resolve_hub_or_signed_url;
use crate::connection::{self, Failure};

/// A transfer fails when no data arrives for this long, or when it is slower than `MIN_BYTES_PER_SEC` overall.
const STALL_TIMEOUT: Duration = Duration::from_secs(60);
const MIN_BYTES_PER_SEC: u64 = 256 * 1024;
const MAX_DOWNLOAD_TIME: Duration = Duration::from_secs(6 * 3600);
/// Downloaded and uploaded files are kept for reuse up to this much disk space.
pub const CACHE_MAX_BYTES: u64 = 20 * 1024 * 1024 * 1024;

/// The stored object is not the file its producer declared; downloading it again cannot help.
#[derive(Debug)]
pub struct ChecksumMismatch {
    expected: String,
    got: String,
}

impl std::fmt::Display for ChecksumMismatch {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "SHA-256 mismatch: expected {}, got {}",
            self.expected, self.got
        )
    }
}

impl std::error::Error for ChecksumMismatch {}

pub async fn sha256_file(path: &Path) -> Result<(String, u64)> {
    let mut file = tokio::fs::File::open(path)
        .await
        .with_context(|| format!("Failed to open {} for hashing", path.display()))?;
    let mut hasher = Sha256::new();
    let mut buf = vec![0u8; 256 * 1024];
    let mut total = 0u64;
    loop {
        let n = file.read(&mut buf).await?;
        if n == 0 {
            break;
        }
        hasher.update(&buf[..n]);
        total += n as u64;
    }
    Ok((hex::encode(hasher.finalize()), total))
}

pub(crate) fn cache_blob_path_for(cache_dir: &Path, sha256: &str, private: bool) -> PathBuf {
    let clean = sha256.trim().to_ascii_lowercase();
    let prefix = clean.get(0..2).unwrap_or("00");
    let root = if private { "private_blobs" } else { "shared_blobs" };
    cache_dir.join(root).join(prefix).join(clean)
}

pub(crate) fn cache_blob_path(cache_dir: &Path, sha256: &str) -> PathBuf {
    cache_blob_path_for(cache_dir, sha256, false)
}

pub(crate) fn cache_lock_path(cache_dir: &Path, sha256: &str) -> PathBuf {
    let clean = sha256.trim().to_ascii_lowercase();
    let prefix = clean.get(0..2).unwrap_or("00");
    cache_dir.join("blobs").join(prefix).join(format!(".{clean}.lock"))
}

pub(crate) fn proxy_lock_path(cache_dir: &Path, sha256: &str) -> PathBuf {
    let clean = sha256.trim().to_ascii_lowercase();
    let prefix = clean.get(0..2).unwrap_or("00");
    cache_dir.join("blobs").join(prefix).join(format!(".{clean}.proxy.lock"))
}

async fn try_serve_from_cache(
    blob: &Path,
    digest: &str,
    size_limit: u64,
    dest_path: &Path,
) -> Result<Option<(String, u64)>> {
    if !blob.exists() {
        return Ok(None);
    }
    let _cache_clock = crate::telemetry::timer("cache_read");
    let temp = tempfile::tempdir_in(dest_path.parent().context("missing task input directory")?)?;
    let input = temp.path().join("wire");
    // The cache is pruned while other tasks run: a blob gone since the check above is a miss.
    if tokio::fs::hard_link(blob, &input).await.is_err() {
        match tokio::fs::copy(blob, &input).await {
            Ok(_) => {}
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(None),
            Err(e) => return Err(e.into()),
        }
    }
    let (got_sha, size) = match sha256_file(&input).await {
        Ok(v) => v,
        Err(e)
            if e.downcast_ref::<std::io::Error>()
                .is_some_and(|io| io.kind() == std::io::ErrorKind::NotFound) =>
        {
            return Ok(None);
        }
        Err(e) => return Err(e),
    };
    if got_sha.eq_ignore_ascii_case(digest) {
        if size != size_limit {
            return Err(crate::artifacts::Corrupt("cached size differs from lease".into()).into());
        }
        tokio::fs::rename(input, dest_path).await?;
        crate::telemetry::bytes("cache_hit_bytes", size);
        crate::telemetry::bytes("download_bytes", 0);
        crate::telemetry::add("download", 0.);
        return Ok(Some((got_sha, size)));
    }
    let _ = tokio::fs::remove_file(blob).await;
    Ok(None)
}

pub(crate) async fn acquire_download_lock(lock_path: PathBuf) -> Result<std::fs::File> {
    acquire_download_lock_until(lock_path, None).await
}

pub(crate) async fn acquire_download_lock_until(
    lock_path: PathBuf,
    deadline: Option<tokio::time::Instant>,
) -> Result<std::fs::File> {
    if let Some(parent) = lock_path.parent() {
        tokio::fs::create_dir_all(parent).await?;
    }
    let file = std::fs::File::options()
        .read(true)
        .write(true)
        .create(true)
        .truncate(false)
        .open(&lock_path)
        .with_context(|| format!("Failed to open cache lock {}", lock_path.display()))?;
    loop {
        match file.try_lock() {
            Ok(()) => return Ok(file),
            Err(std::fs::TryLockError::WouldBlock) => {
                if let Some(dl) = deadline {
                    let now = tokio::time::Instant::now();
                    if now >= dl {
                        return Err(std::io::Error::new(
                            std::io::ErrorKind::TimedOut,
                            format!("Timed out waiting for cache lock {}", lock_path.display()),
                        )
                        .into());
                    }
                    tokio::time::sleep((dl - now).min(Duration::from_millis(25))).await;
                } else {
                    tokio::time::sleep(Duration::from_millis(25)).await;
                }
            }
            Err(std::fs::TryLockError::Error(e)) => {
                return Err(e).with_context(|| {
                    format!("Failed to acquire cache lock {}", lock_path.display())
                });
            }
        }
    }
}

async fn commit_verified_tmp(
    tmp_path: &Path,
    blob: &Path,
    dest_path: &Path,
    from_origin: bool,
    size: u64,
) -> Result<()> {
    crate::telemetry::bytes("download_bytes", if from_origin { size } else { 0 });
    cache_wire(tmp_path, blob).await?;
    tokio::fs::rename(tmp_path, dest_path).await?;
    Ok(())
}

enum OriginRegistrationStep {
    ServedFromCache((String, u64)),
    Owner(crate::p2p::OriginFetchGuard),
}

/// Time a fetch from LAN peers or the blob mirror, or a wait for one, as `p2p`. Only the remote part is timed:
/// committing or hashing the local copy afterwards is `cache_read` or untimed, and the origin download is `download`.
async fn lan<T>(fetch: impl std::future::Future<Output = T>) -> T {
    let _clock = crate::telemetry::timer("p2p");
    fetch.await
}

async fn acquire_or_join_origin(
    peer_node: &crate::p2p::P2pNode,
    blob: &Path,
    digest: &str,
    size_limit: u64,
    dest_path: &Path,
) -> std::result::Result<OriginRegistrationStep, Failure> {
    let stop = |e: anyhow::Error| Failure::Stop(e);
    let wait_budget = Duration::from_secs(
        (size_limit / MIN_BYTES_PER_SEC).saturating_add(60).max(60),
    );
    for _ in 0..3 {
        match peer_node.begin_origin_fetch(digest) {
            crate::p2p::OriginFetchRegistration::Owner(guard) => {
                if let Some(hit) = try_serve_from_cache(blob, digest, size_limit, dest_path)
                    .await
                    .map_err(stop)?
                {
                    guard.complete_ok();
                    return Ok(OriginRegistrationStep::ServedFromCache(hit));
                }
                return Ok(OriginRegistrationStep::Owner(guard));
            }
            crate::p2p::OriginFetchRegistration::Joined(rx) => {
                let _ = lan(crate::p2p::wait_for_origin_fetch(rx, wait_budget)).await;
                if let Some(hit) = try_serve_from_cache(blob, digest, size_limit, dest_path)
                    .await
                    .map_err(stop)?
                {
                    return Ok(OriginRegistrationStep::ServedFromCache(hit));
                }
            }
        }
    }
    Err(Failure::Retry(
        anyhow!("in-flight origin fetch did not populate cache; retrying"),
        Duration::ZERO,
    ))
}

async fn cache_wire(source: &Path, blob: &Path) -> Result<()> {
    let parent = blob.parent().context("missing blob directory")?;
    tokio::fs::create_dir_all(parent).await?;
    match tokio::fs::hard_link(source, blob).await {
        Ok(()) => Ok(()),
        Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => Ok(()),
        Err(_) => {
            let temp = tempfile::NamedTempFile::new_in(parent)?;
            tokio::fs::copy(source, temp.path()).await?;
            match temp.persist_noclobber(blob) {
                Ok(_) => Ok(()),
                Err(e) if e.error.kind() == std::io::ErrorKind::AlreadyExists => Ok(()),
                Err(e) => Err(e.error.into()),
            }
        }
    }
}

pub async fn ensure_downloaded(
    client: &Client,
    hub_url: &str,
    cache_dir: &Path,
    raw_url: &str,
    expected_sha256: Option<&str>,
    expected_size: Option<u64>,
    dest_path: &Path,
) -> Result<(String, u64)> {
    let p2p = crate::p2p::active();
    ensure_downloaded_with_p2p(
        client,
        hub_url,
        cache_dir,
        raw_url,
        expected_sha256,
        expected_size,
        dest_path,
        p2p.as_deref(),
    )
    .await
}

pub async fn ensure_downloaded_private(
    client: &Client,
    hub_url: &str,
    cache_dir: &Path,
    raw_url: &str,
    expected_sha256: Option<&str>,
    expected_size: Option<u64>,
    dest_path: &Path,
) -> Result<(String, u64)> {
    ensure_downloaded_inner(
        client,
        hub_url,
        cache_dir,
        raw_url,
        expected_sha256,
        expected_size,
        dest_path,
        None,
        true,
    )
    .await
}

#[allow(clippy::too_many_arguments)]
pub async fn ensure_downloaded_with_p2p(
    client: &Client,
    hub_url: &str,
    cache_dir: &Path,
    raw_url: &str,
    expected_sha256: Option<&str>,
    expected_size: Option<u64>,
    dest_path: &Path,
    p2p: Option<&crate::p2p::P2pNode>,
) -> Result<(String, u64)> {
    ensure_downloaded_inner(
        client,
        hub_url,
        cache_dir,
        raw_url,
        expected_sha256,
        expected_size,
        dest_path,
        p2p,
        false,
    )
    .await
}

#[allow(clippy::too_many_arguments)]
async fn ensure_downloaded_inner(
    client: &Client,
    hub_url: &str,
    cache_dir: &Path,
    raw_url: &str,
    expected_sha256: Option<&str>,
    expected_size: Option<u64>,
    dest_path: &Path,
    p2p: Option<&crate::p2p::P2pNode>,
    private: bool,
) -> Result<(String, u64)> {
    let size_limit = expected_size.context("missing artifact size")?;
    let digest = expected_sha256.context("missing artifact SHA-256")?;
    anyhow::ensure!(
        digest.len() == 64 && digest.bytes().all(|b| b.is_ascii_hexdigit()),
        "invalid artifact digest"
    );
    if let Some(parent) = dest_path.parent() {
        tokio::fs::create_dir_all(parent).await?;
    }
    let blob = cache_blob_path_for(cache_dir, digest, private);
    if let Some(hit) = try_serve_from_cache(&blob, digest, size_limit, dest_path).await? {
        return Ok(hit);
    }

    // Cross-process singleflight: if two workers share `cache_dir` on the same machine,
    // only one downloads from P2P/R2 while the sibling waits and reuses the cached blob.
    let _lock = {
        // Another task of this machine may be fetching the same blob; the wait is fetch time too.
        let _wait = crate::telemetry::timer("p2p");
        acquire_download_lock(cache_lock_path(cache_dir, digest)).await?
    };
    if let Some(hit) = try_serve_from_cache(&blob, digest, size_limit, dest_path).await? {
        return Ok(hit);
    }

    let tmp_path = dest_path.with_added_extension("download.partial");
    let url = resolve_hub_or_signed_url(hub_url, raw_url);
    connection::retry(|| async {
        let stop = |e: anyhow::Error| Failure::Stop(e);
        if let Some(hit) = try_serve_from_cache(&blob, digest, size_limit, dest_path)
            .await
            .map_err(stop)?
        {
            return Ok(hit);
        }

        let mut origin_guard = None;
        if !private {
            let configured_mirror = crate::p2p::blob_mirror();
            // 1) Fast LAN P2P cached hit (skip UDP broadcast wait when a dedicated mirror is set).
            if let Some(peer_node) = p2p {
                if let Some((got_sha, size)) =
                    lan(peer_node.try_fetch_blob(digest, size_limit, &tmp_path, configured_mirror.is_none())).await
                {
                    commit_verified_tmp(&tmp_path, &blob, dest_path, false, size)
                        .await
                        .map_err(stop)?;
                    return Ok((got_sha, size));
                }
            }
            // 2) Explicit LAN pull-through mirror (--blob-mirror / TENGEN_BLOB_MIRROR).
            if let Some(mirror) = configured_mirror {
                if let Some((got_sha, size)) =
                    lan(crate::p2p::fetch_from_blob_mirror(&mirror, &url, digest, size_limit, &tmp_path)).await
                {
                    commit_verified_tmp(&tmp_path, &blob, dest_path, false, size)
                        .await
                        .map_err(stop)?;
                    return Ok((got_sha, size));
                }
            }
            // 3) P2P adaptive consensus leader-fetch (re-runs on every retry so failed origin routes
            //    immediately re-elect a healthy LAN peer).
            if let Some(peer_node) = p2p {
                if let Some((got_sha, size)) =
                    lan(peer_node.try_leader_fetch_blob(&url, digest, size_limit, &tmp_path)).await
                {
                    commit_verified_tmp(&tmp_path, &blob, dest_path, false, size)
                        .await
                        .map_err(stop)?;
                    return Ok((got_sha, size));
                }
                // 4) Register or join local origin singleflight before hitting R2 directly.
                match acquire_or_join_origin(peer_node, &blob, digest, size_limit, dest_path)
                    .await?
                {
                    OriginRegistrationStep::ServedFromCache(hit) => return Ok(hit),
                    OriginRegistrationStep::Owner(guard) => origin_guard = Some(guard),
                }
            }
        }

        // 5) Direct R2 download (timed per attempt for accurate egress EWMA).
        let started = std::time::Instant::now();
        let res = {
            let _network_clock = crate::telemetry::timer("download");
            download_once(client, &url, &tmp_path, size_limit).await
        };
        let (got_sha, size) = match res {
            Ok(v) => v,
            Err(err) => {
                if !private {
                    if let Some(peer_node) = p2p {
                        peer_node.record_origin_failure();
                    }
                }
                // Dropping `origin_guard` notifies any waiting LAN followers immediately.
                drop(origin_guard);
                let _ = tokio::fs::remove_file(&tmp_path).await;
                return Err(err);
            }
        };
        if !got_sha.eq_ignore_ascii_case(digest) {
            drop(origin_guard);
            let _ = tokio::fs::remove_file(&tmp_path).await;
            return Err(Failure::Stop(
                ChecksumMismatch {
                    expected: digest.to_owned(),
                    got: got_sha,
                }
                .into(),
            ));
        }
        if !private {
            if let Some(peer_node) = p2p {
                peer_node.record_origin_success(size, started.elapsed());
            }
        }
        crate::telemetry::bytes("download_bytes", size);
        cache_wire(&tmp_path, &blob).await.map_err(stop)?;
        if let Some(guard) = origin_guard {
            guard.complete_ok();
        }
        tokio::fs::rename(&tmp_path, dest_path)
            .await
            .map_err(|e| Failure::Stop(e.into()))?;
        Ok((got_sha, size))
    })
    .await
    .map_err(|e| {
        if e.is::<ChecksumMismatch>() || e.is::<crate::artifacts::Corrupt>() {
            e
        } else {
            e.context(format!("download {}", without_query(&url)))
        }
    })
}

async fn download_once(
    client: &Client,
    url: &str,
    tmp_path: &Path,
    limit: u64,
) -> std::result::Result<(String, u64), Failure> {
    let resp = connection::send_file(client.get(url).timeout(MAX_DOWNLOAD_TIME)).await?;
    let mut stream = resp.bytes_stream();
    let stop = |e: std::io::Error| Failure::Stop(e.into());
    let mut file = tokio::fs::File::create(tmp_path).await.map_err(stop)?;
    let mut hasher = Sha256::new();
    let mut total = 0u64;
    while let Some(chunk) = tokio::time::timeout(STALL_TIMEOUT, stream.next())
        .await
        .map_err(|_| Failure::Retry(anyhow!("download stalled"), Duration::ZERO))?
    {
        let bytes = chunk.map_err(|e| Failure::Retry(e.without_url().into(), Duration::ZERO))?;
        total += bytes.len() as u64;
        if total > limit {
            return Err(Failure::Stop(
                crate::artifacts::Corrupt("transfer exceeds declared size".into()).into(),
            ));
        }
        file.write_all(&bytes).await.map_err(stop)?;
        hasher.update(&bytes);
    }
    file.flush().await.map_err(stop)?;
    if total != limit {
        return Err(Failure::Stop(
            crate::artifacts::Corrupt("transfer size mismatch".into()).into(),
        ));
    }
    Ok((hex::encode(hasher.finalize()), total))
}

/// Signed URLs grant access, so their query strings stay out of logs and error reports.
fn without_query(url: &str) -> &str {
    url.split('?').next().unwrap_or(url)
}

/// Declare the finished file to the Hub, then PUT it to the returned link (straight to R2 when the Hub has keys for it).
#[allow(clippy::too_many_arguments)]
pub async fn upload_artifact(
    client: &Client,
    hub_url: &str,
    api_token: &str,
    cache_dir: &Path,
    node_id: &str,
    lease_id: &str,
    kind: ArtifactKind,
    local_path: &Path,
) -> Result<()> {
    if let Ok(m) = local_path.metadata() {
        crate::telemetry::bytes("upload_raw_bytes", m.len());
    }
    let wire = if kind == ArtifactKind::Report {
        anyhow::ensure!(
            local_path.metadata()?.len() <= 20 * 1024 * 1024,
            "report exceeds 20 MB"
        );
        local_path.to_path_buf()
    } else {
        crate::artifacts::pack(local_path, kind).await?
    };
    upload_wire(
        client, hub_url, api_token, cache_dir, node_id, lease_id, kind, &wire,
    )
    .await?;
    Ok(())
}

/// An actor model packed for upload: a lossless delta against the lease's anchor when that anchor is cached and the
/// delta saves >= 10% over the anchor size, else the full model.
pub(crate) struct PackedModel {
    local_path: PathBuf,
    wire: PathBuf,
    delta_base_sha256: Option<String>,
}

pub(crate) async fn pack_actor_model(
    cache_dir: &Path,
    local_path: &Path,
    delta_base: Option<&DeltaBaseHint>,
) -> Result<PackedModel> {
    if let Ok(m) = local_path.metadata() {
        crate::telemetry::bytes("upload_raw_bytes", m.len());
    }
    if let Some(hint) = delta_base {
        let base_blob = cache_blob_path(cache_dir, &hint.sha256);
        if base_blob.is_file() {
            match crate::artifacts::pack_model_delta(local_path, &base_blob, &hint.sha256).await {
                Ok(Some(delta_wire)) => {
                    let delta_size = tokio::fs::metadata(&delta_wire).await.map(|m| m.len()).unwrap_or(u64::MAX);
                    if delta_size.saturating_mul(10) < hint.size_bytes.saturating_mul(9) {
                        return Ok(PackedModel {
                            local_path: local_path.to_path_buf(),
                            wire: delta_wire,
                            delta_base_sha256: Some(hint.sha256.to_ascii_lowercase()),
                        });
                    }
                    tracing::info!(
                        delta_bytes = delta_size,
                        anchor_bytes = hint.size_bytes,
                        "Delta actor_model did not save >=10%; uploading full anchor"
                    );
                    let _ = tokio::fs::remove_file(&delta_wire).await;
                }
                Ok(None) => {
                    tracing::info!("Actor model size changed relative to anchor; uploading full anchor");
                }
                Err(err) => {
                    tracing::warn!(error = %err, "Failed to encode actor_model delta; uploading full anchor");
                }
            }
        }
    }
    let wire = crate::artifacts::pack(local_path, ArtifactKind::ActorModel).await?;
    Ok(PackedModel { local_path: local_path.to_path_buf(), wire, delta_base_sha256: None })
}

impl PackedModel {
    /// Declare the model to the Hub (`/uploads`); a refused delta falls back to the full model. The declared wire
    /// is cached at once, so the next round can use it as its delta base while it is still being uploaded.
    pub async fn declare(
        &self,
        client: &Client,
        hub_url: &str,
        api_token: &str,
        cache_dir: &Path,
        node_id: &str,
        lease_id: &str,
    ) -> Result<RegisteredModel> {
        let declare = |wire: PathBuf, base: Option<String>| {
            declare_actor_model(client, hub_url, api_token, cache_dir, node_id, lease_id, wire, base)
        };
        if self.delta_base_sha256.is_none() {
            return declare(self.wire.clone(), None).await;
        }
        match declare(self.wire.clone(), self.delta_base_sha256.clone()).await {
            Ok(model) => Ok(model),
            Err(err) => {
                tracing::warn!(error = %err, "Delta actor_model declaration failed; falling back to full model upload");
                declare(crate::artifacts::pack(&self.local_path, ArtifactKind::ActorModel).await?, None).await
            }
        }
    }
}

/// An actor model declared to the Hub and not yet uploaded.
pub(crate) struct RegisteredModel {
    request: UploadRequest,
    grant_url: String,
    grant: UploadGrant,
    granted_at: tokio::time::Instant,
    wire: PathBuf,
}

#[allow(clippy::too_many_arguments)]
async fn declare_actor_model(
    client: &Client,
    hub_url: &str,
    api_token: &str,
    cache_dir: &Path,
    node_id: &str,
    lease_id: &str,
    wire: PathBuf,
    delta_base_sha256: Option<String>,
) -> Result<RegisteredModel> {
    let (sha256, size_bytes) = sha256_file(&wire).await?;
    let grant_url = format!("{}/api/v1/tasks/{lease_id}/uploads", hub_url.trim_end_matches('/'));
    let request = UploadRequest { node_id: node_id.to_string(), kind: ArtifactKind::ActorModel, size_bytes, sha256, delta_base_sha256 };
    crate::telemetry::retry_stage(Some("upload_grant"));
    // Timed per attempt: the waits between attempts are added by `connection::retry`.
    let grant: UploadGrant = connection::retry(|| async {
        let _clock = crate::telemetry::timer("upload_grant");
        connection::json_once(client.post(&grant_url).bearer_auth(api_token).json(&request)).await
    })
    .await?;
    crate::telemetry::retry_stage(None);
    if let Err(error) = cache_wire(&wire, &cache_blob_path(cache_dir, &request.sha256)).await {
        tracing::warn!(%error, "Declared actor model could not be cached");
    }
    Ok(RegisteredModel { request, grant_url, grant, granted_at: tokio::time::Instant::now(), wire })
}

impl RegisteredModel {
    /// PUT the declared wire. The link from the declaration is used while it is valid; otherwise, and on every
    /// retry, the Hub is first asked for a new link (`upload_regrant`). `false`: the Hub answered that the model
    /// is already published.
    pub async fn upload(&self, client: &Client, hub_url: &str, api_token: &str) -> Result<bool> {
        let mut declared = Some(&self.grant).filter(|g| self.granted_at.elapsed() < Duration::from_secs(g.expires_in));
        connection::retry(|| {
            let valid = declared.take().cloned();
            async move {
                let grant = match valid {
                    Some(grant) => grant,
                    None => {
                        crate::telemetry::retry_stage(Some("upload_regrant"));
                        let _clock = crate::telemetry::timer("upload_regrant");
                        let renewed = connection::json_once(
                            client.post(&self.grant_url).bearer_auth(api_token).json(&self.request),
                        )
                        .await;
                        match renewed {
                            Err(Failure::Stop(e)) if connection::refused_with(&e, "already_published") => return Ok(false),
                            renewed => renewed?,
                        }
                    }
                };
                put_once(client, hub_url, &grant, self.request.size_bytes, &self.wire).await.map(|()| true)
            }
        })
        .await
    }
}

pub async fn upload_wire(
    client: &Client,
    hub_url: &str,
    api_token: &str,
    cache_dir: &Path,
    node_id: &str,
    lease_id: &str,
    kind: ArtifactKind,
    local_path: &Path,
) -> Result<String> {
    upload_wire_with_delta(
        client, hub_url, api_token, cache_dir, node_id, lease_id, kind, local_path, None,
    )
    .await
}

#[allow(clippy::too_many_arguments)]
pub async fn upload_wire_with_delta(
    client: &Client,
    hub_url: &str,
    api_token: &str,
    cache_dir: &Path,
    node_id: &str,
    lease_id: &str,
    kind: ArtifactKind,
    local_path: &Path,
    delta_base_sha256: Option<&str>,
) -> Result<String> {
    let (sha256, size_bytes) = sha256_file(local_path).await?;
    if kind == ArtifactKind::Shard {
        anyhow::ensure!(
            size_bytes <= crate::artifacts::SHARD_WIRE_LIMIT,
            "shard exceeds 256 MiB"
        );
    }
    if kind == ArtifactKind::Resume {
        anyhow::ensure!(size_bytes <= 4 << 30, "resume exceeds 4 GiB");
    }
    if kind == ArtifactKind::ReplayChunk {
        anyhow::ensure!(size_bytes <= 1 << 30, "replay chunk exceeds 1 GiB");
    }
    let grant_url = format!(
        "{}/api/v1/tasks/{lease_id}/uploads",
        hub_url.trim_end_matches('/')
    );
    let req = UploadRequest {
        node_id: node_id.to_string(),
        kind,
        size_bytes,
        sha256,
        delta_base_sha256: delta_base_sha256.map(|s| s.to_ascii_lowercase()),
    };
    connection::retry(|| upload_once(client, hub_url, api_token, &grant_url, &req, local_path))
        .await?;
    let is_private = matches!(kind, ArtifactKind::Resume | ArtifactKind::ReplayChunk);
    let blob = cache_blob_path_for(cache_dir, &req.sha256, is_private);
    if let Err(error) = cache_wire(local_path, &blob).await {
        tracing::warn!(%error, "Uploaded artifact could not be cached");
    }
    Ok(req.sha256)
}

async fn upload_once(
    client: &Client,
    hub_url: &str,
    api_token: &str,
    grant_url: &str,
    req: &UploadRequest,
    local_path: &Path,
) -> std::result::Result<(), Failure> {
    crate::telemetry::retry_stage(Some("upload_grant"));
    let grant_clock = crate::telemetry::timer("upload_grant");
    let grant: UploadGrant =
        connection::json_once(client.post(grant_url).bearer_auth(api_token).json(req)).await?;
    drop(grant_clock);
    put_once(client, hub_url, &grant, req.size_bytes, local_path).await
}

async fn put_once(
    client: &Client,
    hub_url: &str,
    grant: &UploadGrant,
    size_bytes: u64,
    local_path: &Path,
) -> std::result::Result<(), Failure> {
    let retry = |e: reqwest::Error| Failure::Retry(e.without_url().into(), Duration::ZERO);
    crate::telemetry::retry_stage(Some("upload"));
    let _clock = crate::telemetry::timer("upload");
    let file = tokio::fs::File::open(local_path)
        .await
        .map_err(|e| Failure::Stop(e.into()))?;
    let mut put = client
        .put(resolve_hub_or_signed_url(hub_url, &grant.url))
        .timeout(STALL_TIMEOUT + Duration::from_secs(size_bytes / MIN_BYTES_PER_SEC))
        .body(reqwest::Body::wrap_stream(ReaderStream::with_capacity(
            file,
            256 * 1024,
        )));
    for (name, value) in &grant.headers {
        put = put.header(name, value);
    }
    let resp = put.send().await.map_err(retry)?;
    // 412: the object is already there, i.e. an earlier attempt arrived but its response was lost.
    if resp.status().is_success() || resp.status().as_u16() == 412 {
        crate::telemetry::bytes("upload_bytes", size_bytes);
        crate::telemetry::retry_stage(None);
        return Ok(());
    }
    let status = resp.status();
    let delay = connection::retry_after(&resp);
    let err = anyhow!("Object store refused upload (HTTP {status})");
    Err(if connection::transient(status) {
        Failure::Retry(err, delay)
    } else {
        Failure::Stop(err)
    })
}

/// Delete the oldest cached files until at most `max_bytes` remain.
pub fn prune_cache(cache_dir: &Path, max_bytes: u64) -> std::io::Result<()> {
    let mut blobs = Vec::new();
    for subdir in ["shared_blobs", "private_blobs", "blobs"] {
        let root = cache_dir.join(subdir);
        if !root.is_dir() {
            continue;
        }
        for prefix in std::fs::read_dir(root)? {
            for entry in std::fs::read_dir(prefix?.path())? {
                let entry = entry?;
                let name = entry.file_name();
                let name_str = name.to_string_lossy();
                if name_str.starts_with('.') {
                    if let Some(sha) = name_str
                        .strip_prefix('.')
                        .and_then(|s| s.strip_suffix(".proxy.partial"))
                    {
                        // Hold the proxy lock until the orphaned partial is removed so a concurrent
                        // download cannot acquire the lock and recreate the file before removal.
                        let lock_path = proxy_lock_path(cache_dir, sha);
                        match std::fs::File::options()
                            .read(true)
                            .write(true)
                            .open(&lock_path)
                        {
                            Ok(lock_file) => {
                                if lock_file.try_lock().is_ok() {
                                    let _ = std::fs::remove_file(entry.path());
                                }
                            }
                            Err(e) if e.kind() == std::io::ErrorKind::NotFound => {
                                if let Some(parent) = lock_path.parent() {
                                    let _ = std::fs::create_dir_all(parent);
                                }
                                if let Ok(lock_file) = std::fs::File::options()
                                    .read(true)
                                    .write(true)
                                    .create(true)
                                    .truncate(false)
                                    .open(&lock_path)
                                {
                                    if lock_file.try_lock().is_ok() {
                                        let _ = std::fs::remove_file(entry.path());
                                    }
                                }
                            }
                            Err(_) => {}
                        }
                    }
                    continue;
                }
                let meta = match entry.metadata() {
                    Ok(m) => m,
                    Err(e) if e.kind() == std::io::ErrorKind::NotFound => continue,
                    Err(e) => return Err(e),
                };
                blobs.push((meta.modified()?, meta.len(), entry.path()));
            }
        }
    }
    blobs.sort_by(|a, b| b.0.cmp(&a.0));
    let mut kept = 0u64;
    for (_, len, path) in blobs {
        kept += len;
        if kept > max_bytes {
            match std::fs::remove_file(path) {
                Ok(()) => {}
                Err(e) if e.kind() == std::io::ErrorKind::NotFound => {}
                Err(e) => return Err(e),
            }
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::sync::Arc;
    use tokio::io::{AsyncReadExt, AsyncWriteExt};
    use tokio::net::TcpListener;

    #[tokio::test]
    async fn concurrent_shared_cache_downloads_fetch_origin_only_once() {
        let payload = b"shared-cache-singleflight-model-blob-data".to_vec();
        let digest = hex::encode(Sha256::digest(&payload));
        let hits = Arc::new(AtomicUsize::new(0));
        let hits_srv = Arc::clone(&hits);
        let payload_srv = payload.clone();

        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let port = listener.local_addr().unwrap().port();
        let server = tokio::spawn(async move {
            loop {
                let Ok((mut sock, _)) = listener.accept().await else {
                    break;
                };
                let hits = Arc::clone(&hits_srv);
                let body = payload_srv.clone();
                tokio::spawn(async move {
                    let mut buf = [0u8; 1024];
                    let _ = sock.read(&mut buf).await;
                    hits.fetch_add(1, Ordering::SeqCst);
                    tokio::time::sleep(Duration::from_millis(80)).await;
                    let hdr = format!(
                        "HTTP/1.1 200 OK\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
                        body.len()
                    );
                    let _ = sock.write_all(hdr.as_bytes()).await;
                    let _ = sock.write_all(&body).await;
                });
            }
        });

        let dir = tempfile::tempdir().unwrap();
        let cache_dir = dir.path().join("shared_cache");
        let client = Client::builder().no_proxy().build().unwrap();
        let hub = format!("http://127.0.0.1:{port}");
        let dst1 = dir.path().join("w1/model.zst");
        let dst2 = dir.path().join("w2/model.zst");

        let (r1, r2) = tokio::join!(
            ensure_downloaded_with_p2p(
                &client,
                &hub,
                &cache_dir,
                "/model.zst",
                Some(&digest),
                Some(payload.len() as u64),
                &dst1,
                None,
            ),
            ensure_downloaded_with_p2p(
                &client,
                &hub,
                &cache_dir,
                "/model.zst",
                Some(&digest),
                Some(payload.len() as u64),
                &dst2,
                None,
            ),
        );
        r1.unwrap();
        r2.unwrap();
        assert_eq!(std::fs::read(&dst1).unwrap(), payload);
        assert_eq!(std::fs::read(&dst2).unwrap(), payload);
        assert_eq!(
            hits.load(Ordering::SeqCst),
            1,
            "shared cache lock must coalesce concurrent downloads to 1 origin request"
        );
        server.abort();
    }

    #[tokio::test]
    async fn p2p_hit_bypasses_origin_and_populates_local_cache() {
        let peer_cache = tempfile::tempdir().unwrap();
        let local_dir = tempfile::tempdir().unwrap();
        let local_cache = local_dir.path().join("cache");
        let payload = b"bf16-model-served-over-lan-p2p".to_vec();
        let digest = hex::encode(Sha256::digest(&payload));
        let peer_blob = cache_blob_path(peer_cache.path(), &digest);
        std::fs::create_dir_all(peer_blob.parent().unwrap()).unwrap();
        std::fs::write(&peer_blob, &payload).unwrap();

        let peer = crate::p2p::P2pNode::start(
            peer_cache.path().to_path_buf(),
            crate::p2p::P2pOptions {
                enabled: true,
                listen_port: 0,
                advertise_addrs: vec![],
                static_peers: vec![],
                udp_discovery_port: 0,
                fetch_allow_hosts: vec![],
            },
        )
        .await
        .unwrap();
        let local_p2p = crate::p2p::P2pNode::start(
            local_cache.clone(),
            crate::p2p::P2pOptions {
                enabled: true,
                listen_port: 0,
                advertise_addrs: vec![],
                static_peers: vec![format!("127.0.0.1:{}", peer.http_port())],
                udp_discovery_port: 0,
                fetch_allow_hosts: vec![],
            },
        )
        .await
        .unwrap();

        let client = Client::builder().no_proxy().build().unwrap();
        let dst = local_dir.path().join("model.zst");
        // Point origin at an unreachable port; download MUST succeed purely via LAN P2P.
        let (got_sha, got_size) = ensure_downloaded_with_p2p(
            &client,
            "http://127.0.0.1:1",
            &local_cache,
            "/unreachable",
            Some(&digest),
            Some(payload.len() as u64),
            &dst,
            Some(&local_p2p),
        )
        .await
        .unwrap();
        assert_eq!(got_sha, digest);
        assert_eq!(got_size, payload.len() as u64);
        assert_eq!(std::fs::read(&dst).unwrap(), payload);
        assert!(cache_blob_path(&local_cache, &digest).is_file());

        local_p2p.shutdown();
        peer.shutdown();
    }

    #[tokio::test]
    async fn three_cold_lan_peers_elect_one_leader_and_hit_origin_once() {
        let payload = vec![0x7Cu8; 96 * 1024];
        let digest = hex::encode(Sha256::digest(&payload));
        let hits = Arc::new(AtomicUsize::new(0));
        let hits_srv = Arc::clone(&hits);
        let payload_srv = payload.clone();

        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let port = listener.local_addr().unwrap().port();
        let server = tokio::spawn(async move {
            loop {
                let Ok((mut sock, _)) = listener.accept().await else {
                    break;
                };
                let hits = Arc::clone(&hits_srv);
                let body = payload_srv.clone();
                tokio::spawn(async move {
                    let mut buf = [0u8; 1024];
                    let _ = sock.read(&mut buf).await;
                    hits.fetch_add(1, Ordering::SeqCst);
                    tokio::time::sleep(Duration::from_millis(80)).await;
                    let hdr = format!(
                        "HTTP/1.1 200 OK\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
                        body.len()
                    );
                    let _ = sock.write_all(hdr.as_bytes()).await;
                    let _ = sock.write_all(&body).await;
                });
            }
        });

        let origin = format!("http://127.0.0.1:{port}");
        let allow = vec![origin.clone()];
        let dirs = [
            tempfile::tempdir().unwrap(),
            tempfile::tempdir().unwrap(),
            tempfile::tempdir().unwrap(),
        ];

        let mut nodes = Vec::new();
        for d in &dirs {
            let n = crate::p2p::P2pNode::start(
                d.path().join("cache"),
                crate::p2p::P2pOptions {
                    enabled: true,
                    listen_port: 0,
                    advertise_addrs: vec![],
                    static_peers: vec![],
                    udp_discovery_port: 0,
                    fetch_allow_hosts: allow.clone(),
                },
            )
            .await
            .unwrap();
            n.configure_account_scope("https://tengen.atoma.one", "acct_consensus");
            nodes.push(n);
        }

        // Wire full mesh via Hub account_peers (exact production path).
        let mesh: Vec<tengen_protocol::AccountPeer> = nodes
            .iter()
            .enumerate()
            .map(|(i, n)| tengen_protocol::AccountPeer {
                node_id: format!("node_{i}"),
                node_name: format!("peer-{i}"),
                addrs: vec![format!("127.0.0.1:{}", n.http_port())],
            })
            .collect();
        for n in &nodes {
            n.update_hub_peers(&mesh);
        }

        let client = Client::builder().no_proxy().build().unwrap();
        let cache0 = dirs[0].path().join("cache");
        let cache1 = dirs[1].path().join("cache");
        let cache2 = dirs[2].path().join("cache");
        let dst0 = dirs[0].path().join("out.zst");
        let dst1 = dirs[1].path().join("out.zst");
        let dst2 = dirs[2].path().join("out.zst");

        let (r0, r1, r2) = tokio::join!(
            ensure_downloaded_with_p2p(
                &client,
                &origin,
                &cache0,
                "/r2000.zst",
                Some(&digest),
                Some(payload.len() as u64),
                &dst0,
                Some(&nodes[0]),
            ),
            ensure_downloaded_with_p2p(
                &client,
                &origin,
                &cache1,
                "/r2000.zst",
                Some(&digest),
                Some(payload.len() as u64),
                &dst1,
                Some(&nodes[1]),
            ),
            ensure_downloaded_with_p2p(
                &client,
                &origin,
                &cache2,
                "/r2000.zst",
                Some(&digest),
                Some(payload.len() as u64),
                &dst2,
                Some(&nodes[2]),
            ),
        );
        r0.unwrap();
        r1.unwrap();
        r2.unwrap();
        assert_eq!(std::fs::read(&dst0).unwrap(), payload);
        assert_eq!(std::fs::read(&dst1).unwrap(), payload);
        assert_eq!(std::fs::read(&dst2).unwrap(), payload);
        assert_eq!(
            hits.load(Ordering::SeqCst),
            1,
            "3 cold LAN peers must elect 1 consensus leader and fetch origin exactly once"
        );

        for n in &nodes {
            n.shutdown();
        }
        server.abort();
    }

    #[tokio::test]
    async fn locally_produced_artifact_is_verified_without_a_download() {
        let dir = tempfile::tempdir().unwrap();
        let source = dir.path().join("produced");
        tokio::fs::write(&source, b"local shard bytes")
            .await
            .unwrap();
        let (digest, size) = sha256_file(&source).await.unwrap();
        cache_wire(&source, &cache_blob_path(dir.path(), &digest))
            .await
            .unwrap();
        tokio::fs::remove_file(source).await.unwrap();
        let dest = dir.path().join("input");
        let m = crate::telemetry::new(None);
        let result = crate::telemetry::TASK
            .scope(
                m.clone(),
                ensure_downloaded(
                    &Client::new(),
                    "http://127.0.0.1:1",
                    dir.path(),
                    "/never-requested",
                    Some(&digest),
                    Some(size),
                    &dest,
                ),
            )
            .await
            .unwrap();
        assert_eq!(result, (digest, size));
        assert_eq!(tokio::fs::read(dest).await.unwrap(), b"local shard bytes");
        let measurement = crate::telemetry::snapshot(&m);
        assert_eq!(measurement["cache_hit_bytes"], size);
        assert!(measurement["cache_read"].as_f64().unwrap() > 0.);
        assert_eq!(measurement["download"], 0.);
        assert_eq!(measurement["download_bytes"], 0);
    }

    #[tokio::test]
    async fn an_actor_model_is_declared_as_a_delta_only_when_its_cached_anchor_pays() {
        use crate::mock_hub::{cached_anchor, grant_uploads, weights_pair, MockHub, Reply};
        let server = MockHub::start(|r| grant_uploads(r).unwrap_or_else(|| Reply::status(404))).await;
        let dir = tempfile::tempdir().unwrap();
        let cache_dir = dir.path().join("cache");
        let (base, next) = weights_pair(7);
        let hint = cached_anchor(dir.path(), &cache_dir, &base);
        let actor = dir.path().join("actor.safetensors");
        std::fs::write(&actor, &next).unwrap();
        let client = Client::builder().no_proxy().build().unwrap();
        let upload = |lease: &'static str, hint: Option<DeltaBaseHint>| {
            let (client, url, cache_dir, actor) = (client.clone(), server.url.clone(), cache_dir.clone(), actor.clone());
            async move {
                let packed = pack_actor_model(&cache_dir, &actor, hint.as_ref()).await.unwrap();
                let model = packed.declare(&client, &url, "tok", &cache_dir, "n", lease).await.unwrap();
                // Cached once declared, before it is uploaded: the next round's delta base.
                assert!(cache_blob_path(&cache_dir, &model.request.sha256).is_file(), "{lease}");
                assert!(model.upload(&client, &url, "tok").await.unwrap());
            }
        };
        upload("full", None).await;
        upload("delta", Some(hint.clone())).await;
        let missing = DeltaBaseHint { sha256: "ab".repeat(32), ..hint.clone() };
        upload("missing", Some(missing)).await; // anchor not cached
        let (unrelated, _) = weights_pair(99);
        std::fs::write(&actor, &unrelated).unwrap();
        upload("unrelated", Some(hint.clone())).await; // delta saves < 10%
        let declared = |lease: &str| server.calls(&format!("/{lease}/uploads"))[0].json()["delta_base_sha256"].clone();
        assert_eq!(declared("delta"), serde_json::json!(hint.sha256));
        for lease in ["full", "missing", "unrelated"] {
            assert!(declared(lease).is_null(), "{lease}");
        }
    }

    #[test]
    fn test_prune_cache_drops_oldest_first() {
        let dir = tempfile::tempdir().unwrap();
        let blobs = dir.path().join("blobs");
        for (i, name) in ["aa1", "bb2", "cc3"].iter().enumerate() {
            let p = blobs.join(&name[..2]).join(name);
            std::fs::create_dir_all(p.parent().unwrap()).unwrap();
            std::fs::write(&p, vec![0u8; 10]).unwrap();
            let t = std::time::UNIX_EPOCH + Duration::from_secs(1000 + i as u64);
            std::fs::File::options()
                .write(true)
                .open(&p)
                .unwrap()
                .set_modified(t)
                .unwrap();
        }
        prune_cache(dir.path(), 20).unwrap();
        assert!(!blobs.join("aa/aa1").exists());
        assert!(blobs.join("bb/bb2").exists() && blobs.join("cc/cc3").exists());
        // Hidden in-progress proxy partial files are preserved while locked and reclaimed once unlocked.
        let shared = dir.path().join("shared_blobs/aa");
        std::fs::create_dir_all(&shared).unwrap();
        let sha = "aa".repeat(32);
        let partial = shared.join(format!(".{sha}.proxy.partial"));
        std::fs::write(&partial, vec![0u8; 64]).unwrap();
        let lock_path = proxy_lock_path(dir.path(), &sha);
        std::fs::create_dir_all(lock_path.parent().unwrap()).unwrap();
        let held_lock = std::fs::File::options()
            .read(true)
            .write(true)
            .create(true)
            .truncate(false)
            .open(&lock_path)
            .unwrap();
        held_lock.lock().unwrap();
        prune_cache(dir.path(), 0).unwrap();
        assert!(partial.exists(), "actively locked proxy partial must be preserved");
        drop(held_lock);
        prune_cache(dir.path(), 0).unwrap();
        assert!(!partial.exists(), "orphaned unlocked proxy partial must be reclaimed");
        prune_cache(&dir.path().join("missing"), 0).unwrap();
    }

    #[tokio::test]
    async fn acquire_download_lock_until_times_out_promptly_without_blocking() {
        let dir = tempfile::tempdir().unwrap();
        let lock_path = dir.path().join("test.lock");
        let held = acquire_download_lock(lock_path.clone()).await.unwrap();
        let started = std::time::Instant::now();
        let deadline = tokio::time::Instant::now() + Duration::from_millis(60);
        let res = acquire_download_lock_until(lock_path, Some(deadline)).await;
        assert!(res.is_err());
        assert!(
            started.elapsed() < Duration::from_millis(250),
            "lock timeout should return promptly without waiting for holder"
        );
        drop(held);
    }

    #[tokio::test]
    async fn origin_retry_reelects_healthy_lan_leader_after_503() {
        let payload = vec![0x42u8; 80 * 1024];
        let digest = hex::encode(Sha256::digest(&payload));

        // Origin returns 503 on first request (simulating broken local route on node_a),
        // then 200 on second request (when healthy peer_b fetches as re-elected leader).
        let req_count = Arc::new(AtomicUsize::new(0));
        let req_count_srv = Arc::clone(&req_count);
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let port = listener.local_addr().unwrap().port();
        let payload_srv = payload.clone();
        let server = tokio::spawn(async move {
            while let Ok((mut sock, _)) = listener.accept().await {
                let n = req_count_srv.fetch_add(1, Ordering::SeqCst) + 1;
                let mut buf = [0u8; 512];
                let _ = sock.read(&mut buf).await;
                if n == 1 {
                    let _ = sock
                        .write_all(b"HTTP/1.1 503 Service Unavailable\r\nContent-Length: 0\r\nRetry-After: 0\r\nConnection: close\r\n\r\n")
                        .await;
                } else {
                    let hdr = format!(
                        "HTTP/1.1 200 OK\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
                        payload_srv.len()
                    );
                    let _ = sock.write_all(hdr.as_bytes()).await;
                    let _ = sock.write_all(&payload_srv).await;
                }
            }
        });

        let origin = format!("http://127.0.0.1:{port}");
        let allow = vec![origin.clone()];
        let dir_a = tempfile::tempdir().unwrap();
        let dir_b = tempfile::tempdir().unwrap();
        let cache_a = dir_a.path().join("cache");
        let cache_b = dir_b.path().join("cache");

        let node_b = crate::p2p::P2pNode::start(
            cache_b.clone(),
            crate::p2p::P2pOptions {
                enabled: true,
                listen_port: 0,
                advertise_addrs: vec![],
                static_peers: vec![],
                udp_discovery_port: 0,
                fetch_allow_hosts: allow.clone(),
            },
        )
        .await
        .unwrap();
        node_b.configure_account_scope("https://tengen.atoma.one", "acct_failover");
        // Seed node_b as slower healthy peer so node_a elects ITSELF first.
        node_b.record_origin_success(500 * 1024, Duration::from_secs(1));

        let node_a = crate::p2p::P2pNode::start(
            cache_a.clone(),
            crate::p2p::P2pOptions {
                enabled: true,
                listen_port: 0,
                advertise_addrs: vec![],
                static_peers: vec![format!("127.0.0.1:{}", node_b.http_port())],
                udp_discovery_port: 0,
                fetch_allow_hosts: allow,
            },
        )
        .await
        .unwrap();
        node_a.configure_account_scope("https://tengen.atoma.one", "acct_failover");
        // Seed node_a as faster so attempt 1 elects self -> hits 503 -> degrades -> attempt 2 re-elects node_b!
        node_a.record_origin_success(10 * 1024 * 1024, Duration::from_secs(1));

        let client = Client::builder().no_proxy().build().unwrap();
        let dst = dir_a.path().join("failover.zst");
        let (got_sha, got_size) = ensure_downloaded_with_p2p(
            &client,
            &origin,
            &cache_a,
            "/model.zst",
            Some(&digest),
            Some(payload.len() as u64),
            &dst,
            Some(&node_a),
        )
        .await
        .unwrap();
        assert_eq!(got_sha, digest);
        assert_eq!(got_size, payload.len() as u64);
        assert_eq!(std::fs::read(&dst).unwrap(), payload);
        // Proof that node_b (not node_a) fetched on retry: node_b now has the blob cached!
        assert!(cache_blob_path(&cache_b, &digest).is_file());
        assert_eq!(req_count.load(Ordering::SeqCst), 2);

        node_a.shutdown();
        node_b.shutdown();
        server.abort();
    }

    #[tokio::test]
    async fn origin_retry_picks_up_blob_cached_by_lan_peer_after_first_503() {
        let payload = b"recovered-from-healthy-lan-peer-after-503".to_vec();
        let digest = hex::encode(Sha256::digest(&payload));

        let peer_dir = tempfile::tempdir().unwrap();
        let local_dir = tempfile::tempdir().unwrap();
        let peer_cache = peer_dir.path().join("cache");
        let local_cache = local_dir.path().join("cache");

        let peer = crate::p2p::P2pNode::start(
            peer_cache.clone(),
            crate::p2p::P2pOptions {
                enabled: true,
                listen_port: 0,
                advertise_addrs: vec![],
                static_peers: vec![],
                udp_discovery_port: 0,
                fetch_allow_hosts: vec![],
            },
        )
        .await
        .unwrap();
        let local_p2p = crate::p2p::P2pNode::start(
            local_cache.clone(),
            crate::p2p::P2pOptions {
                enabled: true,
                listen_port: 0,
                advertise_addrs: vec![],
                static_peers: vec![format!("127.0.0.1:{}", peer.http_port())],
                udp_discovery_port: 0,
                fetch_allow_hosts: vec![],
            },
        )
        .await
        .unwrap();

        // Mock origin returns 503 and after the first attempt simulates the healthy LAN peer
        // finishing the download and caching the blob.
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let port = listener.local_addr().unwrap().port();
        let peer_blob = cache_blob_path(&peer_cache, &digest);
        let payload_srv = payload.clone();
        let server = tokio::spawn(async move {
            let mut count = 0usize;
            while let Ok((mut sock, _)) = listener.accept().await {
                count += 1;
                let mut buf = [0u8; 512];
                let _ = sock.read(&mut buf).await;
                let _ = sock
                    .write_all(b"HTTP/1.1 503 Service Unavailable\r\nContent-Length: 0\r\nRetry-After: 0\r\nConnection: close\r\n\r\n")
                    .await;
                if count == 1 {
                    std::fs::create_dir_all(peer_blob.parent().unwrap()).unwrap();
                    std::fs::write(&peer_blob, &payload_srv).unwrap();
                }
            }
        });

        let client = Client::builder().no_proxy().build().unwrap();
        let dst = local_dir.path().join("recovered.zst");
        let (got_sha, got_size) = ensure_downloaded_with_p2p(
            &client,
            &format!("http://127.0.0.1:{port}"),
            &local_cache,
            "/model.zst",
            Some(&digest),
            Some(payload.len() as u64),
            &dst,
            Some(&local_p2p),
        )
        .await
        .unwrap();
        assert_eq!(got_sha, digest);
        assert_eq!(got_size, payload.len() as u64);
        assert_eq!(std::fs::read(&dst).unwrap(), payload);

        local_p2p.shutdown();
        peer.shutdown();
        server.abort();
    }

    #[test]
    fn test_signed_query_is_not_reported() {
        assert_eq!(
            without_query("https://h/a/b?X-Amz-Signature=s"),
            "https://h/a/b"
        );
    }
}
