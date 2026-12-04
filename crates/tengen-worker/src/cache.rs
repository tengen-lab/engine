use anyhow::{anyhow, Context, Result};
use futures_util::StreamExt;
use reqwest::Client;
use sha2::{Digest, Sha256};
use std::path::{Path, PathBuf};
use std::time::Duration;
use tengen_protocol::{ArtifactKind, UploadGrant, UploadRequest};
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

fn cache_blob_path(cache_dir: &Path, sha256: &str) -> PathBuf {
    let clean = sha256.trim().to_ascii_lowercase();
    let prefix = clean.get(0..2).unwrap_or("00");
    cache_dir.join("blobs").join(prefix).join(clean)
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
    let size_limit = expected_size.context("missing artifact size")?;
    let digest = expected_sha256.context("missing artifact SHA-256")?;
    anyhow::ensure!(
        digest.len() == 64 && digest.bytes().all(|b| b.is_ascii_hexdigit()),
        "invalid artifact digest"
    );
    if let Some(parent) = dest_path.parent() {
        tokio::fs::create_dir_all(parent).await?;
    }
    let blob = cache_blob_path(cache_dir, digest);
    if blob.exists() {
        let _cache_clock = crate::telemetry::timer("cache_read");
        let temp =
            tempfile::tempdir_in(dest_path.parent().context("missing task input directory")?)?;
        let input = temp.path().join("wire");
        if tokio::fs::hard_link(&blob, &input).await.is_err() {
            tokio::fs::copy(&blob, &input).await?;
        }
        let (got_sha, size) = sha256_file(&input).await?;
        if got_sha.eq_ignore_ascii_case(digest) {
            if size != size_limit {
                return Err(
                    crate::artifacts::Corrupt("cached size differs from lease".into()).into(),
                );
            }
            tokio::fs::rename(input, dest_path).await?;
            crate::telemetry::bytes("cache_hit_bytes", size);
            crate::telemetry::bytes("download_bytes", 0);
            crate::telemetry::add("download", 0.);
            return Ok((got_sha, size));
        }
        let _ = tokio::fs::remove_file(&blob).await;
    }

    let url = resolve_hub_or_signed_url(hub_url, raw_url);
    let tmp_path = dest_path.with_added_extension("download.partial");
    let result = {
        let _network_clock = crate::telemetry::timer("download");
        connection::retry(|| download_once(client, &url, &tmp_path, size_limit)).await
    };
    let (got_sha, size) = match result {
        Ok(v) => v,
        Err(e) => {
            let _ = tokio::fs::remove_file(&tmp_path).await;
            return Err(e.context(format!("download {}", without_query(&url))));
        }
    };
    if !got_sha.eq_ignore_ascii_case(digest) {
        let _ = tokio::fs::remove_file(&tmp_path).await;
        return Err(ChecksumMismatch {
            expected: digest.to_owned(),
            got: got_sha,
        }
        .into());
    }
    crate::telemetry::bytes("download_bytes", size);
    cache_wire(&tmp_path, &blob).await?;
    tokio::fs::rename(&tmp_path, dest_path).await?;
    Ok((got_sha, size))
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
    .await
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
) -> Result<()> {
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
    let grant_url = format!(
        "{}/api/v1/tasks/{lease_id}/uploads",
        hub_url.trim_end_matches('/')
    );
    let req = UploadRequest {
        node_id: node_id.to_string(),
        kind,
        size_bytes,
        sha256,
    };
    connection::retry(|| upload_once(client, hub_url, api_token, &grant_url, &req, local_path))
        .await?;
    let blob = cache_blob_path(cache_dir, &req.sha256);
    if let Err(error) = cache_wire(local_path, &blob).await {
        tracing::warn!(%error, "Uploaded artifact could not be cached");
    }
    Ok(())
}

async fn upload_once(
    client: &Client,
    hub_url: &str,
    api_token: &str,
    grant_url: &str,
    req: &UploadRequest,
    local_path: &Path,
) -> std::result::Result<(), Failure> {
    let retry = |e: reqwest::Error| Failure::Retry(e.without_url().into(), Duration::ZERO);
    crate::telemetry::retry_stage(Some("upload_grant"));
    let grant_clock = crate::telemetry::timer("upload_grant");
    let grant: UploadGrant =
        connection::json_once(client.post(grant_url).bearer_auth(api_token).json(req)).await?;
    drop(grant_clock);
    crate::telemetry::retry_stage(Some("upload"));
    let _clock = crate::telemetry::timer("upload");
    let file = tokio::fs::File::open(local_path)
        .await
        .map_err(|e| Failure::Stop(e.into()))?;
    let mut put = client
        .put(resolve_hub_or_signed_url(hub_url, &grant.url))
        .timeout(STALL_TIMEOUT + Duration::from_secs(req.size_bytes / MIN_BYTES_PER_SEC))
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
        crate::telemetry::bytes("upload_bytes", req.size_bytes);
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
    let root = cache_dir.join("blobs");
    if !root.is_dir() {
        return Ok(());
    }
    for prefix in std::fs::read_dir(root)? {
        for entry in std::fs::read_dir(prefix?.path())? {
            let entry = entry?;
            let name = entry.file_name();
            let name_str = name.to_string_lossy();
            if name_str.starts_with('.') {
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
        prune_cache(&dir.path().join("missing"), 0).unwrap();
    }

    #[test]
    fn test_signed_query_is_not_reported() {
        assert_eq!(
            without_query("https://h/a/b?X-Amz-Signature=s"),
            "https://h/a/b"
        );
    }
}
