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
        write!(f, "SHA-256 mismatch: expected {}, got {}", self.expected, self.got)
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
    anyhow::ensure!(digest.len() == 64 && digest.bytes().all(|b| b.is_ascii_hexdigit()), "invalid artifact digest");
    if let Some(parent) = dest_path.parent() {
        tokio::fs::create_dir_all(parent).await?;
    }
    if let Some(expected) = expected_sha256.filter(|s| !s.trim().is_empty()) {
        let blob = cache_blob_path(cache_dir, expected);
        if blob.exists() {
            let (got_sha, size) = sha256_file(&blob).await?;
            if got_sha.eq_ignore_ascii_case(expected.trim()) {
                if size != size_limit {
                    return Err(crate::artifacts::Corrupt("cached size differs from lease".into()).into());
                }
                tokio::fs::copy(&blob, dest_path).await?;
                return Ok((got_sha, size));
            }
            let _ = tokio::fs::remove_file(&blob).await;
        }
    }

    let url = resolve_hub_or_signed_url(hub_url, raw_url);
    let mut last_err = None;
    for attempt in 0..3 {
        let tmp_path = dest_path.with_extension(format!("dl.{attempt}.tmp"));
        match download_once(client, &url, &tmp_path, size_limit).await {
            Ok((got_sha, size)) => {
                if let Some(expected) = expected_sha256.filter(|s| !s.trim().is_empty()) {
                    if !got_sha.eq_ignore_ascii_case(expected.trim()) {
                        let _ = tokio::fs::remove_file(&tmp_path).await;
                        return Err(ChecksumMismatch {
                            expected: expected.trim().to_string(),
                            got: got_sha,
                        }
                        .into());
                    }
                }
                let blob = cache_blob_path(cache_dir, &got_sha);
                if let Some(p) = blob.parent() {
                    tokio::fs::create_dir_all(p).await?;
                }
                match tokio::fs::hard_link(&tmp_path,&blob).await {
                    Ok(_) => {},
                    Err(e) if e.kind()==std::io::ErrorKind::AlreadyExists => {},
                    Err(_) => {
                        let temp = tempfile::NamedTempFile::new_in(blob.parent().unwrap())?;
                        tokio::fs::copy(&tmp_path,temp.path()).await?;
                        match temp.persist_noclobber(&blob) {
                            Ok(_) => {},
                            Err(e) if e.error.kind()==std::io::ErrorKind::AlreadyExists => {},
                            Err(e) => return Err(e.error.into()),
                        }
                    },
                }
                tokio::fs::rename(&tmp_path, dest_path).await?;
                return Ok((got_sha, size));
            }
            Err(err) => {
                let _ = tokio::fs::remove_file(&tmp_path).await;
                if err.is::<crate::artifacts::Corrupt>() { return Err(err); }
                last_err = Some(err);
                tokio::time::sleep(std::time::Duration::from_millis(500 * (1 << attempt))).await;
            }
        }
    }
    Err(last_err.unwrap_or_else(|| anyhow!("Download failed for {}", without_query(&url))))
}

async fn download_once(client: &Client, url: &str, tmp_path: &Path, limit: u64) -> Result<(String, u64)> {
    let resp = client
        .get(url)
        .timeout(MAX_DOWNLOAD_TIME)
        .send()
        .await
        .and_then(|r| r.error_for_status())
        .map_err(|e| e.without_url())?;
    let mut stream = resp.bytes_stream();
    let mut file = tokio::fs::File::create(tmp_path).await?;
    let mut hasher = Sha256::new();
    let mut total = 0u64;
    while let Some(chunk) = tokio::time::timeout(STALL_TIMEOUT, stream.next())
        .await
        .context("Download stalled")?
    {
        let bytes = chunk.map_err(|e| e.without_url())?;
        if total+bytes.len() as u64 > limit {return Err(crate::artifacts::Corrupt("transfer exceeds declared size".into()).into());}
        file.write_all(&bytes).await?;
        hasher.update(&bytes);
        total += bytes.len() as u64;
    }
    file.flush().await?;
    if total != limit { return Err(crate::artifacts::Corrupt("transfer size mismatch".into()).into()); }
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
    let wire = if kind == ArtifactKind::Report {
        anyhow::ensure!(local_path.metadata()?.len() <= 20*1024*1024, "report exceeds 20 MB");
        local_path.to_path_buf()
    } else {
        crate::artifacts::pack(local_path, kind).await?
    };
    upload_wire(client,hub_url,api_token,cache_dir,node_id,lease_id,kind,&wire).await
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
    let grant_url = format!("{}/api/v1/tasks/{lease_id}/uploads", hub_url.trim_end_matches('/'));
    let req = UploadRequest {
        node_id: node_id.to_string(),
        kind,
        size_bytes,
        sha256,
    };
    let mut last_err = None;
    for attempt in 0..3 {
        // Links are short-lived, so every attempt asks for a new one.
        match upload_once(client, hub_url, api_token, &grant_url, &req, local_path).await {
            Ok(()) => {
                // The next task often needs this file again (a learner resumes from its own checkpoint).
                let blob = cache_blob_path(cache_dir, &req.sha256);
                if let Some(p) = blob.parent() {
                    let _ = tokio::fs::create_dir_all(p).await;
                }
                let _ = tokio::fs::hard_link(local_path, &blob).await;
                return Ok(());
            }
            Err(UploadError::Refused(err)) => return Err(err),
            Err(UploadError::Retry(err)) => last_err = Some(err),
        }
        tokio::time::sleep(Duration::from_secs(2 << attempt)).await;
    }
    Err(last_err.unwrap_or_else(|| anyhow!("Upload failed")).context(format!("Uploading {kind:?}")))
}

enum UploadError {
    /// The Hub will not accept this file however often it is sent (too large, over quota, lease gone).
    Refused(anyhow::Error),
    Retry(anyhow::Error),
}

async fn upload_once(
    client: &Client,
    hub_url: &str,
    api_token: &str,
    grant_url: &str,
    req: &UploadRequest,
    local_path: &Path,
) -> std::result::Result<(), UploadError> {
    let retry = |e: reqwest::Error| UploadError::Retry(e.without_url().into());
    let resp = client
        .post(grant_url)
        .bearer_auth(api_token)
        .json(req)
        .send()
        .await
        .map_err(retry)?;
    let status = resp.status();
    if !status.is_success() {
        let err = anyhow!(
            "Hub refused to accept {:?} ({} bytes): HTTP {status}: {}",
            req.kind,
            req.size_bytes,
            resp.text().await.unwrap_or_default()
        );
        return Err(if status.is_client_error() { UploadError::Refused(err) } else { UploadError::Retry(err) });
    }
    let grant: UploadGrant = resp.json().await.map_err(retry)?;

    let file = tokio::fs::File::open(local_path)
        .await
        .map_err(|e| UploadError::Refused(e.into()))?;
    let mut put = client
        .put(resolve_hub_or_signed_url(hub_url, &grant.url))
        .timeout(STALL_TIMEOUT + Duration::from_secs(req.size_bytes / MIN_BYTES_PER_SEC))
        .body(reqwest::Body::wrap_stream(ReaderStream::with_capacity(file, 256 * 1024)));
    for (name, value) in &grant.headers {
        put = put.header(name, value);
    }
    let resp = put.send().await.map_err(retry)?;
    // 412: the object is already there, i.e. an earlier attempt arrived but its response was lost.
    if resp.status().is_success() || resp.status().as_u16() == 412 {
        return Ok(());
    }
    let status = resp.status();
    let body: String = resp.text().await.unwrap_or_default().chars().take(500).collect();
    Err(UploadError::Retry(anyhow!("Upload failed with HTTP {status}: {body}")))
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
            let meta = entry.metadata()?;
            blobs.push((meta.modified()?, meta.len(), entry.path()));
        }
    }
    blobs.sort_by(|a, b| b.0.cmp(&a.0));
    let mut kept = 0u64;
    for (_, len, path) in blobs {
        kept += len;
        if kept > max_bytes {
            std::fs::remove_file(path)?;
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_prune_cache_drops_oldest_first() {
        let dir = tempfile::tempdir().unwrap();
        let blobs = dir.path().join("blobs");
        for (i, name) in ["aa1", "bb2", "cc3"].iter().enumerate() {
            let p = blobs.join(&name[..2]).join(name);
            std::fs::create_dir_all(p.parent().unwrap()).unwrap();
            std::fs::write(&p, vec![0u8; 10]).unwrap();
            let t = std::time::UNIX_EPOCH + Duration::from_secs(1000 + i as u64);
            std::fs::File::options().write(true).open(&p).unwrap().set_modified(t).unwrap();
        }
        prune_cache(dir.path(), 20).unwrap();
        assert!(!blobs.join("aa/aa1").exists());
        assert!(blobs.join("bb/bb2").exists() && blobs.join("cc/cc3").exists());
        prune_cache(&dir.path().join("missing"), 0).unwrap();
    }

    #[test]
    fn test_signed_query_is_not_reported() {
        assert_eq!(without_query("https://h/a/b?X-Amz-Signature=s"), "https://h/a/b");
    }
}
