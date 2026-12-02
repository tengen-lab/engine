use anyhow::{anyhow, Context, Result};
use futures_util::StreamExt;
use reqwest::Client;
use sha2::{Digest, Sha256};
use std::path::{Path, PathBuf};
use tengen_protocol::UploadedArtifact;
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio_util::io::ReaderStream;

use crate::config::resolve_hub_or_signed_url;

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
    dest_path: &Path,
) -> Result<(String, u64)> {
    if let Some(parent) = dest_path.parent() {
        tokio::fs::create_dir_all(parent).await?;
    }
    if let Some(expected) = expected_sha256.filter(|s| !s.trim().is_empty()) {
        let blob = cache_blob_path(cache_dir, expected);
        if blob.exists() {
            let (got_sha, size) = sha256_file(&blob).await?;
            if got_sha.eq_ignore_ascii_case(expected.trim()) {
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
        match download_once(client, &url, &tmp_path).await {
            Ok((got_sha, size)) => {
                if let Some(expected) = expected_sha256.filter(|s| !s.trim().is_empty()) {
                    if !got_sha.eq_ignore_ascii_case(expected.trim()) {
                        let _ = tokio::fs::remove_file(&tmp_path).await;
                        return Err(anyhow!(
                            "SHA-256 mismatch downloading {}: expected {}, got {}",
                            url,
                            expected,
                            got_sha
                        ));
                    }
                }
                let blob = cache_blob_path(cache_dir, &got_sha);
                if let Some(p) = blob.parent() {
                    tokio::fs::create_dir_all(p).await?;
                }
                if !blob.exists() {
                    let blob_tmp = blob.with_extension("tmp");
                    tokio::fs::copy(&tmp_path, &blob_tmp).await?;
                    tokio::fs::rename(&blob_tmp, &blob).await?;
                }
                tokio::fs::rename(&tmp_path, dest_path).await?;
                return Ok((got_sha, size));
            }
            Err(err) => {
                let _ = tokio::fs::remove_file(&tmp_path).await;
                last_err = Some(err);
                tokio::time::sleep(std::time::Duration::from_millis(500 * (1 << attempt))).await;
            }
        }
    }
    Err(last_err.unwrap_or_else(|| anyhow!("Download failed for {url}")))
}

async fn download_once(client: &Client, url: &str, tmp_path: &Path) -> Result<(String, u64)> {
    let resp = client.get(url).send().await?.error_for_status()?;
    let mut stream = resp.bytes_stream();
    let mut file = tokio::fs::File::create(tmp_path).await?;
    let mut hasher = Sha256::new();
    let mut total = 0u64;
    while let Some(chunk) = stream.next().await {
        let bytes = chunk?;
        file.write_all(&bytes).await?;
        hasher.update(&bytes);
        total += bytes.len() as u64;
    }
    file.flush().await?;
    Ok((hex::encode(hasher.finalize()), total))
}

pub async fn upload_file(
    client: &Client,
    hub_url: &str,
    api_token: &str,
    upload_url: &str,
    object_key: &str,
    local_path: &Path,
) -> Result<UploadedArtifact> {
    let (sha256, size_bytes) = sha256_file(local_path).await?;
    let url = resolve_hub_or_signed_url(hub_url, upload_url);
    let is_hub_blob = !upload_url.starts_with("http://") && !upload_url.starts_with("https://")
        || url.starts_with(&format!("{}/api/", hub_url.trim_end_matches('/')));

    let mut last_err = None;
    for attempt in 0..3 {
        let file = tokio::fs::File::open(local_path).await?;
        let body = reqwest::Body::wrap_stream(ReaderStream::with_capacity(file, 256 * 1024));
        let mut req = client
            .put(&url)
            .header("content-type", "application/octet-stream")
            .header("content-length", size_bytes)
            .body(body);
        if is_hub_blob && !api_token.is_empty() {
            req = req.bearer_auth(api_token);
        }
        match req.send().await {
            Ok(resp) if resp.status().is_success() => {
                return Ok(UploadedArtifact {
                    object_key: object_key.to_string(),
                    sha256,
                    size_bytes,
                });
            }
            Ok(resp) => {
                let status = resp.status();
                let txt = resp.text().await.unwrap_or_default();
                last_err = Some(anyhow!("Upload {} failed with HTTP {}: {}", url, status, txt));
            }
            Err(err) => {
                last_err = Some(anyhow!("Upload {} error: {}", url, err));
            }
        }
        tokio::time::sleep(std::time::Duration::from_millis(500 * (1 << attempt))).await;
    }
    Err(last_err.unwrap_or_else(|| anyhow!("Upload failed for {url}")))
}
