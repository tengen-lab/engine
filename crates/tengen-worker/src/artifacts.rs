use anyhow::{anyhow, Context, Result};
use reqwest::Client;
use std::fs::File;
use std::io::{self, BufReader, BufWriter, Read, Write};
use std::path::{Path, PathBuf};
use tengen_protocol::{ArtifactDownload, ArtifactKind, LocalResume};

use crate::cache::{ensure_downloaded, sha256_file};

pub const MODEL_LIMIT: u64 = 2 << 30;
pub const RESUME_LIMIT: u64 = 16 << 30;
const BLOCK: usize = 64 * 1024;

#[derive(Debug)]
pub struct Corrupt(pub String);

impl std::fmt::Display for Corrupt {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "corrupt artifact: {}", self.0)
    }
}
impl std::error::Error for Corrupt {}

fn transform<R: Read, W: Write>(
    mut src: R,
    mut dst: W,
    shuffle: bool,
    decode: bool,
    limit: u64,
) -> Result<u64> {
    let mut buf = [0u8; BLOCK];
    let mut reordered = [0u8; BLOCK];
    let mut total = 0u64;
    loop {
        let mut len = 0;
        while len < BLOCK {
            let n = src.read(&mut buf[len..]).map_err(|e| {
                if decode {
                    anyhow::Error::new(Corrupt(e.to_string()))
                } else {
                    anyhow::Error::from(e)
                }
            })?;
            if n == 0 {
                break;
            }
            len += n;
            if total + len as u64 > limit {
                return Err(Corrupt(format!("expanded file exceeds {limit} bytes")).into());
            }
        }
        if shuffle {
            let evens = len.div_ceil(2);
            for i in 0..len {
                let j = i / 2 + (i % 2) * evens;
                if decode {
                    reordered[i] = buf[j];
                } else {
                    reordered[j] = buf[i];
                }
            }
            dst.write_all(&reordered[..len])?;
        } else {
            dst.write_all(&buf[..len])?;
        }
        total += len as u64;
        if len < BLOCK {
            break;
        }
    }
    dst.flush()?;
    Ok(total)
}

pub fn compress(src: &Path, dst: &Path, kind: ArtifactKind) -> Result<()> {
    let start = std::time::Instant::now();
    let mut encoder = zstd::Encoder::new(BufWriter::new(File::create(dst)?), 12)?;
    let threads = std::thread::available_parallelism().map_or(1, |n| n.get().min(4));
    encoder.multithread(threads as u32)?;
    encoder.include_checksum(true)?;
    let raw = transform(
        BufReader::new(File::open(src)?),
        &mut encoder,
        kind == ArtifactKind::ActorModel,
        false,
        u64::MAX,
    )?;
    encoder.finish()?.flush()?;
    tracing::info!(
        ?kind,
        raw_bytes = raw,
        wire_bytes = dst.metadata()?.len(),
        seconds = start.elapsed().as_secs_f64(),
        "Compressed artifact"
    );
    Ok(())
}

pub async fn pack(src: &Path, kind: ArtifactKind) -> Result<PathBuf> {
    let source = src.to_path_buf();
    let path = src.with_added_extension("zst");
    let dest = path.clone();
    tokio::task::spawn_blocking(move || compress(&source, &dest, kind)).await??;
    Ok(path)
}

fn decompress(src: &Path, dst: &Path, kind: ArtifactKind, limit: u64) -> Result<()> {
    let input = File::open(src)?;
    let mut decoder = zstd::Decoder::new(input).map_err(|e| Corrupt(e.to_string()))?;
    decoder
        .window_log_max(27)
        .map_err(|e| Corrupt(e.to_string()))?;
    let mut output = BufWriter::new(File::create(dst)?);
    transform(
        decoder,
        &mut output,
        kind == ArtifactKind::ActorModel,
        true,
        limit,
    )?;
    output.flush()?;
    Ok(())
}

pub async fn unpack(src: &Path, dst: &Path, kind: ArtifactKind, limit: u64) -> Result<()> {
    let input = src.to_owned();
    let output = dst.with_added_extension("partial");
    let tmp = output.clone();
    let result =
        tokio::task::spawn_blocking(move || decompress(&input, &output, kind, limit)).await?;
    if let Err(e) = result {
        let _ = tokio::fs::remove_file(&tmp).await;
        return Err(e);
    }
    tokio::fs::rename(tmp, dst).await?;
    Ok(())
}

pub async fn download_model(
    client: &Client,
    hub: &str,
    cache: &Path,
    model: &ArtifactDownload,
    raw: &Path,
) -> Result<()> {
    let wire = raw.with_added_extension("zst");
    let (_, n) = ensure_downloaded(
        client,
        hub,
        cache,
        &model.url,
        model.sha256.as_deref(),
        model.size_bytes,
        &wire,
    )
    .await?;
    if Some(n) != model.size_bytes {
        return Err(Corrupt("model size mismatch".into()).into());
    }
    unpack(&wire, raw, ArtifactKind::ActorModel, MODEL_LIMIT).await
}

fn resume_path(work: &Path, run: &str, digest: &str) -> Result<PathBuf> {
    anyhow::ensure!(
        !run.is_empty()
            && !run.starts_with('.')
            && run
                .bytes()
                .all(|c| c.is_ascii_alphanumeric() || c == b'_' || c == b'-'),
        "invalid run id"
    );
    anyhow::ensure!(
        digest.len() == 64 && digest.bytes().all(|b| b.is_ascii_hexdigit()),
        "invalid resume SHA-256"
    );
    Ok(work.join("resumes").join(run).join(format!("{digest}.zst")))
}

pub async fn keep_resume(work: &Path, run: &str, wire: &Path) -> Result<String> {
    let (digest, _) = sha256_file(wire).await?;
    let path = resume_path(work, run, &digest)?;
    tokio::fs::create_dir_all(path.parent().unwrap()).await?;
    match tokio::fs::hard_link(wire, &path).await {
        Ok(_) => {}
        Err(e) if e.kind() == io::ErrorKind::AlreadyExists => {
            anyhow::ensure!(
                sha256_file(&path).await?.0 == digest,
                "existing local resume is corrupt"
            );
        }
        Err(e) => return Err(e.into()),
    }
    Ok(digest)
}

pub async fn forget_resume(work: &Path, run: &str, digest: &str) -> Result<()> {
    let path = resume_path(work, run, digest)?;
    match tokio::fs::remove_file(path).await {
        Err(e) if e.kind() == io::ErrorKind::NotFound => Ok(()),
        result => Ok(result?),
    }
}

pub async fn list_resumes(work: &Path) -> Result<Vec<LocalResume>> {
    let mut runs = match tokio::fs::read_dir(work.join("resumes")).await {
        Ok(dir) => dir,
        Err(e) if e.kind() == io::ErrorKind::NotFound => return Ok(vec![]),
        Err(e) => return Err(e.into()),
    };
    let mut resumes = Vec::new();
    while let Some(run) = runs.next_entry().await? {
        if !run.file_type().await?.is_dir() {
            continue;
        }
        let run_id = run.file_name().to_string_lossy().into_owned();
        let mut files = tokio::fs::read_dir(run.path()).await?;
        while let Some(file) = files.next_entry().await? {
            let path = file.path();
            if path.extension().and_then(|s| s.to_str()) != Some("zst") {
                continue;
            }
            let expected = path.file_stem().unwrap().to_string_lossy();
            if let Ok((sha256, _)) = sha256_file(&path).await {
                if sha256 == expected {
                    resumes.push(LocalResume {
                        run_id: run_id.clone(),
                        sha256,
                    });
                    continue;
                }
            }
            tracing::warn!(%run_id, "Removing unreadable local resume");
            tokio::fs::remove_file(&path).await?;
        }
    }
    Ok(resumes)
}

pub async fn restore_resume(
    work: &Path,
    run: &str,
    expected: Option<&str>,
    remote: Option<&ArtifactDownload>,
    client: &Client,
    hub: &str,
    cache: &Path,
    raw: &Path,
) -> Result<Option<PathBuf>> {
    let Some(digest) = expected else {
        anyhow::ensure!(remote.is_none(), "resume URL without a fingerprint");
        return Ok(None);
    };
    let local = resume_path(work, run, digest)?;
    let present = tokio::fs::try_exists(&local).await?;
    let wire = if present {
        local.clone()
    } else {
        let source = remote.context("Expected local resume is missing")?;
        anyhow::ensure!(
            source.sha256.as_deref() == Some(digest),
            "leased resume fingerprints disagree"
        );
        let wire = raw.with_added_extension("zst");
        let (_, size) = ensure_downloaded(
            client,
            hub,
            cache,
            &source.url,
            Some(digest),
            source.size_bytes,
            &wire,
        )
        .await?;
        anyhow::ensure!(
            Some(size) == source.size_bytes,
            "downloaded resume size mismatch"
        );
        wire
    };
    if present && !matches!(sha256_file(&local).await,Ok((h,_)) if h==digest) {
        forget_resume(work, run, digest).await?;
        return Err(anyhow!(
            "Local resume fingerprint mismatch; removed damaged copy"
        ));
    }
    if let Err(e) = unpack(&wire, raw, ArtifactKind::Resume, RESUME_LIMIT).await {
        if present && e.is::<Corrupt>() {
            forget_resume(work, run, digest).await?;
        }
        return Err(e);
    }
    if !present {
        keep_resume(work, run, &wire).await?;
    }
    Ok(Some(raw.to_owned()))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn shuffle_round_trip_arbitrary_lengths() {
        let mut seed = 53811u64;
        for n in (0..256).chain([
            BLOCK - 1,
            BLOCK,
            BLOCK + 1,
            2 * BLOCK - 1,
            2 * BLOCK,
            3 * BLOCK + 3,
        ]) {
            let bytes: Vec<u8> = (0..n)
                .map(|_| {
                    seed ^= seed << 13;
                    seed ^= seed >> 7;
                    seed ^= seed << 17;
                    seed as u8
                })
                .collect();
            let mut wire = Vec::new();
            transform(&bytes[..], &mut wire, true, false, n as u64).unwrap();
            if n == 5 {
                assert_eq!(wire, vec![bytes[0], bytes[2], bytes[4], bytes[1], bytes[3]]);
            }
            let mut raw = Vec::new();
            transform(&wire[..], &mut raw, true, true, n as u64).unwrap();
            assert_eq!(raw, bytes);
        }
    }

    #[tokio::test]
    async fn bounded_decompression_and_damaged_local_resume() {
        let temp = tempfile::tempdir().unwrap();
        let (raw, wire, out) = (
            temp.path().join("raw"),
            temp.path().join("wire"),
            temp.path().join("out"),
        );
        std::fs::write(&raw, vec![0; 2 * BLOCK + 1]).unwrap();
        compress(&raw, &wire, ArtifactKind::Resume).unwrap();
        assert!(unpack(&wire, &out, ArtifactKind::Resume, BLOCK as u64)
            .await
            .unwrap_err()
            .is::<Corrupt>());
        assert!(!out.exists());
        let hash = keep_resume(temp.path(), "run", &wire).await.unwrap();
        assert_eq!(list_resumes(temp.path()).await.unwrap()[0].sha256, hash);
        let client = Client::new();
        restore_resume(
            temp.path(),
            "run",
            Some(&hash),
            None,
            &client,
            "",
            temp.path(),
            &out,
        )
        .await
        .unwrap();
        assert_eq!(std::fs::read(out).unwrap(), std::fs::read(raw).unwrap());
        std::fs::write(resume_path(temp.path(), "run", &hash).unwrap(), b"changed").unwrap();
        assert!(restore_resume(
            temp.path(),
            "run",
            Some(&hash),
            None,
            &client,
            "",
            temp.path(),
            &temp.path().join("bad")
        )
        .await
        .is_err());
        assert!(list_resumes(temp.path()).await.unwrap().is_empty());
    }
}
