use anyhow::Result;
use reqwest::Client;
use std::fs::File;
use std::io::{BufReader, BufWriter, Read, Write};
use std::path::{Path, PathBuf};
use tengen_protocol::{ArtifactDownload, ArtifactKind};

use crate::cache::ensure_downloaded;

pub const MODEL_LIMIT: u64 = 2 << 30;
pub const SHARD_WIRE_LIMIT: u64 = 256 << 20;
pub const RESUME_LIMIT: u64 = 16 << 30;
pub const REPLAY_CHUNK_LIMIT: u64 = 4 << 30;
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

fn compression_level(kind: ArtifactKind) -> i32 {
    match kind {
        ArtifactKind::Resume | ArtifactKind::ReplayChunk => 3,
        ArtifactKind::ActorModel | ArtifactKind::Shard | ArtifactKind::Report => 12,
    }
}

pub fn compress(src: &Path, dst: &Path, kind: ArtifactKind) -> Result<()> {
    let start = std::time::Instant::now();
    let level = compression_level(kind);
    let mut encoder = zstd::Encoder::new(BufWriter::new(File::create(dst)?), level)?;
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
        level,
        raw_bytes = raw,
        wire_bytes = dst.metadata()?.len(),
        seconds = start.elapsed().as_secs_f64(),
        "Compressed artifact"
    );
    Ok(())
}

pub async fn pack(src: &Path, kind: ArtifactKind) -> Result<PathBuf> {
    let _clock=crate::telemetry::timer("compress");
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
    let _clock=crate::telemetry::timer("decompress");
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
    if let Ok(m)=dst.metadata(){crate::telemetry::bytes("download_raw_bytes",m.len());}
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

pub async fn download_resume(
    client: &Client,
    hub: &str,
    cache: &Path,
    source: Option<&ArtifactDownload>,
    raw: &Path,
) -> Result<Option<PathBuf>> {
    let Some(source) = source else {
        return Ok(None);
    };
    let wire = raw.with_added_extension("zst");
    ensure_downloaded(
        client,
        hub,
        cache,
        &source.url,
        source.sha256.as_deref(),
        source.size_bytes,
        &wire,
    )
    .await?;
    unpack(&wire, raw, ArtifactKind::Resume, RESUME_LIMIT).await?;
    Ok(Some(raw.to_owned()))
}

pub async fn download_replay_chunk(
    client: &Client,
    hub: &str,
    cache: &Path,
    source: &ArtifactDownload,
    raw: &Path,
) -> Result<(String, PathBuf)> {
    let wire = raw.with_added_extension("zst");
    let (sha, n) = ensure_downloaded(
        client,
        hub,
        cache,
        &source.url,
        source.sha256.as_deref(),
        source.size_bytes,
        &wire,
    )
    .await?;
    if Some(n) != source.size_bytes {
        return Err(Corrupt("replay chunk size mismatch".into()).into());
    }
    unpack(&wire, raw, ArtifactKind::ReplayChunk, REPLAY_CHUNK_LIMIT).await?;
    let _ = tokio::fs::remove_file(&wire).await;
    Ok((sha, raw.to_owned()))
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
    async fn bounded_decompression_and_resume_roundtrip() {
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
        unpack(&wire, &out, ArtifactKind::Resume, RESUME_LIMIT)
            .await
            .unwrap();
        assert_eq!(std::fs::read(out).unwrap(), std::fs::read(raw).unwrap());
    }

    #[test]
    fn resume_uses_fast_zstd_level_while_model_and_shard_keep_level_12() {
        assert_eq!(compression_level(ArtifactKind::Resume), 3);
        assert_eq!(compression_level(ArtifactKind::ActorModel), 12);
        assert_eq!(compression_level(ArtifactKind::Shard), 12);
    }
}
