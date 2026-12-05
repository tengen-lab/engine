use anyhow::Result;
use reqwest::Client;
use sha2::{Digest, Sha256};
use std::fs::File;
use std::io::{BufReader, BufWriter, Read, Write};
use std::path::{Path, PathBuf};
use tengen_protocol::{ArtifactDownload, ArtifactKind};

use crate::cache::{ensure_downloaded, ensure_downloaded_private};

pub const MODEL_LIMIT: u64 = 2 << 30;
pub const SHARD_WIRE_LIMIT: u64 = 256 << 20;
pub const RESUME_LIMIT: u64 = 16 << 30;
pub const REPLAY_CHUNK_LIMIT: u64 = 4 << 30;
const BLOCK: usize = 64 * 1024;
const DELTA_MAGIC: &[u8; 8] = b"TGDELTA1";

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

fn read_block<R: Read>(src: &mut R, buf: &mut [u8], decode: bool) -> Result<usize> {
    let mut len = 0;
    while len < buf.len() {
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
    }
    Ok(len)
}

fn shuffle_block(src: &[u8], dst: &mut [u8], decode: bool) {
    let len = src.len();
    let evens = len.div_ceil(2);
    for i in 0..len {
        let j = i / 2 + (i % 2) * evens;
        if decode {
            dst[i] = src[j];
        } else {
            dst[j] = src[i];
        }
    }
}

struct HashingReader<R: Read> {
    inner: R,
    hasher: Sha256,
}

impl<R: Read> HashingReader<R> {
    fn new(inner: R) -> Self {
        Self {
            inner,
            hasher: Sha256::new(),
        }
    }

    fn finish_hex(mut self) -> Result<String> {
        let mut sink = [0u8; 8192];
        while self.read(&mut sink)? > 0 {}
        Ok(hex::encode(self.hasher.finalize()))
    }
}

impl<R: Read> Read for HashingReader<R> {
    fn read(&mut self, buf: &mut [u8]) -> std::io::Result<usize> {
        let n = self.inner.read(buf)?;
        if n > 0 {
            self.hasher.update(&buf[..n]);
        }
        Ok(n)
    }
}

/// Encode a lossless anchor-relative model delta:
/// `zstd( "TGDELTA1" || raw_len_le64 || block_shuffle_2B(raw XOR base_raw) || raw_sha256_32B )`.
/// Verifies `base_wire`'s actual compressed SHA-256 against `expected_base_wire_sha256` on the fly
/// so a damaged local cache file can never produce an undecodable delta.
/// Returns `Ok(false)` if `base_wire` length differs or fails SHA-256 verification.
pub fn compress_model_delta(
    raw_src: &Path,
    base_wire: &Path,
    expected_base_wire_sha256: &str,
    dst: &Path,
) -> Result<bool> {
    let start = std::time::Instant::now();
    let raw_len = File::open(raw_src)?.metadata()?.len();
    let mut raw_reader = BufReader::new(File::open(raw_src)?);
    let mut base_decoder = zstd::Decoder::new(HashingReader::new(File::open(base_wire)?))?;
    base_decoder.window_log_max(27)?;

    let level = compression_level(ArtifactKind::ActorModel);
    let mut encoder = zstd::Encoder::new(BufWriter::new(File::create(dst)?), level)?;
    let threads = std::thread::available_parallelism().map_or(1, |n| n.get().min(4));
    encoder.multithread(threads as u32)?;
    encoder.include_checksum(true)?;
    encoder.write_all(DELTA_MAGIC)?;
    encoder.write_all(&raw_len.to_le_bytes())?;

    let mut raw_buf = [0u8; BLOCK];
    let mut base_wire_buf = [0u8; BLOCK];
    let mut base_raw_buf = [0u8; BLOCK];
    let mut xor_buf = [0u8; BLOCK];
    let mut shuffled_buf = [0u8; BLOCK];
    let mut hasher = Sha256::new();
    let mut remaining = raw_len;

    while remaining > 0 {
        let want = (remaining as usize).min(BLOCK);
        let rn = read_block(&mut raw_reader, &mut raw_buf[..want], false)?;
        let bn = read_block(&mut base_decoder, &mut base_wire_buf[..want], false)?;
        if rn != want || bn != want {
            drop(encoder);
            let _ = std::fs::remove_file(dst);
            return Ok(false);
        }
        shuffle_block(&base_wire_buf[..want], &mut base_raw_buf[..want], true);
        hasher.update(&raw_buf[..want]);
        for i in 0..want {
            xor_buf[i] = raw_buf[i] ^ base_raw_buf[i];
        }
        shuffle_block(&xor_buf[..want], &mut shuffled_buf[..want], false);
        encoder.write_all(&shuffled_buf[..want])?;
        remaining -= want as u64;
    }

    // Ensure neither base nor raw has trailing bytes past raw_len, and verify the local anchor's wire SHA-256.
    let mut extra = [0u8; 1];
    if read_block(&mut base_decoder, &mut extra, false)? != 0
        || read_block(&mut raw_reader, &mut extra, false)? != 0
    {
        drop(encoder);
        let _ = std::fs::remove_file(dst);
        return Ok(false);
    }
    let got_base_sha = base_decoder.finish().into_inner().finish_hex()?;
    if !got_base_sha.eq_ignore_ascii_case(expected_base_wire_sha256) {
        tracing::warn!(
            expected = expected_base_wire_sha256,
            got = %got_base_sha,
            "Local delta anchor failed wire SHA-256 verification; falling back to full model upload"
        );
        drop(encoder);
        let _ = std::fs::remove_file(dst);
        return Ok(false);
    }

    let raw_sha: [u8; 32] = hasher.finalize().into();
    encoder.write_all(&raw_sha)?;
    encoder.finish()?.flush()?;
    tracing::info!(
        raw_bytes = raw_len,
        wire_bytes = dst.metadata()?.len(),
        seconds = start.elapsed().as_secs_f64(),
        "Compressed actor model delta"
    );
    Ok(true)
}

pub async fn pack_model_delta(
    raw_src: &Path,
    base_wire: &Path,
    expected_base_wire_sha256: &str,
) -> Result<Option<PathBuf>> {
    let _clock = crate::telemetry::timer("compress");
    let source = raw_src.to_path_buf();
    let base = base_wire.to_path_buf();
    let expected_sha = expected_base_wire_sha256.to_owned();
    let path = raw_src.with_added_extension("delta.zst");
    let dest = path.clone();
    let ok = tokio::task::spawn_blocking(move || {
        compress_model_delta(&source, &base, &expected_sha, &dest)
    })
    .await??;
    Ok(ok.then_some(path))
}

fn decompress_model_delta(
    delta_wire: &Path,
    base_wire: &Path,
    dst: &Path,
    limit: u64,
) -> Result<()> {
    let mut delta_decoder =
        zstd::Decoder::new(File::open(delta_wire)?).map_err(|e| Corrupt(e.to_string()))?;
    delta_decoder
        .window_log_max(27)
        .map_err(|e| Corrupt(e.to_string()))?;
    let mut base_decoder =
        zstd::Decoder::new(File::open(base_wire)?).map_err(|e| Corrupt(e.to_string()))?;
    base_decoder
        .window_log_max(27)
        .map_err(|e| Corrupt(e.to_string()))?;

    let mut header = [0u8; 16];
    if read_block(&mut delta_decoder, &mut header, true)? != 16 {
        return Err(Corrupt("truncated delta header".into()).into());
    }
    if &header[..8] != DELTA_MAGIC {
        return Err(Corrupt("invalid delta magic".into()).into());
    }
    let raw_len = u64::from_le_bytes(header[8..16].try_into().unwrap());
    if raw_len > limit {
        return Err(Corrupt(format!("expanded delta exceeds {limit} bytes")).into());
    }

    let mut output = BufWriter::new(File::create(dst)?);
    let mut delta_wire_buf = [0u8; BLOCK];
    let mut xor_buf = [0u8; BLOCK];
    let mut base_wire_buf = [0u8; BLOCK];
    let mut base_raw_buf = [0u8; BLOCK];
    let mut out_buf = [0u8; BLOCK];
    let mut hasher = Sha256::new();
    let mut remaining = raw_len;

    while remaining > 0 {
        let want = (remaining as usize).min(BLOCK);
        let dn = read_block(&mut delta_decoder, &mut delta_wire_buf[..want], true)?;
        let bn = read_block(&mut base_decoder, &mut base_wire_buf[..want], true)?;
        if dn != want || bn != want {
            return Err(Corrupt("delta or base stream ended early".into()).into());
        }
        shuffle_block(&delta_wire_buf[..want], &mut xor_buf[..want], true);
        shuffle_block(&base_wire_buf[..want], &mut base_raw_buf[..want], true);
        for i in 0..want {
            out_buf[i] = base_raw_buf[i] ^ xor_buf[i];
        }
        hasher.update(&out_buf[..want]);
        output.write_all(&out_buf[..want])?;
        remaining -= want as u64;
    }

    let mut extra = [0u8; 1];
    if read_block(&mut base_decoder, &mut extra, true)? != 0 {
        return Err(Corrupt("delta base length exceeds target".into()).into());
    }
    let mut expected_sha = [0u8; 32];
    if read_block(&mut delta_decoder, &mut expected_sha, true)? != 32 {
        return Err(Corrupt("truncated delta checksum trailer".into()).into());
    }
    if read_block(&mut delta_decoder, &mut extra, true)? != 0 {
        return Err(Corrupt("unexpected trailing bytes in delta stream".into()).into());
    }
    let actual_sha: [u8; 32] = hasher.finalize().into();
    if actual_sha != expected_sha {
        return Err(Corrupt("reconstructed delta SHA-256 mismatch".into()).into());
    }
    output.flush()?;
    Ok(())
}

pub async fn unpack_model_delta(
    delta_wire: &Path,
    base_wire: &Path,
    dst: &Path,
    limit: u64,
) -> Result<()> {
    let _clock = crate::telemetry::timer("decompress");
    let delta = delta_wire.to_owned();
    let base = base_wire.to_owned();
    let output = dst.with_added_extension("partial");
    let tmp = output.clone();
    let result = tokio::task::spawn_blocking(move || {
        decompress_model_delta(&delta, &base, &output, limit)
    })
    .await?;
    if let Err(e) = result {
        let _ = tokio::fs::remove_file(&tmp).await;
        return Err(e);
    }
    tokio::fs::rename(tmp, dst).await?;
    if let Ok(m) = dst.metadata() {
        crate::telemetry::bytes("download_raw_bytes", m.len());
    }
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
    if let Some(base) = &model.delta_base {
        if base.delta_base.is_some() {
            return Err(Corrupt("chained delta models are not supported".into()).into());
        }
        let base_wire = raw.with_added_extension("base.zst");
        let (_, base_n) = ensure_downloaded(
            client,
            hub,
            cache,
            &base.url,
            base.sha256.as_deref(),
            base.size_bytes,
            &base_wire,
        )
        .await?;
        if Some(base_n) != base.size_bytes {
            let _ = tokio::fs::remove_file(&base_wire).await;
            return Err(Corrupt("delta base model size mismatch".into()).into());
        }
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
            let _ = tokio::fs::remove_file(&base_wire).await;
            return Err(Corrupt("model size mismatch".into()).into());
        }
        let res = unpack_model_delta(&wire, &base_wire, raw, MODEL_LIMIT).await;
        let _ = tokio::fs::remove_file(&base_wire).await;
        return res;
    }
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
    ensure_downloaded_private(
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
    let (sha, n) = ensure_downloaded_private(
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

    #[tokio::test]
    async fn model_delta_roundtrip_is_bit_exact_and_compresses_bf16_updates() {
        let temp = tempfile::tempdir().unwrap();
        // Simulate 512 KB of BF16 weights with small +-1 ULP updates across 20% of parameters.
        let mut seed = 0x9e37_79b9_7f4a_7c15u64;
        let n_params = 256 * 1024usize;
        let mut base = Vec::with_capacity(n_params * 2 + 13);
        let mut next = Vec::with_capacity(n_params * 2 + 13);
        for i in 0..n_params {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            // Realistic BF16 exponent (~0x3c..0x3f) + random mantissa.
            let hi = (0x3c + (seed & 0x03)) as u8;
            let lo = ((seed >> 8) & 0xff) as u8;
            let w = u16::from_le_bytes([lo, hi]);
            base.extend_from_slice(&w.to_le_bytes());
            let updated = if i % 5 == 0 {
                w.wrapping_add(1)
            } else {
                w
            };
            next.extend_from_slice(&updated.to_le_bytes());
        }
        // Odd tail bytes (e.g. safetensors header / non-block-aligned length).
        base.extend_from_slice(b"header-tail-1");
        next.extend_from_slice(b"header-tail-1");

        let base_raw = temp.path().join("base.safetensors");
        let next_raw = temp.path().join("next.safetensors");
        let base_wire = temp.path().join("base.zst");
        let next_full_wire = temp.path().join("next_full.zst");
        std::fs::write(&base_raw, &base).unwrap();
        std::fs::write(&next_raw, &next).unwrap();
        compress(&base_raw, &base_wire, ArtifactKind::ActorModel).unwrap();
        compress(&next_raw, &next_full_wire, ArtifactKind::ActorModel).unwrap();

        let base_wire_sha = hex::encode(Sha256::digest(std::fs::read(&base_wire).unwrap()));
        // Mismatched expected base wire SHA must refuse delta encoding cleanly and leave no output file.
        assert!(
            pack_model_delta(&next_raw, &base_wire, &"00".repeat(32))
                .await
                .unwrap()
                .is_none()
        );
        let delta_wire = pack_model_delta(&next_raw, &base_wire, &base_wire_sha)
            .await
            .unwrap()
            .expect("delta should encode");
        let full_size = std::fs::metadata(&next_full_wire).unwrap().len();
        let delta_size = std::fs::metadata(&delta_wire).unwrap().len();
        assert!(
            delta_size * 2 < full_size,
            "expected >50% compression on BF16 delta: full={full_size}, delta={delta_size}"
        );

        let restored = temp.path().join("restored.safetensors");
        unpack_model_delta(&delta_wire, &base_wire, &restored, MODEL_LIMIT)
            .await
            .unwrap();
        assert_eq!(std::fs::read(&restored).unwrap(), next);

        // Wrong base must fail with Corrupt and never leave a partial output file.
        let wrong_out = temp.path().join("wrong.safetensors");
        let err = unpack_model_delta(&delta_wire, &next_full_wire, &wrong_out, MODEL_LIMIT)
            .await
            .unwrap_err();
        assert!(err.is::<Corrupt>());
        assert!(!wrong_out.exists());
    }
}
