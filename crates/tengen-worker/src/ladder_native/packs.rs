//! Content-addressed engine pack downloader/verifier and bundled Xiangqi ladder catalog.
//! Shares the exact `~/.cache/tengen/engines/<engine_id>-<platform>-<sha12>` + `.verified` layout
//! with `minimax_flow/engine_packs.py`.

use super::uci::{EngineDevice, EngineSpec};
use anyhow::{anyhow, bail, ensure, Context, Result};
use flate2::read::GzDecoder;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::collections::{BTreeMap, HashMap, HashSet};
use std::fs::{self, File};
use std::io::{Read, Write};
use std::path::{Component, Path, PathBuf};
use std::time::Duration;
use tar::Archive;

const DEFAULT_CACHE_ENV: &str = "TENGEN_ENGINES_CACHE";
const DEFAULT_MIRRORS_ENV: &str = "TENGEN_ENGINE_PACK_MIRRORS";
const MAX_EXTRACTED_BYTES: u64 = 512 * 1024 * 1024;
const MAX_ARCHIVE_MEMBERS: usize = 4096;

const BUNDLED_ENGINES_JSON: &str = include_str!("../../../../data/public_ladder_xiangqi.json");
const BUNDLED_PACKS_JSON: &str = include_str!("../../../../data/xiangqi_engine_packs.json");
const BUNDLED_OPENINGS_124_JSON: &str =
    include_str!("../../../../data/xiangqi_ladder_openings_124.json");

#[derive(Debug, Clone, Deserialize)]
struct EnginesFile {
    engines: Vec<EngineEntry>,
}

#[derive(Debug, Clone, Deserialize)]
struct EngineEntry {
    id: String,
    name: String,
    version: String,
    author: String,
    source: String,
    license: String,
    dir: String,
    command: Vec<String>,
    #[serde(default)]
    protocol: Option<String>,
    #[serde(default)]
    first_rank: i32,
    #[serde(default)]
    optional: bool,
    #[serde(default)]
    device: Option<String>,
    #[serde(default)]
    max_instances: Option<usize>,
    #[serde(default)]
    options: BTreeMap<String, String>,
    limits: Vec<String>,
    method: String,
}

#[derive(Debug, Clone, Deserialize)]
struct PackManifest {
    #[serde(default)]
    mirrors: Vec<String>,
    packs: Vec<PackEntry>,
}

#[derive(Debug, Clone, Deserialize)]
struct PackEntry {
    engine_id: String,
    platform: String,
    filename: String,
    sha256: String,
    size_bytes: u64,
    #[serde(default)]
    required_files: Vec<String>,
    #[serde(default)]
    executables: Vec<String>,
    #[serde(default)]
    requires_system_node: bool,
    #[serde(default)]
    requires_cuda: bool,
}

#[derive(Debug, Clone, Deserialize)]
struct OpeningsFile {
    openings: Vec<OpeningRow>,
}

#[derive(Debug, Clone, Deserialize)]
struct OpeningRow {
    moves: Vec<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LadderPlayerMeta {
    pub id: String,
    pub engine: String,
    pub name: String,
    pub version: String,
    pub search_limit: String,
    pub run_id: Option<String>,
    pub milestone: Option<u64>,
    pub details: serde_json::Value,
}

pub fn load_openings_124() -> Vec<Vec<String>> {
    let parsed: OpeningsFile =
        serde_json::from_str(BUNDLED_OPENINGS_124_JSON).expect("bundled xiangqi_ladder_openings_124");
    parsed.openings.into_iter().map(|r| r.moves).collect()
}

pub fn default_engines_cache_dir() -> PathBuf {
    if let Ok(raw) = std::env::var(DEFAULT_CACHE_ENV) {
        let trimmed = raw.trim();
        if !trimmed.is_empty() {
            return expand_tilde(trimmed);
        }
    }
    if let Ok(xdg) = std::env::var("XDG_CACHE_HOME") {
        let trimmed = xdg.trim();
        if !trimmed.is_empty() {
            return expand_tilde(trimmed).join("tengen").join("engines");
        }
    }
    let home = std::env::var("HOME").unwrap_or_else(|_| ".".into());
    PathBuf::from(home).join(".cache").join("tengen").join("engines")
}

pub fn default_ladder_cache_dir() -> PathBuf {
    if let Ok(xdg) = std::env::var("XDG_CACHE_HOME") {
        let trimmed = xdg.trim();
        if !trimmed.is_empty() {
            return expand_tilde(trimmed).join("tengen").join("ladder").join("xiangqi");
        }
    }
    let home = std::env::var("HOME").unwrap_or_else(|_| ".".into());
    PathBuf::from(home)
        .join(".cache")
        .join("tengen")
        .join("ladder")
        .join("xiangqi")
}

fn expand_tilde(raw: &str) -> PathBuf {
    if let Some(rest) = raw.strip_prefix("~/") {
        if let Ok(home) = std::env::var("HOME") {
            return PathBuf::from(home).join(rest);
        }
    }
    PathBuf::from(raw)
}

pub fn host_platform() -> String {
    let os = std::env::consts::OS;
    let arch = match std::env::consts::ARCH {
        "x86_64" => "x86_64",
        "aarch64" => "arm64",
        other => other,
    };
    format!("{os}-{arch}")
}

fn which_in_path(bin: &str) -> Option<PathBuf> {
    let path_var = std::env::var_os("PATH")?;
    for dir in std::env::split_paths(&path_var) {
        let cand = dir.join(bin);
        if is_executable_file(&cand) {
            return Some(cand);
        }
    }
    None
}

fn is_executable_file(p: &Path) -> bool {
    let Ok(meta) = fs::metadata(p) else {
        return false;
    };
    if !meta.is_file() {
        return false;
    }
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        (meta.permissions().mode() & 0o111) != 0
    }
    #[cfg(not(unix))]
    {
        true
    }
}

fn is_safe_token(v: &str) -> bool {
    if v.is_empty() || v.len() > 128 || v == "." || v == ".." || v.contains("..") {
        return false;
    }
    let mut chars = v.chars();
    let first = chars.next().unwrap();
    if !first.is_ascii_alphanumeric() {
        return false;
    }
    chars.all(|c| c.is_ascii_alphanumeric() || matches!(c, '.' | '_' | '-'))
}

fn is_safe_relpath(raw: &str) -> bool {
    if raw.is_empty() || raw.starts_with('/') || raw.starts_with('\\') {
        return false;
    }
    let p = Path::new(raw);
    if p.is_absolute() {
        return false;
    }
    p.components()
        .all(|c| matches!(c, Component::Normal(_)))
}

fn is_valid_sha256(s: &str) -> bool {
    s.len() == 64 && s.bytes().all(|b| b.is_ascii_hexdigit())
}

fn verify_installed_dir(target: &Path, entry: &PackEntry) -> bool {
    let marker = target.join(".verified");
    let Ok(raw) = fs::read_to_string(&marker) else {
        return false;
    };
    if raw.trim().to_ascii_lowercase() != entry.sha256.to_ascii_lowercase() {
        return false;
    }
    for rel in &entry.required_files {
        if !is_safe_relpath(rel) || !target.join(rel).is_file() {
            return false;
        }
    }
    for rel in &entry.executables {
        if !is_safe_relpath(rel) || !is_executable_file(&target.join(rel)) {
            return false;
        }
    }
    true
}

fn candidate_artifacts<'a>(
    manifest: &'a PackManifest,
    engine_id: &str,
    plat: &str,
    has_system_node: bool,
    has_cuda: bool,
) -> Vec<&'a PackEntry> {
    let matches: Vec<&PackEntry> = manifest
        .packs
        .iter()
        .filter(|p| p.engine_id == engine_id && (!p.requires_cuda || has_cuda))
        .collect();
    let exact = matches.iter().copied().find(|p| p.platform == plat);
    let generic = matches.iter().copied().find(|p| p.platform == "any");
    let generic_needs_node = generic.is_some_and(|g| g.requires_system_node);

    let mut ordered = Vec::new();
    if generic_needs_node && has_system_node {
        if let Some(g) = generic {
            ordered.push(g);
        }
        if let Some(e) = exact {
            ordered.push(e);
        }
    } else {
        if let Some(e) = exact {
            ordered.push(e);
        }
        if let Some(g) = generic {
            if !generic_needs_node || has_system_node {
                ordered.push(g);
            }
        }
    }
    ordered
}

fn resolve_mirrors(manifest: &PackManifest) -> Vec<String> {
    if let Ok(raw) = std::env::var(DEFAULT_MIRRORS_ENV) {
        let trimmed = raw.trim();
        if !trimmed.is_empty() {
            return trimmed
                .split(',')
                .map(|s| s.trim().trim_end_matches('/').to_string())
                .filter(|s| !s.is_empty())
                .collect();
        }
    }
    manifest
        .mirrors
        .iter()
        .map(|s| s.trim().trim_end_matches('/').to_string())
        .filter(|s| !s.is_empty())
        .collect()
}

fn safe_extract_targz(archive_path: &Path, dest_dir: &Path) -> Result<()> {
    let dest_resolved = fs::canonicalize(dest_dir)?;
    let file = File::open(archive_path)?;
    let gz = GzDecoder::new(file);
    let mut archive = Archive::new(gz);
    let mut total_bytes = 0u64;
    let mut members_seen = 0usize;

    for entry_res in archive.entries()? {
        members_seen += 1;
        ensure!(
            members_seen <= MAX_ARCHIVE_MEMBERS,
            "Archive exceeds max member count ({MAX_ARCHIVE_MEMBERS})"
        );
        let mut entry = entry_res?;
        let etype = entry.header().entry_type();
        let raw_path = entry.path()?.into_owned();
        let raw_str = raw_path.to_string_lossy();
        let cleaned = raw_str.trim_start_matches("./");
        if cleaned.is_empty() || cleaned == "." {
            continue;
        }
        ensure!(
            is_safe_relpath(cleaned),
            "Unsafe archive member path: {cleaned:?}"
        );
        ensure!(
            etype.is_file() || etype.is_dir(),
            "Disallowed archive member type for {cleaned:?}"
        );
        let target = dest_resolved.join(cleaned);
        if etype.is_dir() {
            fs::create_dir_all(&target)?;
            continue;
        }
        if let Some(parent) = target.parent() {
            fs::create_dir_all(parent)?;
        }
        let mut out = File::create(&target)?;
        let mut buf = [0u8; 65536];
        loop {
            let n = entry.read(&mut buf)?;
            if n == 0 {
                break;
            }
            total_bytes += n as u64;
            ensure!(
                total_bytes <= MAX_EXTRACTED_BYTES,
                "Archive exceeds extracted size limit ({MAX_EXTRACTED_BYTES} bytes)"
            );
            out.write_all(&buf[..n])?;
        }
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            let mode = entry.header().mode().unwrap_or(0o644);
            let safe_mode = (mode & 0o755) | 0o600;
            fs::set_permissions(&target, fs::Permissions::from_mode(safe_mode))?;
        }
    }
    Ok(())
}

#[cfg(unix)]
pub(crate) struct FileLock {
    _file: File,
}

#[cfg(unix)]
impl FileLock {
    pub(crate) fn acquire(lock_path: &Path) -> Result<Self> {
        use std::os::unix::io::AsRawFd;
        if let Some(parent) = lock_path.parent() {
            fs::create_dir_all(parent)?;
        }
        let file = fs::OpenOptions::new()
            .create(true)
            .read(true)
            .write(true)
            .truncate(false)
            .open(lock_path)?;
        // SAFETY: valid open file descriptor for flock.
        let rc = unsafe { libc::flock(file.as_raw_fd(), libc::LOCK_EX) };
        ensure!(rc == 0, "flock failed on {}", lock_path.display());
        Ok(Self { _file: file })
    }
}

#[cfg(not(unix))]
pub(crate) struct FileLock;
#[cfg(not(unix))]
impl FileLock {
    pub(crate) fn acquire(_lock_path: &Path) -> Result<Self> {
        Ok(Self)
    }
}

async fn download_verified(
    client: &reqwest::Client,
    urls: &[String],
    dest: &Path,
    expected_sha256: &str,
    expected_size: u64,
) -> Result<()> {
    use futures_util::StreamExt;
    let mut errors = Vec::new();
    for url in urls {
        let tmp = dest.with_file_name(format!(
            ".{}.{}.part",
            dest.file_name().and_then(|s| s.to_str()).unwrap_or("pack"),
            std::process::id()
        ));
        let res: Result<()> = async {
            let resp = client
                .get(url)
                .timeout(Duration::from_secs(300))
                .send()
                .await?
                .error_for_status()?;
            let mut stream = resp.bytes_stream();
            let mut out = File::create(&tmp)?;
            let mut hasher = Sha256::new();
            let mut written = 0u64;
            while let Some(chunk) = stream.next().await {
                let bytes = chunk?;
                written += bytes.len() as u64;
                ensure!(
                    written <= expected_size,
                    "size overflow ({written} > {expected_size})"
                );
                hasher.update(&bytes);
                out.write_all(&bytes)?;
            }
            out.sync_all()?;
            ensure!(
                written == expected_size,
                "size mismatch ({written} != {expected_size})"
            );
            let digest = hex::encode(hasher.finalize());
            ensure!(
                digest == expected_sha256,
                "sha256 mismatch ({digest} != {expected_sha256})"
            );
            fs::rename(&tmp, dest)?;
            Ok(())
        }
        .await;
        match res {
            Ok(()) => return Ok(()),
            Err(err) => {
                let _ = fs::remove_file(&tmp);
                errors.push(format!("{url}: {err}"));
            }
        }
    }
    bail!(
        "Failed to download verified engine pack from all mirrors: {}",
        errors.join("; ")
    )
}

async fn ensure_engine_pack(
    client: &reqwest::Client,
    entry: &PackEntry,
    mirrors: &[String],
    cache_dir: &Path,
) -> Result<PathBuf> {
    ensure!(is_safe_token(&entry.engine_id), "unsafe engine_id");
    ensure!(is_safe_token(&entry.platform), "unsafe platform");
    ensure!(is_safe_token(&entry.filename), "unsafe filename");
    let sha = entry.sha256.to_ascii_lowercase();
    ensure!(is_valid_sha256(&sha), "invalid sha256");
    ensure!(entry.size_bytes > 0, "invalid size_bytes");

    fs::create_dir_all(cache_dir)?;
    let root = fs::canonicalize(cache_dir)?;
    let dir_name = format!("{}-{}-{}", entry.engine_id, entry.platform, &sha[..12]);
    let install_dir = root.join(&dir_name);
    if verify_installed_dir(&install_dir, entry) {
        return Ok(install_dir);
    }
    ensure!(!mirrors.is_empty(), "No mirrors configured for engine packs");

    let lock_path = root.join(".locks").join(format!("{dir_name}.lock"));
    let _lock = FileLock::acquire(&lock_path)?;
    if verify_installed_dir(&install_dir, entry) {
        return Ok(install_dir);
    }

    let stage = tempfile::Builder::new()
        .prefix(&format!(".stage-{}-", entry.engine_id))
        .tempdir_in(&root)?;
    let archive_path = stage.path().join(&entry.filename);
    let extract_dir = stage.path().join("unpacked");
    fs::create_dir_all(&extract_dir)?;

    let urls: Vec<String> = mirrors
        .iter()
        .map(|m| format!("{m}/{}", entry.filename))
        .collect();
    download_verified(client, &urls, &archive_path, &sha, entry.size_bytes).await?;
    safe_extract_targz(&archive_path, &extract_dir)?;

    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        for rel in &entry.executables {
            ensure!(is_safe_relpath(rel), "unsafe executable {rel:?}");
            let exe = extract_dir.join(rel);
            let meta = fs::metadata(&exe)
                .with_context(|| format!("missing executable {rel} in pack {}", entry.engine_id))?;
            let mode = meta.permissions().mode() | 0o111;
            fs::set_permissions(&exe, fs::Permissions::from_mode(mode))?;
        }
    }
    fs::write(extract_dir.join(".verified"), format!("{sha}\n"))?;
    ensure!(
        verify_installed_dir(&extract_dir, entry),
        "Extracted pack {} failed verification",
        entry.engine_id
    );
    if install_dir.exists() {
        let _ = fs::remove_dir_all(&install_dir);
    }
    fs::rename(&extract_dir, &install_dir)?;
    Ok(install_dir)
}

pub fn limit_tag(limit: &str) -> Result<String> {
    let mut parts = limit.split_whitespace();
    let kind = parts
        .next()
        .ok_or_else(|| anyhow!("Empty limit {limit:?}"))?;
    let amount = parts
        .next()
        .ok_or_else(|| anyhow!("Missing amount in limit {limit:?}"))?;
    let prefix = kind.chars().next().unwrap();
    Ok(format!("{prefix}{amount}"))
}

pub struct LoadedEngines {
    pub specs: HashMap<String, EngineSpec>,
    pub players: Vec<LadderPlayerMeta>,
}

fn dir_referenced_path(raw: &str, home_str: &str) -> Option<PathBuf> {
    let idx = raw.find("{dir}")?;
    Some(PathBuf::from(raw[idx..].replace("{dir}", home_str)))
}

fn non_empty_file(path: &Path) -> bool {
    fs::metadata(path).is_ok_and(|m| m.is_file() && m.len() > 0)
}

fn local_engine_ready(home: &Path, entry: &EngineEntry) -> bool {
    if !home.is_dir() {
        return false;
    }
    let home_str = home.display().to_string();
    for (idx, part) in entry.command.iter().enumerate() {
        let Some(p) = dir_referenced_path(part, &home_str) else {
            continue;
        };
        if idx == 0 && part.starts_with("{dir}") {
            if !is_executable_file(&p) || !non_empty_file(&p) {
                return false;
            }
        } else if !non_empty_file(&p) {
            return false;
        }
    }
    for val in entry.options.values() {
        if let Some(p) = dir_referenced_path(val, &home_str) {
            if !non_empty_file(&p) {
                return false;
            }
        }
    }
    true
}

/// Resolve and (if needed) download third-party Xiangqi engine packs and build `EngineSpec`s.
pub async fn load_engines(
    client: &reqwest::Client,
    engines_root: Option<&Path>,
    engines_cache: Option<&Path>,
    only_engines: Option<&str>,
    has_cuda: bool,
) -> Result<LoadedEngines> {
    let catalog: EnginesFile =
        serde_json::from_str(BUNDLED_ENGINES_JSON).context("parse bundled public_ladder_xiangqi.json")?;
    let manifest: PackManifest =
        serde_json::from_str(BUNDLED_PACKS_JSON).context("parse bundled xiangqi_engine_packs.json")?;

    let filter: Option<HashSet<String>> = only_engines.map(|raw| {
        raw.split(',')
            .map(|s| s.trim().to_string())
            .filter(|s| !s.is_empty())
            .collect()
    });

    let plat = host_platform();
    let system_node = which_in_path("node");
    let system_python = which_in_path("python3").or_else(|| which_in_path("python"));
    let cache_dir = engines_cache
        .map(PathBuf::from)
        .unwrap_or_else(default_engines_cache_dir);
    let mirrors = resolve_mirrors(&manifest);

    let mut specs = HashMap::new();
    let mut players = Vec::new();

    for entry in catalog.engines {
        if let Some(f) = &filter {
            if !f.contains(&entry.id) {
                continue;
            }
        }
        let device = EngineDevice::parse(entry.device.as_deref())?;
        if let Some(max_inst) = entry.max_instances {
            ensure!(
                max_inst >= 1,
                "Engine {} max_instances must be >= 1 (got {max_inst})",
                entry.id
            );
        }
        if device == EngineDevice::Gpu && !has_cuda {
            tracing::info!(engine = %entry.id, "Skipping GPU ladder engine (CUDA unavailable)");
            continue;
        }
        let needs_python = entry.command.iter().any(|c| c.contains("{python}"));
        if needs_python && system_python.is_none() {
            tracing::info!(engine = %entry.id, "Skipping Python-scripted ladder engine (no python3 in PATH)");
            continue;
        }

        let home = if let Some(root) = engines_root {
            let p = root.join(&entry.dir);
            if !p.is_dir() {
                if entry.optional {
                    tracing::info!(engine = %entry.id, path = %p.display(), "Skipping optional missing engine dir");
                } else {
                    tracing::warn!(engine = %entry.id, path = %p.display(), "Skipping missing engine dir");
                }
                continue;
            }
            let canonical = fs::canonicalize(p)?;
            if entry.optional && !local_engine_ready(&canonical, &entry) {
                tracing::info!(engine = %entry.id, path = %canonical.display(), "Skipping optional engine missing local files");
                continue;
            }
            canonical
        } else {
            let cands =
                candidate_artifacts(&manifest, &entry.id, &plat, system_node.is_some(), has_cuda);
            if cands.is_empty() {
                if entry.optional {
                    let local_dir = cache_dir.join(&entry.dir);
                    if local_engine_ready(&local_dir, &entry) {
                        fs::canonicalize(local_dir)?
                    } else {
                        tracing::info!(engine = %entry.id, path = %local_dir.display(), "Skipping optional engine (not installed locally)");
                        continue;
                    }
                } else {
                    tracing::info!(engine = %entry.id, platform = %plat, "No engine pack for host platform");
                    continue;
                }
            } else {
                let mut resolved = None;
                for cand in cands {
                    match ensure_engine_pack(client, cand, &mirrors, &cache_dir).await {
                        Ok(dir) => {
                            resolved = Some(dir);
                            break;
                        }
                        Err(err) => {
                            tracing::warn!(engine = %entry.id, error = %err, "Failed to install engine pack candidate");
                        }
                    }
                }
                let Some(dir) = resolved else {
                    continue;
                };
                dir
            }
        };

        let local_node = home.join("node");
        let node_bin = if is_executable_file(&local_node) {
            local_node.display().to_string()
        } else if let Some(sys_node) = &system_node {
            sys_node.display().to_string()
        } else {
            local_node.display().to_string()
        };
        let needs_node = entry.command.iter().any(|c| c.contains("{node}"));
        if needs_node && !is_executable_file(Path::new(&node_bin)) {
            tracing::info!(engine = %entry.id, "Skipping Node-based ladder engine (node unavailable)");
            continue;
        }
        let py_bin = system_python
            .as_ref()
            .map(|p| p.display().to_string())
            .unwrap_or_else(|| "python3".into());
        let home_str = home.display().to_string();

        let command: Vec<String> = entry
            .command
            .iter()
            .map(|part| {
                part.replace("{dir}", &home_str)
                    .replace("{python}", &py_bin)
                    .replace("{node}", &node_bin)
            })
            .collect();
        let options: BTreeMap<String, String> = entry
            .options
            .iter()
            .map(|(k, v)| (k.clone(), v.replace("{dir}", &home_str)))
            .collect();
        let protocol = entry.protocol.unwrap_or_else(|| "uci".into());

        for limit in entry.limits {
            let tag = limit_tag(&limit)?;
            let player_id = format!("{}@{tag}", entry.id);
            specs.insert(
                player_id.clone(),
                EngineSpec {
                    command: command.clone(),
                    limit: limit.clone(),
                    protocol: protocol.clone(),
                    options: options.clone(),
                    first_rank: entry.first_rank,
                    cwd: Some(home.clone()),
                    device,
                    max_instances: entry.max_instances,
                    cuda_visible_devices: None,
                },
            );
            players.push(LadderPlayerMeta {
                id: player_id,
                engine: entry.id.clone(),
                name: entry.name.clone(),
                version: entry.version.clone(),
                search_limit: limit,
                run_id: None,
                milestone: None,
                details: serde_json::json!({
                    "author": entry.author,
                    "source": entry.source,
                    "license": entry.license,
                    "method": entry.method,
                }),
            });
        }
    }

    Ok(LoadedEngines { specs, players })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_bundled_data_parses_cleanly() {
        let openings = load_openings_124();
        assert_eq!(openings.len(), 124);
        let catalog: EnginesFile = serde_json::from_str(BUNDLED_ENGINES_JSON).unwrap();
        assert_eq!(catalog.engines.len(), 7);
        let manifest: PackManifest = serde_json::from_str(BUNDLED_PACKS_JSON).unwrap();
        assert_eq!(manifest.packs.len(), 7);
        assert_eq!(limit_tag("nodes 1000").unwrap(), "n1000");
        assert_eq!(limit_tag("depth 6").unwrap(), "d6");
    }

    #[test]
    fn test_local_engine_ready_and_cuda_pack_filter() {
        let dir = tempfile::tempdir().unwrap();
        let home = dir.path().join("px0-295");
        fs::create_dir_all(&home).unwrap();
        let entry = EngineEntry {
            id: "px0-295".into(),
            name: "Px0".into(),
            version: "net-295".into(),
            author: "A".into(),
            source: "https://example.com".into(),
            license: "GPL-3.0".into(),
            dir: "px0-295".into(),
            command: vec![
                "{dir}/lc0".into(),
                "--weights={dir}/weights.pb.gz".into(),
            ],
            protocol: None,
            first_rank: 0,
            optional: true,
            device: Some("gpu".into()),
            max_instances: Some(2),
            options: BTreeMap::new(),
            limits: vec!["nodes 1".into()],
            method: "MCTS".into(),
        };
        assert!(!local_engine_ready(&home, &entry));

        let exe = home.join("lc0");
        fs::write(&exe, b"#!/bin/sh\n").unwrap();
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            fs::set_permissions(&exe, fs::Permissions::from_mode(0o755)).unwrap();
        }
        assert!(!local_engine_ready(&home, &entry));

        // Zero-byte files must fail readiness check (P2 #7).
        fs::write(home.join("weights.pb.gz"), b"").unwrap();
        assert!(!local_engine_ready(&home, &entry));

        fs::write(home.join("weights.pb.gz"), b"weights").unwrap();
        assert!(local_engine_ready(&home, &entry));

        let manifest = PackManifest {
            mirrors: vec![],
            packs: vec![PackEntry {
                engine_id: "px0-295".into(),
                platform: "linux-x86_64".into(),
                filename: "px0-linux-x86_64-000000000000.tar.gz".into(),
                sha256: "a".repeat(64),
                size_bytes: 123,
                required_files: vec!["lc0".into()],
                executables: vec!["lc0".into()],
                requires_system_node: false,
                requires_cuda: true,
            }],
        };
        assert!(candidate_artifacts(&manifest, "px0-295", "linux-x86_64", false, false).is_empty());
        assert_eq!(
            candidate_artifacts(&manifest, "px0-295", "linux-x86_64", false, true).len(),
            1
        );
    }
}
