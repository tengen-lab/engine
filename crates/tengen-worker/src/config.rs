use anyhow::{Context, Result};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::path::{Path, PathBuf};
use std::process::Command;
use tengen_games::registered_games;
use tengen_protocol::NodeCapabilities;

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct WorkerConfig {
    pub hub_url: String,
    pub api_token: String,
    pub node_id: Option<String>,
    pub node_name: String,
    pub machine_fingerprint: String,
    pub cache_dir: PathBuf,
    pub work_dir: PathBuf,
}

impl WorkerConfig {
    pub fn default_config_path() -> PathBuf {
        if let Ok(p) = std::env::var("TENGEN_CONFIG") {
            let trimmed = p.trim();
            if !trimmed.is_empty() {
                return PathBuf::from(trimmed);
            }
        }
        default_tengen_dir().join("worker.json")
    }

    pub fn load_or_init(path: &Path, hub_override: Option<&str>) -> Result<Self> {
        if path.exists() {
            let raw = std::fs::read_to_string(path)
                .with_context(|| format!("Failed to read config {}", path.display()))?;
            let mut cfg: Self = serde_json::from_str(&raw)
                .with_context(|| format!("Invalid config JSON in {}", path.display()))?;
            if let Some(hub) = hub_override {
                cfg.hub_url = normalize_hub_url(hub);
            }
            return Ok(cfg);
        }
        let base_dir = path
            .parent()
            .map(Path::to_path_buf)
            .unwrap_or_else(default_tengen_dir);
        let default_name = hostname();
        Ok(Self {
            hub_url: normalize_hub_url(hub_override.unwrap_or("http://127.0.0.1:8787")),
            api_token: String::new(),
            node_id: None,
            node_name: default_name,
            machine_fingerprint: compute_machine_fingerprint(),
            cache_dir: base_dir.join("cache"),
            work_dir: base_dir.join("work"),
        })
    }

    pub fn save(&self, path: &Path) -> Result<()> {
        if let Some(parent) = path.parent() {
            std::fs::create_dir_all(parent)?;
        }
        let tmp = path.with_extension("json.tmp");
        let content = serde_json::to_string_pretty(self)?;
        std::fs::write(&tmp, content.as_bytes())?;
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            let _ = std::fs::set_permissions(&tmp, std::fs::Permissions::from_mode(0o600));
        }
        std::fs::rename(&tmp, path)?;
        Ok(())
    }
}

pub fn normalize_hub_url(raw: &str) -> String {
    raw.trim().trim_end_matches('/').to_string()
}

pub fn resolve_hub_or_signed_url(hub_url: &str, raw_url: &str) -> String {
    if raw_url.starts_with("http://") || raw_url.starts_with("https://") {
        raw_url.to_string()
    } else if raw_url.starts_with('/') {
        format!("{}{}", normalize_hub_url(hub_url), raw_url)
    } else {
        format!("{}/{}", normalize_hub_url(hub_url), raw_url)
    }
}

pub fn default_tengen_dir() -> PathBuf {
    let home = std::env::var_os("HOME")
        .or_else(|| std::env::var_os("USERPROFILE"))
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from("."));
    home.join(".tengen")
}

pub fn hostname() -> String {
    for key in ["HOSTNAME", "COMPUTERNAME"] {
        if let Ok(v) = std::env::var(key) {
            let trimmed = v.trim();
            if !trimmed.is_empty() {
                return trimmed.to_string();
            }
        }
    }
    if let Ok(out) = Command::new("hostname").output() {
        if out.status.success() {
            let s = String::from_utf8_lossy(&out.stdout).trim().to_string();
            if !s.is_empty() {
                return s;
            }
        }
    }
    "tengen-node".to_string()
}

pub fn compute_machine_fingerprint() -> String {
    let mut hasher = Sha256::new();
    hasher.update(hostname().as_bytes());
    hasher.update(b"|");
    hasher.update(std::env::consts::OS.as_bytes());
    hasher.update(b"|");
    hasher.update(std::env::consts::ARCH.as_bytes());
    if let Ok(mid) = std::fs::read_to_string("/etc/machine-id") {
        hasher.update(b"|");
        hasher.update(mid.trim().as_bytes());
    }
    if let Ok(user) = std::env::var("USER") {
        hasher.update(b"|");
        hasher.update(user.as_bytes());
    }
    hex::encode(hasher.finalize())
}

pub fn probe_gpu() -> (Option<String>, Option<u64>) {
    let Ok(out) = Command::new("nvidia-smi")
        .args(["--query-gpu=name,memory.total", "--format=csv,noheader,nounits"])
        .output()
    else {
        return (None, None);
    };
    if !out.status.success() {
        return (None, None);
    }
    let text = String::from_utf8_lossy(&out.stdout);
    let mut names = Vec::new();
    let mut total_vram: Option<u64> = None;
    for line in text.lines() {
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        let mut parts = trimmed.splitn(2, ',');
        if let Some(name) = parts.next() {
            names.push(name.trim().to_string());
        }
        if let Some(vram) = parts.next() {
            if let Ok(mb) = vram.trim().parse::<u64>() {
                total_vram = Some(total_vram.unwrap_or(0) + mb);
            }
        }
    }
    if names.is_empty() {
        (None, None)
    } else if names.len() == 1 {
        (Some(names.remove(0)), total_vram)
    } else {
        (Some(format!("{}x {}", names.len(), names[0])), total_vram)
    }
}

pub fn client_version() -> u32 {
    include_str!("../../../hub_client_version").trim().parse().expect("invalid embedded hub_client_version")
}

pub fn check_checkout_version(path: &Path) -> Result<()> {
    let version = std::fs::read_to_string(path.join("hub_client_version"))?;
    if version.trim().parse::<u32>()? != client_version() {
        anyhow::bail!("Client version {} differs from checkout {}. Rebuild tengen before starting.", client_version(), version.trim());
    }
    Ok(())
}

pub fn collect_capabilities(python_bin: &str, external_engines: Vec<String>, engine_dir: Option<&Path>) -> NodeCapabilities {
    let (gpu_name, gpu_vram_mb) = probe_gpu();
    let cpu_cores = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(1);
    let supported_games = registered_games()
        .into_iter()
        .map(|g| g.game_id)
        .collect();
    let output=|cmd:&mut Command| cmd.output().ok().filter(|o|o.status.success())
        .map(|o|String::from_utf8_lossy(&o.stdout).trim().to_owned());
    let commit=engine_dir.and_then(|dir|output(Command::new("git").current_dir(dir).args(["rev-parse","HEAD"])));
    let dirty=engine_dir.and_then(|dir|output(Command::new("git").current_dir(dir).args(["status","--porcelain"]))).map(|s|!s.is_empty());
    let torch_version=output(Command::new(python_bin).args(["-c","import torch,numpy;print(torch.__version__)"]));
    let driver_version=output(Command::new("nvidia-smi").args(["--query-gpu=driver_version","--format=csv,noheader"])).and_then(|s|s.lines().next().map(str::to_owned));
    NodeCapabilities {
        client_version: client_version(),
        os: std::env::consts::OS.to_string(),
        arch: std::env::consts::ARCH.to_string(),
        gpu_name,
        gpu_vram_mb,
        cpu_cores,
        python_available: torch_version.is_some(),
        engine_commit:commit, engine_dirty:dirty, torch_version, driver_version,
        supported_games,
        worker_version: env!("CARGO_PKG_VERSION").to_string(),
        external_engines,
    }
}
