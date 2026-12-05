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

    pub fn lock_for_worker(path: &Path) -> Result<(PathBuf, std::fs::File)> {
        let path = match path.canonicalize() {
            Ok(path) => path,
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => std::path::absolute(path)?,
            Err(e) => return Err(e.into()),
        };
        let lock_path = path.with_added_extension("lock");
        std::fs::create_dir_all(lock_path.parent().context("Config has no parent directory")?)?;
        // Saving the config replaces its inode. The sidecar stays in place across saves and exits.
        let lock = std::fs::File::options()
            .read(true)
            .write(true)
            .create(true)
            .truncate(false)
            .open(&lock_path)
            .with_context(|| format!("Cannot open worker lock {}", lock_path.display()))?;
        match lock.try_lock() {
            Ok(()) => Ok((path, lock)),
            Err(std::fs::TryLockError::WouldBlock) => anyhow::bail!(
                "Another tengen process is using config {}. Stop it before starting this node again.", path.display()
            ),
            Err(std::fs::TryLockError::Error(e)) => Err(e).context("Cannot lock worker config"),
        }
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
        let tmp = path.with_added_extension("tmp");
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

pub fn nvidia_smi() -> &'static str {
    let wsl = "/usr/lib/wsl/lib/nvidia-smi";
    if Path::new(wsl).is_file() { wsl } else { "nvidia-smi" }
}

#[derive(Default, Deserialize)]
pub struct TorchDevice {
    pub version: Option<String>,
    #[serde(default)]
    pub internal_eval: bool,
    #[serde(default)]
    pub eval_opponent_pairs: bool,
    pub name: Option<String>,
    pub vram_mib: Option<u64>,
    pub uuid: Option<String>,
}

fn probe_engine(python: &str, device: &str, checkout: Option<&Path>) -> TorchDevice {
    const PROBE: &str = r#"import json, sys, torch, numpy
device = sys.argv[1]
if len(sys.argv) > 2:
    from scripts import run_hub_task
    assert callable(run_hub_task.resolve_run_setup)
result = {"version": torch.__version__}
if len(sys.argv) > 2:
    result["internal_eval"] = getattr(run_hub_task, "INTERNAL_EVAL", False)
    result["eval_opponent_pairs"] = getattr(run_hub_task, "EVAL_OPPONENT_PAIRS", False)
if device == "auto":
    device = "cuda" if torch.cuda.is_available() else "cpu"
if torch.device(device).type == "cuda" and torch.cuda.is_available():
    p = torch.cuda.get_device_properties(device)
    result.update(name=p.name, vram_mib=p.total_memory // 2**20)
    uuid = str(getattr(p, "uuid", "") or "")
    if uuid:
        result["uuid"] = uuid if uuid.startswith(("GPU-", "MIG-")) else "GPU-" + uuid
print(json.dumps(result))"#;
    let mut cmd = Command::new(python);
    cmd.args(["-c", PROBE, device]);
    if let Some(root) = checkout { cmd.current_dir(root).arg("engine"); }
    cmd.output().ok()
        .filter(|o| o.status.success())
        .and_then(|o| serde_json::from_slice(&o.stdout).ok())
        .unwrap_or_default()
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

pub fn collect_capabilities(python_bin: &str, external_engines: Vec<String>, engine_dir: Option<&Path>, device: &str) -> (NodeCapabilities, Option<String>) {
    let probe = probe_engine(python_bin, device, engine_dir);
    let cpu_cores = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(1);
    let supported_games = registered_games()
        .into_iter()
        .map(|g| g.game_id)
        .collect();
    let output=|cmd:&mut Command| cmd.output().ok().filter(|o|o.status.success())
        .map(|o|String::from_utf8_lossy(&o.stdout).trim().to_owned());
    let packaged = engine_dir.and_then(|dir| std::fs::read_to_string(dir.join("ENGINE_COMMIT")).ok())
        .map(|s| s.trim().to_owned());
    let commit = packaged.clone().or_else(|| engine_dir.and_then(|dir|
        output(Command::new("git").current_dir(dir).args(["rev-parse", "HEAD"]))));
    let dirty = if packaged.is_some() { Some(false) } else {
        engine_dir.and_then(|dir| output(Command::new("git").current_dir(dir).args(["status", "--porcelain"])))
            .map(|s| !s.is_empty())
    };
    let torch_version = probe.version;
    let hardware = probe
        .name
        .as_ref()
        .and_then(|_| crate::native::cuda_index(device).ok())
        .and_then(|ordinal| tengen_infer::inspect_cuda(ordinal).ok().flatten())
        .map(|gpu| gpu.info);
    let (gpu_name, gpu_vram_mb, gpu_uuid, driver_version) = match hardware {
        Some(info) => (
            Some(info.name),
            Some(info.memory_bytes >> 20),
            probe.uuid.or(Some(info.uuid)),
            Some(info.driver_version),
        ),
        None => (probe.name, probe.vram_mib, probe.uuid, None),
    };
    (NodeCapabilities {
        client_version: client_version(),
        os: std::env::consts::OS.to_string(),
        arch: std::env::consts::ARCH.to_string(),
        gpu_name,
        gpu_vram_mb,
        cpu_cores,
        actor_backend: torch_version.as_ref().map(|_| "pytorch".to_owned()),
        python_available: torch_version.is_some(),
        engine_commit:commit, engine_dirty:dirty, torch_version, driver_version,
        supported_games,
        worker_version: env!("CARGO_PKG_VERSION").to_string(),
        external_engines,
        internal_eval: probe.internal_eval,
        eval_opponent_pairs: probe.eval_opponent_pairs,
        p2p_addrs: Vec::new(),
    }, gpu_uuid)
}
