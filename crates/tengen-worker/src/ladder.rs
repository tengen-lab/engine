//! `tengen ladder` subcommand: runs the distributed public engine ladder using Hub leases,
//! managed Python runtime (when installed), and content-addressed third-party engine packs.

use crate::config::WorkerConfig;
use crate::driver::NetworkDriver;
use anyhow::{anyhow, bail, ensure, Context, Result};
use std::path::{Path, PathBuf};
use tokio::process::{Child, Command};
use tokio::sync::watch;
use tokio::time::{Duration, Instant};

const IDLE_LADDER_COOLDOWN: Duration = Duration::from_secs(60);
const IDLE_LADDER_DRAIN_TIMEOUT: Duration = Duration::from_secs(45);

pub struct LadderOptions<'a> {
    pub config_path: &'a Path,
    pub python_bin: &'a str,
    pub engine_dir: Option<&'a Path>,
    pub game: &'a str,
    pub device: &'a str,
    pub workers: Option<usize>,
    pub gpu_workers: usize,
    pub evals: &'a str,
    pub precision: &'a str,
    pub engines_root: Option<&'a Path>,
    pub engines_cache: Option<&'a Path>,
    pub out: Option<&'a Path>,
    pub only_engines: Option<&'a str>,
    pub games: Option<u64>,
    pub no_cuda_graphs: bool,
    pub symmetry_cache: bool,
}

fn parse_evals(raw: &str) -> Result<Vec<u32>> {
    let mut out = Vec::new();
    for item in raw.split(',').map(str::trim).filter(|s| !s.is_empty()) {
        let val: u32 = item
            .parse()
            .with_context(|| format!("Invalid evaluation budget {item:?} in --evals"))?;
        ensure!(val >= 1, "--evals values must be positive integers");
        if !out.contains(&val) {
            out.push(val);
        }
    }
    ensure!(!out.is_empty(), "--evals must contain at least one budget");
    Ok(out)
}

fn device_env_and_gpu(
    device: &str,
    requested_gpu_workers: usize,
    parent_cuda_visible: Option<&str>,
) -> Result<(Option<String>, usize)> {
    let d = device.trim();
    if d.eq_ignore_ascii_case("cpu") {
        return Ok((Some(String::new()), 0));
    }
    if d.eq_ignore_ascii_case("auto") || d.eq_ignore_ascii_case("cuda") {
        return Ok((None, requested_gpu_workers));
    }
    if let Some(rest) = d.strip_prefix("cuda:") {
        ensure!(
            !rest.is_empty() && rest.chars().all(|c| c.is_ascii_digit()),
            "Unsupported --device {d:?}: expected auto, cpu, cuda, or cuda:<index>"
        );
        let idx: usize = rest.parse()?;
        // Respect parent CUDA_VISIBLE_DEVICES mapping if already set (e.g. "3,5" + cuda:1 -> "5",
        // and explicit empty "" means GPUs are hidden so cuda:<idx> must fail instead of exposing GPU 0).
        if let Some(parent) = parent_cuda_visible {
            let entries: Vec<&str> = parent
                .split(',')
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .collect();
            let mapped = entries.get(idx).ok_or_else(|| {
                anyhow!("--device {d} is out of range for CUDA_VISIBLE_DEVICES={parent:?}")
            })?;
            return Ok((Some((*mapped).to_string()), requested_gpu_workers));
        }
        return Ok((Some(rest.to_string()), requested_gpu_workers));
    }
    bail!("Unsupported --device {d:?}: expected auto, cpu, cuda, or cuda:<index>");
}

fn abs_path(p: &Path) -> PathBuf {
    std::path::absolute(p).unwrap_or_else(|_| p.to_path_buf())
}

fn build_python_args(
    script: &Path,
    cfg_path: &Path,
    opts: &LadderOptions<'_>,
    evals: &[u32],
    gpu_workers: usize,
) -> Vec<String> {
    let mut args = vec![
        "-u".to_string(),
        abs_path(script).display().to_string(),
        "--distributed".to_string(),
        "--worker-config".to_string(),
        abs_path(cfg_path).display().to_string(),
        "--gpu-workers".to_string(),
        gpu_workers.to_string(),
        "--precision".to_string(),
        opts.precision.to_string(),
        "--evals".to_string(),
    ];
    for e in evals {
        args.push(e.to_string());
    }
    if let Some(w) = opts.workers {
        args.push("--workers".to_string());
        args.push(w.to_string());
    }
    if let Some(root) = opts.engines_root {
        args.push("--root".to_string());
        args.push(abs_path(root).display().to_string());
    }
    if let Some(cache) = opts.engines_cache {
        args.push("--engines-cache".to_string());
        args.push(abs_path(cache).display().to_string());
    }
    if let Some(out) = opts.out {
        args.push("--out".to_string());
        args.push(abs_path(out).display().to_string());
    }
    if let Some(only) = opts.only_engines {
        args.push("--only-engines".to_string());
        args.push(only.to_string());
    }
    if let Some(games) = opts.games {
        args.push("--games".to_string());
        args.push(games.to_string());
    }
    if opts.no_cuda_graphs {
        args.push("--no-cuda-graphs".to_string());
    }
    if opts.symmetry_cache {
        args.push("--symmetry-cache".to_string());
    }
    args
}

#[cfg(unix)]
fn send_signal_pid(sig: libc::c_int, pid: Option<u32>) {
    if let Some(p) = pid {
        // SAFETY: sending a termination signal to our own live child process PID.
        unsafe {
            libc::kill(p as libc::pid_t, sig);
        }
    }
}

#[cfg(unix)]
fn send_signal_pgroup(sig: libc::c_int, pid: Option<u32>) {
    if let Some(p) = pid {
        // SAFETY: child was spawned with process_group(0), so -pid targets its process group.
        unsafe {
            libc::kill(-(p as libc::pid_t), sig);
        }
    }
}

fn spawn_ladder_child(
    python_bin: &str,
    root: &Path,
    py_args: &[String],
    cuda_visible: Option<&str>,
) -> Result<Child> {
    let mut cmd = Command::new(python_bin);
    cmd.args(py_args)
        .current_dir(root)
        .env("TORCHDYNAMO_DISABLE", "1")
        .kill_on_drop(true);

    #[cfg(unix)]
    {
        // Put the Python runner in its own process group so interactive Ctrl-C does not
        // immediately kill child UCI/UCCI engine processes before the runner can drain active games.
        cmd.process_group(0);
    }

    let existing_py = std::env::var("PYTHONPATH").unwrap_or_default();
    let new_py = if existing_py.is_empty() {
        root.display().to_string()
    } else {
        format!("{}:{existing_py}", root.display())
    };
    cmd.env("PYTHONPATH", new_py);

    if let Some(cuda_dev) = cuda_visible {
        cmd.env("CUDA_VISIBLE_DEVICES", cuda_dev);
    }

    cmd.spawn()
        .with_context(|| format!("Failed to start ladder runner using {python_bin}"))
}

pub struct IdleLadderOptions<'a> {
    pub python_bin: &'a str,
    pub engine_dir: Option<&'a Path>,
    pub config_path: &'a Path,
    pub cache_dir: &'a Path,
    pub work_dir: &'a Path,
    pub device: &'a str,
    pub workers: Option<usize>,
    pub gpu_workers: usize,
}

fn build_idle_fill_args(
    script: &Path,
    cfg_path: &Path,
    engines_cache: &Path,
    out_dir: &Path,
    cpu_workers: usize,
    gpu_workers: usize,
) -> Vec<String> {
    vec![
        "-u".to_string(),
        abs_path(script).display().to_string(),
        "--distributed".to_string(),
        "--idle-fill".to_string(),
        "--max-lease-batch".to_string(),
        "1".to_string(),
        "--lease-ttl-sec".to_string(),
        "600".to_string(),
        "--worker-config".to_string(),
        abs_path(cfg_path).display().to_string(),
        "--gpu-workers".to_string(),
        gpu_workers.to_string(),
        "--workers".to_string(),
        cpu_workers.to_string(),
        "--precision".to_string(),
        "auto".to_string(),
        "--evals".to_string(),
        "129".to_string(),
        "1025".to_string(),
        "--engines-cache".to_string(),
        abs_path(engines_cache).display().to_string(),
        "--out".to_string(),
        abs_path(out_dir).display().to_string(),
    ]
}

/// Manages an opportunistic background `public_ladder.py --idle-fill` subprocess while `tengen join` is idle.
pub struct IdleLadderRunner {
    python_bin: String,
    root: PathBuf,
    py_args: Vec<String>,
    cuda_visible: Option<String>,
    child: Option<Child>,
    cooldown_until: Instant,
    drain_timeout: Duration,
}

impl IdleLadderRunner {
    pub fn new(opts: IdleLadderOptions<'_>) -> Result<Self> {
        let root = abs_path(&NetworkDriver::resolve_engine_dir(opts.engine_dir)?);
        let script = root.join("scripts/public_ladder.py");
        ensure!(
            script.is_file(),
            "Ladder runner script not found at {}",
            script.display()
        );
        let parent_cuda = std::env::var("CUDA_VISIBLE_DEVICES").ok();
        let (cuda_visible, gpu_workers) =
            device_env_and_gpu(opts.device, opts.gpu_workers, parent_cuda.as_deref())?;
        let cpu_workers = opts.workers.unwrap_or_else(|| {
            std::thread::available_parallelism()
                .map(|n| (n.get() / 2).clamp(1, 4))
                .unwrap_or(2)
        });
        ensure!(
            cpu_workers > 0 || gpu_workers > 0,
            "at least one CPU or GPU ladder worker must be enabled for idle ladder fill"
        );
        let py_args = build_idle_fill_args(
            &script,
            opts.config_path,
            &opts.cache_dir.join("engines"),
            &opts.work_dir.join("ladder/xiangqi"),
            cpu_workers,
            gpu_workers,
        );
        Ok(Self {
            python_bin: opts.python_bin.to_string(),
            root,
            py_args,
            cuda_visible,
            child: None,
            cooldown_until: Instant::now(),
            drain_timeout: IDLE_LADDER_DRAIN_TIMEOUT,
        })
    }

    #[cfg(test)]
    pub fn is_running(&mut self) -> bool {
        self.poll_status();
        self.child.is_some()
    }

    pub fn poll_status(&mut self) {
        let Some(child) = &mut self.child else {
            return;
        };
        match child.try_wait() {
            Ok(Some(st)) => {
                if st.success() {
                    tracing::info!("Idle public-ladder fill finished or queue empty");
                } else {
                    tracing::warn!(code = ?st.code(), "Idle public-ladder fill exited unexpectedly");
                }
                self.child = None;
                self.cooldown_until = Instant::now() + IDLE_LADDER_COOLDOWN;
            }
            Ok(None) => {}
            Err(err) => {
                tracing::warn!(error = %err, "Failed checking idle public-ladder child status");
                self.child = None;
                self.cooldown_until = Instant::now() + IDLE_LADDER_COOLDOWN;
            }
        }
    }

    pub fn ensure_running(&mut self) -> Result<()> {
        self.poll_status();
        if self.child.is_some() || Instant::now() < self.cooldown_until {
            return Ok(());
        }
        let child = spawn_ladder_child(
            &self.python_bin,
            &self.root,
            &self.py_args,
            self.cuda_visible.as_deref(),
        )?;
        tracing::info!("Idle worker starting background public-ladder fill");
        self.child = Some(child);
        Ok(())
    }

    pub async fn stop_and_drain(&mut self, force_abort_rx: &mut watch::Receiver<bool>) -> bool {
        self.poll_status();
        let Some(mut child) = self.child.take() else {
            return false;
        };
        tracing::info!("Stopping idle public-ladder fill to run Hub task");
        #[cfg(unix)]
        send_signal_pid(libc::SIGTERM, child.id());

        let deadline = tokio::time::sleep(self.drain_timeout);
        tokio::pin!(deadline);
        let wait_force = async {
            if force_abort_rx.wait_for(|&v| v).await.is_err() {
                std::future::pending::<()>().await;
            }
        };
        let force_kill = tokio::select! {
            status = child.wait() => {
                if let Ok(st) = status {
                    tracing::info!(code = ?st.code(), "Idle public-ladder fill drained cleanly");
                }
                false
            }
            _ = &mut deadline => {
                tracing::warn!(timeout_secs = self.drain_timeout.as_secs(), "Timed out waiting for idle public-ladder fill to drain; killing process group");
                true
            }
            _ = wait_force => {
                tracing::warn!("Force-killing idle public-ladder fill on immediate abort signal");
                true
            }
        };
        if force_kill {
            #[cfg(unix)]
            send_signal_pgroup(libc::SIGKILL, child.id());
            let _ = child.kill().await;
            let _ = child.wait().await;
        }
        true
    }
}

impl Drop for IdleLadderRunner {
    fn drop(&mut self) {
        if let Some(child) = &self.child {
            #[cfg(unix)]
            send_signal_pgroup(libc::SIGKILL, child.id());
        }
    }
}

pub async fn command(opts: LadderOptions<'_>) -> Result<()> {
    ensure!(
        opts.game == "xiangqi",
        "Public ladder currently supports only --game xiangqi (got {:?})",
        opts.game
    );
    let evals = parse_evals(opts.evals)?;
    let parent_cuda = std::env::var("CUDA_VISIBLE_DEVICES").ok();
    let (cuda_visible, gpu_workers) =
        device_env_and_gpu(opts.device, opts.gpu_workers, parent_cuda.as_deref())?;
    let root = abs_path(&NetworkDriver::resolve_engine_dir(opts.engine_dir)?);
    let script = root.join("scripts/public_ladder.py");
    ensure!(
        script.is_file(),
        "Ladder runner script not found at {}",
        script.display()
    );

    let cfg_abs = abs_path(opts.config_path);
    let cfg = WorkerConfig::load_or_init(&cfg_abs, None)?;
    ensure!(
        !cfg.api_token.trim().is_empty(),
        "No worker API token in {}. Run `tengen login` first.",
        cfg_abs.display()
    );

    let py_args = build_python_args(&script, &cfg_abs, &opts, &evals, gpu_workers);
    #[cfg(unix)]
    let (mut sigint, mut sigterm, mut sighup) = {
        use tokio::signal::unix::{signal, SignalKind};
        (
            signal(SignalKind::interrupt())?,
            signal(SignalKind::terminate())?,
            signal(SignalKind::hangup())?,
        )
    };

    let mut child = spawn_ladder_child(opts.python_bin, &root, &py_args, cuda_visible.as_deref())?;

    #[cfg(unix)]
    let status = wait_with_signal_forwarding(&mut child, &mut sigint, &mut sigterm, &mut sighup).await?;
    #[cfg(not(unix))]
    let status = child.wait().await?;
    if !status.success() {
        return Err(anyhow!(
            "Ladder runner exited with status {}",
            status
                .code()
                .map(|c| c.to_string())
                .unwrap_or_else(|| "signal".into())
        ));
    }
    Ok(())
}

#[cfg(unix)]
async fn wait_with_signal_forwarding(
    child: &mut Child,
    sigint: &mut tokio::signal::unix::Signal,
    sigterm: &mut tokio::signal::unix::Signal,
    sighup: &mut tokio::signal::unix::Signal,
) -> Result<std::process::ExitStatus> {
    let mut draining = false;
    loop {
        let on_signal = |draining: &mut bool, pid: Option<u32>| {
            if !*draining {
                *draining = true;
                send_signal_pid(libc::SIGTERM, pid);
            } else {
                send_signal_pgroup(libc::SIGKILL, pid);
            }
        };
        tokio::select! {
            status = child.wait() => return Ok(status?),
            _ = sigint.recv() => on_signal(&mut draining, child.id()),
            _ = sigterm.recv() => on_signal(&mut draining, child.id()),
            _ = sighup.recv() => on_signal(&mut draining, child.id()),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_parse_evals_and_device_mapping() {
        assert_eq!(parse_evals("64,800,64").unwrap(), vec![64, 800]);
        assert!(parse_evals("").is_err());
        assert!(parse_evals("0").is_err());
        assert!(parse_evals("abc").is_err());

        assert_eq!(
            device_env_and_gpu("cpu", 8, None).unwrap(),
            (Some(String::new()), 0)
        );
        assert_eq!(device_env_and_gpu("auto", 8, None).unwrap(), (None, 8));
        assert_eq!(
            device_env_and_gpu("cuda:2", 6, None).unwrap(),
            (Some("2".into()), 6)
        );
        // Respects parent CUDA_VISIBLE_DEVICES relative mapping.
        assert_eq!(
            device_env_and_gpu("cuda:1", 6, Some("3,5")).unwrap(),
            (Some("5".into()), 6)
        );
        assert!(device_env_and_gpu("cuda:2", 6, Some("3,5")).is_err());
        assert!(device_env_and_gpu("cuda:0", 6, Some("")).is_err());
        assert!(device_env_and_gpu("cuda:foo", 4, None).is_err());
    }

    #[test]
    fn test_build_python_args_distributed_flags_and_absolute_paths() {
        let opts = LadderOptions {
            config_path: Path::new("rel/worker.json"),
            python_bin: "python3",
            engine_dir: None,
            game: "xiangqi",
            device: "cuda:2",
            workers: Some(7),
            gpu_workers: 8,
            evals: "64,800",
            precision: "auto",
            engines_root: Some(Path::new("rel/engines")),
            engines_cache: Some(Path::new("rel/cache")),
            out: Some(Path::new("rel/out")),
            only_engines: Some("pikafish-20260906"),
            games: Some(10),
            no_cuda_graphs: true,
            symmetry_cache: false,
        };
        let args = build_python_args(
            Path::new("scripts/public_ladder.py"),
            opts.config_path,
            &opts,
            &[64, 800],
            8,
        );
        assert!(args.contains(&"--distributed".to_string()));
        assert!(args.contains(&"--no-cuda-graphs".to_string()));
        assert!(!args.contains(&"--symmetry-cache".to_string()));
        for flag in ["--worker-config", "--root", "--engines-cache", "--out"] {
            let idx = args.iter().position(|a| a == flag).unwrap();
            assert!(
                Path::new(&args[idx + 1]).is_absolute(),
                "path for {flag} must be absolute, got {}",
                args[idx + 1]
            );
        }
        let eval_idx = args.iter().position(|a| a == "--evals").unwrap();
        assert_eq!(&args[eval_idx + 1..eval_idx + 3], &["64", "800"]);
    }

    #[test]
    fn test_build_idle_fill_args_flags_and_absolute_paths() {
        let args = build_idle_fill_args(
            Path::new("scripts/public_ladder.py"),
            Path::new("rel/worker.json"),
            Path::new("rel/cache/engines"),
            Path::new("rel/work/ladder/xiangqi"),
            3,
            2,
        );
        assert!(args.contains(&"--distributed".to_string()));
        assert!(args.contains(&"--idle-fill".to_string()));
        let batch_idx = args.iter().position(|a| a == "--max-lease-batch").unwrap();
        assert_eq!(args[batch_idx + 1], "1");
        let ttl_idx = args.iter().position(|a| a == "--lease-ttl-sec").unwrap();
        assert_eq!(args[ttl_idx + 1], "600");
        let workers_idx = args.iter().position(|a| a == "--workers").unwrap();
        assert_eq!(args[workers_idx + 1], "3");
        let gpu_idx = args.iter().position(|a| a == "--gpu-workers").unwrap();
        assert_eq!(args[gpu_idx + 1], "2");
        let eval_idx = args.iter().position(|a| a == "--evals").unwrap();
        assert_eq!(&args[eval_idx + 1..eval_idx + 3], &["129", "1025"]);
        assert!(Path::new(&args[1]).is_absolute());
        for flag in ["--worker-config", "--engines-cache", "--out"] {
            let idx = args.iter().position(|a| a == flag).unwrap();
            assert!(
                Path::new(&args[idx + 1]).is_absolute(),
                "path for {flag} must be absolute, got {}",
                args[idx + 1]
            );
        }
    }

    #[test]
    fn test_idle_ladder_runner_new_rejects_zero_workers() {
        let tmp = std::env::temp_dir().join(format!(
            "tengen-idle-ladder-test-{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&tmp);
        std::fs::create_dir_all(tmp.join("scripts")).unwrap();
        std::fs::write(tmp.join("scripts/public_ladder.py"), "").unwrap();
        std::fs::write(tmp.join("scripts/run_hub_task.py"), "").unwrap();

        let err = IdleLadderRunner::new(IdleLadderOptions {
            python_bin: "python3",
            engine_dir: Some(&tmp),
            config_path: &tmp.join("worker.json"),
            cache_dir: &tmp.join("cache"),
            work_dir: &tmp.join("work"),
            device: "cpu",
            workers: Some(0),
            gpu_workers: 2,
        })
        .err()
        .unwrap();
        assert!(err
            .to_string()
            .contains("at least one CPU or GPU ladder worker"));

        let ok = IdleLadderRunner::new(IdleLadderOptions {
            python_bin: "python3",
            engine_dir: Some(&tmp),
            config_path: &tmp.join("worker.json"),
            cache_dir: &tmp.join("cache"),
            work_dir: &tmp.join("work"),
            device: "cpu",
            workers: Some(2),
            gpu_workers: 2,
        });
        assert!(ok.is_ok());
        let _ = std::fs::remove_dir_all(&tmp);
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn test_idle_ladder_runner_lifecycle_cooldown_and_drain() {
        let mut runner = IdleLadderRunner {
            python_bin: "sh".to_string(),
            root: std::env::temp_dir(),
            py_args: vec![
                "-c".to_string(),
                "trap 'exit 0' TERM; while true; do sleep 0.05; done".to_string(),
            ],
            cuda_visible: None,
            child: None,
            cooldown_until: Instant::now(),
            drain_timeout: Duration::from_secs(2),
        };
        assert!(!runner.is_running());
        runner.ensure_running().unwrap();
        assert!(runner.is_running());

        let (_tx, mut rx) = watch::channel(false);
        assert!(runner.stop_and_drain(&mut rx).await);
        assert!(!runner.is_running());
        assert!(!runner.stop_and_drain(&mut rx).await);

        let mut exiting_runner = IdleLadderRunner {
            python_bin: "sh".to_string(),
            root: std::env::temp_dir(),
            py_args: vec!["-c".to_string(), "exit 0".to_string()],
            cuda_visible: None,
            child: None,
            cooldown_until: Instant::now(),
            drain_timeout: Duration::from_secs(1),
        };
        exiting_runner.ensure_running().unwrap();
        for _ in 0..40 {
            if !exiting_runner.is_running() {
                break;
            }
            tokio::time::sleep(Duration::from_millis(25)).await;
        }
        assert!(!exiting_runner.is_running());
        assert!(exiting_runner.cooldown_until > Instant::now());
        exiting_runner.ensure_running().unwrap();
        assert!(!exiting_runner.is_running());

        let mut stubborn_runner = IdleLadderRunner {
            python_bin: "sh".to_string(),
            root: std::env::temp_dir(),
            py_args: vec!["-c".to_string(), "trap '' TERM; sleep 10".to_string()],
            cuda_visible: None,
            child: None,
            cooldown_until: Instant::now(),
            drain_timeout: Duration::from_millis(100),
        };
        stubborn_runner.ensure_running().unwrap();
        tokio::time::sleep(Duration::from_millis(50)).await;
        assert!(stubborn_runner.stop_and_drain(&mut rx).await);
        assert!(!stubborn_runner.is_running());
    }
}
