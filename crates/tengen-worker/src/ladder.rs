//! `tengen ladder` subcommand: runs the distributed public engine ladder using Hub leases,
//! managed Python runtime (when installed), and content-addressed third-party engine packs.

use crate::config::WorkerConfig;
use crate::driver::NetworkDriver;
use anyhow::{anyhow, bail, ensure, Context, Result};
use std::path::{Path, PathBuf};
use tokio::process::Command;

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
        // Respect parent CUDA_VISIBLE_DEVICES mapping if already set (e.g. "3,5" + cuda:1 -> "5").
        if let Some(parent) = parent_cuda_visible {
            let entries: Vec<&str> = parent
                .split(',')
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .collect();
            if !entries.is_empty() {
                let mapped = entries.get(idx).ok_or_else(|| {
                    anyhow!("--device {d} is out of range for CUDA_VISIBLE_DEVICES={parent:?}")
                })?;
                return Ok((Some((*mapped).to_string()), requested_gpu_workers));
            }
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
    let mut cmd = Command::new(opts.python_bin);
    cmd.args(&py_args)
        .current_dir(&root)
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

    let mut child = cmd
        .spawn()
        .with_context(|| format!("Failed to start ladder runner using {}", opts.python_bin))?;

    let status = wait_with_signal_forwarding(&mut child).await?;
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

async fn wait_with_signal_forwarding(
    child: &mut tokio::process::Child,
) -> Result<std::process::ExitStatus> {
    #[cfg(unix)]
    {
        use tokio::signal::unix::{signal, SignalKind};
        let mut sigint = signal(SignalKind::interrupt())?;
        let mut sigterm = signal(SignalKind::terminate())?;
        let send_pid = |sig: libc::c_int, pid: Option<u32>| {
            if let Some(p) = pid {
                // SAFETY: sending SIGTERM/SIGKILL to our own live child process PID.
                unsafe {
                    libc::kill(p as libc::pid_t, sig);
                }
            }
        };
        let send_pgroup = |sig: libc::c_int, pid: Option<u32>| {
            if let Some(p) = pid {
                // SAFETY: child was spawned with process_group(0), so -pid targets its process group.
                unsafe {
                    libc::kill(-(p as libc::pid_t), sig);
                }
            }
        };
        let mut draining = false;
        loop {
            tokio::select! {
                status = child.wait() => return Ok(status?),
                _ = sigint.recv() => {
                    if !draining {
                        draining = true;
                        // Forward SIGTERM only to the Python runner so active engine games drain cleanly.
                        send_pid(libc::SIGTERM, child.id());
                    } else {
                        // Second signal force-kills the whole child process group.
                        send_pgroup(libc::SIGKILL, child.id());
                    }
                }
                _ = sigterm.recv() => {
                    if !draining {
                        draining = true;
                        send_pid(libc::SIGTERM, child.id());
                    } else {
                        send_pgroup(libc::SIGKILL, child.id());
                    }
                }
            }
        }
    }
    #[cfg(not(unix))]
    {
        Ok(child.wait().await?)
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
}
