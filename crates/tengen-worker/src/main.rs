mod artifacts;
mod auth;
mod cache;
mod config;
mod connection;
mod driver;
mod engines;
mod executor;
mod import;
mod install_download;
mod ladder;
mod ladder_native;
mod managed;
mod native;
mod native_check;
#[cfg(test)]
mod mock_hub;
mod p2p;
mod pipeline;
mod release_version;
mod resume_uploader;
mod telemetry;
mod worker;

use anyhow::{anyhow, Context, Result};
use clap::{Args, Parser, Subcommand};
use std::path::PathBuf;
use tengen_games::registered_games;
use tengen_protocol::WorkerRole;

use crate::config::{normalize_hub_url, WorkerConfig};
use crate::engines::EnginePaths;
use crate::worker::JoinOptions;

#[derive(Parser)]
#[command(
    name = "tengen",
    version = env!("TENGEN_BUILT_CLI_VERSION"),
    about = "Tengen Distributed Board-Game Training Client (Actor / Evaluator / Learner)"
)]
struct Cli {
    /// Path to worker credential/state config JSON (or set TENGEN_CONFIG)
    #[arg(long, global = true)]
    config: Option<PathBuf>,

    /// Python interpreter for --driver pytorch
    #[arg(long, global = true)]
    python: Option<String>,

    #[command(flatten)]
    engines: EnginePaths,

    #[command(subcommand)]
    command: Commands,
}

#[derive(Args, Clone, Debug, Default)]
struct NodeIdentityArgs {
    /// Logical slot name for ephemeral/cloud hosts (derives a stable fingerprint & default node name across restarts)
    #[arg(long, env = "TENGEN_SLOT", conflicts_with = "machine_fingerprint")]
    slot: Option<String>,
    /// Explicit machine fingerprint override for reusing an existing Hub node identity
    #[arg(long, env = "TENGEN_MACHINE_FINGERPRINT", conflicts_with = "slot")]
    machine_fingerprint: Option<String>,
}

#[derive(Subcommand)]
enum Commands {
    /// Install or repair the signed client and its managed Python environment
    Setup {
        #[arg(long, default_value = "auto")]
        device: String,
        /// Install the managed Python environment for learning and evaluation.
        #[arg(long, conflicts_with="driver")]
        with_learner: bool,
        #[arg(long,value_parser=["pytorch","rust-rollout"])]
        driver: Option<String>,
    },
    /// Check driver, disk, engine and Hub availability
    Doctor {
        #[arg(long, default_value = "auto")]
        device: String,
    },
    #[command(hide = true)]
    ReleaseInfo,
    #[command(hide = true)]
    VerifyInstall,
    #[command(hide = true)]
    PrepareRuntime { slot: PathBuf, device: String },
    /// Display notices for code bundled in the binary
    Licenses,
    /// Attach a validated continual checkpoint to a paused Hub training line
    Import {
        #[arg(long)]
        run: String,
        #[arg(long)]
        resume: PathBuf,
        #[arg(long)]
        meta: Option<PathBuf>,
        #[arg(long)]
        engine_dir: Option<PathBuf>,
    },
    /// Run the distributed public engine ladder (Hub leases + verified cached engine packs)
    Ladder {
        /// Board game identifier (currently: xiangqi)
        #[arg(long, default_value = "xiangqi")]
        game: String,
        /// Inference backend for checkpoint games (auto / native / pytorch)
        #[arg(long, default_value = "auto", value_parser = ["auto", "native", "pytorch"])]
        driver: String,
        /// Path to tengen/engine checkout (optional; uses managed runtime when installed)
        #[arg(long)]
        engine_dir: Option<PathBuf>,
        /// Compute device for checkpoint inference (auto / cuda:<idx> / cpu)
        #[arg(long, default_value = "auto")]
        device: String,
        /// Concurrent CPU engine worker slots
        #[arg(long)]
        workers: Option<usize>,
        /// Concurrent checkpoint games to fill GPU batches (0 disables neural networks)
        #[arg(long, default_value_t = 8)]
        gpu_workers: usize,
        /// Concurrent games using GPU-backed external engines (e.g. px0; 0 disables GPU external engines)
        #[arg(long, default_value_t = 1)]
        gpu_engine_workers: usize,
        /// Comma-separated search evaluation budgets for Tengen checkpoints (e.g. 64,800)
        #[arg(long, default_value = "64,800")]
        evals: String,
        /// Checkpoint inference precision
        #[arg(long, default_value = "auto", value_parser = ["auto", "fp32", "fp16", "bf16"])]
        precision: String,
        /// Optional legacy local engines directory (auto-fetches verified packs when omitted)
        #[arg(long)]
        engines_root: Option<PathBuf>,
        /// Cache directory for downloaded engine packs
        #[arg(long, env = "TENGEN_ENGINES_CACHE")]
        engines_cache: Option<PathBuf>,
        /// Cache directory for ladder checkpoints and pending uploads
        #[arg(long)]
        out: Option<PathBuf>,
        /// Comma-separated engine IDs to enable (default: all available on this host)
        #[arg(long)]
        only_engines: Option<String>,
        /// Stop after finishing this many games
        #[arg(long)]
        games: Option<u64>,
        /// Disable CUDA graph capture for checkpoint inference
        #[arg(long, default_value_t = false)]
        no_cuda_graphs: bool,
        /// Enable horizontal-mirror canonicalization cache (opt-in)
        #[arg(long, default_value_t = false)]
        symmetry_cache: bool,
        /// Tree-reuse budget accounting for checkpoint search (native driver only):
        /// new-evals = up to N new evaluations per move; total-nodes = inherited visits count toward N
        #[arg(long, env = "TENGEN_LADDER_REUSE_BUDGET_MODE", default_value = "new-evals", value_parser = parse_reuse_budget_mode_arg)]
        reuse_budget_mode: tengen_games::ReuseBudgetMode,
        /// Root smart-pruning factor for checkpoint search (0 disables; otherwise >= 1.0; native driver only)
        #[arg(long, env = "TENGEN_LADDER_SMART_PRUNING_FACTOR", default_value_t = 0.0, value_parser = parse_smart_pruning_factor_arg)]
        smart_pruning_factor: f64,
        /// Maximum leaves gathered per search wave for checkpoint search (>= 1; native driver only)
        #[arg(long, env = "TENGEN_LADDER_MAX_LEAVES_PER_WAVE", default_value_t = ladder_native::DEFAULT_MAX_LEAVES_PER_WAVE, value_parser = parse_max_leaves_per_wave_arg)]
        max_leaves_per_wave: usize,
    },
    /// Register & authorize this machine with a Tengen Hub server
    Login {
        /// Central Hub base URL (e.g. https://tengen-hub.example.com or http://127.0.0.1:8787)
        #[arg(long)]
        hub: Option<String>,
        /// Optional personal worker API key (skips browser device flow when provided)
        #[arg(long)]
        token: Option<String>,
        /// Custom display name for this compute node
        #[arg(long)]
        name: Option<String>,
        #[command(flatten)]
        identity: NodeIdentityArgs,
        /// Comma-separated roles this node intends to run (actor,evaluator,learner)
        #[arg(long, default_value = "actor,evaluator")]
        roles: String,
    },
    /// Pull and run distributed selfplay / evaluation / learning tasks from the Hub
    Join {
        #[command(flatten)]
        identity: NodeIdentityArgs,
        /// Optional subset of the roles granted by the Hub.
        #[arg(long)]
        roles: Option<String>,
        /// Optional run ID filter
        #[arg(long)]
        run: Option<String>,
        /// Optional comma-separated game filter (e.g. go9,gomoku15_multirule,xiangqi)
        #[arg(long, default_value = "")]
        games: String,
        /// Prefer a native GPU for Xiangqi or select an explicit driver.
        #[arg(long, default_value = "auto", value_parser=["auto","native","pytorch","rust-rollout","rust_rollout"])]
        driver: String,
        /// Path to tengen/engine checkout containing scripts/run_hub_task.py
        #[arg(long)]
        engine_dir: Option<PathBuf>,
        /// Compute device passed to driver (cuda:0 / cpu / auto)
        #[arg(long, default_value = "auto")]
        device: String,
        /// Shared artifact cache directory (set the same path across multi-GPU workers on one host)
        #[arg(long, env = "TENGEN_CACHE_DIR")]
        cache_dir: Option<PathBuf>,
        /// Optional LAN pull-through blob cache proxy URL (e.g. http://192.168.1.10:41780)
        #[arg(long, env = "TENGEN_BLOB_MIRROR")]
        blob_mirror: Option<String>,
        /// Disable built-in LAN P2P artifact sharing
        #[arg(long, env = "TENGEN_NO_P2P", default_value_t = false)]
        no_p2p: bool,
        /// TCP port for serving cached artifacts to LAN peers (0 = auto)
        #[arg(long, env = "TENGEN_P2P_PORT", default_value_t = 0)]
        p2p_port: u16,
        /// Comma-separated explicit LAN/Tailscale peers (host:port)
        #[arg(long, env = "TENGEN_P2P_PEERS", default_value = "")]
        p2p_peers: String,
        /// Comma-separated host:port addresses to advertise to same-account peers on Hub
        #[arg(long, env = "TENGEN_P2P_ADVERTISE", default_value = "")]
        p2p_advertise: String,
        /// Run at most one leased task and exit 0 (waits if queue empty)
        #[arg(long)]
        once: bool,
        /// Run one task if immediately available, else exit 0 right away
        #[arg(long)]
        once_if_available: bool,
        /// Disable filling idle wait windows with public engine ladder games
        #[arg(long, env = "TENGEN_NO_IDLE_LADDER", default_value_t = false)]
        no_idle_ladder: bool,
        /// CPU external-engine worker count for idle public ladder fill
        #[arg(long)]
        idle_ladder_workers: Option<usize>,
        /// Concurrent neural-network games for idle public ladder fill (0 disables NN ladder play)
        #[arg(long, default_value_t = 2)]
        idle_ladder_gpu_workers: usize,
    },
    /// Run a standalone LAN pull-through blob cache proxy (singleflight R2 fetch + SHA-256 verified)
    CacheProxy {
        /// Address to listen on (e.g. 0.0.0.0:41780)
        #[arg(long, env = "TENGEN_CACHE_LISTEN", default_value = "0.0.0.0:41780")]
        listen: String,
        /// Directory for cached blobs
        #[arg(long, env = "TENGEN_CACHE_DIR")]
        cache_dir: Option<PathBuf>,
        /// Maximum disk usage in GiB before LRU eviction
        #[arg(long, env = "TENGEN_CACHE_MAX_GB", default_value_t = 20)]
        max_gb: u64,
        /// Additional allowed upstream hosts beyond *.r2.cloudflarestorage.com (comma-separated or repeatable)
        #[arg(long = "allow-host", env = "TENGEN_CACHE_ALLOW_HOSTS", value_delimiter = ',')]
        allow_hosts: Vec<String>,
    },
    /// Print compiled pure-Rust board game plugins (GameSpec registry)
    Games,
    /// Query current Hub dashboard summary and saved node identity
    Status {
        #[arg(long)]
        hub: Option<String>,
    },
}

fn parse_reuse_budget_mode_arg(raw: &str) -> Result<tengen_games::ReuseBudgetMode, String> {
    ladder_native::parse_reuse_budget_mode(raw).map_err(|e| e.to_string())
}

fn parse_smart_pruning_factor_arg(raw: &str) -> Result<f64, String> {
    let factor: f64 = raw
        .trim()
        .parse()
        .map_err(|_| format!("invalid smart pruning factor {raw:?}"))?;
    ladder_native::validate_smart_pruning_factor(factor).map_err(|e| e.to_string())?;
    Ok(factor)
}

fn parse_max_leaves_per_wave_arg(raw: &str) -> Result<usize, String> {
    let n: usize = raw
        .trim()
        .parse()
        .map_err(|_| format!("invalid leaves-per-wave count {raw:?}"))?;
    if n == 0 {
        return Err("--max-leaves-per-wave must be >= 1".into());
    }
    Ok(n)
}

fn parse_roles(csv: &str) -> Result<Vec<WorkerRole>> {
    let mut out = Vec::new();
    for item in csv.split(',').map(str::trim).filter(|s| !s.is_empty()) {
        let role = WorkerRole::from_str_lossy(item).map_err(|e| anyhow!(e))?;
        if !out.contains(&role) {
            out.push(role);
        }
    }
    if out.is_empty() {
        return Err(anyhow!("At least one role must be specified"));
    }
    Ok(out)
}

#[tokio::main]
async fn main() -> Result<()> {
    tracing_subscriber::fmt()
        .with_ansi(false)
        .without_time()
        .with_writer(telemetry::Writer::default)
        .with_env_filter(
            std::env::var("RUST_LOG").unwrap_or_else(|_| "info,tengen_worker=info".to_string()),
        )
        .init();

    let cli = Cli::parse();
    let cfg_path = cli.config.unwrap_or_else(WorkerConfig::default_config_path);

    // Ladder only reads worker.json and may run alongside `tengen join` or across multiple GPUs,
    // so it does not acquire the exclusive worker config lock.
    let (cfg_path, _config_lock) = match &cli.command {
        Commands::Login { .. } | Commands::Join { .. } | Commands::Import { .. } => {
            let (path, lock) = WorkerConfig::lock_for_worker(&cfg_path)?;
            (path, Some(lock))
        }
        _ => (cfg_path, None),
    };

    let python = cli.python.as_deref().unwrap_or("python3");
    match cli.command {
        Commands::Licenses => {
            println!(
                "{}\n{}",
                include_str!("../../../LICENSE"),
                include_str!(concat!(env!("OUT_DIR"), "/notices"))
            );
            Ok(())
        }
        Commands::PrepareRuntime { slot, device } => managed::prepare_runtime(&slot, &device).await,
        Commands::VerifyInstall => managed::verify_install().await,
        Commands::ReleaseInfo => {
            println!("{} {}", managed::built(), config::client_version());
            Ok(())
        }
        Commands::Setup { device, driver, with_learner } => {
            managed::setup(&device, with_learner || driver.as_deref() == Some("pytorch") ||
                (driver.is_none() && managed::root()?.join("current/run-python").is_file()), managed::UpdateReason::Repair).await?;
            Ok(())
        }
        Commands::Doctor { device } => managed::doctor(&cfg_path, &device).await,
        Commands::Import {
            run,
            resume,
            meta,
            engine_dir,
        } => {
            if managed::managed_mode(engine_dir.as_deref(), cli.python.as_deref()) {
                managed::refresh("cpu", true, false).await?;
                let (root, _active) = managed::hold_active()?;
                let res = import::command(
                    &cfg_path,
                    root.join("run-python")
                        .to_str()
                        .context("Non-UTF8 install path")?,
                    &cli.engines,
                    Some(&root.join("engine")),
                    &run,
                    &resume,
                    meta.as_deref(),
                )
                .await;
                return managed::handle_required_update(res, "cpu", true, true).await;
            }
            import::command(
                &cfg_path,
                python,
                &cli.engines,
                engine_dir.as_deref(),
                &run,
                &resume,
                meta.as_deref(),
            )
            .await
        }
        Commands::Ladder {
            game,
            driver,
            engine_dir,
            device,
            workers,
            gpu_workers,
            gpu_engine_workers,
            evals,
            precision,
            engines_root,
            engines_cache,
            out,
            only_engines,
            games,
            no_cuda_graphs,
            symmetry_cache,
            reuse_budget_mode,
            smart_pruning_factor,
            max_leaves_per_wave,
        } => {
            let search = ladder_native::LadderSearchParams {
                reuse_budget_mode,
                max_leaves_per_wave,
                smart_pruning_factor,
            };
            let use_native = ladder::should_use_native_driver(
                &driver,
                &device,
                gpu_workers,
                &precision,
                symmetry_cache,
                &search,
            )?;
            let installed =
                !use_native && managed::managed_mode(engine_dir.as_deref(), cli.python.as_deref());
            let mut resolved_engine = engine_dir;
            let mut interpreter = python.to_owned();
            let mut _active = None;
            if installed {
                // Keep a GPU host's installed CUDA runtime intact even when running `tengen ladder --device cpu`
                // (CUDA PyTorch runs CPU-only fine with CUDA_VISIBLE_DEVICES="").
                let refresh_device = if device.eq_ignore_ascii_case("cpu") {
                    "auto"
                } else {
                    device.as_str()
                };
                managed::refresh(refresh_device, true, false).await?;
                let (slot, guard) = managed::hold_active()?;
                _active = guard;
                resolved_engine = Some(slot.join("engine"));
                interpreter = slot
                    .join("run-python")
                    .to_str()
                    .context("Non-UTF8 install path")?
                    .into();
            }
            ladder::command(ladder::LadderOptions {
                config_path: &cfg_path,
                python_bin: &interpreter,
                engine_dir: resolved_engine.as_deref(),
                driver: &driver,
                game: &game,
                device: &device,
                workers,
                gpu_workers,
                gpu_engine_workers,
                evals: &evals,
                precision: &precision,
                engines_root: engines_root.as_deref(),
                engines_cache: engines_cache.as_deref(),
                out: out.as_deref(),
                only_engines: only_engines.as_deref(),
                games,
                no_cuda_graphs,
                symmetry_cache,
                search,
            })
            .await
        }
        Commands::Login {
            hub,
            token,
            name,
            identity,
            roles,
        } => {
            let parsed_roles = parse_roles(&roles)?;
            let result = auth::cmd_login(
                &cfg_path,
                hub.as_deref(),
                token.as_deref(),
                name.as_deref(),
                identity.slot.as_deref(),
                identity.machine_fingerprint.as_deref(),
                parsed_roles,
                python,
                cli.engines.available(),
            )
            .await;
            managed::handle_required_update(
                result,
                "cpu",
                false,
                managed::managed_mode(None, cli.python.as_deref()),
            )
            .await
        }
        Commands::Join {
            identity,
            roles,
            run,
            games,
            driver,
            engine_dir,
            device,
            cache_dir,
            blob_mirror,
            no_p2p,
            p2p_port,
            p2p_peers,
            p2p_advertise,
            once,
            once_if_available,
            no_idle_ladder,
            idle_ladder_workers,
            idle_ladder_gpu_workers,
        } => {
            let parsed_roles = roles
                .as_deref()
                .map(parse_roles)
                .transpose()?
                .unwrap_or_default();
            let games_list = games
                .split(',')
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .map(ToString::to_string)
                .collect();
            let installed = managed::managed_mode(engine_dir.as_deref(), cli.python.as_deref());
            let with_engine = driver == "pytorch" || (installed && matches!(driver.as_str(), "auto" | "native")
                && managed::root()?.join("current/run-python").is_file());
            let mut engine_dir = engine_dir;
            let mut interpreter = python.to_owned();
            let mut _active = None;
            if installed {
                managed::refresh(&device, with_engine, false).await?;
                let (slot, guard) = managed::hold_active()?;
                _active = guard;
                if with_engine {
                    engine_dir = Some(slot.join("engine"));
                    interpreter = slot
                        .join("run-python")
                        .to_str()
                        .context("Non-UTF8 install path")?
                        .into();
                }
            }
            let parse_csv = |raw: &str| -> Vec<String> {
                raw.split(',')
                    .map(str::trim)
                    .filter(|s| !s.is_empty())
                    .map(ToString::to_string)
                    .collect()
            };
            let result = worker::cmd_join(JoinOptions {
                managed: installed,
                config_path: &cfg_path,
                slot: identity.slot.as_deref(),
                machine_fingerprint: identity.machine_fingerprint.as_deref(),
                roles: parsed_roles,
                run_id: run,
                games: games_list,
                driver_kind: &driver,
                python_bin: &interpreter,
                engines: &cli.engines,
                engine_dir: engine_dir.as_deref(),
                device: &device,
                cache_dir,
                blob_mirror,
                p2p: p2p::P2pOptions {
                    enabled: !no_p2p,
                    listen_port: p2p_port,
                    advertise_addrs: parse_csv(&p2p_advertise),
                    static_peers: parse_csv(&p2p_peers),
                    udp_discovery_port: p2p::DEFAULT_UDP_DISCOVERY_PORT,
                    fetch_allow_hosts: Vec::new(),
                },
                once,
                once_if_available,
                no_idle_ladder,
                idle_ladder_workers,
                idle_ladder_gpu_workers,
            })
            .await;
            managed::handle_required_update(result, &device, with_engine, installed).await
        }
        Commands::CacheProxy {
            listen,
            cache_dir,
            max_gb,
            allow_hosts,
        } => {
            let dir = cache_dir.unwrap_or_else(|| {
                WorkerConfig::default_config_path()
                    .parent()
                    .map(|p| p.join("cache"))
                    .unwrap_or_else(|| PathBuf::from("cache"))
            });
            p2p::run_cache_proxy(p2p::CacheProxyOptions {
                listen,
                cache_dir: dir,
                max_bytes: max_gb.max(1).saturating_mul(1024 * 1024 * 1024),
                allow_hosts,
            })
            .await
        }
        Commands::Games => {
            let games = registered_games();
            println!("{}", serde_json::to_string_pretty(&games)?);
            Ok(())
        }
        Commands::Status { hub } => {
            let cfg = WorkerConfig::load_or_init(&cfg_path, hub.as_deref())?;
            let hub_url = hub
                .as_deref()
                .map(normalize_hub_url)
                .unwrap_or(cfg.hub_url.clone());
            println!("Local config : {}", cfg_path.display());
            println!("Hub URL      : {hub_url}");
            println!(
                "Node ID      : {}",
                cfg.node_id.as_deref().unwrap_or("<unregistered>")
            );
            println!("Node Name    : {}", cfg.node_name);
            println!("Fingerprint  : {}", cfg.machine_fingerprint);
            let client = reqwest::Client::builder()
                .timeout(std::time::Duration::from_secs(10))
                .build()?;
            let url = format!("{hub_url}/api/v1/dashboard/overview");
            match client.get(&url).send().await {
                Ok(resp) if resp.status().is_success() => {
                    let v: serde_json::Value = resp.json().await?;
                    println!("{}", serde_json::to_string_pretty(&v["summary"])?);
                }
                Ok(resp) => {
                    println!("Hub status check HTTP {}", resp.status());
                }
                Err(err) => {
                    println!("Hub unreachable ({url}): {err}");
                }
            }
            Ok(())
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn ladder_search_from(args: &[&str]) -> Result<ladder_native::LadderSearchParams, clap::Error> {
        let mut argv = vec!["tengen", "ladder"];
        argv.extend_from_slice(args);
        match Cli::try_parse_from(argv)?.command {
            Commands::Ladder {
                reuse_budget_mode,
                smart_pruning_factor,
                max_leaves_per_wave,
                ..
            } => Ok(ladder_native::LadderSearchParams {
                reuse_budget_mode,
                max_leaves_per_wave,
                smart_pruning_factor,
            }),
            _ => panic!("expected ladder"),
        }
    }

    #[test]
    fn ladder_search_flags_default_and_validate() {
        use tengen_games::ReuseBudgetMode;
        let defaults = ladder_search_from(&[]).unwrap();
        assert_eq!(defaults, ladder_native::LadderSearchParams::default());
        assert!(defaults.is_default());
        assert_eq!(defaults.reuse_budget_mode, ReuseBudgetMode::NewEvals);
        assert_eq!(defaults.max_leaves_per_wave, 32);
        assert_eq!(defaults.smart_pruning_factor, 0.0);

        let custom = ladder_search_from(&[
            "--reuse-budget-mode",
            "total-nodes",
            "--smart-pruning-factor",
            "1.5",
            "--max-leaves-per-wave",
            "8",
        ])
        .unwrap();
        assert_eq!(custom.reuse_budget_mode, ReuseBudgetMode::TotalVisits);
        assert_eq!(custom.smart_pruning_factor, 1.5);
        assert_eq!(custom.max_leaves_per_wave, 8);
        assert!(!custom.is_default());
        assert_eq!(
            ladder_search_from(&["--reuse-budget-mode", "new-evals"])
                .unwrap()
                .reuse_budget_mode,
            ReuseBudgetMode::NewEvals
        );
        assert_eq!(
            ladder_search_from(&["--smart-pruning-factor", "1.0"])
                .unwrap()
                .smart_pruning_factor,
            1.0
        );

        for bad in [
            vec!["--reuse-budget-mode", "total-visits-ish"],
            vec!["--smart-pruning-factor", "0.5"],
            vec!["--smart-pruning-factor", "0.999"],
            vec!["--smart-pruning-factor", "-1"],
            vec!["--smart-pruning-factor", "NaN"],
            vec!["--smart-pruning-factor", "inf"],
            vec!["--smart-pruning-factor", "abc"],
            vec!["--max-leaves-per-wave", "0"],
            vec!["--max-leaves-per-wave", "-3"],
        ] {
            assert!(ladder_search_from(&bad).is_err(), "{bad:?} must be rejected");
        }
    }

    #[test]
    fn cli_parses_slot_and_machine_fingerprint_flags() {
        let login = Cli::try_parse_from([
            "tengen",
            "login",
            "--hub",
            "https://hub.example",
            "--token",
            "tok",
            "--slot",
            "colab-a100",
        ])
        .unwrap();
        match login.command {
            Commands::Login { identity, .. } => {
                assert_eq!(identity.slot.as_deref(), Some("colab-a100"));
                assert_eq!(identity.machine_fingerprint, None);
            }
            _ => panic!("expected login"),
        }

        let join = Cli::try_parse_from([
            "tengen",
            "join",
            "--machine-fingerprint",
            "abc123",
            "--roles",
            "actor",
        ])
        .unwrap();
        match join.command {
            Commands::Join { identity, .. } => {
                assert_eq!(identity.slot, None);
                assert_eq!(identity.machine_fingerprint.as_deref(), Some("abc123"));
            }
            _ => panic!("expected join"),
        }

        // Passing both --slot and --machine-fingerprint is rejected by clap.
        assert!(Cli::try_parse_from([
            "tengen",
            "join",
            "--slot",
            "colab-a100",
            "--machine-fingerprint",
            "abc123",
        ])
        .is_err());

        let cli = Cli::try_parse_from([
            "tengen",
            "join",
            "--no-idle-ladder",
            "--idle-ladder-workers",
            "3",
            "--idle-ladder-gpu-workers",
            "0",
        ])
        .unwrap();
        match cli.command {
            Commands::Join {
                no_idle_ladder,
                idle_ladder_workers,
                idle_ladder_gpu_workers,
                ..
            } => {
                assert!(no_idle_ladder);
                assert_eq!(idle_ladder_workers, Some(3));
                assert_eq!(idle_ladder_gpu_workers, 0);
            }
            _ => panic!("expected Join command"),
        }
    }
}
