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
mod managed;
mod native;
mod native_check;
mod telemetry;
mod worker;

use anyhow::{anyhow, Context, Result};
use clap::{Parser, Subcommand};
use std::path::PathBuf;
use tengen_games::registered_games;
use tengen_protocol::WorkerRole;

use crate::config::{normalize_hub_url, WorkerConfig};
use crate::engines::EnginePaths;
use crate::worker::JoinOptions;

#[derive(Parser)]
#[command(
    name = "tengen",
    version,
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
        /// Comma-separated roles this node intends to run (actor,evaluator,learner)
        #[arg(long, default_value = "actor,evaluator")]
        roles: String,
    },
    /// Pull and run distributed selfplay / evaluation / learning tasks from the Hub
    Join {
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
        /// Run at most one leased task and exit 0 (waits if queue empty)
        #[arg(long)]
        once: bool,
        /// Run one task if immediately available, else exit 0 right away
        #[arg(long)]
        once_if_available: bool,
    },
    /// Print compiled pure-Rust board game plugins (GameSpec registry)
    Games,
    /// Query current Hub dashboard summary and saved node identity
    Status {
        #[arg(long)]
        hub: Option<String>,
    },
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
        Commands::Doctor { device } => {
            managed::doctor(&WorkerConfig::load_or_init(&cfg_path, None)?, &device).await
        }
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
        Commands::Login {
            hub,
            token,
            name,
            roles,
        } => {
            let parsed_roles = parse_roles(&roles)?;
            let result = auth::cmd_login(
                &cfg_path,
                hub.as_deref(),
                token.as_deref(),
                name.as_deref(),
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
            roles,
            run,
            games,
            driver,
            engine_dir,
            device,
            once,
            once_if_available,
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
            let result = worker::cmd_join(JoinOptions {
                managed: installed,
                config_path: &cfg_path,
                roles: parsed_roles,
                run_id: run,
                games: games_list,
                driver_kind: &driver,
                python_bin: &interpreter,
                engines: &cli.engines,
                engine_dir: engine_dir.as_deref(),
                device: &device,
                once,
                once_if_available,
            })
            .await;
            managed::handle_required_update(result, &device, with_engine, installed).await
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
