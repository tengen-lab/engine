mod artifacts;
mod telemetry;
mod executor;
mod import;
mod auth;
mod cache;
mod config;
mod connection;
mod driver;
mod engines;
mod npy_npz;
mod worker;

use anyhow::{anyhow, Result};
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
    #[arg(long, default_value = "python3", global = true)]
    python: String,

    #[command(flatten)]
    engines: EnginePaths,

    #[command(subcommand)]
    command: Commands,
}

#[derive(Subcommand)]
enum Commands {
    /// Attach a validated continual checkpoint to a paused Hub training line
    Import {
        #[arg(long)] run: String,
        #[arg(long)] resume: PathBuf,
        #[arg(long)] meta: Option<PathBuf>,
        #[arg(long)] engine_dir: Option<PathBuf>,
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
        /// Execution driver: 'pytorch' (PyTorch+Triton engine) or 'rust-rollout' (pure Rust CPU)
        #[arg(long, default_value = "pytorch")]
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
    tracing_subscriber::fmt().with_ansi(false).without_time().with_writer(telemetry::Writer::default)
        .with_env_filter(
            std::env::var("RUST_LOG").unwrap_or_else(|_| "info,tengen_worker=info".to_string()),
        )
        .init();

    let cli = Cli::parse();
    let cfg_path = cli
        .config
        .unwrap_or_else(WorkerConfig::default_config_path);

    match cli.command {
        Commands::Import{run,resume,meta,engine_dir} => import::command(&cfg_path,&cli.python,&cli.engines,engine_dir.as_deref(),&run,&resume,meta.as_deref()).await,
        Commands::Login {
            hub,
            token,
            name,
            roles,
        } => {
            let parsed_roles = parse_roles(&roles)?;
            auth::cmd_login(
                &cfg_path,
                hub.as_deref(),
                token.as_deref(),
                name.as_deref(),
                parsed_roles,
                &cli.python,
                cli.engines.available(),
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
            let parsed_roles = roles.as_deref().map(parse_roles).transpose()?.unwrap_or_default();
            let games_list = games
                .split(',')
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .map(ToString::to_string)
                .collect();
            worker::cmd_join(JoinOptions {
                config_path: &cfg_path,
                roles: parsed_roles,
                run_id: run,
                games: games_list,
                driver_kind: &driver,
                python_bin: &cli.python,
                engines: &cli.engines,
                engine_dir: engine_dir.as_deref(),
                device: &device,
                    once,
                once_if_available,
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
            println!("Node ID      : {}", cfg.node_id.as_deref().unwrap_or("<unregistered>"));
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
