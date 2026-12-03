use anyhow::{anyhow, Result};
use reqwest::Client;
use std::path::Path;
use tengen_games::registered_games;
use tengen_protocol::{
    CompletionReport, TaskCompleteRequest, TaskCompleteResponse, TaskFailRequest,
    TaskHeartbeatRequest, TaskHeartbeatResponse, TaskLease, TaskLeaseRequest, TaskLeaseResponse,
    WorkerRole,
};
use tokio::sync::watch;

use crate::auth::register_node;
use crate::cache::{prune_cache, CACHE_MAX_BYTES};
use crate::config::WorkerConfig;
use crate::driver::{AnyDriver, ProgressSample, RuntimeDriver};
use crate::engines::EnginePaths;

pub struct JoinOptions<'a> {
    pub config_path: &'a Path,
    pub roles: Vec<WorkerRole>,
    pub run_id: Option<String>,
    pub games: Vec<String>,
    pub driver_kind: &'a str,
    pub python_bin: &'a str,
    pub engines: &'a EnginePaths,
    pub engine_dir: Option<&'a Path>,
    pub device: &'a str,
    pub poll_sec: u64,
    pub once: bool,
    pub once_if_available: bool,
}

pub async fn cmd_join(opts: JoinOptions<'_>) -> Result<()> {
    let mut cfg = WorkerConfig::load_or_init(opts.config_path, None)?;
    if cfg.api_token.trim().is_empty() {
        return Err(anyhow!(
            "No saved credentials in {}. Run `tengen login --hub <URL>` first.",
            opts.config_path.display()
        ));
    }

    // Default for API calls; file transfers set their own limit by size.
    let client = Client::builder()
        .connect_timeout(std::time::Duration::from_secs(15))
        .timeout(std::time::Duration::from_secs(60))
        .build()?;

    // Only the PyTorch driver can play external engines; rust-rollout must not attract rated evaluations.
    let external_engines = match opts.driver_kind {
        "pytorch" => opts.engines.available(),
        _ => Vec::new(),
    };
    let checkout = if opts.driver_kind == "pytorch" || opts.engine_dir.is_some() {
        Some(crate::driver::PyTorchEngineDriver::resolve_engine_dir(opts.engine_dir)?)
    } else {
        crate::driver::PyTorchEngineDriver::resolve_engine_dir(None).ok()
    };
    if let Some(dir) = &checkout {
        crate::config::check_checkout_version(dir)?;
    }
    let reg = register_node(&client, &mut cfg, &opts.roles, opts.python_bin, external_engines).await?;
    cfg.save(opts.config_path)?;

    if reg.approval_status != "approved" {
        return Err(anyhow!(
            "Account status is '{}'. Wait for administrator approval or redeem an invite code in the Hub before running tasks.",
            reg.approval_status
        ));
    }

    for r in &opts.roles {
        if !reg.allowed_roles.contains(r) {
            return Err(anyhow!(
                "Requested role '{}' is not permitted for your account (allowed: {:?}). Ask an admin to grant permissions or drop that role.",
                r.as_str(),
                reg.allowed_roles
            ));
        }
    }

    let node_id = reg.node_id;
    let driver = match opts.driver_kind {
        "pytorch" => {
            let ed = checkout.expect("PyTorch checkout resolved");
            AnyDriver::PyTorch(crate::driver::PyTorchEngineDriver {
                python_bin: opts.python_bin.to_string(),
                engines: opts.engines.clone(),
                engine_dir: ed,
                device: opts.device.to_string(),
                node_id: node_id.clone(),
            })
        }
        "rust-rollout" | "rust_rollout" => AnyDriver::RustRollout(crate::driver::RustRolloutDriver {
            node_id: node_id.clone(),
        }),
        other => {
            return Err(anyhow!(
                "Unknown driver '{other}'; expected 'pytorch' or 'rust-rollout'"
            ));
        }
    };

    let games_filter = if opts.games.is_empty() {
        registered_games()
            .into_iter()
            .map(|g| g.game_id)
            .collect::<Vec<_>>()
    } else {
        opts.games.clone()
    };

    tracing::info!(
        node_id = %node_id,
        hub = %cfg.hub_url,
        driver = %driver.driver_name(),
        roles = ?opts.roles,
        "Worker online and polling for tasks"
    );

    let (shutdown_tx, mut shutdown_rx) = watch::channel(false);
    tokio::spawn(async move {
        let _ = tokio::signal::ctrl_c().await;
        tracing::info!("Received Ctrl+C, shutting down cleanly...");
        let _ = shutdown_tx.send(true);
    });

    loop {
        if *shutdown_rx.borrow() {
            break;
        }
        let lease_url = format!("{}/api/v1/tasks/lease", cfg.hub_url);
        let req = TaskLeaseRequest {
            node_id: node_id.clone(),
            local_resumes: if opts.roles.contains(&WorkerRole::Learner) {crate::artifacts::list_resumes(&cfg.work_dir).await?} else {vec![]},
            roles: opts.roles.clone(),
            games: games_filter.clone(),
            run_id: opts.run_id.clone(),
            driver: driver.driver_name().to_string(),
        };

        let resp = match client
            .post(&lease_url)
            .bearer_auth(&cfg.api_token)
            .json(&req)
            .send()
            .await
        {
            Ok(r) => r,
            Err(err) => {
                tracing::warn!("Failed to poll lease: {err}");
                tokio::time::sleep(std::time::Duration::from_secs(opts.poll_sec)).await;
                continue;
            }
        };

        let status = resp.status();
        if !status.is_success() {
            let txt = resp.text().await.unwrap_or_default();
            if status.as_u16() == 426 {
                return Err(anyhow!("Upgrade and rebuild tengen before leasing tasks: {txt}"));
            }
            if status.as_u16() == 401 || status.as_u16() == 403 {
                return Err(anyhow!("Hub rejected worker lease (HTTP {status}): {txt}"));
            }
            tracing::warn!("Lease endpoint returned HTTP {status}: {txt}");
            tokio::time::sleep(std::time::Duration::from_secs(opts.poll_sec)).await;
            continue;
        }

        let lease_resp: TaskLeaseResponse = resp.json().await?;
        let Some(lease) = lease_resp.lease else {
            tracing::debug!(reason = ?lease_resp.reason, "No runnable task yet");
            if opts.once_if_available {
                return Ok(());
            }
            let wait_s = lease_resp.retry_after_sec.max(1).min(opts.poll_sec.max(1));
            tokio::select! {
                _ = tokio::time::sleep(std::time::Duration::from_secs(wait_s)) => {},
                _ = shutdown_rx.changed() => break,
            }
            continue;
        };

        tracing::info!(
            lease_id = %lease.lease_id,
            run_id = %lease.run_id,
            "Leased task"
        );

        let res = match run_leased_task(&client, &cfg, &node_id, &driver, &lease).await {
            Ok(report) => {
                let result = complete_lease(&client,&cfg,&node_id,&lease.lease_id,report).await;
                if result.is_ok() {
                    if let tengen_protocol::TaskPayload::LearnRound {run,resume_sha256:Some(prev),..}=&lease.payload {
                        if let Err(e)=crate::artifacts::forget_resume(&cfg.work_dir,&run.id,prev).await {
                            tracing::warn!("Could not retire previous local resume: {e}");
                        }
                    }
                }
                result
            },
            Err(err) => Err(err),
        };
        // Inputs and outputs of a round can be gigabytes; everything worth keeping is in the cache or on the Hub.
        let _ = tokio::fs::remove_dir_all(cfg.work_dir.join("leases").join(&lease.lease_id)).await;
        if let Err(err) = prune_cache(&cfg.cache_dir, CACHE_MAX_BYTES) {
            tracing::warn!("Failed to prune {}: {err}", cfg.cache_dir.display());
        }
        match res {
            Ok(()) => {
                tracing::info!(lease_id = %lease.lease_id, "Task completed and accepted by Hub");
                if opts.once || opts.once_if_available {
                    return Ok(());
                }
            }
            Err(err) => {
                tracing::error!(lease_id = %lease.lease_id, error = %err, "Task execution failed");
                let _ = report_fail(&client, &cfg, &node_id, &lease.lease_id, &err.to_string()).await;
                if opts.once || opts.once_if_available {
                    return Err(err);
                }
                if err.to_string().starts_with("verifier_self_test_failed") {
                    return Err(err.context("Check verifier software and device before restarting tengen"));
                }
                if err.to_string().starts_with("device_self_check_failed") {
                    return Err(err.context("Check the GPU and driver before restarting tengen"));
                }
                // The Hub may hand the same task straight back.
                tokio::select! {
                    _ = tokio::time::sleep(std::time::Duration::from_secs(opts.poll_sec.max(1))) => {},
                    _ = shutdown_rx.changed() => break,
                }
            }
        }
    }
    Ok(())
}

async fn run_leased_task(
    client: &Client,
    cfg: &WorkerConfig,
    node_id: &str,
    driver: &AnyDriver,
    lease: &TaskLease,
) -> Result<CompletionReport> {
    let (prog_tx, prog_rx) = watch::channel(ProgressSample::default());
    let (cancel_tx, mut cancel_rx) = watch::channel(false);

    let hb_client = client.clone();
    let hb_url = format!("{}/api/v1/tasks/{}/heartbeat", cfg.hub_url, lease.lease_id);
    let hb_token = cfg.api_token.clone();
    let hb_node = node_id.to_string();
    let hb_interval = lease.heartbeat_interval_sec.max(5);

    let hb_handle = tokio::spawn(async move {
        let mut ticker = tokio::time::interval(std::time::Duration::from_secs(hb_interval));
        ticker.tick().await;
        loop {
            ticker.tick().await;
            let sample = prog_rx.borrow().clone();
            let req = TaskHeartbeatRequest {
                node_id: hb_node.clone(),
                evals_done: sample.evals_done,
                games_done: sample.games_done,
                sps: sample.sps,
                message: sample.message,
            };
            if let Ok(resp) = hb_client
                .post(&hb_url)
                .bearer_auth(&hb_token)
                .json(&req)
                .send()
                .await
            {
                if let Ok(parsed) = resp.json::<TaskHeartbeatResponse>().await {
                    if parsed.cancel || !parsed.ok {
                        let _ = cancel_tx.send(true);
                        break;
                    }
                }
            }
        }
    });

    let exec_fut = driver.execute_lease(
        &cfg.work_dir,
        client,
        &cfg.hub_url,
        &cfg.api_token,
        &cfg.cache_dir,
        lease,
        &prog_tx,
    );

    let outcome = tokio::select! {
        res = exec_fut => res,
        _ = async {
            loop {
                if *cancel_rx.borrow() {
                    break;
                }
                if cancel_rx.changed().await.is_err() {
                    std::future::pending::<()>().await;
                }
            }
        } => Err(anyhow!("Lease cancelled by Hub during heartbeat")),
    };

    hb_handle.abort();
    outcome
}

async fn complete_lease(
    client: &Client,
    cfg: &WorkerConfig,
    node_id: &str,
    lease_id: &str,
    report: CompletionReport,
) -> Result<()> {
    let url = format!("{}/api/v1/tasks/{}/complete", cfg.hub_url, lease_id);
    let req = TaskCompleteRequest {
        node_id: node_id.to_string(),
        report,
    };
    let resp = client
        .post(&url)
        .bearer_auth(&cfg.api_token)
        .json(&req)
        .send()
        .await?;
    if !resp.status().is_success() {
        let status = resp.status();
        let body = resp.text().await.unwrap_or_default();
        return Err(anyhow!("Hub /complete returned HTTP {status}: {body}"));
    }
    let parsed: TaskCompleteResponse = resp.json().await?;
    if !parsed.quarantined_shards.is_empty() {
        tracing::warn!(quarantined = ?parsed.quarantined_shards, "Some shards were quarantined by Hub");
    }
    Ok(())
}

async fn report_fail(
    client: &Client,
    cfg: &WorkerConfig,
    node_id: &str,
    lease_id: &str,
    error: &str,
) -> Result<()> {
    let url = format!("{}/api/v1/tasks/{}/fail", cfg.hub_url, lease_id);
    let req = TaskFailRequest {
        node_id: node_id.to_string(),
        error: error.chars().take(2000).collect(),
        retryable: true,
    };
    let _ = client
        .post(&url)
        .bearer_auth(&cfg.api_token)
        .json(&req)
        .send()
        .await?;
    Ok(())
}
