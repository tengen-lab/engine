use anyhow::{anyhow, Result};
use reqwest::Client;
use std::path::Path;
use tengen_protocol::{
    AccountPeersResponse, ReleaseSessionsRequest, TaskCompleteRequest, TaskCompleteResponse,
    TaskFailRequest, TaskHeartbeatRequest, TaskHeartbeatResponse, TaskLease, TaskLeaseRequest,
    TaskLeaseResponse, WorkerRole,
};
use tokio::sync::watch;

use crate::auth::register_node;
use crate::cache::{prune_cache, CACHE_MAX_BYTES};
use crate::config::{NodeIdentityOverride, WorkerConfig};
use crate::connection;
use crate::driver::{AnyDriver, ProgressSample, RuntimeDriver};
use crate::engines::EnginePaths;
use std::time::Duration;
use tokio::time::{sleep_until, Instant};

const SHUTDOWN_FLUSH_TIMEOUT: Duration = Duration::from_secs(30);

pub(crate) fn spawn_shutdown_signals() -> (
    watch::Receiver<bool>,
    watch::Receiver<bool>,
    tokio::task::JoinHandle<()>,
) {
    let (shutdown_tx, shutdown_rx) = watch::channel(false);
    let (force_abort_tx, force_abort_rx) = watch::channel(false);
    let handle = tokio::spawn(async move {
        #[cfg(unix)]
        {
            let sigint = tokio::signal::unix::signal(tokio::signal::unix::SignalKind::interrupt());
            let sigterm = tokio::signal::unix::signal(tokio::signal::unix::SignalKind::terminate());
            match (sigint, sigterm) {
                (Ok(mut sigint), Ok(mut sigterm)) => {
                    let first_signal = tokio::select! {
                        r = sigint.recv() => r.map(|_| "SIGINT"),
                        r = sigterm.recv() => r.map(|_| "SIGTERM"),
                    };
                    let Some(sig) = first_signal else {
                        return;
                    };
                    if sig == "SIGINT" {
                        tracing::info!("Received Ctrl+C, shutting down cleanly...");
                    } else {
                        tracing::info!(signal = sig, "Received SIGTERM, shutting down cleanly...");
                    }
                    let _ = shutdown_tx.send(true);
                    let second_signal = tokio::select! {
                        r = sigint.recv() => r.map(|_| "SIGINT"),
                        r = sigterm.recv() => r.map(|_| "SIGTERM"),
                    };
                    if let Some(sig2) = second_signal {
                        if sig2 == "SIGINT" {
                            tracing::warn!(
                                "Received second Ctrl+C, aborting pending background uploads"
                            );
                        } else {
                            tracing::warn!(
                                signal = sig2,
                                "Received second shutdown signal, aborting pending background uploads"
                            );
                        }
                        let _ = force_abort_tx.send(true);
                    }
                    return;
                }
                (Err(e), _) | (_, Err(e)) => {
                    tracing::warn!(
                        error = %e,
                        "Failed to install Unix signal streams; falling back to ctrl_c"
                    );
                }
            }
        }
        if tokio::signal::ctrl_c().await.is_err() {
            return;
        }
        tracing::info!("Received Ctrl+C, shutting down cleanly...");
        let _ = shutdown_tx.send(true);
        if tokio::signal::ctrl_c().await.is_ok() {
            tracing::warn!("Received second Ctrl+C, aborting pending background uploads");
            let _ = force_abort_tx.send(true);
        }
    });
    (shutdown_rx, force_abort_rx, handle)
}

async fn wait_true(rx: &mut watch::Receiver<bool>) {
    if rx.wait_for(|&v| v).await.is_err() {
        std::future::pending::<()>().await;
    }
}

async fn finish_pending_uploads(
    driver: &AnyDriver,
    loop_failed: bool,
    shutdown_rx: &mut watch::Receiver<bool>,
    force_abort_rx: &mut watch::Receiver<bool>,
) {
    if loop_failed {
        driver.abort_pending_uploads().await;
        return;
    }

    let interrupted = if !*shutdown_rx.borrow() {
        tokio::select! {
            _ = driver.flush_pending_uploads() => false,
            _ = wait_true(shutdown_rx) => true,
        }
    } else {
        true
    };

    if interrupted {
        let flush_deadline = tokio::time::sleep(SHUTDOWN_FLUSH_TIMEOUT);
        tokio::pin!(flush_deadline);
        tokio::select! {
            _ = driver.flush_pending_uploads() => {},
            _ = &mut flush_deadline => {
                tracing::warn!(
                    timeout_secs = SHUTDOWN_FLUSH_TIMEOUT.as_secs(),
                    "Timed out waiting for background resume uploads during shutdown; aborting"
                );
                driver.abort_pending_uploads().await;
            }
            _ = wait_true(force_abort_rx) => {
                tracing::warn!("Aborting background resume uploads on second Ctrl+C");
                driver.abort_pending_uploads().await;
            }
        }
    }
}

pub struct JoinOptions<'a> {
    pub managed: bool,
    pub config_path: &'a Path,
    pub slot: Option<&'a str>,
    pub machine_fingerprint: Option<&'a str>,
    pub roles: Vec<WorkerRole>,
    pub run_id: Option<String>,
    pub games: Vec<String>,
    pub driver_kind: &'a str,
    pub python_bin: &'a str,
    pub engines: &'a EnginePaths,
    pub engine_dir: Option<&'a Path>,
    pub device: &'a str,
    pub cache_dir: Option<std::path::PathBuf>,
    pub blob_mirror: Option<String>,
    pub p2p: crate::p2p::P2pOptions,
    pub once: bool,
    pub once_if_available: bool,
    pub no_idle_ladder: bool,
    pub idle_ladder_workers: Option<usize>,
    pub idle_ladder_gpu_workers: usize,
}

async fn refresh_account_peers(
    client: &Client,
    cfg: &WorkerConfig,
    node_id: &str,
    p2p: &crate::p2p::P2pNode,
) {
    let url = format!(
        "{}/api/v1/nodes/peers?node_id={}",
        cfg.hub_url.trim_end_matches('/'),
        node_id
    );
    if let Ok(resp) = client
        .get(&url)
        .bearer_auth(&cfg.api_token)
        .timeout(Duration::from_secs(10))
        .send()
        .await
    {
        if resp.status().is_success() {
            if let Ok(parsed) = resp.json::<AccountPeersResponse>().await {
                p2p.update_hub_peers(&parsed.peers);
            }
        }
    }
}

pub async fn cmd_join(opts: JoinOptions<'_>) -> Result<()> {
    let is_new_config = !opts.config_path.exists();
    let mut cfg = WorkerConfig::load_or_init(opts.config_path, None)?;
    cfg.apply_identity_override(
        NodeIdentityOverride {
            slot: opts.slot,
            machine_fingerprint: opts.machine_fingerprint,
            node_name: None,
        },
        is_new_config,
    )?;
    if let Some(dir) = opts.cache_dir {
        cfg.cache_dir = dir;
    }
    if cfg.api_token.trim().is_empty() {
        return Err(anyhow!(
            "No saved credentials in {}. Run `tengen login --hub <URL>` first.",
            opts.config_path.display()
        ));
    }

    // Default for API calls; file transfers set their own limit by size.
    crate::telemetry::configure(&cfg.work_dir,&cfg.api_token);
    crate::resume_uploader::clean_pending_resumes(&cfg.work_dir).await;
    let client = Client::builder()
        .connect_timeout(std::time::Duration::from_secs(15))
        .timeout(std::time::Duration::from_secs(60))
        .build()?;

    let rollout = matches!(opts.driver_kind,"rust-rollout"|"rust_rollout");
    let device = if rollout { "cpu" } else { opts.device };
    let external_engines = if rollout { vec![] } else { opts.engines.available() };
    let checkout = if opts.driver_kind=="pytorch" || opts.engine_dir.is_some() {
        Some(crate::driver::NetworkDriver::resolve_engine_dir(opts.engine_dir)?)
    } else {
        crate::driver::NetworkDriver::resolve_engine_dir(None).ok()
    };
    if let Some(dir) = &checkout { crate::config::check_checkout_version(dir)?; }
    let native = if matches!(opts.driver_kind,"auto"|"native") {
        match crate::native::detect(device) {
            Ok(native) => Some(native),
            Err(e) if opts.driver_kind=="auto" => {
                tracing::info!(reason=%e, "Native actor unavailable");
                None
            }
            Err(e) => return Err(e),
        }
    } else { None };
    let p2p_node = crate::p2p::P2pNode::start(cfg.cache_dir.clone(), opts.p2p).await;
    crate::p2p::set_active(p2p_node.clone());
    crate::p2p::set_blob_mirror(opts.blob_mirror.clone());
    struct P2pGuard;
    impl Drop for P2pGuard {
        fn drop(&mut self) {
            if let Some(n) = crate::p2p::active() {
                n.shutdown();
            }
            crate::p2p::set_active(None);
            crate::p2p::set_blob_mirror(None);
        }
    }
    let _p2p_guard = P2pGuard;

    let describe = || {
        let (mut caps,mut uuid) = crate::config::collect_capabilities(opts.python_bin,external_engines.clone(),checkout.as_deref(),device);
        let python = checkout.is_some() && caps.python_available;
        if let Some((backend,_,info)) = &native {
            caps.actor_backend=Some(crate::native::name(*backend).into());
            caps.gpu_name=Some(info.name.clone());
            caps.gpu_vram_mb=Some(info.memory_bytes >> 20);
            caps.driver_version=Some(info.driver_version.clone());
            uuid=Some(info.uuid.clone());
            if !python || opts.driver_kind == "native" {
                caps.supported_games=vec![crate::native::GAME.into()];
            }
            if !python {
                caps.external_engines.clear();
            }
        } else if rollout {
            caps.actor_backend=Some("rust-rollout".into());
        }
        caps.internal_eval &= python && !rollout;
        caps.eval_opponent_pairs &= caps.internal_eval;
        if let Some(p2p) = &p2p_node {
            caps.p2p_addrs = p2p.advertise_addrs();
        }
        (caps,uuid,python)
    };
    let (mut capabilities,mut gpu_uuid,python) = describe();
    anyhow::ensure!(rollout || native.is_some() || python,
        "No supported native GPU or Python engine. Run tengen setup --with-learner or provide a working --engine-dir and --python");
    let actor_only = !rollout && !python;
    let requested = if opts.roles.is_empty() {
        if actor_only { vec![WorkerRole::Actor] } else {
            vec![WorkerRole::Actor, WorkerRole::Evaluator, WorkerRole::Learner]
        }
    } else {
        anyhow::ensure!(!actor_only || opts.roles.iter().all(|r|*r==WorkerRole::Actor),
            "Learning and evaluation require tengen setup --with-learner or a Python engine");
        opts.roles.clone()
    };
    let mut next_probe = Instant::now()+Duration::from_secs(600);
    let reg = register_node(
        &client,
        &mut cfg,
        &requested,
        capabilities.clone(),
    )
    .await?;
    cfg.save(opts.config_path)?;
    if let Some(p2p) = &p2p_node {
        p2p.configure_account_scope(&cfg.hub_url, &reg.owner_user_id);
        p2p.update_hub_peers(&reg.peers);
    }
    let mut next_peer_refresh = Instant::now() + Duration::from_secs(900);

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

    let roles = if opts.roles.is_empty() {
        requested.iter().copied().filter(|r|reg.allowed_roles.contains(r)).collect()
    } else {
        opts.roles.clone()
    };
    anyhow::ensure!(!roles.is_empty(),"No permitted role can run with the installed backends");
    let node_id = reg.node_id;
    let driver = match opts.driver_kind {
        "pytorch" | "auto" | "native" => {
            AnyDriver::Network(crate::driver::NetworkDriver {
                python_bin: opts.python_bin.to_string(),
                engines: opts.engines.clone(),
                executor: Default::default(),
                engine_dir: checkout.clone().filter(|_| python),
                native: native.as_ref().map(|(b,i,_)|crate::native::Native::new(*b,*i)).transpose()?,
                auto: opts.driver_kind == "auto",
                device: opts.device.to_string(),
                node_id: node_id.clone(),
                resume_uploader: Default::default(),
            })
        }
        "rust-rollout" | "rust_rollout" => {
            AnyDriver::RustRollout(crate::driver::RustRolloutDriver {
                sessions: Default::default(),
                node_id: node_id.clone(),
                resume_uploader: Default::default(),
            })
        }
        other => {
            return Err(anyhow!(
                "Unknown driver '{other}'; expected auto, native, pytorch or rust-rollout"
            ));
        }
    };

    let games_filter = if opts.games.is_empty() {
        capabilities.supported_games.clone()
    } else {
        anyhow::ensure!(!(actor_only || opts.driver_kind == "native") || opts.games.iter().all(|s|s==crate::native::GAME),
            "Native actor supports xiangqi");
        opts.games.clone()
    };

    tracing::info!(
        node_id = %node_id,
        hub = %cfg.hub_url,
        driver = %driver.driver_name(),
        actor_backend = ?capabilities.actor_backend,
        roles = ?roles,
        "Worker online and polling for tasks"
    );

    let (mut shutdown_rx, mut force_abort_rx, signal_task) = spawn_shutdown_signals();

    let mut request = TaskLeaseRequest {
        exclude_runs: vec![],
        node_id: node_id.clone(),
        roles,
        games: games_filter,
        run_id: opts.run_id.clone(),
        driver: driver.driver_name().to_owned(),
        live_sessions: vec![],
    };
    let mut idle_ladder = if !opts.no_idle_ladder
        && !opts.once
        && !opts.once_if_available
        && python
        && checkout.is_some()
        && request.roles.contains(&WorkerRole::Evaluator)
        && request.games.iter().any(|g| g == "xiangqi")
    {
        match crate::ladder::IdleLadderRunner::new(crate::ladder::IdleLadderOptions {
            python_bin: opts.python_bin,
            engine_dir: checkout.as_deref(),
            config_path: opts.config_path,
            cache_dir: &cfg.cache_dir,
            work_dir: &cfg.work_dir,
            device,
            workers: opts.idle_ladder_workers,
            gpu_workers: opts.idle_ladder_gpu_workers,
        }) {
            Ok(runner) => Some(runner),
            Err(err) => {
                tracing::warn!(error = %err, "Idle public-ladder fill disabled");
                None
            }
        }
    } else {
        None
    };

    let mut supplied: Option<TaskLeaseResponse> = None;
    let mut last_wait = None;
    let mut previous_end: Option<Instant> = None;
    let mut shutdown_sessions_to_release: Vec<tengen_protocol::LiveSession> = Vec::new();
    let loop_result: Result<()> = async {
        loop {
            if *shutdown_rx.borrow() {
                if let Some(il) = &mut idle_ladder {
                    il.stop_and_drain(&mut force_abort_rx).await;
                }
                if let Some(lease) = supplied.take().and_then(|r| r.lease) {
                    report_fail(
                        &client,
                        &cfg,
                        &node_id,
                        &lease.lease_id,
                        "Client stopped before starting the next task", None,
                    )
                    .await?;
                }
                break;
            }
            if opts.managed
                && supplied.as_ref().is_none_or(|next| next.lease.is_none())
                && crate::managed::due()
                && !driver.has_pending_uploads()
                && driver
                    .live_sessions()
                    .await
                    .iter()
                    .all(|s| driver.is_session_saved(&s.run_id, s.epoch, s.round))
            {
                if let Some(il) = &mut idle_ladder {
                    il.stop_and_drain(&mut force_abort_rx).await;
                }
                crate::managed::refresh(opts.device, opts.engine_dir.is_some(), false).await?;
            }
            if Instant::now() >= next_probe {
                let (current, uuid, _) = describe();
                gpu_uuid = uuid;
                if capabilities != current {
                    let r = register_node(&client,&mut cfg,&requested,current.clone()).await?;
                    if let Some(p2p) = &p2p_node {
                        p2p.update_hub_peers(&r.peers);
                    }
                    capabilities=current;
                }
                next_probe=Instant::now()+Duration::from_secs(600);
            }
            if Instant::now() >= next_peer_refresh {
                if let Some(p2p) = &p2p_node {
                    refresh_account_peers(&client, &cfg, &node_id, p2p).await;
                }
                next_peer_refresh = Instant::now() + Duration::from_secs(900);
            }
            let chained=supplied.is_some();
            let response = if let Some(r) = supplied.take() {
                r
            } else {
                let current_live = driver.live_sessions().await;
                if driver.has_pending_for_missing_session(&current_live) {
                    tracing::info!(
                        "Flushing pending background resume upload for dropped session before polling next lease"
                    );
                    let flush_deadline = tokio::time::sleep(SHUTDOWN_FLUSH_TIMEOUT);
                    tokio::pin!(flush_deadline);
                    let stop_loop = tokio::select! {
                        _ = driver.flush_pending_uploads() => false,
                        _ = &mut flush_deadline => {
                            tracing::warn!(
                                timeout_secs = SHUTDOWN_FLUSH_TIMEOUT.as_secs(),
                                "Timed out waiting for dropped-session resume upload before polling next lease"
                            );
                            false
                        }
                        _ = wait_true(&mut shutdown_rx) => true,
                        _ = wait_true(&mut force_abort_rx) => {
                            driver.abort_pending_uploads().await;
                            true
                        }
                    };
                    if stop_loop {
                        break;
                    }
                }
                let url = format!("{}/api/v1/tasks/lease", cfg.hub_url);
                tokio::select! {
                    res=connection::retry(||async {
                        let mut live=request.clone();
                        live.live_sessions=driver.live_sessions().await;
                        connection::json_once(client.post(&url).bearer_auth(&cfg.api_token).json(&live)).await
                    })=>res?,
                    _=wait_true(&mut shutdown_rx)=>break,
                }
            };
            if !response.discard_sessions.is_empty() {
                for run_id in &response.discard_sessions {
                    tracing::info!(run_id = %run_id, "Releasing superseded resident learning session");
                    driver.discard_learning_session_by_id(run_id).await;
                }
            }
            let Some(lease) = response.lease else {
                let reason = response.reason.as_deref().unwrap_or("waiting_for_work");
                if last_wait.as_deref() != Some(reason) {
                    let message = match reason {
                        "enough_workers" => "算力已够，等待中",
                        "no_active_runs" => "目前没有运行中的训练线",
                        "too_many_active_leases" => "账号正在执行的任务已达上限，等待中",
                        "handover_pending" => "正在向更优节点交接学习会话，等待中",
                        _ => "目前没有适合这台机器的任务，等待中",
                    };
                    tracing::info!(reason, "{message}");
                    last_wait = Some(reason.to_owned());
                }
                if opts.once_if_available {
                    if let Some(il) = &mut idle_ladder {
                        il.stop_and_drain(&mut force_abort_rx).await;
                    }
                    break;
                }
                let can_fill_ladder =
                    matches!(reason, "enough_workers" | "waiting_for_work" | "no_active_runs")
                        && !driver.has_pending_uploads()
                        && driver.live_sessions().await.is_empty();
                if let Some(il) = &mut idle_ladder {
                    if can_fill_ladder {
                        if let Err(e) = il.ensure_running() {
                            tracing::warn!(error = %e, "Failed to start idle public-ladder runner");
                        }
                    } else {
                        il.stop_and_drain(&mut force_abort_rx).await;
                    }
                }
                tokio::select! {
                    _=tokio::time::sleep(connection::idle_wait(response.retry_after_sec))=>{},
                    _=shutdown_rx.changed()=>break,
                }
                continue;
            };
            last_wait = None;
            if let Some(il) = &mut idle_ladder {
                if il.stop_and_drain(&mut force_abort_rx).await {
                    previous_end = Some(Instant::now());
                }
            }
            if *shutdown_rx.borrow() {
                report_fail(
                    &client,
                    &cfg,
                    &node_id,
                    &lease.lease_id,
                    "Client stopped before starting the task", None,
                )
                .await?;
                break;
            }
            let one = opts.once || opts.once_if_available;
            let metrics=crate::telemetry::new(previous_end.map(|t| if chained {0.} else {t.elapsed().as_secs_f64()}));
            crate::telemetry::lease(Some(&lease.lease_id));
            let sampler = gpu_uuid.clone().map(|uuid|
                tokio::spawn(crate::telemetry::sample_gpu(metrics.clone(), uuid))
            );
            let mut pre_task_sessions = driver.live_sessions().await;
            // Older hubs can grant a run they were asked to skip. Return it without downloading again.
            let already_excluded = request.exclude_runs.contains(&lease.run_id);
            let result = if already_excluded {
                Ok(TaskEnd::UnsupportedNetwork("Run previously excluded by this client".into()))
            } else {
                    let skip_next = one
                        || matches!(lease.payload, tengen_protocol::TaskPayload::LearnRound { release_session: true, .. })
                        || (opts.managed && crate::managed::due() && !driver.has_pending_uploads());
                    crate::telemetry::TASK.scope(metrics.clone(),run_leased_task(
                        &client,
                        &cfg,
                        &node_id,
                        &driver,
                        &lease,
                        shutdown_rx.clone(),
                        force_abort_rx.clone(),
                        if skip_next { None } else { Some(&request) },
                        None,
                    )).await
            };
            previous_end=Some(Instant::now());
            if let Some(h)=sampler { h.abort(); }
            let times=crate::telemetry::snapshot(&metrics);
            let (outcome,error)=match &result {
                Ok(TaskEnd::Completed(_))=>("completed",None), Ok(TaskEnd::Cancelled(s))=>("cancelled",Some(s.clone())),
                Ok(TaskEnd::UnsupportedNetwork(s))=>("unsupported_network",Some(s.clone())),
                Ok(TaskEnd::Failed(e))|Err(e)=>("failed",Some(e.to_string())),
            };
            let (kind,round)=match &lease.payload {
                tengen_protocol::TaskPayload::Import{round,..}=>("import",round),
                tengen_protocol::TaskPayload::SelfPlayBatch{model_round,..}=>("self_play_batch",model_round),
                tengen_protocol::TaskPayload::LearnRound{target_round,..}=>("learn_round",target_round),
                tengen_protocol::TaskPayload::EvalMilestone{milestone,..}=>("eval_milestone",milestone),
                tengen_protocol::TaskPayload::VerifyEval{milestone,..}=>("verify_eval",milestone),
            };
            crate::telemetry::task_log(serde_json::json!({"lease_id":lease.lease_id,"run_id":lease.run_id,"kind":kind,"round":round,"result":outcome,"error":error,"timings":times}));
            crate::telemetry::lease(None);
            let _ = tokio::fs::remove_dir_all(cfg.work_dir.join("leases").join(&lease.lease_id)).await;
            if let Err(e) = prune_cache(&cfg.cache_dir, CACHE_MAX_BYTES) {
                tracing::warn!("Cannot prune cache: {e}");
            }
            match result.unwrap_or_else(TaskEnd::Failed) {
                TaskEnd::Completed(next) => {
                    driver.commit_staged_resume(&lease.lease_id).await;
                    if let tengen_protocol::TaskPayload::LearnRound {
                        run,
                        target_round,
                        upload_resume,
                        release_session: true,
                        ..
                    } = &lease.payload
                    {
                        tracing::info!(
                            run_id = %run.id,
                            target_round = *target_round,
                            "Handing over learning session: flushing resume upload before releasing local VRAM"
                        );
                        let flush_deadline = tokio::time::sleep(SHUTDOWN_FLUSH_TIMEOUT);
                        tokio::pin!(flush_deadline);
                        tokio::select! {
                            _ = driver.flush_pending_uploads() => {},
                            _ = &mut flush_deadline => {
                                tracing::warn!(
                                    run_id = %run.id,
                                    timeout_secs = SHUTDOWN_FLUSH_TIMEOUT.as_secs(),
                                    "Timed out flushing handover resume upload"
                                );
                            }
                            _ = wait_true(&mut force_abort_rx) => {
                                driver.abort_pending_uploads().await;
                            }
                        }
                        if !*upload_resume || driver.is_session_saved(&run.id, run.epoch, *target_round) {
                            driver.discard_learning_session(run).await;
                        } else {
                            tracing::warn!(
                                run_id = %run.id,
                                target_round = *target_round,
                                "Handover resume upload has not committed yet; keeping resident learning session alive to avoid rollback"
                            );
                        }
                    }
                    supplied=next;
                },
                TaskEnd::Cancelled(reason) => {
                    driver.discard_staged_resume(&lease.lease_id).await;
                    if let tengen_protocol::TaskPayload::LearnRound { run, .. } = &lease.payload {
                        driver.discard_learning_session(run).await;
                    }
                    tracing::warn!(%reason,lease_id=%lease.lease_id,"Lease ended");
                }
                TaskEnd::UnsupportedNetwork(reason) => {
                    driver.discard_staged_resume(&lease.lease_id).await;
                    report_fail(&client, &cfg, &node_id, &lease.lease_id, "unsupported_network", Some(times)).await?;
                    if already_excluded {
                        if one { break; }
                        tokio::select! {
                            _ = tokio::time::sleep(connection::idle_wait(response.retry_after_sec)) => {},
                            _ = shutdown_rx.changed() => break,
                        }
                    } else {
                        tracing::warn!(run_id=%lease.run_id, %reason, "这条训练线使用了新的网络结构，请更新客户端。已交回任务，继续领取其他训练线。");
                        if request.exclude_runs.len() == 100 {
                            request.exclude_runs.remove(0);
                        }
                        request.exclude_runs.push(lease.run_id.clone());
                    }
                    continue;
                }
                TaskEnd::Failed(e) => {
                    driver.discard_staged_resume(&lease.lease_id).await;
                    if *shutdown_rx.borrow() {
                        let live = driver.live_sessions().await;
                        shutdown_sessions_to_release = if live.is_empty() {
                            std::mem::take(&mut pre_task_sessions)
                        } else {
                            live
                        };
                    }
                    if *force_abort_rx.borrow() {
                        return Err(e);
                    }
                    if connection::fatal_hub_error(&e) {
                        return Err(e);
                    }
                    if let tengen_protocol::TaskPayload::LearnRound { run, .. } = &lease.payload {
                        driver.discard_learning_session(run).await;
                    }
                    if connection::obsolete_task(&e) {
                        tracing::warn!(error=%e,lease_id=%lease.lease_id,"Discarded obsolete task");
                        if one { break; }
                        continue;
                    }
                    let msg = e.to_string();
                    tokio::select! {
                        res = report_fail(&client, &cfg, &node_id, &lease.lease_id, &msg, Some(times)) => res?,
                        _ = wait_true(&mut force_abort_rx) => {
                            return Err(anyhow!("Aborted on second Ctrl+C while reporting task failure"));
                        }
                    }
                    if msg.starts_with("verifier_self_test_failed")
                        || msg.starts_with("device_self_check_failed")
                    {
                        return Err(e.context(
                            "Check verifier software, GPU and driver before restarting tengen",
                        ));
                    }
                    if one {
                        return Err(e);
                    }
                    tracing::error!(error=%e,"Task execution failed");
                }
            }
            if one {
                break;
            }
        }
        Ok(())
    }
    .await;
    if let Some(il) = &mut idle_ladder {
        il.stop_and_drain(&mut force_abort_rx).await;
    }
    finish_pending_uploads(
        &driver,
        loop_result.is_err(),
        &mut shutdown_rx,
        &mut force_abort_rx,
    )
    .await;
    let mut remaining_sessions = driver.live_sessions().await;
    for prev in shutdown_sessions_to_release {
        if !remaining_sessions.iter().any(|s| s.run_id == prev.run_id) {
            remaining_sessions.push(prev);
        }
    }
    if !remaining_sessions.is_empty() {
        release_hub_sessions(&client, &cfg, &node_id, &remaining_sessions).await;
    }
    signal_task.abort();
    loop_result
}

pub(crate) enum TaskEnd {
    Completed(Option<TaskLeaseResponse>),
    Failed(anyhow::Error),
    UnsupportedNetwork(String),
    Cancelled(String),
}

pub(crate) async fn run_leased_task(
    client: &Client,
    cfg: &WorkerConfig,
    node_id: &str,
    driver: &AnyDriver,
    lease: &TaskLease,
    mut shutdown: watch::Receiver<bool>,
    mut force_abort: watch::Receiver<bool>,
    next: Option<&TaskLeaseRequest>,
    import_files: Option<(&Path,Option<&Path>)>,
) -> Result<TaskEnd> {
    let (tx, rx) = watch::channel(ProgressSample::default());
    let renewal = heartbeat(client, cfg, node_id, lease, rx);
    tokio::pin!(renewal);
    let execute = async {
        if let Some((source, meta)) = import_files {
            crate::import::execute(driver, cfg, client, node_id, lease, source, meta, &tx).await
        } else {
            driver.execute_lease(&cfg.work_dir, client, &cfg.hub_url, &cfg.api_token, &cfg.cache_dir, lease, &tx).await
        }
    };
    let report = tokio::select! {
        result = execute => match result {
            Ok(report) => report,
            Err(e) if e.is::<tengen_infer::UnsupportedNetwork>() => return Ok(TaskEnd::UnsupportedNetwork(e.to_string())),
            Err(e) => return Ok(TaskEnd::Failed(e)),
        },
        ended = &mut renewal => return Ok(TaskEnd::Cancelled(ended?)),
        _ = shutdown.changed() => return Ok(TaskEnd::Failed(anyhow!("Client stopped while executing task"))),
    };
    let deliver = async {
        let url = format!("{}/api/v1/tasks/{}/complete", cfg.hub_url, lease.lease_id);
        crate::telemetry::retry_stage(Some("complete"));
        let res: TaskCompleteResponse = connection::retry(|| async {
            let mut next = next.cloned();
            if let Some(req) = &mut next {
                req.live_sessions = driver.live_sessions().await;
            }
            // Refresh this field on every retry; a signal may arrive after a failed exchange.
            let request = TaskCompleteRequest {
                timings:crate::telemetry::TASK.try_with(crate::telemetry::snapshot).ok(),
                node_id: node_id.to_owned(),
                report: report.clone(),
                next: if *shutdown.borrow() {
                    None
                } else {
                    next.clone()
                },
            };
            connection::json_once(client.post(&url).bearer_auth(&cfg.api_token).json(&request))
                .await
        })
        .await?;
        anyhow::ensure!(res.ok, "Hub did not accept completed task");
        Ok(TaskEnd::Completed(res.next))
    };
    tokio::pin!(deliver);
    tokio::select! {
        result = &mut deliver => result,
        _ = wait_true(&mut force_abort) => {
            Err(anyhow!("Aborted on second Ctrl+C during task completion"))
        }
        _ = renewal => {
            // /complete can commit and grant the next lease before its response arrives.
            tracing::info!("Heartbeat ended during delivery; waiting for completion response");
            tokio::select! {
                result = &mut deliver => result,
                _ = wait_true(&mut force_abort) => {
                    Err(anyhow!("Aborted on second Ctrl+C during task completion"))
                }
            }
        }
    }
}

fn heartbeat_wait(interval_sec: u64, remaining: Duration) -> Duration {
    let clamped = if interval_sec == 0 {
        tengen_protocol::HEARTBEAT_SECS
    } else {
        interval_sec.clamp(10, tengen_protocol::HEARTBEAT_SECS)
    };
    Duration::from_secs(clamped).min(remaining / 2)
}

async fn release_hub_sessions(
    client: &Client,
    cfg: &WorkerConfig,
    node_id: &str,
    sessions: &[tengen_protocol::LiveSession],
) {
    let url = format!("{}/api/v1/sessions/release", cfg.hub_url.trim_end_matches('/'));
    let run_ids: Vec<String> = sessions.iter().map(|s| s.run_id.clone()).collect();
    let req = ReleaseSessionsRequest {
        node_id: node_id.to_owned(),
        run_ids: run_ids.clone(),
        sessions: sessions.to_vec(),
    };
    match client
        .post(&url)
        .bearer_auth(&cfg.api_token)
        .timeout(Duration::from_secs(5))
        .json(&req)
        .send()
        .await
    {
        Ok(resp) if resp.status().is_success() => {
            tracing::info!(run_ids = ?run_ids, "Released resident learning sessions on Hub before exit");
        }
        Ok(resp) => {
            tracing::warn!(status = %resp.status(), run_ids = ?run_ids, "Hub declined graceful session release");
        }
        Err(e) => {
            tracing::warn!(error = %e, run_ids = ?run_ids, "Failed to notify Hub of graceful session release");
        }
    }
}

async fn heartbeat(
    client: &Client,
    cfg: &WorkerConfig,
    node: &str,
    lease: &TaskLease,
    rx: watch::Receiver<ProgressSample>,
) -> Result<String> {
    let url = format!("{}/api/v1/tasks/{}/heartbeat", cfg.hub_url, lease.lease_id);
    let mut deadline = connection::expiry(&lease.expires_at)?;
    loop {
        let now = Instant::now();
        if now >= deadline {
            return Ok("Lease expired".into());
        }
        let wait = heartbeat_wait(lease.heartbeat_interval_sec, deadline - now);
        sleep_until(now + wait).await;
        let request = || {
            let p = rx.borrow().clone();
            client
                .post(&url)
                .bearer_auth(&cfg.api_token)
                .json(&TaskHeartbeatRequest {
                    node_id: node.into(),
                    evals_done: p.evals_done,
                    games_done: p.games_done,
                    sps: p.sps,
                })
        };
        let renewal = tokio::time::timeout_at(
            deadline,
            connection::json::<TaskHeartbeatResponse, _>(request),
        )
        .await;
        match renewal {
            Ok(Ok(r)) if r.cancel || !r.ok => return Ok("Hub cancelled lease".into()),
            Ok(Ok(r)) => {
                deadline = match r.expires_at {
                    Some(t) => connection::expiry(&t)?,
                    None => Instant::now() + Duration::from_secs(tengen_protocol::LEASE_TTL_SECS),
                }
            }
            Ok(Err(e)) if connection::fatal_hub_error(&e) => return Err(e),
            Ok(Err(e)) => return Ok(format!("Heartbeat refused: {e}")),
            Err(_) => return Ok("Lease expired before renewal".into()),
        }
    }
}

pub(crate) async fn report_fail(
    client: &Client,
    cfg: &WorkerConfig,
    node_id: &str,
    lease_id: &str,
    error: &str,
    timings: Option<serde_json::Value>,
) -> Result<()> {
    let url = format!("{}/api/v1/tasks/{}/fail", cfg.hub_url, lease_id);
    let req = TaskFailRequest {
        timings,
        node_id: node_id.to_string(),
        error: crate::telemetry::clean(error,&cfg.api_token).chars().take(2000).collect(),
    };
    match tokio::time::timeout(
        Duration::from_secs(tengen_protocol::LEASE_TTL_SECS),
        connection::json::<serde_json::Value, _>(|| client.post(&url).bearer_auth(&cfg.api_token).json(&req)),
    ).await {
        Ok(Ok(_)) => (),
        Ok(Err(e)) if connection::fatal_hub_error(&e) => return Err(e),
        Ok(Err(e)) => tracing::warn!(%lease_id,error=%e,"Hub declined task failure report"),
        Err(_) => tracing::warn!(%lease_id,"Lease expired while reporting task failure"),
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn heartbeat_wait_respects_hub_interval_and_deadline_half() {
        assert_eq!(
            heartbeat_wait(45, Duration::from_secs(180)),
            Duration::from_secs(45)
        );
        assert_eq!(
            heartbeat_wait(120, Duration::from_secs(600)),
            Duration::from_secs(120)
        );
        assert_eq!(
            heartbeat_wait(120, Duration::from_secs(180)),
            Duration::from_secs(90)
        );
        assert_eq!(
            heartbeat_wait(0, Duration::from_secs(600)),
            Duration::from_secs(tengen_protocol::HEARTBEAT_SECS)
        );
        assert_eq!(
            heartbeat_wait(3, Duration::from_secs(600)),
            Duration::from_secs(10)
        );
    }
}
