use anyhow::{anyhow, Result};
use reqwest::Client;
use std::future::Future;
use std::path::{Path, PathBuf};
use tengen_protocol::{
    AccountPeersResponse, CompletionReport, ReleaseSessionsRequest, TaskLease, TaskLeaseRequest,
    TaskLeaseResponse, TaskPayload, WorkerRole,
};
use tokio::sync::watch;

use crate::auth::register_node;
use crate::config::{NodeIdentityOverride, WorkerConfig};
use crate::connection;
use crate::driver::{ActorUpload, AnyDriver, PlayedBatch, RuntimeDriver, SelfPlayStage, TrainedRound};
use crate::engines::EnginePaths;
use crate::pipeline::{
    deliver, post_fail, wait_true, ActiveLease, Delivered, Finalizer, HeldLease, HubCtx, LeaseClock, Lookahead,
    Stop, LOOKAHEAD_DELAY, SHUTDOWN_FLUSH_TIMEOUT,
};
use crate::resume_uploader::ResumeUploader;
use std::time::Duration;
use tokio::time::Instant;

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

/// Let in-flight background deliveries finish before exit, bounded like the resume uploads.
async fn flush_finalizers(
    learner: &mut Finalizer<ActorUpload>,
    actor: &mut Finalizer<()>,
    loop_failed: bool,
    force_abort_rx: &mut watch::Receiver<bool>,
    timeout: Duration,
) {
    if loop_failed {
        learner.abort();
        actor.abort();
        return;
    }
    if !learner.is_busy() && !actor.is_busy() {
        return;
    }
    tracing::info!("Finishing background task deliveries before exit");
    let settle = async {
        for (lease_id, result) in [learner.settle().await.map(|(id, r)| (id, r.map(|_| ()))), actor.settle().await]
            .into_iter()
            .flatten()
        {
            if let Err(e) = result {
                tracing::warn!(%lease_id, error = %e, "Background delivery failed during shutdown");
            }
        }
    };
    let flush_deadline = tokio::time::sleep(timeout);
    tokio::pin!(flush_deadline);
    let finished = tokio::select! {
        _ = settle => true,
        _ = &mut flush_deadline => {
            tracing::warn!(timeout_secs = timeout.as_secs(), "Timed out finishing background deliveries; aborting");
            false
        }
        _ = wait_true(force_abort_rx) => {
            tracing::warn!("Aborting background deliveries on second Ctrl+C");
            false
        }
    };
    if !finished {
        learner.abort();
        actor.abort();
    }
}

/// A finished background self-play delivery: its failure stops the worker only when it would stop a foreground one.
fn actor_delivery_result(settled: Option<(String, Result<()>)>) -> Result<()> {
    if let Some((lease_id, Err(e))) = settled {
        if stops_worker(&e) {
            return Err(e.context(format!("Background delivery of {lease_id} failed")));
        }
        tracing::error!(%lease_id, error = %e, "Background self-play delivery failed");
    }
    Ok(())
}

fn stops_worker(e: &anyhow::Error) -> bool {
    let msg = e.to_string();
    connection::fatal_hub_error(e)
        || msg.starts_with("verifier_self_test_failed")
        || msg.starts_with("device_self_check_failed")
}

/// The task log entry and local files of one lease, finished by whichever task delivers it.
#[derive(Clone)]
struct TaskRecord {
    lease_id: String,
    run_id: String,
    kind: &'static str,
    round: i64,
    metrics: crate::telemetry::Shared,
    lease_dir: PathBuf,
    cache_dir: PathBuf,
}

impl TaskRecord {
    fn new(lease: &TaskLease, metrics: &crate::telemetry::Shared, cfg: &WorkerConfig) -> Self {
        let (kind, round) = match &lease.payload {
            TaskPayload::Import { round, .. } => ("import", *round),
            TaskPayload::SelfPlayBatch { model_round, .. } => ("self_play_batch", *model_round),
            TaskPayload::LearnRound { target_round, .. } => ("learn_round", *target_round),
            TaskPayload::EvalMilestone { milestone, .. } => ("eval_milestone", *milestone),
            TaskPayload::VerifyEval { milestone, .. } => ("verify_eval", *milestone),
            TaskPayload::VerifyShards { run, .. } => ("verify_shards", run.current_round),
            TaskPayload::EvalBudgetProbe { milestone, .. } => ("eval_budget_probe", *milestone),
        };
        Self {
            lease_id: lease.lease_id.clone(),
            run_id: lease.run_id.clone(),
            kind,
            round,
            metrics: metrics.clone(),
            lease_dir: cfg.work_dir.join("leases").join(&lease.lease_id),
            cache_dir: cfg.cache_dir.clone(),
        }
    }

    /// Log the lease, remove its files and bring the shared cache back under `CACHE_MAX_BYTES`: every retired lease
    /// may have added downloads and uploads to it, whether the foreground or a background delivery retires it.
    ///
    /// Other tasks may be using the cache meanwhile. That is safe: a lease works on its own hard link or copy of a
    /// cached blob, a blob pruned between lookup and link is a cache miss, and a pruned delta anchor makes the upload
    /// fall back to a full one.
    async fn finish(&self, outcome: &str, error: Option<String>) -> serde_json::Value {
        let times = crate::telemetry::snapshot(&self.metrics);
        crate::telemetry::task_log(serde_json::json!({"lease_id":self.lease_id,"run_id":self.run_id,"kind":self.kind,
            "round":self.round,"result":outcome,"error":error,"timings":times}));
        let _ = tokio::fs::remove_dir_all(&self.lease_dir).await;
        let cache_dir = self.cache_dir.clone();
        match tokio::task::spawn_blocking(move || crate::cache::prune_cache(&cache_dir, crate::cache::CACHE_MAX_BYTES)).await {
            Ok(Ok(())) => {}
            Ok(Err(e)) => tracing::warn!("Cannot prune cache: {e}"),
            Err(e) => tracing::warn!("Cache pruning stopped: {e}"),
        }
        times
    }
}

/// Deliver a held lease in the background (`next: null`), then record it. The resume staged for it is queued
/// only after the Hub accepted the round.
async fn deliver_in_background<X, P>(
    hub: HubCtx,
    mut held: HeldLease,
    prepare: P,
    uploader: ResumeUploader,
    record: TaskRecord,
) -> Result<X>
where
    P: Future<Output = Result<(CompletionReport, X)>>,
{
    let lease_id = held.id().to_owned();
    let outcome = match deliver(&hub, &mut held, prepare, || async { None }).await {
        Delivered::Completed { extra, .. } => {
            uploader.commit_staged(&lease_id).await;
            Ok(extra)
        }
        Delivered::Cancelled(reason) => {
            uploader.discard_staged(&lease_id).await;
            Err(anyhow!("Lease ended during background delivery: {reason}"))
        }
        Delivered::Failed(e) => {
            uploader.discard_staged(&lease_id).await;
            let times = crate::telemetry::snapshot(&record.metrics);
            // Bounded by the finalizer, which a stopping client aborts.
            post_fail(&hub, &lease_id, &e.to_string(), Some(times), None).await?;
            Err(e)
        }
    };
    drop(held);
    let (result, error) = match &outcome {
        Ok(_) => ("completed", None),
        Err(e) => ("failed", Some(e.to_string())),
    };
    record.finish(result, error).await;
    outcome
}

/// Give back a lease this node holds but will not run; gives way to Ctrl+C like any other wait on the Hub.
async fn release_held(hub: &HubCtx, held: HeldLease, reason: &str, stop: &Stop) -> Result<()> {
    tracing::info!(lease_id = %held.id(), %reason, "Returning a lease that will not run");
    let id = held.id().to_owned();
    drop(held);
    post_fail(hub, &id, reason, None, Some(stop)).await
}

/// The learner's overlap of two rounds: the round delivered in the background and the next round, held from its
/// lookahead grant until the foreground runs it.
struct LearnerPipeline {
    slot: Finalizer<ActorUpload>,
    run_id: Option<String>,
    child: Option<HeldLease>,
}

enum LearnRoute {
    /// Delivered in the background; the held successor runs next.
    Background,
    /// Deliver here (no usable successor, the client is stopping, or the previous round moved the delta anchor), in
    /// full in the last case.
    Foreground { held: Box<HeldLease>, trained: Box<TrainedRound>, force_full: bool },
    /// The previous round never reached the Hub, so this one cannot be committed.
    PredecessorFailed(anyhow::Error),
}

impl LearnerPipeline {
    fn new() -> Self {
        Self { slot: Finalizer::new("learner"), run_id: None, child: None }
    }

    /// Turns true when the background round fails, so the round after it stops early.
    fn failure(&self) -> Option<watch::Receiver<bool>> {
        self.slot.is_busy().then(|| self.slot.failure())
    }

    /// The held next round, unless the Hub ended it meanwhile.
    fn take_child(&mut self) -> Option<HeldLease> {
        let child = self.child.take()?;
        if child.is_ended() {
            tracing::warn!(lease_id = %child.id(), "The next learning round ended before it started; requesting a new lease");
            return None;
        }
        Some(child)
    }

    /// Wait for the round before `staged`, then deliver `staged` behind its successor when there is one.
    ///
    /// The background slot is the node's only one: a self-play shard still being delivered by `actor` is settled
    /// before `staged` takes it.
    ///
    /// A round whose predecessor moved the delta anchor (an unexpected full upload) uploads in full, because it was
    /// leased against the old anchor. Its successor was leased against the old anchor as well, so it is given back
    /// and this round delivered here: the next round is then leased once the Hub knows the new anchor, instead of
    /// every pipelined round after it uploading in full too.
    #[allow(clippy::too_many_arguments)]
    async fn route(
        &mut self,
        hub: &HubCtx,
        staged: StagedLearn,
        stopping: bool,
        uploader: ResumeUploader,
        record: TaskRecord,
        actor: &mut Finalizer<()>,
        stop: &Stop,
    ) -> Result<LearnRoute> {
        let StagedLearn { held, trained, child } = staged;
        // A round that finished training while the previous round is still being delivered (upload, /complete and
        // its cleanup) waits for it here; that wait is this round's `wait_predecessor`. Only a running delivery adds
        // the field, so rounds that did not wait do not report it.
        let delivering = self.slot.active().get().is_some();
        let waiting = std::time::Instant::now();
        let settled = self.slot.settle_or_abort(stop).await?;
        if delivering {
            crate::telemetry::add("wait_predecessor", waiting.elapsed().as_secs_f64());
        }
        let force_full = match settled {
            Some((previous, Err(e))) => {
                self.run_id = None;
                if let Some(c) = child {
                    release_held(hub, c, "The previous learning round was not delivered", stop).await?;
                }
                return Ok(LearnRoute::PredecessorFailed(
                    e.context(format!("Background delivery of the previous round {previous} failed")),
                ));
            }
            Some((_, Ok(upload))) => upload.moved_anchor(),
            None => false,
        };
        let give_back = if stopping {
            Some("Client stopped before starting the next task")
        } else if force_full {
            Some("The previous learning round moved the delta anchor; this round is delivered before the next is leased")
        } else {
            None
        };
        let child = match (child.filter(|c| !c.is_ended()), give_back) {
            (Some(c), Some(reason)) => {
                release_held(hub, c, reason, stop).await?;
                None
            }
            (Some(c), None) => {
                actor_delivery_result(actor.settle_or_abort(stop).await?)?;
                Some(c).filter(|c| !c.is_ended())
            }
            (None, _) => None,
        };
        let Some(c) = child else {
            crate::telemetry::delivery(false);
            return Ok(LearnRoute::Foreground { held: Box::new(held), trained: Box::new(trained), force_full });
        };
        crate::telemetry::delivery(true);
        let lease_id = held.id().to_owned();
        let metrics = record.metrics.clone();
        self.run_id = Some(record.run_id.clone());
        let job = deliver_in_background(hub.clone(), held, trained.deliver(false), uploader, record);
        self.slot.submit(lease_id, crate::telemetry::TASK.scope(metrics, job))?;
        self.child = Some(c);
        Ok(LearnRoute::Background)
    }

    /// Before asking the Hub for an unrelated lease (which would expire a round still being delivered): finish
    /// the background round, and drop the local session if it never reached the Hub.
    async fn settle(&mut self, hub: &HubCtx, driver: &AnyDriver, stop: &Stop) -> Result<()> {
        if let Some((lease_id, Err(e))) = self.slot.settle_or_abort(stop).await? {
            tracing::error!(%lease_id, error = %e, "Background delivery of a learning round failed; discarding the local session");
            if connection::fatal_hub_error(&e) {
                return Err(e);
            }
            if let Some(c) = self.child.take() {
                release_held(hub, c, "The previous learning round was not delivered", stop).await?;
            }
            if let Some(run_id) = self.run_id.take() {
                driver.discard_learning_session_by_id(&run_id).await;
            }
        }
        Ok(())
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
        caps.budget_probe &= caps.internal_eval;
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
        finalizing_lease_id: None,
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
    // Background deliveries: one learning round behind the round training in the foreground (`child`),
    // and one self-play shard whose self-check and upload run while the GPU plays the next lease.
    let mut learner = LearnerPipeline::new();
    let mut actor: Finalizer<()> = Finalizer::new("actor");
    let stop = Stop::new(shutdown_rx.clone(), force_abort_rx.clone());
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
                        Some(&stop),
                    )
                    .await?;
                }
                if let Some(c) = learner.child.take() {
                    release_held(&HubCtx::new(&client, &cfg, &node_id), c, "Client stopped before starting the next task", &stop).await?;
                }
                break;
            }
            actor_delivery_result(actor.settle_finished().await)?;
            let waiting = supplied.as_ref().is_none_or(|next| next.lease.is_none()) && learner.child.is_none();
            if opts.managed && waiting && crate::managed::due() {
                // An update waits for deliveries in flight.
                actor_delivery_result(actor.settle_or_abort(&stop).await?)?;
                learner.settle(&HubCtx::new(&client, &cfg, &node_id), &driver, &stop).await?;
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
            let held_child = learner.take_child();
            let chained = supplied.is_some() || held_child.is_some();
            let response = if let Some(c) = &held_child {
                TaskLeaseResponse { lease: Some(c.lease.clone()), retry_after_sec: 0, reason: None, discard_sessions: vec![] }
            } else if let Some(r) = supplied.take() {
                r
            } else {
                // A new lease request would expire the learning round still being delivered.
                learner.settle(&HubCtx::new(&client, &cfg, &node_id), &driver, &stop).await?;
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
                let finalizing = actor.active();
                tokio::select! {
                    res=connection::retry(||async {
                        let mut live=request.clone();
                        live.live_sessions=driver.live_sessions().await;
                        live.finalizing_lease_id = finalizing.get();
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
                        // The ladder takes the GPU and CPUs; the last self-play delivery finishes first.
                        actor_delivery_result(actor.settle_or_abort(&stop).await?)?;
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
                    Some(&stop),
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
            let skip_next = one
                || matches!(lease.payload, tengen_protocol::TaskPayload::LearnRound { release_session: true, .. })
                || (opts.managed && crate::managed::due() && !driver.has_pending_uploads());
            let next = if skip_next { None } else { Some(&request) };
            let hub = HubCtx::new(&client, &cfg, &node_id);
            let record = TaskRecord::new(&lease, &metrics, &cfg);
            let finalizing = actor.active();
            let result = if already_excluded {
                Ok(TaskEnd::UnsupportedNetwork("Run previously excluded by this client".into()))
            } else {
                crate::telemetry::TASK.scope(metrics.clone(),run_leased_task(
                    &client,
                    &cfg,
                    &node_id,
                    &driver,
                    &lease,
                    shutdown_rx.clone(),
                    force_abort_rx.clone(),
                    next,
                    None,
                    RunOptions {
                        held: held_child,
                        finalizing: Some(&finalizing),
                        predecessor_failed: learner.failure(),
                        stage_selfplay: true,
                    },
                )).await
            };
            // A learning round is delivered behind the next round when the Hub granted one; a native shard is
            // checked and uploaded while the GPU plays on. Both wait for the delivery before them first.
            let result = match result {
                Ok(TaskEnd::Trained(staged)) => {
                    let uploader = driver.resume_uploader().clone();
                    // Read the flag first: a `borrow()` guard kept across the awaits below would block the
                    // signal task's next `send`.
                    let stopping = *shutdown_rx.borrow();
                    let routed = crate::telemetry::TASK.scope(
                        metrics.clone(),
                        learner.route(&hub, *staged, stopping, uploader, record.clone(), &mut actor, &stop),
                    );
                    match routed.await? {
                        LearnRoute::Background => None,
                        LearnRoute::PredecessorFailed(e) => Some(Ok(TaskEnd::Failed(e))),
                        LearnRoute::Foreground { held, trained, force_full } => {
                            let report = async move { Ok(trained.deliver(force_full).await?.0) };
                            Some(crate::telemetry::TASK.scope(metrics.clone(), deliver_in_foreground(
                                &hub, &driver, *held, report, next, Some(&finalizing), &shutdown_rx, &mut force_abort_rx,
                            )).await)
                        }
                    }
                }
                Ok(TaskEnd::Played(staged)) => {
                    let StagedPlay { held, played } = *staged;
                    // The background slot is the node's only one, whichever finalizer last used it.
                    learner.settle(&hub, &driver, &stop).await?;
                    let previous = actor.settle_or_abort(&stop).await;
                    if let Err(e) = previous.and_then(actor_delivery_result) {
                        release_held(&hub, held, "The previous self-play delivery did not finish", &stop).await?;
                        return Err(e);
                    }
                    if *shutdown_rx.borrow() {
                        Some(crate::telemetry::TASK.scope(metrics.clone(), deliver_in_foreground(
                            &hub, &driver, held, played.deliver(), None, None, &shutdown_rx, &mut force_abort_rx,
                        )).await)
                    } else {
                        let job = deliver_in_background(
                            hub.clone(),
                            held,
                            async move { Ok((played.deliver().await?, ())) },
                            driver.resume_uploader().clone(),
                            record.clone(),
                        );
                        actor.submit(lease.lease_id.clone(), crate::telemetry::TASK.scope(metrics.clone(), job))?;
                        None
                    }
                }
                other => Some(other),
            };
            previous_end=Some(Instant::now());
            if let Some(h)=sampler { h.abort(); }
            crate::telemetry::lease(None);
            let Some(result) = result else {
                // Handed to a background delivery, which records the lease when it ends.
                continue;
            };
            let (outcome,error)=match &result {
                Ok(TaskEnd::Completed(_))=>("completed",None), Ok(TaskEnd::Cancelled(s))=>("cancelled",Some(s.clone())),
                Ok(TaskEnd::UnsupportedNetwork(s))=>("unsupported_network",Some(s.clone())),
                Ok(TaskEnd::Failed(e))|Err(e)=>("failed",Some(e.to_string())),
                Ok(TaskEnd::Trained(_) | TaskEnd::Played(_))=>unreachable!("staged leases are routed above"),
            };
            let times = record.finish(outcome, error).await;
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
                    report_fail(&client, &cfg, &node_id, &lease.lease_id, "unsupported_network", Some(times), Some(&stop)).await?;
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
                    report_fail(&client, &cfg, &node_id, &lease.lease_id, &msg, Some(times), Some(&stop)).await?;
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
                TaskEnd::Trained(_) | TaskEnd::Played(_) => unreachable!("staged leases are routed above"),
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
    if let Some(c) = learner.child.take() {
        let _ = release_held(&HubCtx::new(&client, &cfg, &node_id), c, "Client stopped before starting the next task", &stop).await;
    }
    // Deliveries commit staged resumes, so they finish before the resume uploads are flushed.
    flush_finalizers(&mut learner.slot, &mut actor, loop_result.is_err(), &mut force_abort_rx, SHUTDOWN_FLUSH_TIMEOUT).await;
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
    /// A trained learning round, still to be delivered; `child` is its successor if the Hub granted one.
    Trained(Box<StagedLearn>),
    /// A natively played shard, still to be self-checked and delivered.
    Played(Box<StagedPlay>),
    Failed(anyhow::Error),
    UnsupportedNetwork(String),
    Cancelled(String),
}

pub(crate) struct StagedLearn {
    pub held: HeldLease,
    pub trained: TrainedRound,
    pub child: Option<HeldLease>,
}

pub(crate) struct StagedPlay {
    pub held: HeldLease,
    pub played: PlayedBatch,
}

#[derive(Default)]
pub(crate) struct RunOptions<'a> {
    /// A lease already held (a lookahead round); otherwise the lease is held from its grant.
    pub held: Option<HeldLease>,
    /// The self-play lease delivered in the background, sent as `finalizing_lease_id` with `next`.
    pub finalizing: Option<&'a ActiveLease>,
    /// Fails the task once the delivery of the round before it has failed.
    pub predecessor_failed: Option<watch::Receiver<bool>>,
    /// Return native self-play as `Played` when the next lease is chained, instead of finishing it here.
    pub stage_selfplay: bool,
}

enum Executed {
    Report(CompletionReport),
    Trained(TrainedRound),
    Played(PlayedBatch),
}

#[allow(clippy::too_many_arguments)]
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
    opts: RunOptions<'_>,
) -> Result<TaskEnd> {
    let hub = HubCtx::new(client, cfg, node_id);
    let stop = Stop::new(shutdown.clone(), force_abort.clone());
    let mut held = match opts.held {
        Some(held) => held,
        None => HeldLease::hold(&hub, lease.clone(), LeaseClock::for_lease(lease)?),
    };
    // Overlap only when the loop goes on to another lease.
    let pipelined = next.is_some() && !*shutdown.borrow() && import_files.is_none();
    let lookahead = (pipelined && matches!(lease.payload, TaskPayload::LearnRound { .. }))
        .then(|| Lookahead::new(hub.clone(), lease, LOOKAHEAD_DELAY, opts.finalizing.cloned().unwrap_or_default(), stop.clone()));
    let progress = held.progress().clone();
    let (work_dir, cache_dir) = (&cfg.work_dir, &cfg.cache_dir);
    let execute = async {
        if let Some((source, meta)) = import_files {
            return crate::import::execute(driver, cfg, client, node_id, lease, source, meta, &progress)
                .await
                .map(Executed::Report);
        }
        match &lease.payload {
            TaskPayload::LearnRound { .. } => driver
                .train_learn(work_dir, client, &cfg.hub_url, &cfg.api_token, cache_dir, lease, &progress, lookahead.as_ref())
                .await
                .map(Executed::Trained),
            TaskPayload::SelfPlayBatch { .. } if opts.stage_selfplay && pipelined => {
                match driver
                    .stage_selfplay(work_dir, client, &cfg.hub_url, &cfg.api_token, cache_dir, lease, &progress)
                    .await?
                {
                    SelfPlayStage::Played(played) => Ok(Executed::Played(*played)),
                    SelfPlayStage::Done(report) => Ok(Executed::Report(report)),
                }
            }
            _ => driver
                .execute_lease(work_dir, client, &cfg.hub_url, &cfg.api_token, cache_dir, lease, &progress)
                .await
                .map(Executed::Report),
        }
    };
    let mut predecessor_failed = opts.predecessor_failed;
    let predecessor = async {
        match predecessor_failed.as_mut() {
            Some(failed) => wait_true(failed).await,
            None => std::future::pending().await,
        }
    };
    let executed = tokio::select! {
        result = execute => match result {
            Ok(executed) => Ok(executed),
            Err(e) if e.is::<tengen_infer::UnsupportedNetwork>() => Err(TaskEnd::UnsupportedNetwork(e.to_string())),
            Err(e) => Err(TaskEnd::Failed(e)),
        },
        ended = held.ended() => Err(match ended {
            Ok(reason) => TaskEnd::Cancelled(reason),
            Err(e) => TaskEnd::Failed(e),
        }),
        _ = shutdown.changed() => Err(TaskEnd::Failed(anyhow!("Client stopped while executing task"))),
        _ = predecessor => Err(TaskEnd::Failed(anyhow!("Delivery of the previous learning round failed"))),
    };
    let child = match &lookahead {
        Some(lookahead) => lookahead.finish().await,
        None => None,
    };
    match executed {
        Ok(Executed::Trained(trained)) => Ok(TaskEnd::Trained(Box::new(StagedLearn { held, trained, child }))),
        Ok(Executed::Played(played)) => Ok(TaskEnd::Played(Box::new(StagedPlay { held, played }))),
        Ok(Executed::Report(report)) => {
            deliver_in_foreground(&hub, driver, held, async { Ok(report) }, next, opts.finalizing, &shutdown, &mut force_abort).await
        }
        Err(end) => {
            if let Some(child) = child {
                release_held(&hub, child, "The learning round before it did not finish", &stop).await?;
            }
            Ok(end)
        }
    }
}

/// Upload (`prepare`) and `/complete` a held lease here, chaining `next` unless the client is stopping.
#[allow(clippy::too_many_arguments)]
pub(crate) async fn deliver_in_foreground<P>(
    hub: &HubCtx,
    driver: &AnyDriver,
    mut held: HeldLease,
    prepare: P,
    next: Option<&TaskLeaseRequest>,
    finalizing: Option<&ActiveLease>,
    shutdown: &watch::Receiver<bool>,
    force_abort: &mut watch::Receiver<bool>,
) -> Result<TaskEnd>
where
    P: Future<Output = Result<CompletionReport>>,
{
    // Rebuilt for every attempt: sessions and the background delivery may change, a signal may arrive.
    let next_request = || async {
        if *shutdown.borrow() {
            return None;
        }
        let mut request = next?.clone();
        request.live_sessions = driver.live_sessions().await;
        request.finalizing_lease_id = finalizing.and_then(ActiveLease::get);
        Some(request)
    };
    let prepare = async { prepare.await.map(|report| (report, ())) };
    tokio::select! {
        delivered = deliver(hub, &mut held, prepare, next_request) => Ok(match delivered {
            Delivered::Completed { next, .. } => TaskEnd::Completed(next.map(|next| *next)),
            Delivered::Cancelled(reason) => TaskEnd::Cancelled(reason),
            Delivered::Failed(e) => TaskEnd::Failed(e),
        }),
        _ = wait_true(force_abort) => Err(anyhow!("Aborted on second Ctrl+C during task completion")),
    }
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

pub(crate) async fn report_fail(
    client: &Client,
    cfg: &WorkerConfig,
    node_id: &str,
    lease_id: &str,
    error: &str,
    timings: Option<serde_json::Value>,
    stop: Option<&Stop>,
) -> Result<()> {
    post_fail(&HubCtx::new(client, cfg, node_id), lease_id, error, timings, stop).await
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::mock_hub::{cached_anchor, grant_uploads, learn_lease, weights_pair, MockHub, Reply};
    use serde_json::json;
    use std::sync::{Arc, Mutex};
    use tengen_protocol::DeltaBaseHint;

    struct Fixture {
        server: MockHub,
        dir: tempfile::TempDir,
        hub: HubCtx,
        uploader: ResumeUploader,
        stop: Stop,
        abort: watch::Sender<bool>,
        shutdown: watch::Sender<bool>,
    }

    /// A Hub that grants uploads, renews leases and accepts completions, except for leases in `refuse`.
    async fn fixture(refuse: Arc<Mutex<Vec<String>>>) -> Fixture {
        let server = MockHub::start(move |r| {
            if let Some(reply) = grant_uploads(r) {
                return reply;
            }
            let lease = r.path.rsplit('/').nth(1).unwrap_or_default().to_owned();
            if lease.starts_with("stuck") && (r.path.ends_with("/complete") || r.path.ends_with("/fail")) {
                return Reply::status(503);
            }
            if r.path.ends_with("/complete") {
                if refuse.lock().unwrap().contains(&lease) {
                    return Reply::json(json!({"error": "predecessor_not_completed"})).with_status(409);
                }
                return Reply::json(json!({"ok": true, "next": null}));
            }
            if r.path.ends_with("/heartbeat") {
                return Reply::json(json!({"ok": true, "cancel": false, "expires_at": null}));
            }
            Reply::json(json!({"ok": true}))
        })
        .await;
        let hub = HubCtx {
            client: Client::builder().no_proxy().build().unwrap(),
            hub_url: server.url.clone(),
            api_token: "tok".into(),
            node_id: "node_1".into(),
        };
        let (shutdown_tx, shutdown) = watch::channel(false);
        let (abort, force_abort) = watch::channel(false);
        Fixture {
            server,
            dir: tempfile::tempdir().unwrap(),
            hub,
            uploader: ResumeUploader::new(),
            stop: Stop::new(shutdown, force_abort),
            abort,
            shutdown: shutdown_tx,
        }
    }

    impl Fixture {
        fn hold(&self, lease: &TaskLease) -> HeldLease {
            HeldLease::hold(&self.hub, lease.clone(), LeaseClock::for_lease(lease).unwrap())
        }

        /// Round `id` trained from `from_round`, its actor weights, optional delta hint and granted successor.
        fn staged(&self, id: &str, from_round: i64, weights: &[u8], hint: Option<DeltaBaseHint>, child: Option<&str>) -> StagedLearn {
            let lease = learn_lease(id, from_round, Some("sess"), 60);
            let actor = self.dir.path().join(format!("{id}.safetensors"));
            std::fs::write(&actor, weights).unwrap();
            let cache = self.dir.path().join("cache");
            StagedLearn {
                held: self.hold(&lease),
                trained: TrainedRound::for_test(self.hub.clone(), &cache, &lease, actor, hint, self.uploader.clone()),
                child: child.map(|c| self.hold(&learn_lease(c, from_round + 1, Some("sess"), 60))),
            }
        }

        fn record(&self, id: &str) -> TaskRecord {
            let lease_dir = self.dir.path().join("leases").join(id);
            std::fs::create_dir_all(&lease_dir).unwrap();
            TaskRecord {
                lease_id: id.into(),
                run_id: "r1".into(),
                kind: "learn_round",
                round: 0,
                metrics: crate::telemetry::new(Some(0.0)),
                lease_dir,
                cache_dir: self.dir.path().join("cache"),
            }
        }

        fn delta_declared(&self, lease: &str) -> bool {
            let uploads = self.server.calls(&format!("/{lease}/uploads"));
            assert_eq!(uploads.len(), 1, "{lease} uploads once");
            !uploads[0].json()["delta_base_sha256"].is_null()
        }
    }

    #[tokio::test]
    async fn learner_rounds_are_delivered_in_order_behind_the_next_round() {
        let f = fixture(Default::default()).await;
        let cache = f.dir.path().join("cache");
        let (base, next) = weights_pair(3);
        let anchor = cached_anchor(f.dir.path(), &cache, &base);
        let mut pipeline = LearnerPipeline::new();
        let mut actor = Finalizer::new("actor");

        // Each round routes under its own timing record, as in the worker loop.
        let record_a = f.record("A");
        // A has a successor: delivered behind it, with its anchor.
        let route = crate::telemetry::TASK
            .scope(record_a.metrics.clone(), pipeline.route(&f.hub, f.staged("A", 10, &next, Some(anchor.clone()), Some("B")), false, f.uploader.clone(), record_a, &mut actor, &f.stop))
            .await
            .unwrap();
        assert!(matches!(route, LearnRoute::Background));
        assert_eq!(pipeline.take_child().map(|c| c.id().to_owned()).as_deref(), Some("B"));
        assert!(pipeline.failure().is_some());
        // B waits for A, then goes behind C. The wait is B's own time, reported as B's `wait_predecessor`.
        let record_b = f.record("B");
        let route = crate::telemetry::TASK
            .scope(record_b.metrics.clone(), pipeline.route(&f.hub, f.staged("B", 11, &next, Some(anchor.clone()), Some("C")), false, f.uploader.clone(), record_b, &mut actor, &f.stop))
            .await
            .unwrap();
        assert!(matches!(route, LearnRoute::Background));
        assert!(!f.dir.path().join("leases/A").exists(), "A's files go once it is delivered");
        assert_eq!(pipeline.take_child().map(|c| c.id().to_owned()).as_deref(), Some("C"));
        // C has no successor: delivered here, with the anchor.
        let record_c = f.record("C");
        let metrics_c = record_c.metrics.clone();
        let route = crate::telemetry::TASK
            .scope(metrics_c.clone(), pipeline.route(&f.hub, f.staged("C", 12, &next, Some(anchor), None), false, f.uploader.clone(), record_c, &mut actor, &f.stop))
            .await
            .unwrap();
        let c_timings = crate::telemetry::snapshot(&metrics_c);
        assert_eq!(c_timings["foreground"], c_timings["total"], "C is delivered in the foreground: all of it is its own time");
        assert!(c_timings.get("background").is_none());
        assert!(c_timings["wait_predecessor"].as_f64().is_some_and(|s| s > 0.0), "C waited for B's delivery");
        let LearnRoute::Foreground { trained, force_full, .. } = route else { panic!("C has no successor") };
        assert!(!force_full);
        assert_eq!(trained.deliver(false).await.unwrap().1.mode, crate::cache::ModelUploadMode::Delta);
        assert!(f.delta_declared("A") && f.delta_declared("B") && f.delta_declared("C"));

        let completed: Vec<String> = f.server.requests().into_iter().filter(|r| r.path.ends_with("/complete"))
            .map(|r| r.path.rsplit('/').nth(1).unwrap().to_owned()).collect();
        assert_eq!(completed, ["A", "B"], "background rounds complete in lease order");
        for lease in ["A", "B"] {
            let body = f.server.calls(&format!("/{lease}/complete"))[0].json();
            assert!(body["next"].is_null(), "a background delivery never chains a lease");
            assert_eq!(body["report"]["kind"], "learn_done");
            assert!(body["timings"]["upload"].as_f64().is_some(), "{lease} records its own upload timings");
        }
        let timings = |lease: &str| f.server.calls(&format!("/{lease}/complete"))[0].json()["timings"].clone();
        assert!(timings("A")["wait_predecessor"].is_null(), "A had no delivery to wait for");
        let waited = timings("B")["wait_predecessor"].clone();
        assert!(waited.as_f64().is_some_and(|s| s > 0.0), "B waited for A: {waited}");
        for lease in ["A", "B"] {
            // Delivered behind the next round: the round's own time ends at the hand-off, the rest is the delivery's.
            let t = timings(lease);
            let (fg, bg, total) = (t["foreground"].as_f64().unwrap(), t["background"].as_f64().unwrap(), t["total"].as_f64().unwrap());
            assert!(fg > 0.0 && bg > 0.0, "{lease}: {t}");
            assert!((fg + bg - total).abs() < 1e-6, "{lease}: foreground {fg} + background {bg} != total {total}");
        }
        assert!(f.server.calls("/fail").is_empty());
    }

    #[tokio::test]
    async fn a_full_fallback_realigns_the_delta_anchor_after_one_serial_round() {
        let f = fixture(Default::default()).await;
        let cache = f.dir.path().join("cache");
        let (base, next) = weights_pair(19);
        let anchor = cached_anchor(f.dir.path(), &cache, &base);
        let missing = DeltaBaseHint { sha256: "cd".repeat(32), ..anchor.clone() };
        let mut pipeline = LearnerPipeline::new();
        let mut actor = Finalizer::new("actor");

        // A: its anchor is gone locally, so it uploads in full and moves the Hub's anchor.
        let route = pipeline.route(&f.hub, f.staged("A", 10, &next, Some(missing), Some("B")), false, f.uploader.clone(), f.record("A"), &mut actor, &f.stop).await.unwrap();
        assert!(matches!(route, LearnRoute::Background));
        assert_eq!(pipeline.take_child().map(|c| c.id().to_owned()).as_deref(), Some("B"));

        // B was leased against the old anchor, and so was its successor C: C is given back and B delivered here,
        // in full, so the next round is leased against the anchor B leaves.
        let route = pipeline.route(&f.hub, f.staged("B", 11, &next, Some(anchor.clone()), Some("C")), false, f.uploader.clone(), f.record("B"), &mut actor, &f.stop).await.unwrap();
        let LearnRoute::Foreground { trained, force_full, .. } = route else { panic!("B is delivered serially") };
        assert!(force_full);
        let fails = f.server.calls("/C/fail");
        assert_eq!(fails.len(), 1, "the successor leased against the old anchor is given back");
        assert!(fails[0].json()["error"].as_str().unwrap().contains("delta anchor"), "{:?}", fails[0].json());
        assert!(pipeline.take_child().is_none());
        let (_, upload) = trained.deliver(force_full).await.unwrap();
        assert_eq!(upload, ActorUpload { mode: crate::cache::ModelUploadMode::Full, hinted: true });

        // Realigned after that one round: D, leased against the anchor the Hub now knows, pipelines and uses it.
        let route = pipeline.route(&f.hub, f.staged("D", 12, &next, Some(anchor.clone()), Some("E")), false, f.uploader.clone(), f.record("D"), &mut actor, &f.stop).await.unwrap();
        assert!(matches!(route, LearnRoute::Background));
        assert_eq!(pipeline.take_child().map(|c| c.id().to_owned()).as_deref(), Some("E"));
        let route = pipeline.route(&f.hub, f.staged("E", 13, &next, Some(anchor), None), false, f.uploader.clone(), f.record("E"), &mut actor, &f.stop).await.unwrap();
        let LearnRoute::Foreground { trained, force_full, .. } = route else { panic!("E has no successor") };
        assert!(!force_full, "D used its anchor, so E is not forced into a full upload");
        assert_eq!(trained.deliver(false).await.unwrap().1.mode, crate::cache::ModelUploadMode::Delta);
        assert!(!f.delta_declared("A") && !f.delta_declared("B"));
        assert!(f.delta_declared("D") && f.delta_declared("E"));
        let completed: Vec<String> = f.server.requests().into_iter().filter(|r| r.path.ends_with("/complete"))
            .map(|r| r.path.rsplit('/').nth(1).unwrap().to_owned()).collect();
        assert_eq!(completed, ["A", "D"]);
        assert_eq!(f.server.calls("/fail").len(), 1);
    }

    #[tokio::test]
    async fn a_learning_round_takes_the_background_slot_only_after_the_self_play_delivery() {
        let f = fixture(Default::default()).await;
        let (_, next) = weights_pair(15);
        let mut pipeline = LearnerPipeline::new();
        let mut actor: Finalizer<()> = Finalizer::new("actor");
        // Self-play shard X is still being uploaded when learning round L, with a successor, has trained.
        let (release, gate) = tokio::sync::oneshot::channel::<()>();
        actor.submit("X".into(), async move {
            gate.await.ok();
            Ok(())
        })
        .unwrap();
        let x = actor.active();
        let watch_slot = async {
            tokio::time::sleep(Duration::from_millis(300)).await;
            assert_eq!(x.get().as_deref(), Some("X"), "X is still being delivered");
            assert!(f.server.calls("/L/uploads").is_empty() && f.server.calls("/L/complete").is_empty(), "L waits for X");
            release.send(()).unwrap();
        };
        let route = pipeline.route(&f.hub, f.staged("L", 10, &next, None, Some("C")), false, f.uploader.clone(), f.record("L"), &mut actor, &f.stop);
        let (route, ()) = tokio::join!(route, watch_slot);
        assert!(matches!(route.unwrap(), LearnRoute::Background));
        assert!(!actor.is_busy(), "X was settled before L took the slot");
        assert_eq!(pipeline.take_child().map(|c| c.id().to_owned()).as_deref(), Some("C"));
        pipeline.settle(&f.hub, &AnyDriver::RustRollout(rollout()), &f.stop).await.unwrap();
        assert_eq!(f.server.calls("/L/complete").len(), 1);

        // A self-play failure that would stop a foreground task still stops the worker.
        actor.submit("Y".into(), async { Err(anyhow!("device_self_check_failed v difference=1")) }).unwrap();
        let err = pipeline.route(&f.hub, f.staged("M", 20, &next, None, Some("N")), false, f.uploader.clone(), f.record("M"), &mut actor, &f.stop).await.err().expect("fatal");
        assert!(format!("{err:#}").contains("Background delivery of Y failed"), "{err:#}");
        assert!(!pipeline.slot.is_busy() && f.server.calls("/M/uploads").is_empty());
    }

    #[tokio::test]
    async fn a_background_delivery_prunes_the_cache_when_it_retires_its_lease() {
        let f = fixture(Default::default()).await;
        let (_, next) = weights_pair(17);
        let old = f.dir.path().join("cache/shared_blobs/ab").join("ab".repeat(32));
        std::fs::create_dir_all(old.parent().unwrap()).unwrap();
        let blob = std::fs::File::create(&old).unwrap();
        blob.set_len(crate::cache::CACHE_MAX_BYTES + 1).unwrap();
        blob.set_modified(std::time::SystemTime::now() - Duration::from_secs(3600)).unwrap();
        drop(blob);
        let StagedLearn { held, trained, .. } = f.staged("A", 10, &next, None, None);
        let record = f.record("A");
        deliver_in_background(f.hub.clone(), held, trained.deliver(false), f.uploader.clone(), record).await.unwrap();
        assert_eq!(f.server.calls("/A/complete").len(), 1);
        assert!(!f.dir.path().join("leases/A").exists());
        assert!(!old.exists(), "the cache is back under its limit once the background delivery retired its lease");
    }

    #[tokio::test]
    async fn returning_the_next_round_on_exit_gives_way_to_a_second_ctrl_c() {
        let f = fixture(Default::default()).await;
        let (_, next) = weights_pair(13);
        let mut pipeline = LearnerPipeline::new();
        // A has trained and holds its successor; the client is stopping, and the Hub answers /fail with 503.
        let staged = f.staged("A", 10, &next, None, Some("stuck"));
        f.shutdown.send_replace(true);
        let abort = f.abort.clone();
        tokio::spawn(async move {
            tokio::time::sleep(Duration::from_millis(150)).await;
            abort.send_replace(true);
        });
        let begun = std::time::Instant::now();
        let err = tokio::time::timeout(
            Duration::from_secs(10),
            pipeline.route(&f.hub, staged, true, f.uploader.clone(), f.record("A"), &mut Finalizer::new("actor"), &f.stop),
        )
        .await
        .expect("returning the successor must not outlast a second Ctrl+C")
        .err()
        .expect("aborted");
        assert!(err.to_string().contains("second Ctrl+C"), "{err}");
        assert!(begun.elapsed() < Duration::from_secs(5));
        assert!(!f.server.calls("/stuck/fail").is_empty());
    }

    #[tokio::test]
    async fn a_failed_background_round_stops_the_rounds_after_it() {
        let refuse = Arc::new(Mutex::new(vec!["A".to_string()]));
        let f = fixture(refuse.clone()).await;
        let (_, next) = weights_pair(5);
        let mut pipeline = LearnerPipeline::new();
        pipeline.route(&f.hub, f.staged("A", 10, &next, None, Some("B")), false, f.uploader.clone(), f.record("A"), &mut Finalizer::new("actor"), &f.stop).await.unwrap();
        let child = pipeline.take_child().unwrap();
        let mut failed = pipeline.failure().unwrap();
        tokio::time::timeout(Duration::from_secs(10), failed.wait_for(|f| *f)).await.unwrap().unwrap();
        assert_eq!(f.server.calls("/A/fail").len(), 1, "the refused round is reported failed");
        assert!(!f.dir.path().join("leases/A").exists());

        // B trained anyway (its abort raced the failure) and was granted C: both are given back.
        let mut staged = f.staged("B", 11, &next, None, Some("C"));
        staged.held = child;
        match pipeline.route(&f.hub, staged, false, f.uploader.clone(), f.record("B"), &mut Finalizer::new("actor"), &f.stop).await.unwrap() {
            LearnRoute::PredecessorFailed(e) => assert!(format!("{e:#}").contains("previous round A"), "{e:#}"),
            _ => panic!("B cannot be committed after A"),
        }
        assert_eq!(f.server.calls("/C/fail").len(), 1);
        assert!(f.server.calls("/B/uploads").is_empty() && f.server.calls("/B/complete").is_empty());

        // A failure noticed before the next lease request drops the session that ran ahead of the Hub.
        let driver = AnyDriver::RustRollout(rollout());
        if let AnyDriver::RustRollout(d) = &driver {
            d.sessions.lock().await.insert("r1".into(), tengen_protocol::LiveSession {
                run_id: "r1".into(), session_id: "sess".into(), round: 12, epoch: 3,
            });
        }
        refuse.lock().unwrap().push("E".into());
        pipeline.route(&f.hub, f.staged("E", 20, &next, None, Some("F")), false, f.uploader.clone(), f.record("E"), &mut Finalizer::new("actor"), &f.stop).await.unwrap();
        pipeline.settle(&f.hub, &driver, &f.stop).await.unwrap();
        assert!(driver.live_sessions().await.is_empty());
        assert_eq!(f.server.calls("/F/fail").len(), 1, "the held next round is given back");
        assert!(pipeline.child.is_none() && pipeline.failure().is_none());
    }

    #[tokio::test]
    async fn a_successor_is_not_used_when_the_client_stops() {
        let f = fixture(Default::default()).await;
        let (_, next) = weights_pair(9);
        let mut pipeline = LearnerPipeline::new();
        let route = pipeline.route(&f.hub, f.staged("A", 10, &next, None, Some("B")), true, f.uploader.clone(), f.record("A"), &mut Finalizer::new("actor"), &f.stop).await.unwrap();
        assert!(matches!(route, LearnRoute::Foreground { force_full: false, .. }));
        assert_eq!(f.server.calls("/B/fail").len(), 1);
        assert!(pipeline.take_child().is_none());
    }

    #[tokio::test]
    async fn a_second_ctrl_c_stops_waiting_for_a_stuck_background_round() {
        let f = fixture(Default::default()).await;
        let (_, next) = weights_pair(11);
        let mut pipeline = LearnerPipeline::new();
        // The Hub answers stuck's /complete with 503 forever: the delivery keeps retrying.
        pipeline.route(&f.hub, f.staged("stuck", 10, &next, None, Some("B")), false, f.uploader.clone(), f.record("stuck"), &mut Finalizer::new("actor"), &f.stop).await.unwrap();
        let mut staged = f.staged("B", 11, &next, None, None);
        staged.held = pipeline.take_child().unwrap();
        let abort = f.abort.clone();
        tokio::spawn(async move {
            tokio::time::sleep(Duration::from_millis(300)).await;
            abort.send_replace(true);
        });
        let begun = std::time::Instant::now();
        let err = tokio::time::timeout(
            Duration::from_secs(10),
            pipeline.route(&f.hub, staged, false, f.uploader.clone(), f.record("B"), &mut Finalizer::new("actor"), &f.stop),
        )
        .await
        .expect("route must not wait for the stuck delivery")
        .err()
        .expect("aborted");
        assert!(err.to_string().contains("second Ctrl+C"), "{err}");
        assert!(begun.elapsed() < Duration::from_secs(5));
        assert!(pipeline.failure().is_none(), "the stuck delivery was aborted");
        assert!(!f.server.calls("/stuck/complete").is_empty());
        assert!(f.server.calls("/B/complete").is_empty());
    }

    #[test]
    fn only_errors_that_stop_a_foreground_task_stop_the_worker_from_the_background() {
        assert!(actor_delivery_result(None).is_ok());
        assert!(actor_delivery_result(Some(("B".into(), Ok(())))).is_ok());
        assert!(actor_delivery_result(Some(("B".into(), Err(anyhow!("Object store refused upload (HTTP 400)"))))).is_ok());
        let device = actor_delivery_result(Some(("B".into(), Err(anyhow!("device_self_check_failed v difference=1"))))).unwrap_err();
        assert!(format!("{device:#}").contains("Background delivery of B failed"), "{device:#}");
        let auth = anyhow::Error::msg(reqwest::StatusCode::UNAUTHORIZED).context("Hub HTTP 401");
        assert!(actor_delivery_result(Some(("B".into(), Err(auth)))).is_err());
        assert!(actor_delivery_result(Some(("B".into(), Err(anyhow!("verifier_self_test_failed x"))))).is_err());
    }

    #[tokio::test]
    async fn exit_flush_is_bounded_and_aborts_on_failure() {
        let (_tx, mut force_abort) = watch::channel(false);
        let mut learner: Finalizer<ActorUpload> = Finalizer::new("learner");
        let mut actor: Finalizer<()> = Finalizer::new("actor");
        learner.submit("L".into(), std::future::pending()).unwrap();
        actor.submit("A".into(), async { Ok(()) }).unwrap();
        let begun = std::time::Instant::now();
        flush_finalizers(&mut learner, &mut actor, false, &mut force_abort, Duration::from_millis(200)).await;
        assert!(begun.elapsed() >= Duration::from_millis(200) && begun.elapsed() < Duration::from_secs(5));
        assert!(!learner.is_busy() && !actor.is_busy());
        learner.submit("L2".into(), std::future::pending()).unwrap();
        let begun = std::time::Instant::now();
        flush_finalizers(&mut learner, &mut actor, true, &mut force_abort, Duration::from_secs(600)).await;
        assert!(begun.elapsed() < Duration::from_secs(1), "a failed loop does not wait");
        assert!(!learner.is_busy());
    }

    fn rollout() -> crate::driver::RustRolloutDriver {
        crate::driver::RustRolloutDriver { sessions: Default::default(), node_id: "node_1".into(), resume_uploader: Default::default() }
    }
}
