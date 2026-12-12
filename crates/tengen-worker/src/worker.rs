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
use crate::cache::RegisteredModel;
use crate::driver::{AnyDriver, PlayedBatch, RuntimeDriver, SelfPlayStage, TrainedRound};
use crate::engines::EnginePaths;
use crate::pipeline::{
    deliver, post_fail, post_publish, wait_true, ActiveLease, Delivered, Finalizer, HeldLease, HubCtx, LeaseClock,
    Stop, SHUTDOWN_FLUSH_TIMEOUT,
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
    learner: &mut Finalizer<()>,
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
        for (lease_id, result) in [learner.settle().await, actor.settle().await]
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

/// The learner's overlap: a committed round's actor model is uploaded and published in the background while the
/// node runs whatever comes next. One publish runs at a time, and a learning round is declared only after it.
struct LearnerPipeline {
    slot: Finalizer<()>,
    /// The run and epoch of the round being published: a failed publish ends their work only.
    publishing: Option<(String, i64)>,
}

/// How a trained round ended.
enum LearnEnd {
    /// Committed, with its actor model publishing in the background, which also retires the lease.
    Deferred(Option<TaskLeaseResponse>),
    /// Delivered here, model included.
    Done(TaskEnd),
}

/// The session goes on after this round (not its last round, not a handover), so its actor model may be published
/// after `/complete`. The Hub applies the same rule.
fn session_continues(lease: &TaskLease) -> bool {
    matches!(&lease.payload, TaskPayload::LearnRound { run, target_round, release_session: false, .. }
        if run.target_rounds <= 0 || *target_round < run.target_rounds)
}

fn continues_run(lease: &TaskLease, run_id: &str, epoch: i64) -> bool {
    matches!(&lease.payload, TaskPayload::LearnRound { run, .. } if run.id == run_id && run.epoch == epoch)
}

impl LearnerPipeline {
    fn new() -> Self {
        Self { slot: Finalizer::new("learner"), publishing: None }
    }

    /// Turns true when the publish in flight fails, for a learning lease that continues its run and epoch. Stopping
    /// that lease's Python call stops the executor, and with it every session it holds; the Hub rolls them back.
    fn failure_for(&self, lease: &TaskLease) -> Option<watch::Receiver<bool>> {
        let (run_id, epoch) = self.publishing.as_ref().filter(|_| self.slot.is_busy())?;
        continues_run(lease, run_id, *epoch).then(|| self.slot.failure())
    }

    /// True when an in-flight deferred publish belongs to a `run_id` missing from `live`.
    /// Settling that publish first ensures its staged resume is committed into `ResumeUploader`
    /// before `has_pending_for_missing_session` decides whether to flush prior to `/tasks/lease`.
    fn is_publishing_missing_session(&self, live: &[tengen_protocol::LiveSession]) -> bool {
        let Some((run_id, _epoch)) = self.publishing.as_ref().filter(|_| self.slot.is_busy()) else {
            return false;
        };
        !live.iter().any(|s| s.run_id == *run_id)
    }

    /// Act on a settled publish: a failed one drops the session of its run and epoch. The failure is returned when
    /// `lease` continues that run and epoch, so that it is not committed.
    async fn settled(
        &mut self,
        driver: &AnyDriver,
        settled: Option<(String, Result<()>)>,
        lease: Option<&TaskLease>,
    ) -> Result<Option<anyhow::Error>> {
        let Some((lease_id, result)) = settled else { return Ok(None) };
        let publishing = self.publishing.take();
        let (Err(e), Some((run_id, epoch))) = (result, publishing) else { return Ok(None) };
        if connection::fatal_hub_error(&e) {
            return Err(e);
        }
        tracing::error!(%lease_id, error = %e, "Publishing a learning round failed; discarding its session");
        driver.discard_learning_session_by_id(&run_id, Some(epoch)).await;
        let depends = lease.is_some_and(|l| continues_run(l, &run_id, epoch));
        // A fresh error: the Hub's refusal (409) must not make the worker loop drop this lease without `/fail`.
        Ok(depends.then(|| anyhow!("Publishing the previous round {lease_id} failed: {e:#}")))
    }

    /// Settle a publish that ended (with `wait`, wait for it): before the node asks for work or updates itself.
    async fn settle(&mut self, driver: &AnyDriver, wait: bool, stop: &Stop) -> Result<()> {
        let settled = if wait { self.slot.settle_or_abort(stop).await? } else { self.slot.settle_finished().await };
        self.settled(driver, settled, None).await.map(drop)
    }

    /// Deliver a trained round: pack its actor model, wait for the previous publish, declare the model, then
    /// `/complete`. With `defer`, the round is committed first and its model uploaded and published in the
    /// background; otherwise, when the client is stopping by then, or when the Hub does not defer it, the model is
    /// uploaded before `/complete`. A publish already running when the client stops finishes in the exit flush.
    #[allow(clippy::too_many_arguments)]
    async fn deliver(
        &mut self,
        driver: &AnyDriver,
        staged: StagedLearn,
        defer: bool,
        next: Option<&TaskLeaseRequest>,
        finalizing: &ActiveLease,
        shutdown: &watch::Receiver<bool>,
        force_abort: &mut watch::Receiver<bool>,
        record: TaskRecord,
        stop: &Stop,
    ) -> Result<LearnEnd> {
        let StagedLearn { mut held, trained } = staged;
        crate::telemetry::delivery();
        let mut packed = match trained.pack().await {
            Ok(packed) => packed,
            Err(e) => return Ok(LearnEnd::Done(TaskEnd::Failed(e))),
        };
        let hub = packed.hub().clone();
        // The previous round's publish is this round's `wait_predecessor`. Only a running publish adds the field.
        let publishing = self.slot.active().get().is_some();
        let waiting = std::time::Instant::now();
        let settled = self.slot.settle_or_abort(stop).await?;
        if publishing {
            crate::telemetry::add("wait_predecessor", waiting.elapsed().as_secs_f64());
        }
        if let Some(e) = self.settled(driver, settled, Some(&held.lease)).await? {
            return Ok(LearnEnd::Done(TaskEnd::Failed(e)));
        }
        let mut delivered = complete_here(&hub, driver, &mut held, async {
            let model = packed.declare().await?;
            // Decided as the first `/complete` goes out: a client stopping by then uploads first, so that it leaves
            // no committed round behind without publishing it.
            let deferred = defer && !*shutdown.borrow();
            if !deferred {
                model.upload(&hub.client, &hub.hub_url, &hub.api_token).await?;
            }
            Ok((packed.report(deferred), (model, deferred)))
        }, next, Some(finalizing), shutdown, force_abort).await;
        if matches!(&delivered, Ok(Delivered::Failed(e)) if connection::refused_with(e, "deferral_not_allowed")) {
            tracing::info!(lease_id = %held.id(), "The Hub publishes this round with its commit; uploading the actor model first");
            delivered = complete_here(&hub, driver, &mut held, async {
                let model = packed.declare().await?;
                model.upload(&hub.client, &hub.hub_url, &hub.api_token).await?;
                Ok((packed.report(false), (model, false)))
            }, next, Some(finalizing), shutdown, force_abort).await;
        }
        Ok(match delivered {
            Ok(Delivered::Completed { next, extra: (model, true) }) => {
                let TaskPayload::LearnRound { run, .. } = &held.lease.payload else { unreachable!("a learning lease") };
                self.publishing = Some((run.id.clone(), run.epoch));
                let lease_id = held.id().to_owned();
                drop(held);
                let job = publish_in_background(hub, model, driver.resume_uploader().clone(), record);
                self.slot.submit(lease_id, job)?;
                LearnEnd::Deferred(next.map(|next| *next))
            }
            Ok(delivered) => LearnEnd::Done(delivered.into()),
            Err(e) => LearnEnd::Done(TaskEnd::Failed(e)),
        })
    }
}

/// Upload a deferred round's actor model and publish it, then upload the resume staged for it and retire the lease.
/// The background timings (`upload`, `upload_regrant`) go with `/publish`.
async fn publish_in_background(
    hub: HubCtx,
    model: RegisteredModel,
    uploader: ResumeUploader,
    record: TaskRecord,
) -> Result<()> {
    let times = crate::telemetry::new(None);
    let outcome = crate::telemetry::TASK
        .scope(times.clone(), async {
            if !model.upload(&hub.client, &hub.hub_url, &hub.api_token).await? {
                tracing::info!(lease_id = %record.lease_id, "The actor model was already published");
                return Ok(());
            }
            let t = crate::telemetry::snapshot(&times);
            let (upload, regrant) = (t["upload"].as_f64().unwrap_or(0.0), t["upload_regrant"].as_f64().unwrap_or(0.0));
            let timings = serde_json::json!({"upload": upload, "upload_regrant": regrant, "background": upload + regrant});
            post_publish(&hub, &record.lease_id, timings).await
        })
        .await;
    match &outcome {
        Ok(()) => uploader.commit_staged(&record.lease_id).await,
        Err(_) => uploader.discard_staged(&record.lease_id).await,
    }
    let error = outcome.as_ref().err().map(|e| format!("Publishing the actor model failed: {e}"));
    record.finish(if error.is_none() { "completed" } else { "failed" }, error).await;
    outcome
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
    if let Some(dir) = opts.cache_dir.as_ref() {
        cfg.cache_dir = dir.clone();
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
    let p2p_node = crate::p2p::P2pNode::start(cfg.cache_dir.clone(), opts.p2p.clone()).await;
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
                caps.supported_games = crate::native::GAMES.iter().map(|&g| g.to_owned()).collect();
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
    let (capabilities, gpu_uuid, python) = describe();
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
    let next_probe = Instant::now()+Duration::from_secs(600);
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
    let next_peer_refresh = Instant::now() + Duration::from_secs(900);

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
        anyhow::ensure!(
            !(actor_only || opts.driver_kind == "native")
                || opts.games.iter().all(|s| crate::native::supports_game(s)),
            "Native actor supports {}",
            crate::native::GAMES.join(", ")
        );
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

    let (shutdown_rx, force_abort_rx, signal_task) = spawn_shutdown_signals();

    let request = TaskLeaseRequest {
        exclude_runs: vec![],
        node_id: node_id.clone(),
        roles,
        games: games_filter,
        run_id: opts.run_id.clone(),
        driver: driver.driver_name().to_owned(),
        live_sessions: vec![],
        finalizing_lease_id: None,
        departing: false,
    };
    let idle_ladder_has_backend = (python && checkout.is_some())
        || opts.driver_kind == "native"
        || (opts.driver_kind == "auto"
            && (opts.idle_ladder_gpu_workers == 0
                || device.eq_ignore_ascii_case("cpu")
                || crate::ladder_native::probe_native_cuda_index(device)
                    .ok()
                    .flatten()
                    .is_some()));
    let idle_ladder = if !opts.no_idle_ladder
        && !opts.once
        && !opts.once_if_available
        && idle_ladder_has_backend
        && request.roles.contains(&WorkerRole::Evaluator)
        && request.games.iter().any(|g| g == "xiangqi")
    {
        match crate::ladder::IdleLadderRunner::new(crate::ladder::IdleLadderOptions {
            python_bin: opts.python_bin,
            engine_dir: checkout.as_deref(),
            config_path: opts.config_path,
            cache_dir: &cfg.cache_dir,
            work_dir: &cfg.work_dir,
            driver_kind: opts.driver_kind,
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

    run_worker_loop(
        &client,
        &mut cfg,
        &opts,
        &node_id,
        &driver,
        request,
        &requested,
        capabilities,
        gpu_uuid,
        describe,
        p2p_node.as_deref(),
        idle_ladder,
        next_probe,
        next_peer_refresh,
        shutdown_rx,
        force_abort_rx,
        Some(signal_task),
    )
    .await
}

async fn has_unsaved_live_session(driver: &AnyDriver) -> bool {
    driver
        .live_sessions()
        .await
        .iter()
        .any(|s| !driver.is_session_saved(&s.run_id, s.epoch, s.round))
}

#[allow(clippy::too_many_arguments)]
async fn run_worker_loop<F>(
    client: &Client,
    cfg: &mut WorkerConfig,
    opts: &JoinOptions<'_>,
    node_id: &str,
    driver: &AnyDriver,
    mut request: TaskLeaseRequest,
    requested: &[WorkerRole],
    mut capabilities: tengen_protocol::NodeCapabilities,
    mut gpu_uuid: Option<String>,
    describe: F,
    p2p_node: Option<&crate::p2p::P2pNode>,
    mut idle_ladder: Option<crate::ladder::IdleLadderRunner>,
    mut next_probe: Instant,
    mut next_peer_refresh: Instant,
    mut shutdown_rx: watch::Receiver<bool>,
    mut force_abort_rx: watch::Receiver<bool>,
    signal_task: Option<tokio::task::JoinHandle<()>>,
) -> Result<()>
where
    F: Fn() -> (tengen_protocol::NodeCapabilities, Option<String>, bool),
{
    let mut supplied: Option<TaskLeaseResponse> = None;
    // Background work: the publish of the last learning round committed with a deferred actor model, and one
    // self-play shard whose self-check and upload run while the GPU plays the next lease.
    let mut learner = LearnerPipeline::new();
    let mut actor: Finalizer<()> = Finalizer::new("actor");
    let stop = Stop::new(shutdown_rx.clone(), force_abort_rx.clone());
    let mut departing = false;
    let mut last_wait = None;
    let mut previous_end: Option<Instant> = None;
    let mut shutdown_sessions_to_release: Vec<tengen_protocol::LiveSession> = Vec::new();
    let loop_result: Result<()> = async {
        loop {
            if *force_abort_rx.borrow() {
                if let Some(il) = &mut idle_ladder {
                    il.stop_and_drain(&mut force_abort_rx).await;
                }
                break;
            }
            if *shutdown_rx.borrow() {
                if let Some(il) = &mut idle_ladder {
                    il.stop_and_drain(&mut force_abort_rx).await;
                }
                // Wait for any deferred publish (which may promote a staged resume) and flush background resume uploads
                // for up to 30s before deciding whether an unarchived session still requires a handover round.
                let settle_stop = if departing || has_unsaved_live_session(driver).await {
                    Stop::new(force_abort_rx.clone(), force_abort_rx.clone())
                } else {
                    stop.clone()
                };
                learner.settle(driver, true, &settle_stop).await?;
                if driver.has_pending_uploads() {
                    let flush_deadline = tokio::time::sleep(SHUTDOWN_FLUSH_TIMEOUT);
                    tokio::pin!(flush_deadline);
                    let aborted = tokio::select! {
                        _ = driver.flush_pending_uploads() => false,
                        _ = &mut flush_deadline => {
                            tracing::warn!(
                                timeout_secs = SHUTDOWN_FLUSH_TIMEOUT.as_secs(),
                                "Timed out waiting for background resume uploads while checking departure state"
                            );
                            false
                        }
                        _ = wait_true(&mut force_abort_rx) => {
                            tracing::warn!("Aborting background resume uploads on second Ctrl+C");
                            driver.abort_pending_uploads().await;
                            true
                        }
                    };
                    if aborted {
                        break;
                    }
                }
                if *force_abort_rx.borrow() {
                    break;
                }
                if !has_unsaved_live_session(driver).await {
                    if let Some(lease) = supplied.take().and_then(|r| r.lease) {
                        report_fail(
                            client,
                            cfg,
                            node_id,
                            &lease.lease_id,
                            "Client stopped before starting the next task",
                            None,
                            Some(&stop),
                        )
                        .await?;
                    }
                    break;
                }
                if !departing {
                    departing = true;
                    request.departing = true;
                    tracing::info!(
                        "正在交接学习会话：训完下一轮并上传存档后退出；再按一次 Ctrl+C 立即退出，训练线会回退到上一次存档。"
                    );
                }
                let keep_supplied = matches!(
                    supplied.as_ref().and_then(|r| r.lease.as_ref()).map(|l| &l.payload),
                    Some(TaskPayload::LearnRound { release_session: true, .. })
                );
                if !keep_supplied {
                    if let Some(lease) = supplied.take().and_then(|r| r.lease) {
                        report_fail(
                            client,
                            cfg,
                            node_id,
                            &lease.lease_id,
                            "Client entering departure handover before starting chained task",
                            None,
                            Some(&stop),
                        )
                        .await?;
                    }
                }
            }
            let active_stop = if departing {
                Stop::new(force_abort_rx.clone(), force_abort_rx.clone())
            } else {
                stop.clone()
            };
            actor_delivery_result(actor.settle_finished().await)?;
            let waiting = supplied.as_ref().is_none_or(|next| next.lease.is_none());
            if !departing && !*shutdown_rx.borrow() && opts.managed && waiting && crate::managed::due() {
                // An update waits for deliveries in flight.
                actor_delivery_result(actor.settle_or_abort(&active_stop).await?)?;
                learner.settle(driver, true, &active_stop).await?;
            }
            if !departing
                && !*shutdown_rx.borrow()
                && opts.managed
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
            if !departing && !*shutdown_rx.borrow() && Instant::now() >= next_probe {
                let (current, uuid, _) = describe();
                gpu_uuid = uuid;
                if capabilities != current {
                    let r = register_node(client, cfg, requested, current.clone()).await?;
                    if let Some(p2p) = p2p_node {
                        p2p.update_hub_peers(&r.peers);
                    }
                    capabilities = current;
                }
                next_probe = Instant::now() + Duration::from_secs(600);
            }
            if !departing && Instant::now() >= next_peer_refresh {
                if let Some(p2p) = p2p_node {
                    refresh_account_peers(client, cfg, node_id, p2p).await;
                }
                next_peer_refresh = Instant::now() + Duration::from_secs(900);
            }
            let chained = supplied.is_some();
            let response = if let Some(r) = supplied.take() {
                r
            } else {
                // A publish that failed meanwhile drops its session before the Hub is told which sessions live.
                learner.settle(driver, false, &active_stop).await?;
                let mut current_live = driver.live_sessions().await;
                if learner.is_publishing_missing_session(&current_live) {
                    tracing::info!(
                        "Settling in-flight deferred publish for dropped session before checking pending resume uploads"
                    );
                    learner.settle(driver, true, &active_stop).await?;
                    if *force_abort_rx.borrow() {
                        break;
                    }
                    if *shutdown_rx.borrow() && !departing {
                        continue;
                    }
                    current_live = driver.live_sessions().await;
                }
                if driver.has_pending_for_missing_session(&current_live) {
                    tracing::info!(
                        "Flushing pending background resume upload for dropped session before polling next lease"
                    );
                    let flush_deadline = tokio::time::sleep(SHUTDOWN_FLUSH_TIMEOUT);
                    tokio::pin!(flush_deadline);
                    enum FlushOutcome {
                        Continue,
                        ReenterLoop,
                        Break,
                    }
                    let outcome = tokio::select! {
                        _ = driver.flush_pending_uploads() => FlushOutcome::Continue,
                        _ = &mut flush_deadline => {
                            tracing::warn!(
                                timeout_secs = SHUTDOWN_FLUSH_TIMEOUT.as_secs(),
                                "Timed out waiting for dropped-session resume upload before polling next lease"
                            );
                            FlushOutcome::Continue
                        }
                        _ = wait_true(&mut shutdown_rx), if !departing => FlushOutcome::ReenterLoop,
                        _ = wait_true(&mut force_abort_rx) => {
                            driver.abort_pending_uploads().await;
                            FlushOutcome::Break
                        }
                    };
                    match outcome {
                        FlushOutcome::Continue => {}
                        FlushOutcome::ReenterLoop => continue,
                        FlushOutcome::Break => break,
                    }
                }
                let url = format!("{}/api/v1/tasks/lease", cfg.hub_url);
                let finalizing = actor.active();
                let poll = connection::retry(|| async {
                    let mut live = request.clone();
                    live.live_sessions = driver.live_sessions().await;
                    live.finalizing_lease_id = finalizing.get();
                    connection::json_once(client.post(&url).bearer_auth(&cfg.api_token).json(&live)).await
                });
                if departing {
                    tokio::select! {
                        res = poll => res?,
                        _ = wait_true(&mut force_abort_rx) => break,
                    }
                } else {
                    tokio::select! {
                        res = poll => res?,
                        _ = wait_true(&mut shutdown_rx) => continue,
                    }
                }
            };
            if !response.discard_sessions.is_empty() {
                for run_id in &response.discard_sessions {
                    tracing::info!(run_id = %run_id, "Releasing superseded resident learning session");
                    driver.discard_learning_session_by_id(run_id, None).await;
                    shutdown_sessions_to_release.retain(|s| s.run_id != *run_id);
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
                    !departing
                        && !*shutdown_rx.borrow()
                        && matches!(reason, "enough_workers" | "waiting_for_work" | "no_active_runs")
                        && !driver.has_pending_uploads()
                        && driver.live_sessions().await.is_empty();
                if let Some(il) = &mut idle_ladder {
                    if can_fill_ladder {
                        // The ladder takes the GPU and CPUs; the last self-play delivery finishes first.
                        actor_delivery_result(actor.settle_or_abort(&active_stop).await?)?;
                        if let Err(e) = il.ensure_running() {
                            tracing::warn!(error = %e, "Failed to start idle public-ladder runner");
                        }
                    } else {
                        il.stop_and_drain(&mut force_abort_rx).await;
                    }
                }
                if departing {
                    tokio::select! {
                        _ = tokio::time::sleep(connection::idle_wait(response.retry_after_sec)) => {},
                        _ = wait_true(&mut force_abort_rx) => break,
                    }
                } else {
                    tokio::select! {
                        _ = tokio::time::sleep(connection::idle_wait(response.retry_after_sec)) => {},
                        _ = wait_true(&mut shutdown_rx) => continue,
                    }
                }
                continue;
            };
            last_wait = None;
            if let Some(il) = &mut idle_ladder {
                if il.stop_and_drain(&mut force_abort_rx).await {
                    previous_end = Some(Instant::now());
                }
            }
            if *force_abort_rx.borrow() {
                break;
            }
            if *shutdown_rx.borrow()
                && !matches!(lease.payload, TaskPayload::LearnRound { release_session: true, .. })
            {
                report_fail(
                    client,
                    cfg,
                    node_id,
                    &lease.lease_id,
                    "Client stopped before starting the task",
                    None,
                    Some(&active_stop),
                )
                .await?;
                continue;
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
                || departing
                || *shutdown_rx.borrow()
                || matches!(lease.payload, tengen_protocol::TaskPayload::LearnRound { release_session: true, .. })
                || (opts.managed && crate::managed::due() && !driver.has_pending_uploads());
            let next = if skip_next { None } else { Some(&request) };
            let hub = HubCtx::new(client, cfg, node_id);
            let record = TaskRecord::new(&lease, &metrics, cfg);
            let finalizing = actor.active();
            let result = if already_excluded {
                Ok(TaskEnd::UnsupportedNetwork("Run previously excluded by this client".into()))
            } else {
                crate::telemetry::TASK.scope(metrics.clone(),run_leased_task(
                    client,
                    cfg,
                    node_id,
                    driver,
                    &lease,
                    shutdown_rx.clone(),
                    force_abort_rx.clone(),
                    next,
                    None,
                    RunOptions {
                        finalizing: Some(&finalizing),
                        predecessor_failed: learner.failure_for(&lease),
                        stage_selfplay: true,
                    },
                )).await
            };
            // A learning round is committed here and, while its session goes on, its actor model published in the
            // background; a native shard is checked and uploaded while the GPU plays on. Both wait for the
            // background work of their kind first.
            let result = match result {
                Ok(TaskEnd::Trained(staged)) => {
                    let defer = next.is_some() && session_continues(&lease);
                    let delivered = crate::telemetry::TASK.scope(
                        metrics.clone(),
                        learner.deliver(driver, *staged, defer, next, &finalizing, &shutdown_rx, &mut force_abort_rx, record.clone(), &active_stop),
                    );
                    match delivered.await? {
                        LearnEnd::Deferred(next) => {
                            supplied = next;
                            None
                        }
                        LearnEnd::Done(end) => Some(Ok(end)),
                    }
                }
                Ok(TaskEnd::Played(staged)) => {
                    let StagedPlay { held, played } = *staged;
                    let previous = actor.settle_or_abort(&active_stop).await;
                    if let Err(e) = previous.and_then(actor_delivery_result) {
                        release_held(&hub, held, "The previous self-play delivery did not finish", &active_stop).await?;
                        return Err(e);
                    }
                    if *shutdown_rx.borrow() {
                        Some(crate::telemetry::TASK.scope(metrics.clone(), deliver_in_foreground(
                            &hub, driver, held, played.deliver(), None, None, &shutdown_rx, &mut force_abort_rx,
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
                            shutdown_sessions_to_release.retain(|s| s.run_id != run.id);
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
                    report_fail(client, cfg, node_id, &lease.lease_id, "unsupported_network", Some(times), Some(&active_stop)).await?;
                    if already_excluded {
                        if one { break; }
                        if departing {
                            tokio::select! {
                                _ = tokio::time::sleep(connection::idle_wait(response.retry_after_sec)) => {},
                                _ = wait_true(&mut force_abort_rx) => break,
                            }
                        } else {
                            tokio::select! {
                                _ = tokio::time::sleep(connection::idle_wait(response.retry_after_sec)) => {},
                                _ = wait_true(&mut shutdown_rx) => continue,
                            }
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
                    report_fail(client, cfg, node_id, &lease.lease_id, &msg, Some(times), Some(&active_stop)).await?;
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
    // Deliveries commit staged resumes, so they finish before the resume uploads are flushed.
    flush_finalizers(&mut learner.slot, &mut actor, loop_result.is_err(), &mut force_abort_rx, SHUTDOWN_FLUSH_TIMEOUT).await;
    finish_pending_uploads(
        driver,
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
        release_hub_sessions(client, cfg, node_id, &remaining_sessions).await;
    }
    if let Some(signal_task) = signal_task {
        signal_task.abort();
    }
    loop_result
}

pub(crate) enum TaskEnd {
    Completed(Option<TaskLeaseResponse>),
    /// A trained learning round, still to be delivered.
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
}

pub(crate) struct StagedPlay {
    pub held: HeldLease,
    pub played: PlayedBatch,
}

#[derive(Default)]
pub(crate) struct RunOptions<'a> {
    /// The self-play lease delivered in the background, sent as `finalizing_lease_id` with `next`.
    pub finalizing: Option<&'a ActiveLease>,
    /// Fails the task once the publish of the round before it has failed.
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
    let mut held = HeldLease::hold(&hub, lease.clone(), LeaseClock::for_lease(lease)?);
    // Overlap only when the loop goes on to another lease.
    let pipelined = next.is_some() && !*shutdown.borrow() && import_files.is_none();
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
                .train_learn(work_dir, client, &cfg.hub_url, &cfg.api_token, cache_dir, lease, &progress)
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
    let preserve_on_first_shutdown = matches!(lease.payload, TaskPayload::LearnRound { .. })
        || has_unsaved_live_session(driver).await;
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
        _ = shutdown.changed(), if !preserve_on_first_shutdown => {
            Err(TaskEnd::Failed(anyhow!("Client stopped while executing task")))
        }
        _ = wait_true(&mut force_abort) => {
            Err(TaskEnd::Failed(anyhow!("Aborted on second Ctrl+C while executing task")))
        }
        _ = predecessor => Err(TaskEnd::Failed(anyhow!("Publishing the previous learning round failed"))),
    };
    match executed {
        Ok(Executed::Trained(trained)) => Ok(TaskEnd::Trained(Box::new(StagedLearn { held, trained }))),
        Ok(Executed::Played(played)) => Ok(TaskEnd::Played(Box::new(StagedPlay { held, played }))),
        Ok(Executed::Report(report)) => {
            deliver_in_foreground(&hub, driver, held, async { Ok(report) }, next, opts.finalizing, &shutdown, &mut force_abort).await
        }
        Err(end) => Ok(end),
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
    let prepare = async { prepare.await.map(|report| (report, ())) };
    complete_here(hub, driver, &mut held, prepare, next, finalizing, shutdown, force_abort).await.map(TaskEnd::from)
}

/// `deliver_in_foreground` for a lease still held afterwards, with what `prepare` returned besides the report.
#[allow(clippy::too_many_arguments)]
async fn complete_here<X, P>(
    hub: &HubCtx,
    driver: &AnyDriver,
    held: &mut HeldLease,
    prepare: P,
    next: Option<&TaskLeaseRequest>,
    finalizing: Option<&ActiveLease>,
    shutdown: &watch::Receiver<bool>,
    force_abort: &mut watch::Receiver<bool>,
) -> Result<Delivered<X>>
where
    P: Future<Output = Result<(CompletionReport, X)>>,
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
    tokio::select! {
        delivered = deliver(hub, held, prepare, next_request) => Ok(delivered),
        _ = wait_true(force_abort) => Err(anyhow!("Aborted on second Ctrl+C during task completion")),
    }
}

impl<X> From<Delivered<X>> for TaskEnd {
    fn from(delivered: Delivered<X>) -> Self {
        match delivered {
            Delivered::Completed { next, .. } => TaskEnd::Completed(next.map(|next| *next)),
            Delivered::Cancelled(reason) => TaskEnd::Cancelled(reason),
            Delivered::Failed(e) => TaskEnd::Failed(e),
        }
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
    use crate::mock_hub::{learn_lease, weights_pair, MockHub, Reply};
    use serde_json::{json, Value};
    use std::collections::HashMap;
    use std::sync::{Arc, Mutex};
    use tengen_protocol::DeltaBaseHint;

    /// How the mock Hub answers, per lease id.
    #[derive(Default)]
    struct Rules {
        /// Lifetime of every upload link; 0 makes the link from the declaration unusable.
        expires_in: u64,
        /// PUTs that take this long.
        slow_put: HashMap<String, Duration>,
        /// A re-grant answers `already_published`.
        published: Vec<String>,
        /// A re-grant and `/publish` answer `stale_round`.
        stale: Vec<String>,
        /// `/publish` answers 503 forever.
        stuck: Vec<String>,
        /// A deferred `/complete` answers `deferral_not_allowed`.
        no_defer: Vec<String>,
        /// Declarations answered this late.
        slow_declare: HashMap<String, Duration>,
        /// The first declaration answers 503.
        busy_once: Vec<String>,
        uploads: HashMap<String, usize>,
    }

    struct Fixture {
        server: MockHub,
        rules: Arc<Mutex<Rules>>,
        dir: tempfile::TempDir,
        hub: HubCtx,
        stop: Stop,
        shutdown: watch::Sender<bool>,
        abort: watch::Sender<bool>,
        next: TaskLeaseRequest,
    }

    fn lease_of(r: &crate::mock_hub::Recorded) -> String {
        r.path.rsplit('/').nth(1).unwrap_or_default().to_owned()
    }

    async fn fixture() -> Fixture {
        let rules = Arc::new(Mutex::new(Rules { expires_in: 60, ..Default::default() }));
        let shared = rules.clone();
        let server = MockHub::start(move |r| {
            let mut rules = shared.lock().unwrap();
            if r.method == "PUT" {
                let lease = r.path.rsplit('/').next().unwrap_or_default();
                return Reply::status(200).after(rules.slow_put.get(lease).copied().unwrap_or_default());
            }
            let lease = lease_of(r);
            if r.path.ends_with("/uploads") {
                let n = rules.uploads.entry(lease.clone()).or_default();
                *n += 1;
                let regrant = *n > 1;
                if regrant && rules.published.contains(&lease) {
                    return Reply::json(json!({"error": "already_published"})).with_status(409);
                }
                if regrant && rules.stale.contains(&lease) {
                    return Reply::json(json!({"error": "stale_round"})).with_status(409);
                }
                if !regrant && rules.busy_once.contains(&lease) {
                    return Reply::status(503);
                }
                let late = rules.slow_declare.get(&lease).copied().unwrap_or_default();
                return Reply::json(json!({"url": format!("/put/{lease}"), "headers": {}, "expires_in": rules.expires_in})).after(late);
            }
            if r.path.ends_with("/complete") {
                let body = r.json();
                if body["report"]["actor_model"] == "deferred" && rules.no_defer.contains(&lease) {
                    return Reply::json(json!({"error": "deferral_not_allowed"})).with_status(400);
                }
                let next = (!body["next"].is_null()).then(|| learn_lease(&format!("after-{lease}"), 11, Some("sess"), 60));
                return Reply::json(json!({"ok": true, "next": {"lease": next, "retry_after_sec": 0, "reason": null}}));
            }
            if r.path.ends_with("/publish") {
                if rules.stuck.contains(&lease) {
                    return Reply::status(503);
                }
                if rules.stale.contains(&lease) {
                    return Reply::json(json!({"error": "stale_round"})).with_status(409);
                }
                return Reply::json(json!({"ok": true}));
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
        let next = TaskLeaseRequest {
            exclude_runs: vec![], live_sessions: vec![], node_id: "node_1".into(), roles: vec![WorkerRole::Learner],
            games: vec![], run_id: None, driver: "rust-rollout".into(), finalizing_lease_id: None, departing: false,
        };
        Fixture { server, rules, dir: tempfile::tempdir().unwrap(), hub, stop: Stop::new(shutdown, force_abort), shutdown: shutdown_tx, abort, next }
    }

    /// A learning lease of `run` at `epoch`, training `from_round` + 1 of `target_rounds` (0: open-ended).
    fn lease(id: &str, run_id: &str, epoch: i64, from_round: i64, target_rounds: i64) -> TaskLease {
        let mut lease = learn_lease(id, from_round, Some("sess"), 60);
        lease.run_id = run_id.into();
        let TaskPayload::LearnRound { run, .. } = &mut lease.payload else { unreachable!() };
        (run.id, run.epoch, run.target_rounds) = (run_id.into(), epoch, target_rounds);
        lease
    }

    fn rollout() -> crate::driver::RustRolloutDriver {
        crate::driver::RustRolloutDriver { sessions: Default::default(), node_id: "node_1".into(), resume_uploader: Default::default() }
    }

    impl Fixture {
        fn staged(&self, lease: &TaskLease, weights: &[u8], hint: Option<DeltaBaseHint>) -> StagedLearn {
            let actor = self.dir.path().join(format!("{}.safetensors", lease.lease_id));
            std::fs::write(&actor, weights).unwrap();
            let cache = self.dir.path().join("cache");
            StagedLearn {
                held: HeldLease::hold(&self.hub, lease.clone(), LeaseClock::for_lease(lease).unwrap()),
                trained: TrainedRound::for_test(self.hub.clone(), &cache, lease, actor, hint, ResumeUploader::new()),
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

        /// Deliver a trained round as the worker loop does, under its own timing record.
        async fn deliver(&self, p: &mut LearnerPipeline, driver: &AnyDriver, staged: StagedLearn, defer: bool) -> Result<LearnEnd> {
            let record = self.record(staged.held.id());
            let mut force_abort = self.stop.force_abort.clone();
            let shutdown = self.stop.shutdown.clone();
            let finalizing = ActiveLease::default();
            let work = p.deliver(driver, staged, defer, Some(&self.next), &finalizing, &shutdown, &mut force_abort, record.clone(), &self.stop);
            crate::telemetry::TASK.scope(record.metrics.clone(), work).await
        }

        /// What was sent about `lease` (endpoint, or `put`), in arrival order, without heartbeats.
        fn trail(&self, lease: &str) -> Vec<String> {
            self.server
                .requests()
                .into_iter()
                .filter(|r| r.path.ends_with(&format!("/put/{lease}")) || lease_of(r) == lease)
                .map(|r| if r.method == "PUT" { "put".into() } else { r.path.rsplit('/').next().unwrap().to_owned() })
                .filter(|what| what != "heartbeat")
                .collect()
        }

        fn body(&self, lease: &str, what: &str) -> Value {
            self.server.calls(&format!("/{lease}/{what}")).last().expect(what).json()
        }
    }

    #[tokio::test]
    async fn a_continuing_round_is_committed_first_and_its_model_published_behind_the_next_round() {
        let f = fixture().await;
        let driver = AnyDriver::RustRollout(rollout());
        let (base, next) = weights_pair(3);
        let mut p = LearnerPipeline::new();

        // A: no anchor, so its model is declared in full; committed with the next round, then uploaded and published.
        let a = lease("A", "r1", 3, 10, 0);
        let LearnEnd::Deferred(Some(granted)) = f.deliver(&mut p, &driver, f.staged(&a, &base, None), true).await.unwrap() else {
            panic!("A is committed before its model is published");
        };
        assert_eq!(granted.lease.unwrap().lease_id, "after-A", "the next round comes with /complete");
        p.settle(&driver, true, &f.stop).await.unwrap();
        assert_eq!(f.trail("A"), ["uploads", "complete", "put", "publish"]);
        let complete = f.body("A", "complete");
        assert_eq!(complete["report"]["actor_model"], "deferred");
        assert!(!complete["next"].is_null());
        let t = &complete["timings"];
        assert!(t["compress"].as_f64().is_some() && t["upload_grant"].as_f64().is_some(), "{t}");
        assert_eq!(t["foreground"], t["total"], "everything up to /complete is the round's own time: {t}");
        assert!(t["upload"].is_null() && t.get("background").is_none(), "the upload is reported with /publish: {t}");
        let publish = f.body("A", "publish");
        assert_eq!(publish["node_id"], "node_1");
        let pt = &publish["timings"];
        let (upload, regrant) = (pt["upload"].as_f64().unwrap(), pt["upload_regrant"].as_f64().unwrap());
        assert!(upload > 0.0 && regrant == 0.0, "{pt}");
        assert_eq!(pt["background"].as_f64().unwrap(), upload + regrant);
        assert!(!f.dir.path().join("leases/A").exists(), "the publish retires A's lease");

        // B is leased against A's full model as its anchor: the copy declared locally is its delta base.
        let declared = f.body("A", "uploads");
        let hint = DeltaBaseHint { round: 11, sha256: declared["sha256"].as_str().unwrap().into(), size_bytes: declared["size_bytes"].as_u64().unwrap() };
        let b = lease("B", "r1", 3, 11, 0);
        f.deliver(&mut p, &driver, f.staged(&b, &next, Some(hint.clone())), true).await.unwrap();
        p.settle(&driver, true, &f.stop).await.unwrap();
        assert_eq!(f.body("B", "uploads")["delta_base_sha256"], json!(hint.sha256));
        assert!(f.server.calls("/fail").is_empty());
    }

    #[tokio::test]
    async fn a_round_is_declared_only_after_the_previous_round_is_published() {
        let f = fixture().await;
        let driver = AnyDriver::RustRollout(rollout());
        let (base, next) = weights_pair(5);
        f.rules.lock().unwrap().slow_put.insert("A".into(), Duration::from_millis(400));
        let mut p = LearnerPipeline::new();
        f.deliver(&mut p, &driver, f.staged(&lease("A", "r1", 3, 10, 0), &base, None), true).await.unwrap();
        assert!(f.server.calls("/A/publish").is_empty(), "A uploads in the background");
        f.deliver(&mut p, &driver, f.staged(&lease("B", "r1", 3, 11, 0), &next, None), true).await.unwrap();
        let order: Vec<String> = f.server.requests().into_iter()
            .filter(|r| r.path.ends_with("/A/publish") || r.path.ends_with("/B/uploads"))
            .map(|r| r.path).collect();
        assert!(order[0].ends_with("/A/publish") && order[1].ends_with("/B/uploads"), "{order:?}");
        let waited = &f.body("B", "complete")["timings"]["wait_predecessor"];
        assert!(waited.as_f64().is_some_and(|s| s > 0.0), "B reports its wait for A's publish: {waited}");
        assert!(f.body("A", "complete")["timings"]["wait_predecessor"].is_null(), "A had nothing to wait for");
        p.settle(&driver, true, &f.stop).await.unwrap();
    }

    #[tokio::test]
    async fn an_expired_link_is_granted_again_after_complete() {
        let f = fixture().await;
        let driver = AnyDriver::RustRollout(rollout());
        f.rules.lock().unwrap().expires_in = 0;
        let mut p = LearnerPipeline::new();
        f.deliver(&mut p, &driver, f.staged(&lease("A", "r1", 3, 10, 0), &weights_pair(7).0, None), true).await.unwrap();
        p.settle(&driver, true, &f.stop).await.unwrap();
        assert_eq!(f.trail("A"), ["uploads", "complete", "uploads", "put", "publish"]);
        let declared = f.server.calls("/A/uploads");
        assert_eq!(declared[0].json(), declared[1].json(), "the same record is granted again");
        let t = &f.body("A", "publish")["timings"];
        // Each duration and their sum passed through JSON separately. Compare at the timer's nanosecond resolution.
        let elapsed = |field: &str| Duration::from_secs_f64(t[field].as_f64().unwrap());
        assert!(!elapsed("upload_regrant").is_zero(), "{t}");
        assert_eq!(elapsed("background"), elapsed("upload") + elapsed("upload_regrant"));
    }

    #[tokio::test]
    async fn an_already_published_model_is_not_uploaded_again() {
        let f = fixture().await;
        let driver = AnyDriver::RustRollout(rollout());
        {
            let mut rules = f.rules.lock().unwrap();
            rules.expires_in = 0;
            rules.published.push("A".into());
        }
        let mut p = LearnerPipeline::new();
        f.deliver(&mut p, &driver, f.staged(&lease("A", "r1", 3, 10, 0), &weights_pair(9).0, None), true).await.unwrap();
        let (_, result) = p.slot.settle().await.unwrap();
        result.unwrap();
        assert_eq!(f.trail("A"), ["uploads", "complete", "uploads"]);
    }

    #[tokio::test]
    async fn a_stale_round_ends_only_the_work_of_its_run_and_epoch() {
        let f = fixture().await;
        let driver = AnyDriver::RustRollout(rollout());
        if let AnyDriver::RustRollout(d) = &driver {
            let mut sessions = d.sessions.lock().await;
            for (run_id, epoch) in [("r1", 3), ("r2", 7)] {
                sessions.insert(run_id.into(), tengen_protocol::LiveSession { run_id: run_id.into(), session_id: "sess".into(), round: 11, epoch });
            }
        }
        f.rules.lock().unwrap().stale.push("A".into());
        let mut p = LearnerPipeline::new();
        let (base, next) = weights_pair(11);
        f.deliver(&mut p, &driver, f.staged(&lease("A", "r1", 3, 10, 0), &base, None), true).await.unwrap();
        // The round training behind A on the same run and epoch learns of the failure; other work does not.
        let b = lease("B", "r1", 3, 11, 0);
        let mut failed = p.failure_for(&b).expect("B continues A");
        tokio::time::timeout(Duration::from_secs(10), failed.wait_for(|f| *f)).await.unwrap().unwrap();
        assert!(p.failure_for(&lease("X", "r1", 4, 11, 0)).is_none(), "another epoch of the run");
        assert!(p.failure_for(&lease("Y", "r2", 7, 11, 0)).is_none(), "another run");

        // B trained anyway: it is not declared, and only A's session goes.
        let LearnEnd::Done(TaskEnd::Failed(e)) = f.deliver(&mut p, &driver, f.staged(&b, &next, None), true).await.unwrap() else {
            panic!("B cannot be committed after A");
        };
        assert!(format!("{e:#}").contains("Publishing the previous round A failed") && format!("{e:#}").contains("stale_round"), "{e:#}");
        assert!(!connection::obsolete_task(&e), "B is reported with /fail, not dropped as obsolete");
        assert!(f.server.calls("/B/uploads").is_empty());
        let live: Vec<_> = driver.live_sessions().await.into_iter().map(|s| (s.run_id, s.epoch)).collect();
        assert_eq!(live, [("r2".to_string(), 7)]);

        // The same failure, from a re-grant this time, noticed before the next lease request keeps a session at
        // another epoch.
        if let AnyDriver::RustRollout(d) = &driver {
            d.sessions.lock().await.insert("r1".into(), tengen_protocol::LiveSession { run_id: "r1".into(), session_id: "s4".into(), round: 2, epoch: 4 });
        }
        {
            let mut rules = f.rules.lock().unwrap();
            rules.stale.push("C".into());
            rules.expires_in = 0;
        }
        f.deliver(&mut p, &driver, f.staged(&lease("C", "r1", 3, 12, 0), &next, None), true).await.unwrap();
        while p.slot.active().get().is_some() {
            tokio::time::sleep(Duration::from_millis(20)).await;
        }
        p.settle(&driver, false, &f.stop).await.unwrap();
        assert!(!p.slot.is_busy());
        assert_eq!(f.trail("C"), ["uploads", "complete", "uploads"], "nothing is uploaded for a stale round");
        assert_eq!(driver.live_sessions().await.len(), 2, "r1 at epoch 4 and r2 stay");
    }

    #[tokio::test]
    async fn last_and_handover_rounds_upload_their_model_before_complete() {
        assert!(session_continues(&lease("A", "r1", 3, 10, 0)), "an open-ended run goes on");
        assert!(session_continues(&lease("A", "r1", 3, 10, 12)));
        assert!(!session_continues(&lease("A", "r1", 3, 11, 12)), "round 12 of 12 is the last");
        let mut handover = lease("A", "r1", 3, 10, 0);
        if let TaskPayload::LearnRound { release_session, .. } = &mut handover.payload {
            *release_session = true;
        }
        assert!(!session_continues(&handover));

        let f = fixture().await;
        let driver = AnyDriver::RustRollout(rollout());
        let mut p = LearnerPipeline::new();
        let end = f.deliver(&mut p, &driver, f.staged(&lease("L", "r1", 3, 11, 12), &weights_pair(13).0, None), false).await.unwrap();
        assert!(matches!(end, LearnEnd::Done(TaskEnd::Completed(_))));
        assert_eq!(f.trail("L"), ["uploads", "put", "complete"]);
        assert!(f.body("L", "complete")["report"].get("actor_model").is_none());
        assert!(!p.slot.is_busy());

        // The Hub has the last word: a deferral it refuses (the run was paused meanwhile) is delivered the same way.
        f.rules.lock().unwrap().no_defer.push("P".into());
        let end = f.deliver(&mut p, &driver, f.staged(&lease("P", "r1", 3, 12, 0), &weights_pair(13).1, None), true).await.unwrap();
        assert!(matches!(end, LearnEnd::Done(TaskEnd::Completed(_))));
        assert_eq!(f.trail("P"), ["uploads", "complete", "uploads", "put", "complete"]);
        let completes = f.server.calls("/P/complete");
        assert_eq!(completes[0].json()["report"]["actor_model"], "deferred");
        assert!(completes[1].json()["report"].get("actor_model").is_none());
        assert!(!p.slot.is_busy() && f.server.calls("/publish").is_empty());
    }

    #[tokio::test]
    async fn a_stopping_client_leaves_no_committed_round_unpublished() {
        let f = fixture().await;
        let driver = AnyDriver::RustRollout(rollout());
        let (base, next) = weights_pair(19);
        let mut p = LearnerPipeline::new();
        // Ctrl+C while S's model is being declared: S was meant to be deferred, but uploads before /complete.
        f.rules.lock().unwrap().slow_declare.insert("S".into(), Duration::from_millis(300));
        let shutdown = f.shutdown.clone();
        tokio::spawn(async move {
            tokio::time::sleep(Duration::from_millis(100)).await;
            shutdown.send_replace(true);
        });
        let end = f.deliver(&mut p, &driver, f.staged(&lease("S", "r1", 3, 10, 0), &base, None), true).await.unwrap();
        assert!(matches!(end, LearnEnd::Done(TaskEnd::Completed(_))));
        assert_eq!(f.trail("S"), ["uploads", "put", "complete"]);
        let complete = f.body("S", "complete");
        assert!(complete["report"].get("actor_model").is_none() && complete["next"].is_null(), "{complete}");
        assert!(!p.slot.is_busy());

        // A publish already running when the client stops finishes in the exit flush.
        let f = fixture().await;
        f.rules.lock().unwrap().slow_put.insert("A".into(), Duration::from_millis(300));
        let mut p = LearnerPipeline::new();
        assert!(matches!(f.deliver(&mut p, &driver, f.staged(&lease("A", "r1", 3, 11, 0), &next, None), true).await.unwrap(), LearnEnd::Deferred(_)));
        f.shutdown.send_replace(true);
        let mut force_abort = f.stop.force_abort.clone();
        flush_finalizers(&mut p.slot, &mut Finalizer::new("actor"), false, &mut force_abort, SHUTDOWN_FLUSH_TIMEOUT).await;
        assert_eq!(f.trail("A"), ["uploads", "complete", "put", "publish"]);
    }

    #[tokio::test]
    async fn a_retried_declaration_counts_its_wait_once() {
        let f = fixture().await;
        let driver = AnyDriver::RustRollout(rollout());
        f.rules.lock().unwrap().busy_once.push("G".into());
        let mut p = LearnerPipeline::new();
        f.deliver(&mut p, &driver, f.staged(&lease("G", "r1", 3, 10, 0), &weights_pair(21).0, None), false).await.unwrap();
        let t = &f.body("G", "complete")["timings"];
        let (waited, grant) = (t["deliver_retries"]["seconds"].as_f64().unwrap(), t["upload_grant"].as_f64().unwrap());
        assert!(waited > 0.5, "{t}");
        // The two attempts take milliseconds; the wait between them is counted once.
        assert!(grant >= waited && grant < waited + 0.5, "{t}");
        assert!(t["total"].as_f64().unwrap() >= grant, "{t}");
    }

    #[tokio::test]
    async fn dropped_session_in_flight_publish_settles_and_promotes_staged_resume() {
        let f = fixture().await;
        let driver = AnyDriver::RustRollout(rollout());
        f.rules.lock().unwrap().slow_put.insert("A".into(), Duration::from_millis(200));
        let staged_path = f.dir.path().join("staged_a.pt");
        std::fs::write(&staged_path, b"resume-payload").unwrap();
        driver
            .resume_uploader()
            .stage(crate::resume_uploader::ResumeUploadJob {
                lease_id: "A".into(),
                run_id: "r1".into(),
                epoch: 3,
                target_round: 10,
                staged_path,
                replay_chunks_dir: None,
                replay_chunk_ids: vec![],
                client: f.hub.client.clone(),
                hub_url: f.hub.hub_url.clone(),
                api_token: f.hub.api_token.clone(),
                cache_dir: f.dir.path().join("cache"),
                node_id: "node_1".into(),
            })
            .await;

        let mut p = LearnerPipeline::new();
        let end = f
            .deliver(&mut p, &driver, f.staged(&lease("A", "r1", 3, 10, 0), &weights_pair(23).0, None), true)
            .await
            .unwrap();
        assert!(matches!(end, LearnEnd::Deferred(_)));
        assert!(p.slot.is_busy());
        assert!(!p.is_publishing_missing_session(&[tengen_protocol::LiveSession {
            run_id: "r1".into(),
            epoch: 3,
            round: 10,
            session_id: "s".into(),
        }]));
        assert!(p.is_publishing_missing_session(&[]));
        assert!(!driver.has_pending_for_missing_session(&[]));

        p.settle(&driver, true, &f.stop).await.unwrap();
        assert!(!p.is_publishing_missing_session(&[]));
        assert!(driver.has_pending_for_missing_session(&[]));
        driver.abort_pending_uploads().await;
    }

    #[tokio::test]
    async fn a_second_ctrl_c_stops_waiting_for_a_stuck_publish() {
        let f = fixture().await;
        let driver = AnyDriver::RustRollout(rollout());
        f.rules.lock().unwrap().stuck.push("A".into());
        let mut p = LearnerPipeline::new();
        let (base, next) = weights_pair(15);
        f.deliver(&mut p, &driver, f.staged(&lease("A", "r1", 3, 10, 0), &base, None), true).await.unwrap();
        let abort = f.abort.clone();
        tokio::spawn(async move {
            tokio::time::sleep(Duration::from_millis(300)).await;
            abort.send_replace(true);
        });
        let begun = std::time::Instant::now();
        let deliver_b = f.deliver(&mut p, &driver, f.staged(&lease("B", "r1", 3, 11, 0), &next, None), true);
        let err = tokio::time::timeout(Duration::from_secs(10), deliver_b).await.expect("must not wait for the stuck publish").err().expect("aborted");
        assert!(err.to_string().contains("second Ctrl+C"), "{err}");
        assert!(begun.elapsed() < Duration::from_secs(5));
        assert!(!p.slot.is_busy(), "the stuck publish was aborted");
        assert!(!f.server.calls("/A/publish").is_empty() && f.server.calls("/B/uploads").is_empty());
    }

    #[tokio::test]
    async fn a_background_publish_prunes_the_cache_when_it_retires_its_lease() {
        let f = fixture().await;
        let driver = AnyDriver::RustRollout(rollout());
        let old = f.dir.path().join("cache/shared_blobs/ab").join("ab".repeat(32));
        std::fs::create_dir_all(old.parent().unwrap()).unwrap();
        let blob = std::fs::File::create(&old).unwrap();
        blob.set_len(crate::cache::CACHE_MAX_BYTES + 1).unwrap();
        blob.set_modified(std::time::SystemTime::now() - Duration::from_secs(3600)).unwrap();
        drop(blob);
        let mut p = LearnerPipeline::new();
        f.deliver(&mut p, &driver, f.staged(&lease("A", "r1", 3, 10, 0), &weights_pair(17).1, None), true).await.unwrap();
        p.settle(&driver, true, &f.stop).await.unwrap();
        assert_eq!(f.server.calls("/A/publish").len(), 1);
        assert!(!f.dir.path().join("leases/A").exists());
        assert!(!old.exists(), "the cache is back under its limit once the publish retired its lease");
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
        let mut learner: Finalizer<()> = Finalizer::new("learner");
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

    fn test_capabilities() -> tengen_protocol::NodeCapabilities {
        tengen_protocol::NodeCapabilities {
            client_version: 20,
            engine_commit: None,
            engine_dirty: None,
            actor_backend: Some("rust-rollout".into()),
            torch_version: None,
            driver_version: None,
            os: "linux".into(),
            arch: "x86_64".into(),
            gpu_name: None,
            gpu_vram_mb: None,
            cpu_cores: 4,
            python_available: false,
            supported_games: vec!["xiangqi".into()],
            worker_version: "0.31.0".into(),
            external_engines: vec![],
            internal_eval: false,
            eval_opponent_pairs: false,
            budget_probe: false,
            p2p_addrs: vec![],
            shard_formats: vec![3],
        }
    }

    fn test_join_opts<'a>(cfg_path: &'a Path, engines: &'a EnginePaths) -> JoinOptions<'a> {
        JoinOptions {
            managed: false,
            config_path: cfg_path,
            slot: None,
            machine_fingerprint: None,
            roles: vec![WorkerRole::Learner],
            run_id: None,
            games: vec!["xiangqi".into()],
            driver_kind: "rust-rollout",
            python_bin: "python3",
            engines,
            engine_dir: None,
            device: "cpu",
            cache_dir: None,
            blob_mirror: None,
            p2p: crate::p2p::P2pOptions { enabled: false, ..Default::default() },
            once: false,
            once_if_available: false,
            no_idle_ladder: true,
            idle_ladder_workers: None,
            idle_ladder_gpu_workers: 0,
        }
    }

    fn shard_input_json(id: &str, url: &str) -> Value {
        json!({
            "producer_epoch": 3,
            "node_id": "actor_1",
            "target_evals": 64,
            "model_rounds": [10],
            "check_level": "normal",
            "shard_id": id,
            "url": url,
            "sha256": "0".repeat(64),
            "size_bytes": 2,
            "model_round": 10,
            "actor_id": "actor_1",
            "evals_spent": 64,
            "games_count": 1,
            "rows_count": 16,
            "signature_json": "{}",
            "config_overrides": {}
        })
    }

    fn learn_lease_with_opts(
        id: &str,
        from_round: i64,
        session: Option<&str>,
        upload_resume: bool,
        release_session: bool,
        shards: Vec<Value>,
    ) -> TaskLease {
        let mut v = serde_json::to_value(learn_lease(id, from_round, session, 60)).unwrap();
        v["payload"]["run"]["arm"] = json!("mini");
        v["payload"]["upload_resume"] = json!(upload_resume);
        v["payload"]["release_session"] = json!(release_session);
        v["payload"]["shards"] = json!(shards);
        serde_json::from_value(v).unwrap()
    }

    fn test_worker_config(dir: &Path, hub_url: &str) -> WorkerConfig {
        WorkerConfig {
            hub_url: hub_url.into(),
            api_token: "tok".into(),
            node_id: Some("node_1".into()),
            node_name: "node_1".into(),
            machine_fingerprint: "fp_1".into(),
            cache_dir: dir.join("cache"),
            work_dir: dir.join("work"),
        }
    }

    async fn run_departure_loop(
        server_url: &str,
        dir: &Path,
        driver: AnyDriver,
        shutdown_rx: watch::Receiver<bool>,
        force_abort_rx: watch::Receiver<bool>,
    ) -> Result<()> {
        let mut cfg = test_worker_config(dir, server_url);
        let cfg_path = dir.join("config.json");
        let engines = EnginePaths::default();
        let opts = test_join_opts(&cfg_path, &engines);
        let client = Client::builder().no_proxy().build().unwrap();
        let req = TaskLeaseRequest {
            exclude_runs: vec![],
            live_sessions: vec![],
            node_id: "node_1".into(),
            roles: vec![WorkerRole::Learner],
            games: vec!["xiangqi".into()],
            run_id: None,
            driver: "rust-rollout".into(),
            finalizing_lease_id: None,
            departing: false,
        };
        let far_future = Instant::now() + Duration::from_secs(3600);
        run_worker_loop(
            &client,
            &mut cfg,
            &opts,
            "node_1",
            &driver,
            req,
            &[WorkerRole::Learner],
            test_capabilities(),
            None,
            || (test_capabilities(), None, false),
            None,
            None,
            far_future,
            far_future,
            shutdown_rx,
            force_abort_rx,
            None,
        )
        .await
    }

    #[tokio::test]
    async fn first_ctrl_c_mid_learn_finishes_round_polls_departing_and_exits_after_handover_resume() {
        let (shutdown_tx, shutdown_rx) = watch::channel(false);
        let (_abort_tx, force_abort_rx) = watch::channel(false);
        let lease_calls = Arc::new(Mutex::new(0usize));
        let lease_calls_h = lease_calls.clone();
        let shutdown_h = shutdown_tx.clone();
        let server = MockHub::start(move |r| {
            if r.path == "/shard/r1" {
                // Trigger 1st Ctrl+C while round 1 is actively running inside train_learn.
                shutdown_h.send_replace(true);
                return Reply::status(200).after(Duration::from_millis(120));
            }
            if r.path.ends_with("/tasks/lease") {
                let mut n = lease_calls_h.lock().unwrap();
                *n += 1;
                if *n == 1 {
                    let l1 = learn_lease_with_opts(
                        "L1",
                        10,
                        Some("sess"),
                        false,
                        false,
                        vec![shard_input_json("sh1", "/shard/r1")],
                    );
                    return Reply::json(json!({"lease": l1, "retry_after_sec": 0, "reason": null}));
                }
                let body = r.json();
                assert_eq!(body["departing"], json!(true), "second lease request must carry departing:true: {body}");
                let l2 = learn_lease_with_opts("L2", 11, Some("sess"), true, true, vec![]);
                return Reply::json(json!({"lease": l2, "retry_after_sec": 0, "reason": null}));
            }
            if r.path.ends_with("/uploads") {
                let lease = lease_of(r);
                return Reply::json(json!({"url": format!("/put/{lease}"), "headers": {}, "expires_in": 60}));
            }
            if r.method == "PUT" {
                return Reply::status(200);
            }
            if r.path.ends_with("/complete") {
                return Reply::json(json!({"ok": true, "next": null}));
            }
            if r.path.ends_with("/resume") || r.path.ends_with("/heartbeat") {
                return Reply::json(json!({"ok": true}));
            }
            Reply::json(json!({"ok": true}))
        })
        .await;

        let dir = tempfile::tempdir().unwrap();
        let driver = AnyDriver::RustRollout(rollout());
        if let AnyDriver::RustRollout(d) = &driver {
            d.sessions.lock().await.insert(
                "r1".into(),
                tengen_protocol::LiveSession { run_id: "r1".into(), epoch: 3, round: 10, session_id: "sess".into() },
            );
        }
        tokio::time::timeout(
            Duration::from_secs(10),
            run_departure_loop(&server.url, dir.path(), driver, shutdown_rx, force_abort_rx),
        )
        .await
        .expect("worker must exit cleanly after handover")
        .unwrap();

        assert_eq!(server.calls("/L1/complete").len(), 1, "in-flight learn round must complete");
        let c1 = server.calls("/L1/complete")[0].json();
        assert!(c1["report"].get("actor_model").is_none(), "stopping round uploads synchronously");
        assert!(c1["next"].is_null(), "stopping round does not chain next on /complete");
        assert_eq!(server.calls("/L2/complete").len(), 1, "handover round must complete");
        assert_eq!(server.calls("/L2/resume").len(), 1, "handover resume must commit before exit");
        let leases = server.calls("/tasks/lease");
        assert_eq!(leases.len(), 2);
        assert!(leases[0].json().get("departing").is_none());
        assert_eq!(leases[1].json()["departing"], json!(true));
        assert!(server.calls("/fail").is_empty());
    }

    #[tokio::test]
    async fn first_ctrl_c_with_no_live_session_exits_immediately_without_departing() {
        let (shutdown_tx, shutdown_rx) = watch::channel(false);
        let (_abort_tx, force_abort_rx) = watch::channel(false);
        let shutdown_h = shutdown_tx.clone();
        let server = MockHub::start(move |r| {
            if r.path.ends_with("/tasks/lease") {
                shutdown_h.send_replace(true);
                return Reply::json(json!({"lease": null, "retry_after_sec": 30, "reason": "waiting_for_work"}));
            }
            Reply::json(json!({"ok": true}))
        })
        .await;

        let dir = tempfile::tempdir().unwrap();
        let driver = AnyDriver::RustRollout(rollout());
        let begun = std::time::Instant::now();
        tokio::time::timeout(
            Duration::from_secs(5),
            run_departure_loop(&server.url, dir.path(), driver, shutdown_rx, force_abort_rx),
        )
        .await
        .expect("idle worker with no session must exit immediately")
        .unwrap();

        assert!(begun.elapsed() < Duration::from_secs(2));
        let leases = server.calls("/tasks/lease");
        assert_eq!(leases.len(), 1);
        assert!(leases[0].json().get("departing").is_none());
    }

    #[tokio::test]
    async fn first_ctrl_c_flushes_inflight_resume_and_exits_when_session_becomes_saved() {
        let (shutdown_tx, shutdown_rx) = watch::channel(false);
        let (_abort_tx, force_abort_rx) = watch::channel(false);
        let server = MockHub::start(move |r| {
            if r.path.ends_with("/uploads") {
                let lease = lease_of(r);
                return Reply::json(json!({"url": format!("/put/{lease}"), "headers": {}, "expires_in": 60}));
            }
            if r.method == "PUT" {
                return Reply::status(200).after(Duration::from_millis(120));
            }
            if r.path.ends_with("/resume") {
                return Reply::json(json!({"ok": true}));
            }
            Reply::json(json!({"ok": true}))
        })
        .await;

        let dir = tempfile::tempdir().unwrap();
        let driver = AnyDriver::RustRollout(rollout());
        if let AnyDriver::RustRollout(d) = &driver {
            d.sessions.lock().await.insert(
                "r1".into(),
                tengen_protocol::LiveSession { run_id: "r1".into(), epoch: 3, round: 11, session_id: "sess".into() },
            );
        }
        let staged = dir.path().join("staged_resume.pt");
        std::fs::write(&staged, b"resume-bytes").unwrap();
        driver
            .resume_uploader()
            .stage(crate::resume_uploader::ResumeUploadJob {
                lease_id: "L_prev".into(),
                run_id: "r1".into(),
                epoch: 3,
                target_round: 11,
                staged_path: staged,
                replay_chunks_dir: None,
                replay_chunk_ids: vec![],
                client: Client::builder().no_proxy().build().unwrap(),
                hub_url: server.url.clone(),
                api_token: "tok".into(),
                cache_dir: dir.path().join("cache"),
                node_id: "node_1".into(),
            })
            .await;
        driver.commit_staged_resume("L_prev").await;

        // First Ctrl+C arrives while L_prev's resume is uploading in the background.
        shutdown_tx.send_replace(true);
        tokio::time::timeout(
            Duration::from_secs(5),
            run_departure_loop(&server.url, dir.path(), driver, shutdown_rx, force_abort_rx),
        )
        .await
        .expect("worker must flush pending resume and exit without extra round")
        .unwrap();

        assert_eq!(server.calls("/L_prev/resume").len(), 1, "in-flight resume must finish committing");
        assert!(server.calls("/tasks/lease").is_empty(), "must not poll for another round once saved");
    }

    #[tokio::test]
    async fn first_ctrl_c_during_idle_wait_with_unsaved_session_enters_departure_handover() {
        let (shutdown_tx, shutdown_rx) = watch::channel(false);
        let (_abort_tx, force_abort_rx) = watch::channel(false);
        let lease_calls = Arc::new(Mutex::new(0usize));
        let lease_calls_h = lease_calls.clone();
        let shutdown_h = shutdown_tx.clone();
        let server = MockHub::start(move |r| {
            if r.path.ends_with("/tasks/lease") {
                let mut n = lease_calls_h.lock().unwrap();
                *n += 1;
                if *n == 1 {
                    let tx = shutdown_h.clone();
                    tokio::spawn(async move {
                        tokio::time::sleep(Duration::from_millis(80)).await;
                        tx.send_replace(true);
                    });
                    return Reply::json(json!({"lease": null, "retry_after_sec": 30, "reason": "waiting_for_work"}));
                }
                assert_eq!(r.json()["departing"], json!(true));
                let l2 = learn_lease_with_opts("L_ho", 11, Some("sess"), true, true, vec![]);
                return Reply::json(json!({"lease": l2, "retry_after_sec": 0, "reason": null}));
            }
            if r.path.ends_with("/uploads") {
                let lease = lease_of(r);
                return Reply::json(json!({"url": format!("/put/{lease}"), "headers": {}, "expires_in": 60}));
            }
            if r.method == "PUT" {
                return Reply::status(200);
            }
            Reply::json(json!({"ok": true, "next": null}))
        })
        .await;

        let dir = tempfile::tempdir().unwrap();
        let driver = AnyDriver::RustRollout(rollout());
        if let AnyDriver::RustRollout(d) = &driver {
            d.sessions.lock().await.insert(
                "r1".into(),
                tengen_protocol::LiveSession { run_id: "r1".into(), epoch: 3, round: 11, session_id: "sess".into() },
            );
        }

        tokio::time::timeout(
            Duration::from_secs(10),
            run_departure_loop(&server.url, dir.path(), driver, shutdown_rx, force_abort_rx),
        )
        .await
        .expect("worker in idle wait with unsaved session must wake and hand over")
        .unwrap();

        assert_eq!(server.calls("/L_ho/complete").len(), 1);
        assert_eq!(server.calls("/L_ho/resume").len(), 1);
    }

    #[tokio::test]
    async fn second_ctrl_c_during_handover_round_aborts_immediately() {
        let (shutdown_tx, shutdown_rx) = watch::channel(false);
        let (abort_tx, force_abort_rx) = watch::channel(false);
        let abort_h = abort_tx.clone();
        let server = MockHub::start(move |r| {
            if r.path == "/shard/handover_slow" {
                abort_h.send_replace(true);
                return Reply::status(200).after(Duration::from_secs(30));
            }
            if r.path.ends_with("/tasks/lease") {
                assert_eq!(r.json()["departing"], json!(true));
                let l_ho = learn_lease_with_opts(
                    "L_ho",
                    11,
                    Some("sess"),
                    true,
                    true,
                    vec![shard_input_json("sh_ho", "/shard/handover_slow")],
                );
                return Reply::json(json!({"lease": l_ho, "retry_after_sec": 0, "reason": null}));
            }
            Reply::json(json!({"ok": true}))
        })
        .await;

        let dir = tempfile::tempdir().unwrap();
        let driver = AnyDriver::RustRollout(rollout());
        if let AnyDriver::RustRollout(d) = &driver {
            d.sessions.lock().await.insert(
                "r1".into(),
                tengen_protocol::LiveSession { run_id: "r1".into(), epoch: 3, round: 11, session_id: "sess".into() },
            );
        }
        shutdown_tx.send_replace(true);

        let begun = std::time::Instant::now();
        let err = tokio::time::timeout(
            Duration::from_secs(5),
            run_departure_loop(&server.url, dir.path(), driver, shutdown_rx, force_abort_rx),
        )
        .await
        .expect("second Ctrl+C must abort handover immediately")
        .expect_err("second Ctrl+C returns error");
        assert!(begun.elapsed() < Duration::from_secs(2));
        assert!(err.to_string().contains("second Ctrl+C"), "{err:#}");
        assert!(server.calls("/L_ho/complete").is_empty());
    }
}
