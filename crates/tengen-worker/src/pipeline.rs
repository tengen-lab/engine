//! Overlapping a finished lease's delivery with the next lease.
//!
//! A lease whose GPU work is done can be *held*: its heartbeat keeps running in a task of its own while a
//! background finalizer uploads its artifact and calls `/complete`, and the foreground starts the next lease.
//! Each finalizer has one slot, and a node fills one of its finalizers only once the other is empty, so at most one
//! lease is delivered behind the foreground at a time, whatever the roles of the leases. A learner additionally asks
//! for its next round (`/lookahead`) while the current one trains.

use std::future::Future;
use std::sync::{Arc, Mutex};
use std::time::Duration;

use anyhow::{anyhow, Result};
use reqwest::Client;
use serde_json::Value;
use tengen_protocol::{
    CompletionReport, TaskCompleteRequest, TaskCompleteResponse, TaskHeartbeatRequest,
    TaskHeartbeatResponse, TaskLease, TaskLeaseRequest, TaskLeaseResponse, TaskLookaheadRequest,
    TaskPayload,
};
use tokio::sync::watch;
use tokio::task::JoinHandle;
use tokio::time::{sleep_until, Instant};

use crate::config::WorkerConfig;
use crate::connection;
use crate::driver::ProgressSample;

/// How long a learning round trains before it asks for its successor; shorter rounds stay serial.
pub(crate) const LOOKAHEAD_DELAY: Duration = Duration::from_secs(10);
/// Upper bound on the `/lookahead` exchange, retries included. The request is idempotent per parent lease.
const LOOKAHEAD_TIMEOUT: Duration = Duration::from_secs(30);
/// How long a first Ctrl+C leaves work that talks to the Hub (a delivery, a failure report) to finish.
pub(crate) const SHUTDOWN_FLUSH_TIMEOUT: Duration = Duration::from_secs(30);

/// The Hub endpoint and this node's identity, cheap to clone into background tasks.
#[derive(Clone)]
pub(crate) struct HubCtx {
    pub client: Client,
    pub hub_url: String,
    pub api_token: String,
    pub node_id: String,
}

impl HubCtx {
    pub fn new(client: &Client, cfg: &WorkerConfig, node_id: &str) -> Self {
        Self {
            client: client.clone(),
            hub_url: cfg.hub_url.clone(),
            api_token: cfg.api_token.clone(),
            node_id: node_id.to_owned(),
        }
    }

    fn task_url(&self, lease_id: &str, action: &str) -> String {
        format!("{}/api/v1/tasks/{lease_id}/{action}", self.hub_url.trim_end_matches('/'))
    }
}

/// The live expiry of a lease. Renewals move it forward, so a heartbeat that takes over a lease continues from
/// the last renewal instead of the original grant.
#[derive(Clone)]
pub(crate) struct LeaseClock(Arc<Mutex<Instant>>);

impl LeaseClock {
    pub fn for_lease(lease: &TaskLease) -> Result<Self> {
        Ok(Self(Arc::new(Mutex::new(connection::expiry(&lease.expires_at)?))))
    }

    pub fn deadline(&self) -> Instant {
        *self.0.lock().unwrap()
    }

    fn renewed(&self, deadline: Instant) {
        *self.0.lock().unwrap() = deadline;
    }
}

pub(crate) fn heartbeat_wait(interval_sec: u64, remaining: Duration) -> Duration {
    let clamped = if interval_sec == 0 {
        tengen_protocol::HEARTBEAT_SECS
    } else {
        interval_sec.clamp(10, tengen_protocol::HEARTBEAT_SECS)
    };
    Duration::from_secs(clamped).min(remaining / 2)
}

/// Renew a lease until it expires or the Hub ends it; returns why it ended.
pub(crate) async fn heartbeat(
    hub: &HubCtx,
    lease_id: &str,
    interval_sec: u64,
    clock: &LeaseClock,
    rx: watch::Receiver<ProgressSample>,
) -> Result<String> {
    let url = hub.task_url(lease_id, "heartbeat");
    loop {
        let deadline = clock.deadline();
        let now = Instant::now();
        if now >= deadline {
            return Ok("Lease expired".into());
        }
        sleep_until(now + heartbeat_wait(interval_sec, deadline - now)).await;
        let request = || {
            let p = rx.borrow().clone();
            hub.client.post(&url).bearer_auth(&hub.api_token).json(&TaskHeartbeatRequest {
                node_id: hub.node_id.clone(),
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
            Ok(Ok(r)) => clock.renewed(match r.expires_at {
                Some(t) => connection::expiry(&t)?,
                None => Instant::now() + Duration::from_secs(tengen_protocol::LEASE_TTL_SECS),
            }),
            Ok(Err(e)) if connection::fatal_hub_error(&e) => return Err(e),
            Ok(Err(e)) => return Ok(format!("Heartbeat refused: {e}")),
            Err(_) => return Ok("Lease expired before renewal".into()),
        }
    }
}

/// A spawned task that is aborted when dropped.
struct Spawned<T>(JoinHandle<T>);

impl<T> Drop for Spawned<T> {
    fn drop(&mut self) {
        self.0.abort();
    }
}

/// A lease this node owns, renewed by its own task so the Hub keeps it whichever task works on it.
pub(crate) struct HeldLease {
    pub lease: TaskLease,
    progress: watch::Sender<ProgressSample>,
    beat: Spawned<Result<String>>,
    ended: Option<Result<String>>,
}

impl HeldLease {
    pub fn hold(hub: &HubCtx, lease: TaskLease, clock: LeaseClock) -> Self {
        let (progress, rx) = watch::channel(ProgressSample::default());
        let (hub, id, interval) = (hub.clone(), lease.lease_id.clone(), lease.heartbeat_interval_sec);
        let beat = tokio::spawn(async move { heartbeat(&hub, &id, interval, &clock, rx).await });
        Self { lease, progress, beat: Spawned(beat), ended: None }
    }

    pub fn id(&self) -> &str {
        &self.lease.lease_id
    }

    /// Progress reported with the heartbeats.
    pub fn progress(&self) -> &watch::Sender<ProgressSample> {
        &self.progress
    }

    /// The heartbeat has stopped (the Hub ended the lease, or it expired).
    pub fn is_ended(&self) -> bool {
        self.ended.is_some() || self.beat.0.is_finished()
    }

    /// Resolves once the heartbeat stops; cancel-safe, and resolves again with the same reason.
    pub async fn ended(&mut self) -> Result<String> {
        if self.ended.is_none() {
            let reason = match (&mut self.beat.0).await {
                Ok(r) => r,
                Err(e) => Err(anyhow!("Heartbeat task stopped: {e}")),
            };
            self.ended = Some(reason);
        }
        match self.ended.as_ref().unwrap() {
            Ok(reason) => Ok(reason.clone()),
            Err(e) => Err(anyhow!("{e:#}")),
        }
    }
}

/// `POST /tasks/{lease_id}/complete`, retried until the Hub answers. `next` is rebuilt for every attempt.
pub(crate) async fn post_complete<N, NF>(
    hub: &HubCtx,
    lease_id: &str,
    report: &CompletionReport,
    next: N,
) -> Result<TaskCompleteResponse>
where
    N: Fn() -> NF,
    NF: Future<Output = Option<TaskLeaseRequest>>,
{
    let url = hub.task_url(lease_id, "complete");
    crate::telemetry::retry_stage(Some("complete"));
    let next = &next;
    let res: TaskCompleteResponse = connection::retry(|| async {
        let request = TaskCompleteRequest {
            timings: crate::telemetry::TASK.try_with(crate::telemetry::snapshot).ok(),
            node_id: hub.node_id.clone(),
            report: report.clone(),
            next: next().await,
        };
        connection::json_once(hub.client.post(&url).bearer_auth(&hub.api_token).json(&request)).await
    })
    .await?;
    anyhow::ensure!(res.ok, "Hub did not accept completed task");
    Ok(res)
}

/// `POST /tasks/{lease_id}/fail`; a refusal is logged, only a fatal Hub error is returned. The retries last at
/// most until the lease expires, and with `stop` they also give way to Ctrl+C: a first one leaves them the grace
/// period (the lease then expires on the Hub), a second one aborts them with an error. Pass `None` only where
/// something else bounds the call, such as a finalizer that can be aborted.
pub(crate) async fn post_fail(
    hub: &HubCtx,
    lease_id: &str,
    error: &str,
    timings: Option<Value>,
    stop: Option<&Stop>,
) -> Result<()> {
    let req = tengen_protocol::TaskFailRequest {
        timings,
        node_id: hub.node_id.clone(),
        error: crate::telemetry::clean(error, &hub.api_token).chars().take(2000).collect(),
    };
    let url = hub.task_url(lease_id, "fail");
    let report = tokio::time::timeout(
        Duration::from_secs(tengen_protocol::LEASE_TTL_SECS),
        connection::json::<Value, _>(|| hub.client.post(&url).bearer_auth(&hub.api_token).json(&req)),
    );
    let reported = match stop {
        Some(stop) => stop.bound(report).await,
        None => Ok(report.await),
    };
    match reported {
        Ok(Ok(Ok(_))) => (),
        Ok(Ok(Err(e))) if connection::fatal_hub_error(&e) => return Err(e),
        Ok(Ok(Err(e))) => tracing::warn!(%lease_id, error=%e, "Hub declined task failure report"),
        Ok(Err(_)) => tracing::warn!(%lease_id, "Lease expired while reporting task failure"),
        Err(Interrupted::TimedOut) => {
            tracing::warn!(%lease_id, "Gave up reporting task failure during shutdown; the lease will expire")
        }
        Err(Interrupted::Aborted) => {
            return Err(anyhow!("Aborted on second Ctrl+C while reporting task failure"));
        }
    }
    Ok(())
}

pub(crate) enum Delivered<X> {
    Completed { next: Option<Box<TaskLeaseResponse>>, extra: X },
    Cancelled(String),
    Failed(anyhow::Error),
}

/// Finish a held lease: `prepare` (uploads) builds the report, then `/complete` sends it. The Hub ending the
/// lease cancels the preparation; once `/complete` is under way only its answer counts, because the Hub may
/// commit before a lost response.
pub(crate) async fn deliver<X, P, N, NF>(
    hub: &HubCtx,
    held: &mut HeldLease,
    prepare: P,
    next: N,
) -> Delivered<X>
where
    P: Future<Output = Result<(CompletionReport, X)>>,
    N: Fn() -> NF,
    NF: Future<Output = Option<TaskLeaseRequest>>,
{
    let (report, extra) = tokio::select! {
        prepared = prepare => match prepared {
            Ok(v) => v,
            Err(e) => return Delivered::Failed(e),
        },
        ended = held.ended() => return match ended {
            Ok(reason) => Delivered::Cancelled(reason),
            Err(e) => Delivered::Failed(e),
        },
    };
    let lease_id = held.id().to_owned();
    let complete = post_complete(hub, &lease_id, &report, next);
    tokio::pin!(complete);
    let completed = tokio::select! {
        completed = &mut complete => completed,
        _ = held.ended() => {
            tracing::info!("Heartbeat ended during delivery; waiting for completion response");
            complete.await
        }
    };
    match completed {
        Ok(res) => Delivered::Completed { next: res.next.map(Box::new), extra },
        Err(e) => Delivered::Failed(e),
    }
}

/// Resolves once the flag is set; never if its sender is gone.
pub(crate) async fn wait_true(rx: &mut watch::Receiver<bool>) {
    if rx.wait_for(|&v| v).await.is_err() {
        std::future::pending::<()>().await;
    }
}

/// The client's stop signals: the first Ctrl+C (`shutdown`) and the second (`force_abort`), and how long work
/// that talks to the Hub may still run after the first.
#[derive(Clone)]
pub(crate) struct Stop {
    pub shutdown: watch::Receiver<bool>,
    pub force_abort: watch::Receiver<bool>,
    pub grace: Duration,
}

/// Why `Stop::bound` gave up on its work.
#[derive(Debug, PartialEq, Eq)]
pub(crate) enum Interrupted {
    /// A second Ctrl+C.
    Aborted,
    /// The grace period after a first Ctrl+C ran out.
    TimedOut,
}

impl Stop {
    pub fn new(shutdown: watch::Receiver<bool>, force_abort: watch::Receiver<bool>) -> Self {
        Self { shutdown, force_abort, grace: SHUTDOWN_FLUSH_TIMEOUT }
    }

    /// Run `work` unless the client stops: a second Ctrl+C ends it at once, a first one leaves it `grace` from the
    /// moment it arrives. `work` is dropped when it gives way.
    pub async fn bound<T>(&self, work: impl Future<Output = T>) -> Result<T, Interrupted> {
        let (mut shutdown, mut force_abort) = (self.shutdown.clone(), self.force_abort.clone());
        let grace = self.grace;
        let stopping = async {
            wait_true(&mut shutdown).await;
            tokio::time::sleep(grace).await;
        };
        tokio::select! {
            done = work => Ok(done),
            _ = wait_true(&mut force_abort) => Err(Interrupted::Aborted),
            _ = stopping => Err(Interrupted::TimedOut),
        }
    }
}

/// The id of the lease a finalizer is delivering, readable from any task while the delivery runs.
#[derive(Clone)]
pub(crate) struct ActiveLease(Arc<watch::Sender<Option<String>>>);

impl Default for ActiveLease {
    fn default() -> Self {
        Self(Arc::new(watch::channel(None).0))
    }
}

impl ActiveLease {
    pub fn get(&self) -> Option<String> {
        self.0.borrow().clone()
    }

    fn set(&self, id: Option<String>) {
        self.0.send_replace(id);
    }

    /// Resolves once no lease is being delivered.
    pub async fn idle(&self) {
        let mut rx = self.0.subscribe();
        // The sender lives in `self`, so the wait cannot fail; the guard is dropped before returning.
        let _ = rx.wait_for(Option::is_none).await;
    }
}

struct InFlight<V> {
    lease_id: String,
    job: JoinHandle<Result<V>>,
}

/// One background delivery at a time. A caller settles the previous delivery before it submits the next, so a
/// result is always seen (and acted on) in lease order.
pub(crate) struct Finalizer<V> {
    kind: &'static str,
    slot: Option<InFlight<V>>,
    active: ActiveLease,
    failed: watch::Sender<bool>,
}

impl<V: Send + 'static> Finalizer<V> {
    pub fn new(kind: &'static str) -> Self {
        Self { kind, slot: None, active: ActiveLease::default(), failed: watch::channel(false).0 }
    }

    pub fn is_busy(&self) -> bool {
        self.slot.is_some()
    }

    /// The lease being delivered right now; cleared as soon as its delivery ends.
    pub fn active(&self) -> ActiveLease {
        self.active.clone()
    }

    /// Turns true when the delivery in the slot fails, before it is settled.
    pub fn failure(&self) -> watch::Receiver<bool> {
        self.failed.subscribe()
    }

    pub fn submit<F>(&mut self, lease_id: String, job: F) -> Result<()>
    where
        F: Future<Output = Result<V>> + Send + 'static,
    {
        anyhow::ensure!(
            self.slot.is_none(),
            "{} finalizer is still delivering {}",
            self.kind,
            self.slot.as_ref().map_or("", |s| s.lease_id.as_str())
        );
        self.failed.send_replace(false);
        self.active.set(Some(lease_id.clone()));
        let (active, failed) = (self.active.clone(), self.failed.clone());
        let job = tokio::spawn(async move {
            let result = job.await;
            active.set(None);
            if result.is_err() {
                failed.send_replace(true);
            }
            result
        });
        self.slot = Some(InFlight { lease_id, job });
        Ok(())
    }

    /// Wait for the delivery in the slot, if any, and empty the slot. Cancel-safe: the slot is only emptied
    /// once the delivery ended.
    pub async fn settle(&mut self) -> Option<(String, Result<V>)> {
        let in_flight = self.slot.as_mut()?;
        let ended = (&mut in_flight.job).await;
        let InFlight { lease_id, .. } = self.slot.take()?;
        let result = match ended {
            Ok(r) => r,
            Err(e) => Err(anyhow!("{} delivery of {lease_id} stopped: {e}", self.kind)),
        };
        self.active.set(None);
        Some((lease_id, result))
    }

    /// `settle` for a client that may be stopping (`Stop::bound`). When the wait gives way the delivery is aborted
    /// and an error returned.
    pub async fn settle_or_abort(&mut self, stop: &Stop) -> Result<Option<(String, Result<V>)>> {
        if !self.is_busy() {
            return Ok(None);
        }
        let reason = match stop.bound(self.settle()).await {
            Ok(settled) => return Ok(settled),
            Err(Interrupted::Aborted) => "Aborted on second Ctrl+C while a background delivery was running",
            Err(Interrupted::TimedOut) => "Timed out finishing a background delivery during shutdown",
        };
        self.abort();
        Err(anyhow!(reason))
    }

    /// Like `settle`, but only when the delivery already ended.
    pub async fn settle_finished(&mut self) -> Option<(String, Result<V>)> {
        if self.slot.as_ref()?.job.is_finished() {
            self.settle().await
        } else {
            None
        }
    }

    /// Stop the delivery in the slot (second Ctrl+C or a shutdown timeout).
    pub fn abort(&mut self) {
        if let Some(s) = self.slot.take() {
            s.job.abort();
            self.active.set(None);
            tracing::warn!(kind = self.kind, lease_id = %s.lease_id, "Aborted background delivery");
        }
    }
}

/// The stop signal and task of a started lookahead.
type LookaheadTask = (watch::Sender<bool>, JoinHandle<Option<HeldLease>>);

/// Asks once, `LOOKAHEAD_DELAY` after a round started training, for the next round of the same session.
///
/// A node delivers at most one lease behind the foreground, and the parent round goes there once it is trained.
/// So the request also waits until `finalizing` (the self-play shard delivered in the background, if any) is
/// done: a child granted while that delivery runs would leave the parent no free slot.
pub(crate) struct Lookahead {
    hub: HubCtx,
    parent: TaskLease,
    delay: Duration,
    finalizing: ActiveLease,
    stop: Stop,
    task: Mutex<Option<LookaheadTask>>,
}

impl Lookahead {
    pub fn new(hub: HubCtx, parent: &TaskLease, delay: Duration, finalizing: ActiveLease, stop: Stop) -> Self {
        Self { hub, parent: parent.clone(), delay, finalizing, stop, task: Mutex::new(None) }
    }

    /// Start waiting for the `train_started` event (`accepted_rows`, `planned_samples`); at most once.
    pub fn start(&self, train_started: watch::Receiver<Option<Value>>) {
        let mut task = self.task.lock().unwrap();
        if task.is_some() {
            return;
        }
        let (finish, finished) = watch::channel(false);
        let job = tokio::spawn(ask_for_successor(
            self.hub.clone(),
            self.parent.clone(),
            self.delay,
            self.finalizing.clone(),
            self.stop.clone(),
            train_started,
            finished,
        ));
        *task = Some((finish, job));
    }

    /// The parent round has ended: give up if the request was not sent yet, else wait for the Hub's answer
    /// (it may already have granted the child).
    pub async fn finish(&self) -> Option<HeldLease> {
        let (finish, job) = self.task.lock().unwrap().take()?;
        finish.send_replace(true);
        job.await.ok().flatten()
    }
}

/// Whether `child` is the next round of `parent` on the same resident session.
fn is_successor(parent: &TaskLease, child: &TaskLease) -> bool {
    match (&parent.payload, &child.payload) {
        (
            TaskPayload::LearnRound { run: p_run, target_round, session_id: p_session, .. },
            TaskPayload::LearnRound { run, from_round, session_id, .. },
        ) => {
            child.run_id == parent.run_id
                && run.id == p_run.id
                && run.epoch == p_run.epoch
                && from_round == target_round
                && session_id.is_some()
                && session_id == p_session
        }
        _ => false,
    }
}

async fn ask_for_successor(
    hub: HubCtx,
    parent: TaskLease,
    delay: Duration,
    finalizing: ActiveLease,
    stop: Stop,
    mut train_started: watch::Receiver<Option<Value>>,
    mut finished: watch::Receiver<bool>,
) -> Option<HeldLease> {
    // No request is started once the parent round ended or the client began stopping.
    let mut shutdown = stop.shutdown.clone();
    let info = tokio::select! {
        started = train_started.wait_for(Option::is_some) => started.ok()?.clone()?,
        _ = give_up(&mut finished, &mut shutdown) => return None,
    };
    let request = TaskLookaheadRequest {
        node_id: hub.node_id.clone(),
        accepted_rows: info["accepted_rows"].as_i64()?,
        planned_samples: info["planned_samples"].as_i64()?,
    };
    tokio::select! {
        _ = tokio::time::sleep(delay) => {}
        _ = give_up(&mut finished, &mut shutdown) => return None,
    }
    tokio::select! {
        _ = finalizing.idle() => {}
        _ = give_up(&mut finished, &mut shutdown) => {
            tracing::info!("A self-play delivery was still running; delivering this round before the next");
            return None;
        }
    }
    let url = hub.task_url(&parent.lease_id, "lookahead");
    // A request already sent may still bring a granted child after a first Ctrl+C; a second one drops it.
    let answer = stop
        .bound(tokio::time::timeout(
            LOOKAHEAD_TIMEOUT,
            connection::json::<TaskLeaseResponse, _>(|| {
                hub.client.post(&url).bearer_auth(&hub.api_token).json(&request)
            }),
        ))
        .await;
    let answer = match answer {
        Ok(answer) => answer,
        Err(why) => {
            tracing::info!(?why, "Client stopped while asking for the next learning round");
            return None;
        }
    };
    let child = match answer {
        Ok(Ok(response)) => match response.lease {
            Some(child) => child,
            None => {
                tracing::debug!(reason = ?response.reason, "No lookahead round");
                return None;
            }
        },
        Ok(Err(e)) => {
            tracing::info!(error = %e, "Lookahead request failed; delivering this round before the next");
            return None;
        }
        Err(_) => {
            tracing::info!("Lookahead request timed out; delivering this round before the next");
            return None;
        }
    };
    let clock = match LeaseClock::for_lease(&child) {
        Ok(clock) if is_successor(&parent, &child) => clock,
        _ => {
            tracing::warn!(lease_id = %child.lease_id, "Hub answered lookahead with a lease that does not follow this round");
            let _ = post_fail(&hub, &child.lease_id, "Lookahead lease does not continue the parent round", None, Some(&stop)).await;
            return None;
        }
    };
    tracing::info!(parent = %parent.lease_id, child = %child.lease_id, "Leased the next learning round while training");
    Some(HeldLease::hold(&hub, child, clock))
}

/// Resolves once the parent round ended (or its `Lookahead` is gone) or the client began stopping.
async fn give_up(finished: &mut watch::Receiver<bool>, shutdown: &mut watch::Receiver<bool>) {
    tokio::select! {
        _ = finished.wait_for(|s| *s) => {}
        _ = wait_true(shutdown) => {}
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::mock_hub::{expiry_in, learn_lease, MockHub, Reply};
    use serde_json::json;

    fn hub_for(server: &MockHub) -> HubCtx {
        HubCtx {
            client: Client::builder().no_proxy().build().unwrap(),
            hub_url: server.url.clone(),
            api_token: "tok".into(),
            node_id: "node_1".into(),
        }
    }

    fn lease_reply(lease: Option<&TaskLease>) -> Reply {
        Reply::json(json!({"lease": lease, "retry_after_sec": 5, "reason": if lease.is_some() { Value::Null } else { json!("no_lookahead") }}))
    }

    /// Stop signals that never fire.
    fn no_stop() -> Stop {
        Stop::new(watch::channel(false).1, watch::channel(false).1)
    }

    fn started(rows: i64, samples: i64) -> watch::Receiver<Option<Value>> {
        watch::channel(Some(json!({"parallel": 1, "accepted_rows": rows, "planned_samples": samples}))).1
    }

    #[test]
    fn heartbeat_wait_respects_hub_interval_and_deadline_half() {
        assert_eq!(heartbeat_wait(45, Duration::from_secs(180)), Duration::from_secs(45));
        assert_eq!(heartbeat_wait(120, Duration::from_secs(600)), Duration::from_secs(120));
        assert_eq!(heartbeat_wait(120, Duration::from_secs(180)), Duration::from_secs(90));
        assert_eq!(heartbeat_wait(0, Duration::from_secs(600)), Duration::from_secs(tengen_protocol::HEARTBEAT_SECS));
        assert_eq!(heartbeat_wait(3, Duration::from_secs(600)), Duration::from_secs(10));
    }

    #[tokio::test]
    async fn a_held_lease_continues_from_the_latest_renewal_not_the_grant() {
        let server = MockHub::start(|_| Reply::status(500)).await;
        let hub = hub_for(&server);
        let mut lease = learn_lease("L1", 5, Some("s"), 10);
        lease.expires_at = expiry_in(-5);
        let mut gone = HeldLease::hold(&hub, lease.clone(), LeaseClock::for_lease(&lease).unwrap());
        assert_eq!(gone.ended().await.unwrap(), "Lease expired");
        assert_eq!(gone.ended().await.unwrap(), "Lease expired", "ended() resolves again");
        // A foreground heartbeat renewed the lease after its grant; the held lease continues from there.
        let clock = LeaseClock::for_lease(&lease).unwrap();
        clock.renewed(Instant::now() + Duration::from_secs(600));
        let held = HeldLease::hold(&hub, lease, clock.clone());
        tokio::time::sleep(Duration::from_millis(200)).await;
        assert!(!held.is_ended());
        assert!(server.requests().is_empty(), "the next renewal is due after the heartbeat interval");
        assert!(clock.deadline() > Instant::now() + Duration::from_secs(500));
    }

    #[tokio::test]
    async fn a_cancelled_held_lease_reports_why() {
        let server = MockHub::start(|_| Reply::json(json!({"ok": true, "cancel": true, "expires_at": null}))).await;
        let hub = hub_for(&server);
        let mut lease = learn_lease("L1", 5, Some("s"), 10);
        lease.expires_at = expiry_in(1);
        let clock = LeaseClock::for_lease(&lease).unwrap();
        let mut held = HeldLease::hold(&hub, lease, clock);
        assert_eq!(held.ended().await.unwrap(), "Hub cancelled lease");
        assert!(held.is_ended());
    }

    #[tokio::test]
    async fn finalizer_keeps_one_delivery_and_reports_failures_in_order() {
        let mut slot: Finalizer<u32> = Finalizer::new("test");
        assert!(slot.settle().await.is_none());
        let (release, wait) = tokio::sync::oneshot::channel::<()>();
        let mut failed = slot.failure();
        slot.submit("A".into(), async move {
            wait.await.ok();
            Ok(7)
        })
        .unwrap();
        assert!(slot.is_busy());
        assert_eq!(slot.active().get().as_deref(), Some("A"));
        let refused = slot.submit("B".into(), async { Ok(8) }).unwrap_err();
        assert!(refused.to_string().contains("still delivering A"), "{refused}");
        assert!(slot.settle_finished().await.is_none(), "an unfinished delivery is not settled early");
        release.send(()).unwrap();
        let (id, result) = slot.settle().await.unwrap();
        assert_eq!((id.as_str(), result.unwrap()), ("A", 7));
        assert_eq!(slot.active().get(), None);
        assert!(!*failed.borrow());

        slot.submit("B".into(), async { Err(anyhow!("upload refused")) }).unwrap();
        failed.wait_for(|f| *f).await.unwrap();
        assert_eq!(slot.active().get(), None, "a finished delivery no longer needs protection");
        let (id, result) = slot.settle_finished().await.unwrap();
        assert_eq!(id, "B");
        assert_eq!(result.unwrap_err().to_string(), "upload refused");
        slot.submit("C".into(), async { Ok(9) }).unwrap();
        assert!(!*slot.failure().borrow(), "a new delivery starts unfailed");
        slot.abort();
        assert!(!slot.is_busy());
    }

    #[tokio::test]
    async fn waiting_for_a_stuck_delivery_yields_to_ctrl_c() {
        let (shutdown_tx, shutdown) = watch::channel(false);
        let (abort_tx, force_abort) = watch::channel(false);
        let mut stop = Stop { shutdown, force_abort, grace: Duration::ZERO };
        let mut slot: Finalizer<()> = Finalizer::new("test");
        assert!(slot.settle_or_abort(&stop).await.unwrap().is_none());

        slot.submit("A".into(), async { Ok(()) }).unwrap();
        let (id, result) = slot.settle_or_abort(&stop).await.unwrap().unwrap();
        assert_eq!(id, "A");
        result.unwrap();

        // A first Ctrl+C leaves the delivery its grace period, then gives up on it.
        slot.submit("B".into(), std::future::pending()).unwrap();
        shutdown_tx.send_replace(true);
        let begun = std::time::Instant::now();
        stop.grace = Duration::from_millis(150);
        let err = slot.settle_or_abort(&stop).await.unwrap_err();
        assert!(err.to_string().contains("Timed out"), "{err}");
        assert!(begun.elapsed() >= Duration::from_millis(150) && begun.elapsed() < Duration::from_secs(5));
        assert!(!slot.is_busy() && slot.active().get().is_none());

        // A second Ctrl+C ends the wait at once.
        slot.submit("C".into(), std::future::pending()).unwrap();
        let abort = tokio::spawn(async move {
            tokio::time::sleep(Duration::from_millis(50)).await;
            abort_tx.send_replace(true);
        });
        let begun = std::time::Instant::now();
        stop.grace = Duration::from_secs(600);
        let err = slot.settle_or_abort(&stop).await.unwrap_err();
        assert!(err.to_string().contains("second Ctrl+C"), "{err}");
        assert!(begun.elapsed() < Duration::from_secs(5));
        assert!(!slot.is_busy());
        abort.await.unwrap();
    }

    #[tokio::test]
    async fn lookahead_posts_after_the_delay_and_holds_the_child() {
        let child = learn_lease("L2", 6, Some("sess"), 10);
        let reply = child.clone();
        let server = MockHub::start(move |r| {
            if r.path.ends_with("/L1/lookahead") {
                lease_reply(Some(&reply))
            } else {
                Reply::json(json!({"ok": true, "cancel": false, "expires_at": null}))
            }
        })
        .await;
        let parent = learn_lease("L1", 5, Some("sess"), 10);
        let look = Lookahead::new(hub_for(&server), &parent, Duration::from_millis(100), ActiveLease::default(), no_stop());
        look.start(started(24500, 65536));
        look.start(started(1, 1));
        tokio::time::sleep(Duration::from_millis(400)).await;
        let held = look.finish().await.expect("child lease");
        assert_eq!(held.id(), "L2");
        assert!(!held.is_ended());
        let calls = server.calls("/lookahead");
        assert_eq!(calls.len(), 1, "a round asks for its successor once");
        assert_eq!(calls[0].json(), json!({"node_id": "node_1", "accepted_rows": 24500, "planned_samples": 65536}));
        assert!(look.finish().await.is_none(), "finish hands the child over once");
    }

    #[tokio::test]
    async fn lookahead_waits_until_no_self_play_delivery_is_running() {
        let child = learn_lease("L2", 6, Some("sess"), 10);
        let reply = child.clone();
        let server = MockHub::start(move |r| {
            if r.path.ends_with("/L1/lookahead") {
                lease_reply(Some(&reply))
            } else {
                Reply::json(json!({"ok": true, "cancel": false, "expires_at": null}))
            }
        })
        .await;
        // Self-play shard X is still delivered in the background when round L1 has trained for the delay.
        let finalizing = ActiveLease::default();
        finalizing.set(Some("X".into()));
        let parent = learn_lease("L1", 5, Some("sess"), 10);
        let look = Lookahead::new(hub_for(&server), &parent, Duration::ZERO, finalizing.clone(), no_stop());
        look.start(started(10, 512));
        tokio::time::sleep(Duration::from_millis(300)).await;
        assert!(server.calls("/lookahead").is_empty(), "no successor is leased while X holds the background slot");
        finalizing.set(None);
        tokio::time::timeout(Duration::from_secs(5), async {
            while server.calls("/L1/lookahead").is_empty() {
                tokio::time::sleep(Duration::from_millis(20)).await;
            }
        })
        .await
        .expect("asks once X is delivered");
        assert_eq!(look.finish().await.expect("child lease").id(), "L2");

        // A round that ends while the delivery still runs never asks.
        finalizing.set(Some("Y".into()));
        let parent = learn_lease("L3", 7, Some("sess"), 10);
        let look = Lookahead::new(hub_for(&server), &parent, Duration::ZERO, finalizing.clone(), no_stop());
        look.start(started(10, 512));
        tokio::time::sleep(Duration::from_millis(100)).await;
        let begun = std::time::Instant::now();
        assert!(look.finish().await.is_none());
        assert!(begun.elapsed() < Duration::from_secs(1));
        assert!(server.calls("/L3/lookahead").is_empty());
    }

    #[tokio::test]
    async fn a_stopping_client_never_starts_a_lookahead_and_drops_one_in_flight_on_a_second_ctrl_c() {
        let server = MockHub::start(|r| {
            if r.path.ends_with("/lookahead") {
                Reply::status(503)
            } else {
                Reply::json(json!({"ok": true, "cancel": false, "expires_at": null}))
            }
        })
        .await;
        let parent = learn_lease("L1", 5, Some("sess"), 10);

        // Stopping before the delay ran out: nothing is sent, even before the round is finished.
        let (shutdown_tx, shutdown) = watch::channel(false);
        let (_abort_tx, force_abort) = watch::channel(false);
        let look = Lookahead::new(hub_for(&server), &parent, Duration::from_millis(300), ActiveLease::default(), Stop::new(shutdown, force_abort));
        look.start(started(10, 512));
        shutdown_tx.send_replace(true);
        tokio::time::sleep(Duration::from_millis(500)).await;
        assert!(look.finish().await.is_none());
        assert!(server.calls("/lookahead").is_empty(), "a stopping client starts no lookahead");

        // A request the Hub keeps answering with 503: the first Ctrl+C leaves it the grace period, the second ends it.
        let (shutdown_tx, shutdown) = watch::channel(false);
        let (abort_tx, force_abort) = watch::channel(false);
        let stop = Stop { shutdown, force_abort, grace: Duration::from_secs(600) };
        let look = Lookahead::new(hub_for(&server), &parent, Duration::ZERO, ActiveLease::default(), stop);
        look.start(started(10, 512));
        tokio::time::timeout(Duration::from_secs(5), async {
            while server.calls("/L1/lookahead").is_empty() {
                tokio::time::sleep(Duration::from_millis(20)).await;
            }
        })
        .await
        .expect("the request is sent");
        shutdown_tx.send_replace(true);
        tokio::spawn(async move {
            tokio::time::sleep(Duration::from_millis(200)).await;
            abort_tx.send_replace(true);
        });
        let begun = std::time::Instant::now();
        assert!(look.finish().await.is_none());
        assert!(begun.elapsed() < Duration::from_secs(1), "{:?}", begun.elapsed());
        let sent = server.calls("/L1/lookahead").len();
        tokio::time::sleep(Duration::from_millis(1500)).await;
        assert_eq!(server.calls("/L1/lookahead").len(), sent, "no retry after the second Ctrl+C");
    }

    #[tokio::test]
    async fn failure_reports_give_way_to_ctrl_c() {
        let server = MockHub::start(|_| Reply::status(503)).await;
        let hub = hub_for(&server);
        let (shutdown_tx, shutdown) = watch::channel(false);
        let (abort_tx, force_abort) = watch::channel(false);
        let mut stop = Stop { shutdown, force_abort, grace: Duration::from_millis(300) };
        // Running normally, the report retries for as long as the lease lives.
        let retrying = tokio::time::timeout(Duration::from_millis(500), post_fail(&hub, "A", "boom", None, Some(&stop))).await;
        assert!(retrying.is_err(), "no grace period runs before a Ctrl+C");

        // A first Ctrl+C leaves it the grace period; the lease then expires on the Hub.
        shutdown_tx.send_replace(true);
        let begun = std::time::Instant::now();
        post_fail(&hub, "A", "boom", None, Some(&stop)).await.unwrap();
        assert!(begun.elapsed() >= Duration::from_millis(300) && begun.elapsed() < Duration::from_secs(5));

        // A second Ctrl+C ends it at once, however long the grace period.
        stop.grace = Duration::from_secs(600);
        let abort = tokio::spawn(async move {
            tokio::time::sleep(Duration::from_millis(150)).await;
            abort_tx.send_replace(true);
        });
        let begun = std::time::Instant::now();
        let err = post_fail(&hub, "A", "boom", None, Some(&stop)).await.unwrap_err();
        assert!(err.to_string().contains("second Ctrl+C"), "{err}");
        assert!(begun.elapsed() < Duration::from_secs(5));
        abort.await.unwrap();
        assert!(server.calls("/A/fail").len() >= 3);
    }

    #[tokio::test]
    async fn lookahead_is_cancelled_if_the_round_ends_before_the_delay() {
        let server = MockHub::start(|_| Reply::status(500)).await;
        let parent = learn_lease("L1", 5, Some("sess"), 10);
        let look = Lookahead::new(hub_for(&server), &parent, Duration::from_secs(30), ActiveLease::default(), no_stop());
        look.start(started(10, 512));
        tokio::time::sleep(Duration::from_millis(50)).await;
        let begun = std::time::Instant::now();
        assert!(look.finish().await.is_none());
        assert!(begun.elapsed() < Duration::from_secs(1));
        // Training never started: nothing is sent either.
        let idle = Lookahead::new(hub_for(&server), &parent, Duration::ZERO, ActiveLease::default(), no_stop());
        idle.start(watch::channel(None).1);
        assert!(idle.finish().await.is_none());
        let never = Lookahead::new(hub_for(&server), &parent, Duration::ZERO, ActiveLease::default(), no_stop());
        assert!(never.finish().await.is_none());
        assert!(server.requests().is_empty());
    }

    #[tokio::test]
    async fn lookahead_waits_for_an_answer_already_requested() {
        let child = learn_lease("L2", 6, Some("sess"), 10);
        let reply = child.clone();
        let server = MockHub::start(move |r| {
            if r.path.ends_with("/lookahead") {
                lease_reply(Some(&reply)).after(Duration::from_millis(300))
            } else {
                Reply::json(json!({"ok": true, "cancel": false, "expires_at": null}))
            }
        })
        .await;
        let parent = learn_lease("L1", 5, Some("sess"), 10);
        let look = Lookahead::new(hub_for(&server), &parent, Duration::ZERO, ActiveLease::default(), no_stop());
        look.start(started(10, 512));
        tokio::time::sleep(Duration::from_millis(100)).await;
        assert_eq!(server.calls("/lookahead").len(), 1);
        let held = look.finish().await.expect("a granted child is never dropped");
        assert_eq!(held.id(), "L2");
    }

    #[tokio::test]
    async fn lookahead_without_a_grant_or_with_a_wrong_round_yields_no_child() {
        let parent = learn_lease("L1", 5, Some("sess"), 10);
        for (case, child) in [
            ("refused", None),
            ("wrong round", Some(learn_lease("X1", 9, Some("sess"), 10))),
            ("other session", Some(learn_lease("X2", 6, Some("other"), 10))),
        ] {
            let reply = child.clone();
            let server = MockHub::start(move |r| {
                if r.path.ends_with("/lookahead") {
                    lease_reply(reply.as_ref())
                } else {
                    Reply::json(json!({}))
                }
            })
            .await;
            let look = Lookahead::new(hub_for(&server), &parent, Duration::ZERO, ActiveLease::default(), no_stop());
            look.start(started(10, 512));
            tokio::time::sleep(Duration::from_millis(100)).await;
            assert_eq!(server.calls("/L1/lookahead").len(), 1, "{case}");
            assert!(look.finish().await.is_none(), "{case}");
            if let Some(child) = child {
                let fails = server.calls(&format!("/{}/fail", child.lease_id));
                assert_eq!(fails.len(), 1, "{case}: an unusable grant is returned at once");
            }
        }
        // A missing train_started field means the Python side is too old to report the intake.
        let server = MockHub::start(|_| Reply::status(500)).await;
        let look = Lookahead::new(hub_for(&server), &parent, Duration::ZERO, ActiveLease::default(), no_stop());
        look.start(watch::channel(Some(json!({"parallel": 1}))).1);
        assert!(look.finish().await.is_none());
        assert!(server.requests().is_empty());
    }

    #[tokio::test]
    async fn delivery_is_cancelled_by_the_hub_only_before_complete() {
        let server = MockHub::start(|r| {
            if r.path.ends_with("/complete") {
                Reply::json(json!({"ok": true, "next": null}))
            } else {
                Reply::json(json!({"ok": true, "cancel": true, "expires_at": null}))
            }
        })
        .await;
        let hub = hub_for(&server);
        let report = CompletionReport::EvalDone { self_check_sec: 0.0, milestone: 1, wall_sec: 1.0 };
        let mut lease = learn_lease("L1", 5, Some("s"), 10);
        lease.expires_at = expiry_in(1);
        let mut held = HeldLease::hold(&hub, lease.clone(), LeaseClock::for_lease(&lease).unwrap());
        let slow_upload = async {
            tokio::time::sleep(Duration::from_secs(5)).await;
            Ok((report.clone(), ()))
        };
        match deliver(&hub, &mut held, slow_upload, || async { None }).await {
            Delivered::Cancelled(reason) => assert_eq!(reason, "Hub cancelled lease"),
            _ => panic!("expected the Hub's cancellation"),
        }
        assert!(server.calls("/complete").is_empty());

        let mut held = HeldLease::hold(&hub, lease.clone(), LeaseClock::for_lease(&lease).unwrap());
        let next = TaskLeaseRequest {
            exclude_runs: vec![], live_sessions: vec![], node_id: "node_1".into(), roles: vec![],
            games: vec![], run_id: None, driver: "pytorch".into(), finalizing_lease_id: Some("B".into()),
        };
        match deliver(&hub, &mut held, async { Ok((report.clone(), 5u8)) }, || async { Some(next.clone()) }).await {
            Delivered::Completed { next, extra } => assert_eq!((next.is_none(), extra), (true, 5)),
            _ => panic!("expected completion"),
        }
        let completes = server.calls("/L1/complete");
        assert_eq!(completes.len(), 1);
        assert_eq!(completes[0].method, "POST");
        let body = completes[0].json();
        assert_eq!(body["report"]["kind"], "eval_done");
        assert_eq!(body["next"]["finalizing_lease_id"], "B");
    }
}
