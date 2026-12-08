//! Multi-checkpoint async-coalescing CUDA inference pool for the native Xiangqi public ladder.
//!
//! Concurrent game worker threads drive `RustGumbelForest` and submit root/leaf evaluation waves
//! into a single dedicated CUDA thread (`tengen-infer`), maximizing batch size across games with
//! zero Python/GIL overhead and exact sparse legal-mask evaluation caching.

use super::uci::LadderPlayer;
use anyhow::{anyhow, bail, ensure, Context, Result};
use std::collections::{HashMap, HashSet, VecDeque};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::{mpsc, Arc, Condvar, Mutex, RwLock};
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant};
use tengen_games::{
    xiangqi::{XiangqiState, N_ACTIONS, N_CELLS},
    GameKind, GameState, ReuseBudgetMode, ReuseStats, RustGumbelForest, SearchOptions,
    StatefulGumbelSearcher,
};
use tengen_infer::{
    Backend, Batch, DeviceInfo, Inference, NetworkChanged, OutOfMemory, Output, Precision,
};

const EVAL_MAX_MOVES: u16 = 0;
const EVAL_TAU: f32 = 1.0;
const MAX_CONSIDERED_ACTIONS: usize = 16;
const C_VISIT: f64 = 50.0;
const C_SCALE: f64 = 1.0;
const ILLEGAL_LOG_PI: f32 = -1e9;

const MAX_INFER_BATCH: usize = 256;
const MAX_RESIDENT_SLOTS: usize = 6;
/// A queued checkpoint whose oldest request has waited this long pre-empts the preferred
/// (currently resident) checkpoint, bounding slot-locality starvation.
const STARVATION_WAIT: Duration = Duration::from_micros(1500);
/// Adaptive coalescing window bounds (microseconds) and EMA smoothing.
const MIN_COALESCE_WAIT_US: f64 = 120.0;
const MAX_COALESCE_WAIT_US: f64 = 350.0;
const COALESCE_WAIT_FRACTION: f64 = 0.25;
const MIN_COALESCE_TARGET_ROWS: usize = 32;
const EMA_ALPHA: f64 = 0.1;
/// Initial EMAs reproduce the previous fixed policy (16 rows/request target, 120 us window).
const INITIAL_EMA_ROWS_PER_REQ: f64 = 16.0;
const INITIAL_EMA_BATCH_US: f64 = MIN_COALESCE_WAIT_US / COALESCE_WAIT_FRACTION;
/// Optional fixed coalescing window override in microseconds (read once when the pool opens).
pub const COALESCE_US_ENV: &str = "TENGEN_LADDER_COALESCE_US";
const EVAL_CACHE_SHARDS: usize = 16;
const MAX_SPARSE_CACHE_ENTRIES: usize = 512_000;
const MAX_MOVE_CACHE_ENTRIES: usize = 16_384;

/// Default number of leaves gathered per search wave in the ladder (Wave 1 behaviour).
pub const DEFAULT_MAX_LEAVES_PER_WAVE: usize = 32;

/// Ladder search controls threaded from the CLI down to `StatefulGumbelSearcher`.
///
/// The defaults (`NewEvals`, 32 leaves per wave, smart pruning off) reproduce the Wave 1 ladder
/// search exactly, so Hub player semantics (`{run_id}:r{milestone}@e{evals}`) are unchanged.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LadderSearchParams {
    pub reuse_budget_mode: ReuseBudgetMode,
    pub max_leaves_per_wave: usize,
    pub smart_pruning_factor: f64,
}

impl Default for LadderSearchParams {
    fn default() -> Self {
        Self {
            reuse_budget_mode: ReuseBudgetMode::NewEvals,
            max_leaves_per_wave: DEFAULT_MAX_LEAVES_PER_WAVE,
            smart_pruning_factor: 0.0,
        }
    }
}

impl LadderSearchParams {
    pub fn validate(&self) -> Result<()> {
        ensure!(
            self.max_leaves_per_wave >= 1,
            "max_leaves_per_wave must be >= 1 (got {})",
            self.max_leaves_per_wave
        );
        validate_smart_pruning_factor(self.smart_pruning_factor)
    }

    pub fn is_default(&self) -> bool {
        *self == Self::default()
    }

    pub fn search_options(&self) -> SearchOptions {
        SearchOptions {
            reuse_budget_mode: self.reuse_budget_mode,
            max_leaves_per_wave: self.max_leaves_per_wave,
            smart_pruning_factor: self.smart_pruning_factor,
        }
    }
}

/// Smart pruning is either disabled (`0.0`) or a finite factor `>= 1.0`.
pub fn validate_smart_pruning_factor(factor: f64) -> Result<()> {
    ensure!(
        factor.is_finite() && (factor == 0.0 || factor >= 1.0),
        "smart_pruning_factor must be 0.0 (disabled) or a finite value >= 1.0 (got {factor})"
    );
    Ok(())
}

/// CLI / conditions label for a reuse budget mode (`new-evals` or `total-nodes`).
pub fn reuse_budget_mode_label(mode: ReuseBudgetMode) -> &'static str {
    match mode {
        ReuseBudgetMode::NewEvals => "new-evals",
        ReuseBudgetMode::TotalVisits => "total-nodes",
    }
}

pub fn parse_reuse_budget_mode(raw: &str) -> Result<ReuseBudgetMode> {
    match raw.trim().to_ascii_lowercase().replace('_', "-").as_str() {
        "new-evals" => Ok(ReuseBudgetMode::NewEvals),
        "total-nodes" => Ok(ReuseBudgetMode::TotalVisits),
        other => bail!("invalid reuse budget mode {other:?}; expected new-evals or total-nodes"),
    }
}

/// A request's rows inside one coalesced GPU batch: every request of the batch shares the same
/// `Arc<Output>`, so the GPU thread never copies per-request `log_pi` slices.
struct BatchRows {
    out: Arc<Output>,
    off: usize,
    n: usize,
}

impl BatchRows {
    #[inline]
    fn log_pi_row(&self, i: usize) -> &[f32] {
        debug_assert!(i < self.n);
        let r = self.off + i;
        &self.out.log_pi[r * N_ACTIONS..(r + 1) * N_ACTIONS]
    }

    #[inline]
    fn value(&self, i: usize) -> f32 {
        debug_assert!(i < self.n);
        self.out.value[self.off + i]
    }
}

type EvalReply = Result<BatchRows>;

struct EvalRequest {
    n: usize,
    tokens: Vec<u8>,
    legal: Vec<u8>,
    enqueued_at: Instant,
    reply: mpsc::SyncSender<EvalReply>,
}

/// Lock-free pool counters (monotonic since the pool opened).
#[derive(Default)]
pub struct PoolStats {
    cache_hits: AtomicU64,
    cache_misses: AtomicU64,
    dedup_hits: AtomicU64,
    gpu_batches: AtomicU64,
    gpu_reqs: AtomicU64,
    gpu_rows: AtomicU64,
    gpu_busy_us: AtomicU64,
    coalesce_wait_us: AtomicU64,
}

/// Point-in-time copy of [`PoolStats`].
///
/// `cache_misses` counts every row not served by the sparse cache; `dedup_hits` is the subset
/// served by within-wave de-duplication, so `cache_misses - dedup_hits` rows went to the GPU.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct PoolStatsSnapshot {
    pub cache_hits: u64,
    pub cache_misses: u64,
    pub dedup_hits: u64,
    pub gpu_batches: u64,
    pub gpu_reqs: u64,
    pub gpu_rows: u64,
    pub gpu_busy_us: u64,
    pub coalesce_wait_us: u64,
}

impl PoolStats {
    pub fn snapshot(&self) -> PoolStatsSnapshot {
        let ld = |a: &AtomicU64| a.load(Ordering::Relaxed);
        PoolStatsSnapshot {
            cache_hits: ld(&self.cache_hits),
            cache_misses: ld(&self.cache_misses),
            dedup_hits: ld(&self.dedup_hits),
            gpu_batches: ld(&self.gpu_batches),
            gpu_reqs: ld(&self.gpu_reqs),
            gpu_rows: ld(&self.gpu_rows),
            gpu_busy_us: ld(&self.gpu_busy_us),
            coalesce_wait_us: ld(&self.coalesce_wait_us),
        }
    }
}

impl PoolStatsSnapshot {
    /// Counter deltas since an earlier snapshot.
    pub fn since(&self, earlier: &Self) -> Self {
        Self {
            cache_hits: self.cache_hits.saturating_sub(earlier.cache_hits),
            cache_misses: self.cache_misses.saturating_sub(earlier.cache_misses),
            dedup_hits: self.dedup_hits.saturating_sub(earlier.dedup_hits),
            gpu_batches: self.gpu_batches.saturating_sub(earlier.gpu_batches),
            gpu_reqs: self.gpu_reqs.saturating_sub(earlier.gpu_reqs),
            gpu_rows: self.gpu_rows.saturating_sub(earlier.gpu_rows),
            gpu_busy_us: self.gpu_busy_us.saturating_sub(earlier.gpu_busy_us),
            coalesce_wait_us: self.coalesce_wait_us.saturating_sub(earlier.coalesce_wait_us),
        }
    }

    pub fn cache_hit_rate(&self) -> f64 {
        let total = self.cache_hits + self.cache_misses;
        if total == 0 {
            0.0
        } else {
            self.cache_hits as f64 / total as f64
        }
    }

    pub fn avg_gpu_batch(&self) -> f64 {
        if self.gpu_batches == 0 {
            0.0
        } else {
            self.gpu_rows as f64 / self.gpu_batches as f64
        }
    }

    pub fn avg_gpu_batch_us(&self) -> f64 {
        if self.gpu_batches == 0 {
            0.0
        } else {
            self.gpu_busy_us as f64 / self.gpu_batches as f64
        }
    }
}

/// Coalescing window policy, resolved once at pool open.
#[derive(Clone, Copy, Debug)]
struct CoalesceTuning {
    fixed_wait: Option<Duration>,
}

impl CoalesceTuning {
    fn from_env() -> Self {
        let fixed_wait = std::env::var(COALESCE_US_ENV)
            .ok()
            .and_then(|raw| raw.trim().parse::<u64>().ok())
            .map(Duration::from_micros);
        Self { fixed_wait }
    }

    fn wait(&self, ema_batch_us: f64) -> Duration {
        self.fixed_wait.unwrap_or_else(|| {
            let us = (ema_batch_us * COALESCE_WAIT_FRACTION)
                .round()
                .clamp(MIN_COALESCE_WAIT_US, MAX_COALESCE_WAIT_US);
            Duration::from_micros(us as u64)
        })
    }
}

#[inline]
fn coalesce_target(in_flight: usize, ema_rows_per_req: f64) -> usize {
    ((in_flight as f64 * ema_rows_per_req).round() as usize)
        .clamp(MIN_COALESCE_TARGET_ROWS, MAX_INFER_BATCH)
}

/// Keep waiting for more requests only while other searches are still expected to submit.
#[inline]
fn should_coalesce(q: &SharedQueue, in_flight: usize, ema_rows_per_req: f64) -> bool {
    q.controls.is_empty()
        && in_flight > 1
        && q.total_reqs < in_flight
        && q.total_rows < coalesce_target(in_flight, ema_rows_per_req)
}

enum ControlMsg {
    Register {
        ckpt_key: String,
        weights_path: PathBuf,
        reply: mpsc::SyncSender<Result<Precision>>,
    },
    Shutdown,
}

#[derive(Default)]
struct SharedQueue {
    /// Queued evaluation requests grouped by checkpoint key to keep GPU weight slot switches minimal.
    by_ckpt: HashMap<String, VecDeque<EvalRequest>>,
    /// Unique FIFO of checkpoints that currently have queued requests (`in_order` mirrors it).
    order: VecDeque<String>,
    in_order: HashSet<String>,
    controls: VecDeque<ControlMsg>,
    total_rows: usize,
    total_reqs: usize,
    closed: bool,
}

impl SharedQueue {
    fn push_request(&mut self, ckpt_key: &str, req: EvalRequest) {
        self.total_rows += req.n;
        self.total_reqs += 1;
        match self.by_ckpt.get_mut(ckpt_key) {
            Some(deq) => deq.push_back(req),
            None => {
                self.by_ckpt
                    .insert(ckpt_key.to_string(), VecDeque::from([req]));
            }
        }
        if !self.in_order.contains(ckpt_key) {
            self.in_order.insert(ckpt_key.to_string());
            self.order.push_back(ckpt_key.to_string());
        }
    }

    fn oldest_enqueued(&self, ckpt_key: &str) -> Option<Instant> {
        self.by_ckpt
            .get(ckpt_key)
            .and_then(|d| d.front())
            .map(|r| r.enqueued_at)
    }

    /// Pick the checkpoint to serve next.
    ///
    /// The preferred (resident) checkpoint keeps the GPU slot hot unless another queued
    /// checkpoint's oldest request has waited at least `starvation`; otherwise the checkpoint
    /// with the oldest pending request wins (ties resolved in FIFO order).
    fn pick_ckpt(&self, preferred: Option<&str>, now: Instant, starvation: Duration) -> Option<String> {
        if let Some(pref) = preferred.filter(|p| self.in_order.contains(*p)) {
            let other_starving = self.order.iter().any(|k| {
                k != pref
                    && self
                        .oldest_enqueued(k)
                        .is_some_and(|t| now.saturating_duration_since(t) >= starvation)
            });
            if !other_starving {
                return Some(pref.to_string());
            }
        }
        let mut best: Option<(&String, Instant)> = None;
        for k in &self.order {
            if let Some(t) = self.oldest_enqueued(k) {
                if best.is_none_or(|(_, bt)| t < bt) {
                    best = Some((k, t));
                }
            }
        }
        best.map(|(k, _)| k.clone())
    }

    /// Pop up to `max_rows` rows (at least one request) for `ckpt_key`, keeping `order` unique:
    /// a drained checkpoint is removed, a partially drained one rotates to the back.
    fn take_batch(&mut self, ckpt_key: &str, max_rows: usize) -> Vec<EvalRequest> {
        let mut reqs = Vec::new();
        let mut rows = 0usize;
        let drained = match self.by_ckpt.get_mut(ckpt_key) {
            Some(deq) => {
                while let Some(front) = deq.front() {
                    if rows > 0 && rows + front.n > max_rows {
                        break;
                    }
                    let req = deq.pop_front().expect("front exists");
                    rows += req.n;
                    reqs.push(req);
                }
                deq.is_empty()
            }
            None => true,
        };
        self.total_rows -= rows;
        self.total_reqs -= reqs.len();
        if let Some(pos) = self.order.iter().position(|k| k == ckpt_key) {
            let key = self.order.remove(pos).expect("position in range");
            if drained {
                self.in_order.remove(&key);
            } else {
                self.order.push_back(key);
            }
        }
        if drained {
            self.by_ckpt.remove(ckpt_key);
        }
        reqs
    }
}

#[inline(always)]
fn mix64(mut z: u64) -> u64 {
    z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    z ^ (z >> 31)
}

#[inline]
fn shard_index(ckpt_id: u32, tokens: &[u8; N_CELLS]) -> usize {
    let mut h = mix64((ckpt_id as u64).wrapping_add(0x9e37_79b9_7f4a_7c15));
    for chunk in tokens.chunks_exact(8) {
        let v = u64::from_le_bytes(chunk.try_into().unwrap());
        h = mix64(h ^ v);
    }
    let tail = u16::from_le_bytes([tokens[88], tokens[89]]) as u64;
    h = mix64(h ^ tail);
    (h as usize) & (EVAL_CACHE_SHARDS - 1)
}

#[derive(Clone)]
struct CachedEval {
    indices: Vec<u16>,
    log_pi: Vec<f32>,
    value: f32,
}

struct EvalCacheShard {
    cap: usize,
    cursor: usize,
    map: HashMap<(u32, [u8; N_CELLS]), usize>,
    slots: Vec<(u32, [u8; N_CELLS], CachedEval)>,
}

impl EvalCacheShard {
    fn new(cap: usize) -> Self {
        Self {
            cap,
            cursor: 0,
            map: HashMap::with_capacity(cap.min(4096)),
            slots: Vec::with_capacity(cap.min(4096)),
        }
    }

    fn get_into(
        &self,
        ckpt_id: u32,
        tokens: &[u8; N_CELLS],
        legal: &[u8],
        legal_count: usize,
        out_log_pi: &mut [f32],
        out_value: &mut f32,
    ) -> bool {
        let Some(&slot_idx) = self.map.get(&(ckpt_id, *tokens)) else {
            return false;
        };
        let cached = &self.slots[slot_idx].2;
        if cached.indices.len() != legal_count {
            return false;
        }
        if !cached.indices.iter().all(|&a| legal[a as usize] != 0) {
            return false;
        }
        for (&a, &lp) in cached.indices.iter().zip(&cached.log_pi) {
            out_log_pi[a as usize] = lp;
        }
        *out_value = cached.value;
        true
    }

    fn insert_entry(&mut self, ckpt_id: u32, tokens: [u8; N_CELLS], entry: CachedEval) {
        if self.cap == 0 {
            return;
        }
        let key = (ckpt_id, tokens);
        if let Some(&slot_idx) = self.map.get(&key) {
            self.slots[slot_idx].2 = entry;
        } else if self.slots.len() < self.cap {
            let slot_idx = self.slots.len();
            self.slots.push((ckpt_id, tokens, entry));
            self.map.insert(key, slot_idx);
        } else {
            let slot_idx = self.cursor;
            self.cursor = (slot_idx + 1) % self.cap;
            let old_key = (self.slots[slot_idx].0, self.slots[slot_idx].1);
            self.map.remove(&old_key);
            self.slots[slot_idx] = (ckpt_id, tokens, entry);
            self.map.insert(key, slot_idx);
        }
    }
}

struct SparseEvalCache {
    max_entries: usize,
    shards: Vec<Mutex<EvalCacheShard>>,
}

impl SparseEvalCache {
    fn new(max_entries: usize) -> Self {
        let per_shard = if max_entries == 0 {
            0
        } else {
            max_entries.div_ceil(EVAL_CACHE_SHARDS).max(1)
        };
        let shards = (0..EVAL_CACHE_SHARDS)
            .map(|_| Mutex::new(EvalCacheShard::new(per_shard)))
            .collect();
        Self {
            max_entries,
            shards,
        }
    }

    fn get_into(
        &self,
        ckpt_id: u32,
        tokens: &[u8; N_CELLS],
        legal: &[u8],
        legal_count: usize,
        out_log_pi: &mut [f32],
        out_value: &mut f32,
    ) -> bool {
        if self.max_entries == 0 {
            return false;
        }
        let sh = shard_index(ckpt_id, tokens);
        self.shards[sh].lock().unwrap().get_into(
            ckpt_id,
            tokens,
            legal,
            legal_count,
            out_log_pi,
            out_value,
        )
    }

    fn insert(
        &self,
        ckpt_id: u32,
        tokens: [u8; N_CELLS],
        legal: &[u8],
        log_pi: &[f32],
        value: f32,
    ) {
        if self.max_entries == 0 {
            return;
        }
        let mut indices = Vec::with_capacity(48);
        let mut vals = Vec::with_capacity(48);
        for (a, (&lp, &m)) in log_pi.iter().zip(legal).enumerate() {
            if m != 0 {
                indices.push(a as u16);
                vals.push(lp);
            }
        }
        let entry = CachedEval {
            indices,
            log_pi: vals,
            value,
        };
        let sh = shard_index(ckpt_id, &tokens);
        self.shards[sh]
            .lock()
            .unwrap()
            .insert_entry(ckpt_id, tokens, entry);
    }
}

struct MoveCache {
    max_entries: usize,
    map: HashMap<(String, usize, Vec<u8>), usize>,
    fifo: VecDeque<(String, usize, Vec<u8>)>,
}

impl MoveCache {
    fn new(max_entries: usize) -> Self {
        Self {
            max_entries,
            map: HashMap::with_capacity(max_entries.min(4096)),
            fifo: VecDeque::with_capacity(max_entries.min(4096)),
        }
    }

    fn get(&self, ckpt_key: &str, evals: usize, state_bytes: &[u8]) -> Option<usize> {
        self.map
            .get(&(ckpt_key.to_string(), evals, state_bytes.to_vec()))
            .copied()
    }

    fn insert(&mut self, ckpt_key: &str, evals: usize, state_bytes: Vec<u8>, action: usize) {
        if self.max_entries == 0 {
            return;
        }
        let key = (ckpt_key.to_string(), evals, state_bytes);
        if self.map.insert(key.clone(), action).is_none() {
            self.fifo.push_back(key);
            while self.map.len() > self.max_entries {
                if let Some(oldest) = self.fifo.pop_front() {
                    self.map.remove(&oldest);
                } else {
                    break;
                }
            }
        }
    }
}

struct GpuResident {
    infer: Box<dyn Inference>,
    slots: HashMap<String, usize>,
    active_slot: usize,
}

/// Opens a fresh inference engine (primary slot) for a weights file.
pub type InferenceOpener = Arc<dyn Fn(&Path) -> Result<Box<dyn Inference>> + Send + Sync>;

struct GpuWorkerState {
    opener: InferenceOpener,
    paths: HashMap<String, PathBuf>,
    resident: Option<GpuResident>,
    /// Persistent gather buffers for coalesced multi-request batches.
    tok_buf: Vec<u8>,
    leg_buf: Vec<u8>,
}

impl GpuWorkerState {
    fn new(opener: InferenceOpener) -> Self {
        Self {
            opener,
            paths: HashMap::new(),
            resident: None,
            tok_buf: Vec::new(),
            leg_buf: Vec::new(),
        }
    }

    fn ensure_loaded(&mut self, ckpt_key: &str) -> Result<Precision> {
        let path = self
            .paths
            .get(ckpt_key)
            .cloned()
            .ok_or_else(|| anyhow!("Checkpoint {ckpt_key} not registered in GPU pool"))?;

        if let Some(res) = &mut self.resident {
            if let Some(&slot) = res.slots.get(ckpt_key) {
                if res.active_slot != slot {
                    res.infer.select_slot(slot)?;
                    res.active_slot = slot;
                }
                return Ok(res.infer.precision());
            }
            if res.slots.len() < MAX_RESIDENT_SLOTS {
                match res.infer.load_slot(&path) {
                    Ok(slot) => {
                        res.slots.insert(ckpt_key.to_string(), slot);
                        res.infer.select_slot(slot)?;
                        res.active_slot = slot;
                        return Ok(res.infer.precision());
                    }
                    Err(err)
                        if err.downcast_ref::<NetworkChanged>().is_some()
                            || err.downcast_ref::<OutOfMemory>().is_some() =>
                    {
                        tracing::info!(
                            ckpt = ckpt_key,
                            reason = %err,
                            "Reloading native CUDA engine for new ladder checkpoint"
                        );
                    }
                    Err(err) => return Err(err),
                }
            } else {
                // Slot pool full; clear extra slots and try reloading primary slot if compatible.
                res.infer.clear_slots();
                res.slots.clear();
                res.active_slot = 0;
                match res.infer.load(&path) {
                    Ok(()) => {
                        res.slots.insert(ckpt_key.to_string(), 0);
                        return Ok(res.infer.precision());
                    }
                    Err(err) if err.downcast_ref::<NetworkChanged>().is_some() => {}
                    Err(err) => return Err(err),
                }
            }
        }

        // Drop old model before opening fresh CUDA instance to free VRAM cleanly.
        self.resident = None;
        let infer = (self.opener)(&path)
            .with_context(|| format!("Failed to open native inference weights for {ckpt_key}"))?;
        let prec = infer.precision();
        let mut slots = HashMap::new();
        slots.insert(ckpt_key.to_string(), 0);
        self.resident = Some(GpuResident {
            infer,
            slots,
            active_slot: 0,
        });
        Ok(prec)
    }

    /// Run one coalesced batch into a fresh `Output` (shared by all requests via `Arc`), returning
    /// it with the pure inference time (excluding checkpoint slot switches / loads).
    fn run_batch(
        &mut self,
        ckpt_key: &str,
        reqs: &[EvalRequest],
        n: usize,
    ) -> Result<(Output, Duration)> {
        self.ensure_loaded(ckpt_key)?;
        let (tokens, legal): (&[u8], &[u8]) = if let [only] = reqs {
            (&only.tokens, &only.legal)
        } else {
            self.tok_buf.clear();
            self.leg_buf.clear();
            for r in reqs {
                self.tok_buf.extend_from_slice(&r.tokens);
                self.leg_buf.extend_from_slice(&r.legal);
            }
            (&self.tok_buf, &self.leg_buf)
        };
        let res = self.resident.as_mut().expect("resident model loaded");
        let mut out = Output::default();
        let started = Instant::now();
        res.infer
            .run_into(&Batch { n, tokens, legal }, EVAL_TAU, &mut out)?;
        let busy = started.elapsed();
        ensure!(
            out.log_pi.len() == n * N_ACTIONS && out.value.len() == n,
            "inference returned {} log_pi / {} value entries for a {n}-row batch",
            out.log_pi.len(),
            out.value.len()
        );
        Ok((out, busy))
    }
}

pub struct InferPool {
    device_info: DeviceInfo,
    precision_label: Mutex<String>,
    queue: Arc<(Mutex<SharedQueue>, Condvar)>,
    in_flight_searches: Arc<AtomicUsize>,
    abort: Arc<AtomicBool>,
    ckpt_ids: RwLock<HashMap<String, u32>>,
    eval_cache: Arc<SparseEvalCache>,
    move_cache: Arc<Mutex<MoveCache>>,
    stats: Arc<PoolStats>,
    handle: Mutex<Option<JoinHandle<()>>>,
}

struct SearchFlightGuard(Arc<InferPool>);

impl SearchFlightGuard {
    fn enter(pool: &Arc<InferPool>) -> Self {
        pool.in_flight_searches.fetch_add(1, Ordering::AcqRel);
        Self(Arc::clone(pool))
    }
}

impl Drop for SearchFlightGuard {
    fn drop(&mut self) {
        self.0.in_flight_searches.fetch_sub(1, Ordering::AcqRel);
        // Notify under the queue lock: the GPU thread evaluates `in_flight` inside its
        // `wait_timeout_while` predicate while holding this lock, so taking it here orders the
        // decrement before (or after) that check and the wakeup can never fall in between.
        let (lock, cv) = &*self.0.queue;
        let _guard = lock.lock().unwrap_or_else(|poisoned| poisoned.into_inner());
        cv.notify_one();
    }
}

impl InferPool {
    pub fn open_cuda(device_index: usize, abort: Arc<AtomicBool>) -> Result<Arc<Self>> {
        let device_info = tengen_infer::probe(Backend::Cuda, device_index)
            .with_context(|| format!("Failed to probe CUDA device {device_index}"))?;
        let opener: InferenceOpener =
            Arc::new(move |path: &Path| tengen_infer::open(Backend::Cuda, device_index, path));
        Self::open_with_backend(device_info, opener, abort)
    }

    /// Open a pool over an arbitrary inference backend (CUDA in production; CPU or test doubles
    /// for hardware-free benchmarks and unit tests).
    pub fn open_with_backend(
        device_info: DeviceInfo,
        opener: InferenceOpener,
        abort: Arc<AtomicBool>,
    ) -> Result<Arc<Self>> {
        let queue = Arc::new((Mutex::new(SharedQueue::default()), Condvar::new()));
        let in_flight_searches = Arc::new(AtomicUsize::new(0));
        let eval_cache = Arc::new(SparseEvalCache::new(MAX_SPARSE_CACHE_ENTRIES));
        let move_cache = Arc::new(Mutex::new(MoveCache::new(MAX_MOVE_CACHE_ENTRIES)));
        let stats = Arc::new(PoolStats::default());
        let tuning = CoalesceTuning::from_env();

        let ctx = GpuLoopCtx {
            queue: Arc::clone(&queue),
            in_flight_searches: Arc::clone(&in_flight_searches),
            abort: Arc::clone(&abort),
            stats: Arc::clone(&stats),
            tuning,
        };
        let state = GpuWorkerState::new(opener);
        let handle = thread::Builder::new()
            .name("tengen-ladder-gpu".into())
            .spawn(move || gpu_worker_loop(state, ctx))
            .context("Failed to spawn GPU batcher thread")?;

        Ok(Arc::new(Self {
            device_info,
            precision_label: Mutex::new("fp16".into()),
            queue,
            in_flight_searches,
            abort,
            ckpt_ids: RwLock::new(HashMap::new()),
            eval_cache,
            move_cache,
            stats,
            handle: Mutex::new(Some(handle)),
        }))
    }

    /// Snapshot of the pool's cache / GPU batching counters.
    pub fn stats(&self) -> PoolStatsSnapshot {
        self.stats.snapshot()
    }

    fn ckpt_id(&self, ckpt_key: &str) -> u32 {
        if let Some(&id) = self.ckpt_ids.read().unwrap().get(ckpt_key) {
            return id;
        }
        let mut w = self.ckpt_ids.write().unwrap();
        if let Some(&id) = w.get(ckpt_key) {
            return id;
        }
        let next = (w.len() as u32).saturating_add(1);
        w.insert(ckpt_key.to_string(), next);
        next
    }

    pub fn device_info(&self) -> &DeviceInfo {
        &self.device_info
    }

    pub fn precision_name(&self) -> String {
        self.precision_label
            .lock()
            .map(|g| g.clone())
            .unwrap_or_else(|_| "fp16".into())
    }

    /// Register and eagerly validate a checkpoint on the CUDA device.
    pub fn register_checkpoint(&self, ckpt_key: String, weights_path: PathBuf) -> Result<()> {
        ensure!(
            !self.abort.load(Ordering::Relaxed),
            "GPU inference aborted"
        );
        let (tx, rx) = mpsc::sync_channel(1);
        {
            let (lock, cv) = &*self.queue;
            let mut q = lock.lock().unwrap();
            ensure!(!q.closed, "GPU inference pool is shut down");
            q.controls.push_back(ControlMsg::Register {
                ckpt_key,
                weights_path,
                reply: tx,
            });
            cv.notify_one();
        }
        let prec = rx
            .recv()
            .context("GPU thread dropped register reply")??;
        let label = match prec {
            Precision::Float32 => "fp32",
            Precision::BFloat16 => "bf16",
            Precision::Float16 => "fp16",
        };
        if let Ok(mut g) = self.precision_label.lock() {
            *g = label.to_string();
        }
        Ok(())
    }

    /// Evaluate a wave of `(tokens, legal)` rows for `ckpt_key`, serving hits from `SparseEvalCache`
    /// (16 shards, exact orientation), de-duplicating identical rows within the wave, and
    /// coalescing the remaining misses on the GPU thread.
    pub fn eval_wave(
        &self,
        ckpt_key: &str,
        n: usize,
        tokens: &[u8],
        legal: &[u8],
    ) -> Result<(Vec<f32>, Vec<f32>)> {
        ensure!(tokens.len() == n * N_CELLS, "tokens length mismatch");
        ensure!(legal.len() == n * N_ACTIONS, "legal length mismatch");

        let ckpt_id = self.ckpt_id(ckpt_key);
        let mut log_pi_out = vec![ILLEGAL_LOG_PI; n * N_ACTIONS];
        let mut value_out = vec![0.0f32; n];
        // These stay unallocated on the all-hit path (`Vec::new` / `HashMap::new` do not allocate).
        let mut miss_indices: Vec<usize> = Vec::new();
        let mut dup_map: HashMap<([u8; N_CELLS], u16, u64), usize> = HashMap::new();
        let mut dup_targets: Vec<(usize, usize)> = Vec::new();
        let mut hits = 0u64;

        for i in 0..n {
            let tok = &tokens[i * N_CELLS..(i + 1) * N_CELLS];
            let leg = &legal[i * N_ACTIONS..(i + 1) * N_ACTIONS];
            let mut tok_arr = [0u8; N_CELLS];
            tok_arr.copy_from_slice(tok);
            let legal_count = leg.iter().filter(|&&m| m != 0).count();
            let row_out = &mut log_pi_out[i * N_ACTIONS..(i + 1) * N_ACTIONS];
            if self.eval_cache.get_into(
                ckpt_id,
                &tok_arr,
                leg,
                legal_count,
                row_out,
                &mut value_out[i],
            ) {
                hits += 1;
                continue;
            }
            let mut legal_sig = 0u64;
            for (a, &m) in leg.iter().enumerate() {
                if m != 0 {
                    legal_sig ^= mix64((a as u64).wrapping_add(1));
                }
            }
            let dedup_key = (tok_arr, legal_count as u16, legal_sig);
            if let Some(&first_miss_pos) = dup_map.get(&dedup_key) {
                let first = miss_indices[first_miss_pos];
                if &legal[first * N_ACTIONS..(first + 1) * N_ACTIONS] == leg {
                    dup_targets.push((i, first_miss_pos));
                    continue;
                }
            } else {
                dup_map.insert(dedup_key, miss_indices.len());
            }
            miss_indices.push(i);
        }

        let n_misses = miss_indices.len();
        self.stats.cache_hits.fetch_add(hits, Ordering::Relaxed);
        self.stats
            .cache_misses
            .fetch_add((n_misses + dup_targets.len()) as u64, Ordering::Relaxed);
        self.stats
            .dedup_hits
            .fetch_add(dup_targets.len() as u64, Ordering::Relaxed);
        if n_misses == 0 {
            return Ok((log_pi_out, value_out));
        }

        // Enqueue every chunk before waiting so a >MAX_INFER_BATCH wave pipelines on the GPU.
        let mut pending = Vec::with_capacity(n_misses.div_ceil(MAX_INFER_BATCH));
        for chunk in miss_indices.chunks(MAX_INFER_BATCH) {
            let mut chunk_tokens = Vec::with_capacity(chunk.len() * N_CELLS);
            let mut chunk_legal = Vec::with_capacity(chunk.len() * N_ACTIONS);
            for &i in chunk {
                chunk_tokens.extend_from_slice(&tokens[i * N_CELLS..(i + 1) * N_CELLS]);
                chunk_legal.extend_from_slice(&legal[i * N_ACTIONS..(i + 1) * N_ACTIONS]);
            }
            pending.push(self.submit_gpu(ckpt_key, chunk.len(), chunk_tokens, chunk_legal)?);
        }
        let mut replies = Vec::with_capacity(pending.len());
        for rx in pending {
            replies.push(rx.recv().context("GPU thread dropped eval reply")??);
        }

        for (miss_pos, &orig_idx) in miss_indices.iter().enumerate() {
            let rows = &replies[miss_pos / MAX_INFER_BATCH];
            let r = miss_pos % MAX_INFER_BATCH;
            let lp_src = rows.log_pi_row(r);
            let v_src = rows.value(r);
            let leg_src = &legal[orig_idx * N_ACTIONS..(orig_idx + 1) * N_ACTIONS];
            let dst = &mut log_pi_out[orig_idx * N_ACTIONS..(orig_idx + 1) * N_ACTIONS];
            for a in 0..N_ACTIONS {
                if leg_src[a] != 0 {
                    dst[a] = lp_src[a];
                }
            }
            value_out[orig_idx] = v_src;
            let mut tok_arr = [0u8; N_CELLS];
            tok_arr.copy_from_slice(&tokens[orig_idx * N_CELLS..(orig_idx + 1) * N_CELLS]);
            self.eval_cache
                .insert(ckpt_id, tok_arr, leg_src, lp_src, v_src);
        }
        // Duplicates share the identical legal mask, so copying the finished row is exact.
        for (orig_idx, first_miss_pos) in dup_targets {
            let src_idx = miss_indices[first_miss_pos];
            log_pi_out.copy_within(
                src_idx * N_ACTIONS..(src_idx + 1) * N_ACTIONS,
                orig_idx * N_ACTIONS,
            );
            value_out[orig_idx] = value_out[src_idx];
        }

        Ok((log_pi_out, value_out))
    }

    fn submit_gpu(
        &self,
        ckpt_key: &str,
        n: usize,
        tokens: Vec<u8>,
        legal: Vec<u8>,
    ) -> Result<mpsc::Receiver<EvalReply>> {
        ensure!(
            !self.abort.load(Ordering::Relaxed),
            "GPU inference aborted"
        );
        let (tx, rx) = mpsc::sync_channel(1);
        let (lock, cv) = &*self.queue;
        let mut q = lock.lock().unwrap();
        ensure!(!q.closed, "GPU inference pool is shut down");
        q.push_request(
            ckpt_key,
            EvalRequest {
                n,
                tokens,
                legal,
                enqueued_at: Instant::now(),
                reply: tx,
            },
        );
        cv.notify_one();
        Ok(rx)
    }

    pub fn shutdown(&self) {
        {
            let (lock, cv) = &*self.queue;
            let mut q = lock.lock().unwrap();
            if !q.closed {
                q.closed = true;
                q.controls.push_back(ControlMsg::Shutdown);
                cv.notify_all();
            }
        }
        if let Some(h) = self.handle.lock().unwrap().take() {
            let _ = h.join();
        }
    }
}

impl Drop for InferPool {
    fn drop(&mut self) {
        self.shutdown();
    }
}

fn drain_all_waiters(queue: &(Mutex<SharedQueue>, Condvar), extra: Vec<EvalRequest>) {
    for r in extra {
        let _ = r.reply.send(Err(anyhow!("GPU pool shutting down")));
    }
    let (lock, _) = queue;
    let mut q = lock.lock().unwrap();
    q.closed = true;
    q.total_rows = 0;
    q.total_reqs = 0;
    q.order.clear();
    q.in_order.clear();
    for (_, mut deq) in q.by_ckpt.drain() {
        while let Some(r) = deq.pop_front() {
            let _ = r.reply.send(Err(anyhow!("GPU pool shutting down")));
        }
    }
    while let Some(c) = q.controls.pop_front() {
        if let ControlMsg::Register { reply, .. } = c {
            let _ = reply.send(Err(anyhow!("GPU pool shutting down")));
        }
    }
}

struct GpuLoopCtx {
    queue: Arc<(Mutex<SharedQueue>, Condvar)>,
    in_flight_searches: Arc<AtomicUsize>,
    abort: Arc<AtomicBool>,
    stats: Arc<PoolStats>,
    tuning: CoalesceTuning,
}

fn gpu_worker_loop(mut state: GpuWorkerState, ctx: GpuLoopCtx) {
    let GpuLoopCtx {
        queue,
        in_flight_searches,
        abort,
        stats,
        tuning,
    } = ctx;
    let mut preferred_ckpt: Option<String> = None;
    let mut ema_rows_per_req = INITIAL_EMA_ROWS_PER_REQ;
    let mut ema_batch_us = INITIAL_EMA_BATCH_US;

    loop {
        if abort.load(Ordering::Relaxed) {
            drain_all_waiters(&queue, Vec::new());
            return;
        }
        let (controls, batch_reqs, ckpt_key) = {
            let (lock, cv) = &*queue;
            let mut q = lock.lock().unwrap();
            loop {
                if abort.load(Ordering::Relaxed) || q.closed {
                    drop(q);
                    drain_all_waiters(&queue, Vec::new());
                    return;
                }
                if !q.controls.is_empty() {
                    break;
                }
                if q.total_rows > 0 {
                    let in_flight = in_flight_searches.load(Ordering::Acquire);
                    if should_coalesce(&q, in_flight, ema_rows_per_req) {
                        let wait = tuning.wait(ema_batch_us);
                        let started = Instant::now();
                        let (guard, _) = cv
                            .wait_timeout_while(q, wait, |q| {
                                let cur_in_flight = in_flight_searches.load(Ordering::Acquire);
                                !q.closed
                                    && !abort.load(Ordering::Relaxed)
                                    && should_coalesce(q, cur_in_flight, ema_rows_per_req)
                            })
                            .unwrap();
                        q = guard;
                        stats
                            .coalesce_wait_us
                            .fetch_add(started.elapsed().as_micros() as u64, Ordering::Relaxed);
                    }
                    break;
                }
                let (guard, _) = cv
                    .wait_timeout(q, Duration::from_millis(200))
                    .unwrap();
                q = guard;
            }

            let controls: Vec<ControlMsg> = q.controls.drain(..).collect();
            let picked_key =
                q.pick_ckpt(preferred_ckpt.as_deref(), Instant::now(), STARVATION_WAIT);
            let reqs = match &picked_key {
                Some(key) => q.take_batch(key, MAX_INFER_BATCH),
                None => Vec::new(),
            };
            (controls, reqs, picked_key)
        };

        for ctrl in controls {
            match ctrl {
                ControlMsg::Register {
                    ckpt_key,
                    weights_path,
                    reply,
                } => {
                    state.paths.insert(ckpt_key.clone(), weights_path);
                    let res = state.ensure_loaded(&ckpt_key);
                    let _ = reply.send(res);
                }
                ControlMsg::Shutdown => {
                    drain_all_waiters(&queue, batch_reqs);
                    return;
                }
            }
        }

        let Some(key) = ckpt_key else {
            continue;
        };
        if batch_reqs.is_empty() {
            continue;
        }
        let total_n: usize = batch_reqs.iter().map(|r| r.n).sum();
        let result = state.run_batch(&key, &batch_reqs, total_n);
        preferred_ckpt = Some(key);
        match result {
            Ok((out, busy)) => {
                let busy_us = busy.as_secs_f64() * 1e6;
                stats.gpu_batches.fetch_add(1, Ordering::Relaxed);
                stats
                    .gpu_reqs
                    .fetch_add(batch_reqs.len() as u64, Ordering::Relaxed);
                stats.gpu_rows.fetch_add(total_n as u64, Ordering::Relaxed);
                stats
                    .gpu_busy_us
                    .fetch_add(busy_us.round() as u64, Ordering::Relaxed);
                let rows_per_req = total_n as f64 / batch_reqs.len() as f64;
                ema_rows_per_req += EMA_ALPHA * (rows_per_req - ema_rows_per_req);
                ema_batch_us += EMA_ALPHA * (busy_us - ema_batch_us);

                let out = Arc::new(out);
                let mut off = 0usize;
                for r in batch_reqs {
                    let rows = BatchRows {
                        out: Arc::clone(&out),
                        off,
                        n: r.n,
                    };
                    off += r.n;
                    let _ = r.reply.send(Ok(rows));
                }
            }
            Err(err) => {
                let msg = format!("{err:#}");
                for r in batch_reqs {
                    let _ = r.reply.send(Err(anyhow!("{msg}")));
                }
            }
        }
    }
}

/// Neural-network ladder player for a specific `(ckpt_key, evals)` backed by the shared `InferPool`.
pub struct NativeNetworkPlayer {
    pool: Arc<InferPool>,
    ckpt_key: String,
    evals: usize,
    leaf_tokens: Vec<u8>,
    leaf_legal: Vec<u8>,
    searcher: Option<StatefulGumbelSearcher>,
    search_opts: SearchOptions,
    tracked_state: Option<XiangqiState>,
    tracked_moves: Vec<String>,
}

fn derive_delta_actions(
    tracked_state: Option<&XiangqiState>,
    tracked_moves: &[String],
    state: &XiangqiState,
    moves: &[String],
) -> Option<Vec<usize>> {
    let prev = tracked_state?;
    if moves.len() <= tracked_moves.len() || moves[..tracked_moves.len()] != *tracked_moves {
        return None;
    }
    let mut cursor = prev.clone();
    let mut delta = Vec::with_capacity(moves.len() - tracked_moves.len());
    for mv in &moves[tracked_moves.len()..] {
        let act = cursor.uci_to_action(mv).ok()?;
        if !cursor.legal_actions(EVAL_MAX_MOVES).contains(&act) {
            return None;
        }
        cursor.step_in_place(act);
        delta.push(act);
    }
    if cursor.to_bytes() != state.to_bytes() {
        return None;
    }
    Some(delta)
}

impl NativeNetworkPlayer {
    /// Default-search player (kept for API compatibility; the runner uses `with_search_options`).
    #[allow(dead_code)]
    pub fn new(pool: Arc<InferPool>, ckpt_key: String, evals: usize) -> Self {
        Self::with_tree_reuse(pool, ckpt_key, evals, true)
    }

    #[allow(dead_code)]
    pub fn with_tree_reuse(
        pool: Arc<InferPool>,
        ckpt_key: String,
        evals: usize,
        tree_reuse: bool,
    ) -> Self {
        Self::with_search_options(
            pool,
            ckpt_key,
            evals,
            tree_reuse,
            LadderSearchParams::default().search_options(),
        )
    }

    /// Build a player whose tree-reuse searcher uses `opts` (reuse budget accounting, leaves per
    /// wave, smart pruning). Without tree reuse the legacy cold-search path is used unchanged.
    pub fn with_search_options(
        pool: Arc<InferPool>,
        ckpt_key: String,
        evals: usize,
        tree_reuse: bool,
        opts: SearchOptions,
    ) -> Self {
        let searcher = tree_reuse.then(|| {
            let mut s = StatefulGumbelSearcher::new(
                GameKind::Xiangqi,
                EVAL_MAX_MOVES,
                0.0,
                MAX_CONSIDERED_ACTIONS,
                C_VISIT,
                C_SCALE,
                true,
                false,
            );
            s.set_search_options(opts);
            s
        });
        Self {
            pool,
            ckpt_key,
            evals,
            leaf_tokens: Vec::new(),
            leaf_legal: Vec::new(),
            searcher,
            search_opts: opts,
            tracked_state: None,
            tracked_moves: Vec::new(),
        }
    }

    /// Tree-reuse counters of this player's searcher (`None` without tree reuse).
    #[allow(dead_code)] // read by examples/bench_ladder.rs and unit tests
    pub fn reuse_stats(&self) -> Option<ReuseStats> {
        self.searcher.as_ref().map(StatefulGumbelSearcher::stats)
    }

    /// Search options applied to the tree-reuse searcher.
    #[allow(dead_code)] // read by examples/bench_ladder.rs and unit tests
    pub fn search_options(&self) -> SearchOptions {
        self.search_opts
    }

    fn select_action_reused(&mut self, state: &XiangqiState, moves: &[String]) -> Result<usize> {
        ensure!(
            !self.pool.abort.load(Ordering::Relaxed),
            "Native ladder player aborted"
        );
        ensure!(
            !state.legal_actions(EVAL_MAX_MOVES).is_empty(),
            "non-terminal Xiangqi state has no legal moves"
        );
        let delta = derive_delta_actions(
            self.tracked_state.as_ref(),
            &self.tracked_moves,
            state,
            moves,
        );
        let searcher = self
            .searcher
            .as_mut()
            .expect("select_action_reused requires searcher");
        let actions_since_last = match delta {
            Some(ref d) => d.as_slice(),
            None => {
                searcher.reset();
                &[]
            }
        };
        let pool = &self.pool;
        let ckpt_key = &self.ckpt_key;
        let evals = self.evals;
        let game_state = GameState::Xiangqi(Box::new(state.clone()));
        let (chosen, _hit) = searcher.search_turn(
            &game_state,
            actions_since_last,
            evals,
            false,
            0,
            |n, toks, legal| pool.eval_wave(ckpt_key, n, toks, legal),
        )?;
        self.tracked_state = Some(state.clone());
        self.tracked_moves = moves.to_vec();
        Ok(chosen)
    }

    fn select_action(&mut self, state: &XiangqiState) -> Result<usize> {
        ensure!(
            !self.pool.abort.load(Ordering::Relaxed),
            "Native ladder player aborted"
        );
        let state_bytes = state.to_bytes();
        if let Some(act) = self
            .pool
            .move_cache
            .lock()
            .unwrap()
            .get(&self.ckpt_key, self.evals, &state_bytes)
        {
            return Ok(act);
        }

        let acts = state.legal_actions(EVAL_MAX_MOVES);
        ensure!(!acts.is_empty(), "non-terminal Xiangqi state has no legal moves");
        if acts.len() == 1 {
            let act = acts[0];
            self.pool
                .move_cache
                .lock()
                .unwrap()
                .insert(&self.ckpt_key, self.evals, state_bytes, act);
            return Ok(act);
        }

        let mut root_tokens = vec![0u8; N_CELLS];
        let mut root_legal = vec![0u8; N_ACTIONS];
        state.encode_tokens_into(&mut root_tokens);
        state.legal_mask_into(EVAL_MAX_MOVES, &mut root_legal);

        let (root_lp, root_val) =
            self.pool
                .eval_wave(&self.ckpt_key, 1, &root_tokens, &root_legal)?;

        let chosen = if self.evals <= 1 {
            let mut d_legal = vec![0u8; N_ACTIONS];
            state.admissible_fast_mask_into(EVAL_MAX_MOVES, &root_legal, &mut d_legal);
            let mut best_a = acts[0];
            let mut best_v = f32::NEG_INFINITY;
            let mut found = false;
            for &a in &acts {
                if d_legal[a] != 0 {
                    let v = root_lp[a];
                    if !found || v > best_v {
                        best_v = v;
                        best_a = a;
                        found = true;
                    }
                }
            }
            best_a
        } else {
            let roots = vec![GameState::Xiangqi(Box::new(state.clone()))];
            let mut forest = RustGumbelForest::new(
                GameKind::Xiangqi,
                roots,
                &root_lp,
                &root_val,
                EVAL_MAX_MOVES,
                0.0,
                self.evals,
                MAX_CONSIDERED_ACTIONS,
                C_VISIT,
                C_SCALE,
                false,
                true,
                false,
                0,
            );
            while let Some(n) = forest.next_pending_into(&mut self.leaf_tokens, &mut self.leaf_legal)
            {
                let (leaf_lp, leaf_val) =
                    self.pool
                        .eval_wave(&self.ckpt_key, n, &self.leaf_tokens, &self.leaf_legal)?;
                forest.apply_evals(&leaf_lp, &leaf_val);
            }
            let (actions, _, _, _) = forest.finish();
            actions[0]
        };

        self.pool
            .move_cache
            .lock()
            .unwrap()
            .insert(&self.ckpt_key, self.evals, state_bytes, chosen);
        Ok(chosen)
    }
}

impl LadderPlayer for NativeNetworkPlayer {
    fn new_game(&mut self) -> Result<()> {
        if let Some(searcher) = &mut self.searcher {
            searcher.reset();
        }
        self.tracked_state = None;
        self.tracked_moves.clear();
        Ok(())
    }

    fn best_move(&mut self, state: &XiangqiState, moves: &[String]) -> Result<Option<String>> {
        let _flight = SearchFlightGuard::enter(&self.pool);
        let act = if self.searcher.is_some() {
            self.select_action_reused(state, moves)?
        } else {
            self.select_action(state)?
        };
        let uci = state
            .action_to_uci(act)
            .map_err(|e| anyhow!("action_to_uci({act}) failed: {e}"))?;
        Ok(Some(uci))
    }
}

/// Parse `--device` into a CUDA ordinal without probing hardware (`Ok(None)` for `cpu`).
pub fn parse_cuda_device_ordinal(device: &str) -> Result<Option<usize>> {
    let d = device.trim();
    if d.eq_ignore_ascii_case("cpu") {
        return Ok(None);
    }
    if d.eq_ignore_ascii_case("auto") || d.eq_ignore_ascii_case("cuda") {
        return Ok(Some(0));
    }
    if let Some(rest) = d.strip_prefix("cuda:") {
        ensure!(
            !rest.is_empty() && rest.chars().all(|c| c.is_ascii_digit()),
            "Unsupported --device {d:?}: expected auto, cpu, cuda, or cuda:<index>"
        );
        let idx = rest
            .parse::<usize>()
            .with_context(|| format!("Invalid CUDA device index in {d:?}"))?;
        return Ok(Some(idx));
    }
    bail!("Unsupported --device {d:?}: expected auto, cpu, cuda, or cuda:<index>");
}

/// Probe whether `tengen-infer` CUDA is available on `device` (returns `None` for `cpu`).
pub fn probe_native_cuda_index(device: &str) -> Result<Option<usize>> {
    let Some(idx) = parse_cuda_device_ordinal(device)? else {
        return Ok(None);
    };
    let _info = tengen_infer::probe(Backend::Cuda, idx)?;
    Ok(Some(idx))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Deterministic, hardware-free network with resident slot support.
    struct MockNet {
        slots: usize,
        runs: Arc<AtomicUsize>,
    }

    impl Inference for MockNet {
        fn load(&mut self, _weights: &Path) -> Result<()> {
            Ok(())
        }

        fn run(&mut self, batch: &Batch, _tau: f32) -> Result<Output> {
            self.runs.fetch_add(1, Ordering::SeqCst);
            let mut out = Output {
                log_pi: vec![f32::NEG_INFINITY; batch.n * N_ACTIONS],
                value: vec![0.0; batch.n],
                draw: vec![0.0; batch.n],
            };
            for b in 0..batch.n {
                let toks = &batch.tokens[b * N_CELLS..(b + 1) * N_CELLS];
                let mut h = 0x1234_5678u64;
                for &t in toks {
                    h = mix64(h ^ t as u64);
                }
                out.value[b] = ((h % 1000) as f32 / 1000.0 - 0.5) * 0.6;
                for a in 0..N_ACTIONS {
                    if batch.legal[b * N_ACTIONS + a] != 0 {
                        out.log_pi[b * N_ACTIONS + a] =
                            -((mix64(h ^ a as u64) % 4096) as f32) / 1024.0;
                    }
                }
            }
            Ok(out)
        }

        fn precision(&self) -> Precision {
            Precision::Float32
        }

        fn device(&self) -> DeviceInfo {
            mock_device()
        }

        fn load_slot(&mut self, _weights: &Path) -> Result<usize> {
            self.slots += 1;
            Ok(self.slots)
        }

        fn select_slot(&mut self, _slot: usize) -> Result<()> {
            Ok(())
        }
    }

    fn mock_device() -> DeviceInfo {
        DeviceInfo {
            name: "mock".into(),
            memory_bytes: 0,
            uuid: String::new(),
            driver_version: String::new(),
        }
    }

    fn mock_pool(ckpts: &[&str]) -> (Arc<InferPool>, Arc<AtomicUsize>) {
        let runs = Arc::new(AtomicUsize::new(0));
        let runs_for_opener = Arc::clone(&runs);
        let opener: InferenceOpener = Arc::new(move |_p: &Path| {
            Ok(Box::new(MockNet {
                slots: 0,
                runs: Arc::clone(&runs_for_opener),
            }) as Box<dyn Inference>)
        });
        let pool =
            InferPool::open_with_backend(mock_device(), opener, Arc::new(AtomicBool::new(false)))
                .unwrap();
        for c in ckpts {
            pool.register_checkpoint(c.to_string(), PathBuf::from(format!("/mock/{c}.bin")))
                .unwrap();
        }
        (pool, runs)
    }

    fn req(n: usize, enqueued_at: Instant) -> (EvalRequest, mpsc::Receiver<EvalReply>) {
        let (tx, rx) = mpsc::sync_channel(1);
        (
            EvalRequest {
                n,
                tokens: vec![0; n * N_CELLS],
                legal: vec![0; n * N_ACTIONS],
                enqueued_at,
                reply: tx,
            },
            rx,
        )
    }

    fn assert_queue_invariants(q: &SharedQueue) {
        let unique: HashSet<&String> = q.order.iter().collect();
        assert_eq!(unique.len(), q.order.len(), "order must not hold duplicate keys");
        assert_eq!(q.in_order.len(), q.order.len());
        for k in &q.order {
            assert!(q.in_order.contains(k));
            assert!(q.by_ckpt.get(k).is_some_and(|d| !d.is_empty()), "{k} queued but empty");
        }
        assert_eq!(q.by_ckpt.len(), q.order.len(), "drained checkpoints must be removed");
        let rows: usize = q.by_ckpt.values().flatten().map(|r| r.n).sum();
        let reqs: usize = q.by_ckpt.values().map(VecDeque::len).sum();
        assert_eq!(q.total_rows, rows);
        assert_eq!(q.total_reqs, reqs);
    }

    #[test]
    fn test_shared_queue_order_stays_unique_under_preferred_refill() {
        let mut q = SharedQueue::default();
        let t0 = Instant::now();
        let mut rxs = Vec::new();
        // The preferred checkpoint keeps refilling between every pick (the old code appended a
        // duplicate `order` entry on each refill and never removed it).
        for round in 0..200 {
            let (r, rx) = req(4, t0);
            rxs.push(rx);
            q.push_request("A", r);
            if round % 3 == 0 {
                let (r, rx) = req(2, t0);
                rxs.push(rx);
                q.push_request("A", r);
            }
            assert_queue_invariants(&q);
            let key = q.pick_ckpt(Some("A"), t0, STARVATION_WAIT).unwrap();
            assert_eq!(key, "A");
            let batch = q.take_batch(&key, MAX_INFER_BATCH);
            assert!(!batch.is_empty());
            assert_queue_invariants(&q);
            assert!(q.order.is_empty());
        }

        // Partial drain rotates the key to the back without duplicating it.
        for _ in 0..3 {
            let (r, rx) = req(200, t0);
            rxs.push(rx);
            q.push_request("A", r);
        }
        let (r, rx) = req(1, t0);
        rxs.push(rx);
        q.push_request("B", r);
        assert_eq!(q.order, VecDeque::from(["A".to_string(), "B".to_string()]));
        let batch = q.take_batch("A", MAX_INFER_BATCH);
        assert_eq!(batch.len(), 1, "200 + 200 rows exceed the 256-row batch cap");
        assert_eq!(q.order, VecDeque::from(["B".to_string(), "A".to_string()]));
        assert_queue_invariants(&q);
        q.take_batch("B", MAX_INFER_BATCH);
        q.take_batch("A", MAX_INFER_BATCH);
        q.take_batch("A", MAX_INFER_BATCH);
        assert_queue_invariants(&q);
        assert!(q.order.is_empty() && q.by_ckpt.is_empty());
        assert_eq!((q.total_rows, q.total_reqs), (0, 0));
    }

    #[test]
    fn test_shared_queue_preferred_yields_to_starving_checkpoint() {
        let mut q = SharedQueue::default();
        let now = Instant::now();
        let fresh = now;
        let waited = |us: u64| now.checked_sub(Duration::from_micros(us)).unwrap();
        let mut rxs = Vec::new();

        // B queued 1.0 ms ago: below the 1.5 ms threshold, so the resident A keeps the GPU.
        let (r, rx) = req(1, waited(1000));
        rxs.push(rx);
        q.push_request("B", r);
        let (r, rx) = req(8, fresh);
        rxs.push(rx);
        q.push_request("A", r);
        assert_eq!(q.pick_ckpt(Some("A"), now, STARVATION_WAIT).as_deref(), Some("A"));

        // Once B's oldest request has waited > 1.5 ms it pre-empts the preferred checkpoint.
        let later = now + Duration::from_micros(600);
        assert_eq!(q.pick_ckpt(Some("A"), later, STARVATION_WAIT).as_deref(), Some("B"));

        // Starvation is judged on the oldest request, even when B has newer ones queued too.
        let mut q2 = SharedQueue::default();
        let (r, rx) = req(1, waited(2000));
        rxs.push(rx);
        q2.push_request("B", r);
        let (r, rx) = req(1, fresh);
        rxs.push(rx);
        q2.push_request("B", r);
        let (r, rx) = req(1, fresh);
        rxs.push(rx);
        q2.push_request("A", r);
        assert_eq!(q2.pick_ckpt(Some("A"), now, STARVATION_WAIT).as_deref(), Some("B"));

        // Without a usable preference, the checkpoint with the oldest request is served first.
        let mut q3 = SharedQueue::default();
        let (r, rx) = req(1, waited(50));
        rxs.push(rx);
        q3.push_request("C", r);
        let (r, rx) = req(1, waited(90));
        rxs.push(rx);
        q3.push_request("D", r);
        assert_eq!(q3.pick_ckpt(None, now, STARVATION_WAIT).as_deref(), Some("D"));
        assert_eq!(q3.pick_ckpt(Some("gone"), now, STARVATION_WAIT).as_deref(), Some("D"));
        assert_eq!(SharedQueue::default().pick_ckpt(Some("A"), now, STARVATION_WAIT), None);
    }

    #[test]
    fn test_coalesce_policy_defaults_match_previous_fixed_window() {
        let tuning = CoalesceTuning { fixed_wait: None };
        assert_eq!(tuning.wait(INITIAL_EMA_BATCH_US), Duration::from_micros(120));
        assert_eq!(tuning.wait(10_000.0), Duration::from_micros(350));
        assert_eq!(tuning.wait(1_000.0), Duration::from_micros(250));
        assert_eq!(
            CoalesceTuning {
                fixed_wait: Some(Duration::from_micros(77))
            }
            .wait(10_000.0),
            Duration::from_micros(77)
        );
        // in_flight * 16 rows (previous policy), floored at 32 and capped at the batch limit.
        assert_eq!(coalesce_target(2, INITIAL_EMA_ROWS_PER_REQ), 32);
        assert_eq!(coalesce_target(8, INITIAL_EMA_ROWS_PER_REQ), 128);
        assert_eq!(coalesce_target(64, INITIAL_EMA_ROWS_PER_REQ), MAX_INFER_BATCH);
        assert_eq!(coalesce_target(8, 1.0), 32);
    }

    #[test]
    fn test_pool_stats_count_cache_hits_misses_and_dedup() {
        let (pool, runs) = mock_pool(&["ck"]);
        let mut s = XiangqiState::initial();
        let mut tok = [0u8; N_CELLS];
        let mut leg = [0u8; N_ACTIONS];
        let mut rows_t = Vec::new();
        let mut rows_l = Vec::new();
        s.encode_and_legal_into(EVAL_MAX_MOVES, &mut tok, &mut leg, &mut Vec::new());
        let (t0, l0) = (tok, leg);
        let a = s.uci_to_action("b2e2").unwrap();
        s.step_in_place(a);
        s.encode_and_legal_into(EVAL_MAX_MOVES, &mut tok, &mut leg, &mut Vec::new());
        // Wave: [p0, p1, p0] -> 3 cache misses, 1 of them de-duplicated, 2 GPU rows.
        for (t, l) in [(&t0, &l0), (&tok, &leg), (&t0, &l0)] {
            rows_t.extend_from_slice(t);
            rows_l.extend_from_slice(l);
        }
        let (lp, val) = pool.eval_wave("ck", 3, &rows_t, &rows_l).unwrap();
        let st = pool.stats();
        assert_eq!(st.cache_hits, 0);
        assert_eq!(st.cache_misses, 3);
        assert_eq!(st.dedup_hits, 1);
        assert_eq!(st.gpu_batches, 1);
        assert_eq!(st.gpu_reqs, 1);
        assert_eq!(st.gpu_rows, 2);
        assert_eq!(runs.load(Ordering::SeqCst), 1);
        assert_eq!(&lp[..N_ACTIONS], &lp[2 * N_ACTIONS..]);
        assert_eq!(val[0], val[2]);
        for (a, &m) in l0.iter().enumerate() {
            assert_eq!(lp[a] > ILLEGAL_LOG_PI, m != 0);
        }

        // Same wave again: all rows are served by the sparse cache, bit-identical, no GPU call.
        let (lp2, val2) = pool.eval_wave("ck", 3, &rows_t, &rows_l).unwrap();
        assert_eq!((lp2, val2), (lp, val));
        let st2 = pool.stats();
        assert_eq!(st2.cache_hits, 3);
        assert_eq!(st2.cache_misses, 3);
        assert_eq!(st2.gpu_batches, 1);
        assert_eq!(runs.load(Ordering::SeqCst), 1);
        assert!((st2.cache_hit_rate() - 0.5).abs() < 1e-12);
        assert!((st2.avg_gpu_batch() - 2.0).abs() < 1e-12);
        let window = st2.since(&st);
        assert_eq!((window.cache_hits, window.cache_misses, window.gpu_batches), (3, 0, 0));
        pool.shutdown();
    }

    #[test]
    fn test_pool_concurrent_checkpoints_get_exact_rows() {
        let (pool, _runs) = mock_pool(&["a", "b", "c"]);
        let mut handles = Vec::new();
        for t in 0..6usize {
            let pool = Arc::clone(&pool);
            handles.push(thread::spawn(move || {
                let _flight = SearchFlightGuard::enter(&pool);
                let key = ["a", "b", "c"][t % 3];
                let mut s = XiangqiState::initial();
                let mut tok = [0u8; N_CELLS];
                let mut leg = [0u8; N_ACTIONS];
                for ply in 0..12 {
                    s.encode_and_legal_into(EVAL_MAX_MOVES, &mut tok, &mut leg, &mut Vec::new());
                    let (lp, v) = pool.eval_wave(key, 1, &tok, &leg).unwrap();
                    let mut net = MockNet {
                        slots: 0,
                        runs: Arc::new(AtomicUsize::new(0)),
                    };
                    let want = net
                        .run(&Batch { n: 1, tokens: &tok, legal: &leg }, EVAL_TAU)
                        .unwrap();
                    assert_eq!(v[0], want.value[0]);
                    for a in 0..N_ACTIONS {
                        if leg[a] != 0 {
                            assert_eq!(lp[a], want.log_pi[a]);
                        } else {
                            assert_eq!(lp[a], ILLEGAL_LOG_PI);
                        }
                    }
                    let acts = s.legal_actions(EVAL_MAX_MOVES);
                    s.step_in_place(acts[(ply * 7 + t) % acts.len()]);
                }
            }));
        }
        for h in handles {
            h.join().unwrap();
        }
        let st = pool.stats();
        assert!(st.gpu_batches > 0 && st.gpu_rows <= st.cache_misses);
        pool.shutdown();
    }

    fn play_turns(player: &mut NativeNetworkPlayer, plies: usize) -> Vec<(ReuseStats, ReuseStats)> {
        let mut s = XiangqiState::initial();
        let mut moves: Vec<String> = Vec::new();
        player.new_game().unwrap();
        let mut per_turn = Vec::new();
        for _ in 0..plies {
            let before = player.reuse_stats().unwrap();
            let mv = player.best_move(&s, &moves).unwrap().unwrap();
            per_turn.push((before, player.reuse_stats().unwrap()));
            let a = s.uci_to_action(&mv).unwrap();
            assert!(s.legal_actions(EVAL_MAX_MOVES).contains(&a));
            s.step_in_place(a);
            moves.push(mv);
            // The same player answers its own move (self-play), so each new root is the most
            // visited child of the previous tree and reuse is guaranteed to be exercised.
        }
        per_turn
    }

    #[test]
    fn test_native_player_new_evals_and_total_visits_modes() {
        const EVALS: usize = 64;
        let (pool, _runs) = mock_pool(&["ck"]);
        let mk = |mode: ReuseBudgetMode| {
            NativeNetworkPlayer::with_search_options(
                Arc::clone(&pool),
                "ck".into(),
                EVALS,
                true,
                LadderSearchParams {
                    reuse_budget_mode: mode,
                    ..LadderSearchParams::default()
                }
                .search_options(),
            )
        };
        let mut new_evals = mk(ReuseBudgetMode::NewEvals);
        let mut total_visits = mk(ReuseBudgetMode::TotalVisits);
        assert_eq!(
            new_evals.search_options().reuse_budget_mode,
            ReuseBudgetMode::NewEvals
        );
        assert_eq!(
            total_visits.search_options().reuse_budget_mode,
            ReuseBudgetMode::TotalVisits
        );
        assert_eq!(total_visits.search_options().max_leaves_per_wave, 32);
        let ne = play_turns(&mut new_evals, 8);
        let tv = play_turns(&mut total_visits, 8);

        let warm = |turns: &[(ReuseStats, ReuseStats)]| -> Vec<(usize, usize)> {
            turns
                .iter()
                .filter(|(b, a)| a.hits > b.hits)
                .map(|(b, a)| {
                    (
                        a.actual_nn_evals - b.actual_nn_evals,
                        a.inherited_visits - b.inherited_visits,
                    )
                })
                .collect()
        };
        let ne_warm = warm(&ne);
        let tv_warm = warm(&tv);
        assert!(!ne_warm.is_empty() && !tv_warm.is_empty(), "both modes must reuse trees");
        // NewEvals: inherited visits are free; each warm turn still spends the full new budget.
        for &(spent, inherited) in &ne_warm {
            assert!(inherited > 0);
            assert!(spent >= EVALS - 1, "NewEvals warm turn spent only {spent} evals");
        }
        // TotalVisits: inherited root visits count toward the N-node budget, so a warm turn
        // never spends more than N new evaluations. (Strictly fewer once the forest-side
        // accounting in `tengen-games` honours `ReuseBudgetMode::TotalVisits`.)
        for &(spent, inherited) in &tv_warm {
            assert!(inherited > 0);
            assert!(spent <= EVALS, "TotalVisits warm turn spent {spent} > {EVALS} evals");
        }
        let ne_total = new_evals.reuse_stats().unwrap().actual_nn_evals;
        let tv_total = total_visits.reuse_stats().unwrap().actual_nn_evals;
        assert!(tv_total <= ne_total, "TotalVisits {tv_total} must not exceed NewEvals {ne_total}");

        // Default constructors keep the Wave 1 configuration.
        let legacy = NativeNetworkPlayer::new(Arc::clone(&pool), "ck".into(), EVALS);
        assert!(legacy.reuse_stats().is_some());
        assert_eq!(
            legacy.search_options(),
            LadderSearchParams::default().search_options()
        );
        let cold = NativeNetworkPlayer::with_tree_reuse(Arc::clone(&pool), "ck".into(), EVALS, false);
        assert!(cold.reuse_stats().is_none());
        pool.shutdown();
    }

    #[test]
    fn test_search_params_validation_and_labels() {
        let d = LadderSearchParams::default();
        assert!(d.is_default());
        d.validate().unwrap();
        let o = d.search_options();
        assert_eq!(o.reuse_budget_mode, ReuseBudgetMode::NewEvals);
        assert_eq!(o.max_leaves_per_wave, 32);
        assert_eq!(o.smart_pruning_factor, 0.0);
        for ok in [0.0, 1.0, 1.5, 4.0] {
            validate_smart_pruning_factor(ok).unwrap();
        }
        for bad in [0.5, 0.999, -1.0, f64::NAN, f64::INFINITY] {
            assert!(validate_smart_pruning_factor(bad).is_err());
        }
        assert!(LadderSearchParams {
            max_leaves_per_wave: 0,
            ..d
        }
        .validate()
        .is_err());
        for mode in [ReuseBudgetMode::NewEvals, ReuseBudgetMode::TotalVisits] {
            assert_eq!(parse_reuse_budget_mode(reuse_budget_mode_label(mode)).unwrap(), mode);
        }
        assert_eq!(
            parse_reuse_budget_mode("TOTAL_NODES").unwrap(),
            ReuseBudgetMode::TotalVisits
        );
        assert!(parse_reuse_budget_mode("total-visits").is_err());
    }

    #[test]
    fn test_sparse_eval_cache_respects_legal_mask() {
        let cache = SparseEvalCache::new(64);
        let tokens = [1u8; N_CELLS];
        let mut legal_a = vec![0u8; N_ACTIONS];
        legal_a[10] = 1;
        legal_a[20] = 1;
        let mut lp = vec![ILLEGAL_LOG_PI; N_ACTIONS];
        lp[10] = -0.3;
        lp[20] = -1.2;

        cache.insert(1, tokens, &legal_a, &lp, 0.25);
        let mut out_lp = vec![ILLEGAL_LOG_PI; N_ACTIONS];
        let mut out_v = 0.0f32;
        assert!(cache.get_into(1, &tokens, &legal_a, 2, &mut out_lp, &mut out_v));
        assert_eq!(out_v, 0.25);
        assert_eq!(out_lp[10], -0.3);
        assert_eq!(out_lp[20], -1.2);

        // Same tokens but different legal mask (e.g. repetition ban) must NOT hit!
        let mut legal_b = vec![0u8; N_ACTIONS];
        legal_b[10] = 1;
        assert!(!cache.get_into(1, &tokens, &legal_b, 1, &mut out_lp, &mut out_v));

        let mut legal_c = vec![0u8; N_ACTIONS];
        legal_c[10] = 1;
        legal_c[21] = 1;
        assert!(!cache.get_into(1, &tokens, &legal_c, 2, &mut out_lp, &mut out_v));
    }

    #[test]
    fn test_sparse_eval_cache_sharded_hit_eviction_and_ckpt_isolation() {
        // Capacity 32 => 2 slots per shard across 16 shards.
        let cache = SparseEvalCache::new(32);
        let mut s = XiangqiState::initial();
        let m0 = s.uci_to_action("b2e2").unwrap();
        s.step_in_place(m0);
        let mut tok = [0u8; N_CELLS];
        let mut leg = [0u8; N_ACTIONS];
        s.encode_and_legal_into(EVAL_MAX_MOVES, &mut tok, &mut leg, &mut Vec::new());
        let leg_cnt = leg.iter().filter(|&&x| x != 0).count();

        let mut lp_a = vec![ILLEGAL_LOG_PI; N_ACTIONS];
        for (a, &m) in leg.iter().enumerate() {
            if m != 0 {
                lp_a[a] = -(a as f32) * 0.01 - 0.1;
            }
        }
        cache.insert(1, tok, &leg, &lp_a, 0.35);

        // Checkpoint isolation: ckpt 2 must miss ckpt 1's entry even with identical board & mask.
        let mut out_lp = vec![ILLEGAL_LOG_PI; N_ACTIONS];
        let mut out_v = 0.0f32;
        assert!(!cache.get_into(2, &tok, &leg, leg_cnt, &mut out_lp, &mut out_v));
        assert!(cache.get_into(1, &tok, &leg, leg_cnt, &mut out_lp, &mut out_v));
        assert_eq!(out_v, 0.35);
        for (a, &m) in leg.iter().enumerate() {
            if m != 0 {
                assert_eq!(out_lp[a], lp_a[a]);
            }
        }

        // Fill > capacity in the exact shard holding (1, tok) to exercise ring eviction.
        let target_sh = shard_index(1, &tok);
        let mut inserted_same_shard = 0usize;
        for seed in 1u8..=255 {
            let mut other_tok = tok;
            other_tok[0] = seed;
            if other_tok != tok && shard_index(1, &other_tok) == target_sh {
                cache.insert(1, other_tok, &leg, &lp_a, seed as f32 * 0.001);
                inserted_same_shard += 1;
                if inserted_same_shard == 3 {
                    break;
                }
            }
        }
        assert_eq!(inserted_same_shard, 3);
        assert!(
            !cache.get_into(1, &tok, &leg, leg_cnt, &mut out_lp, &mut out_v),
            "ring eviction in full shard should evict oldest entry"
        );
    }

    #[test]
    fn test_derive_delta_actions_valid_and_mismatch_fallback() {
        let mut s = XiangqiState::initial();
        let mut moves = Vec::new();
        for uci in ["b2e2", "b9c7"] {
            let a = s.uci_to_action(uci).unwrap();
            s.step_in_place(a);
            moves.push(uci.to_string());
        }
        // Cold start: no tracked_state -> None
        assert!(derive_delta_actions(None, &[], &s, &moves).is_none());

        let tracked_state = s.clone();
        let tracked_moves = moves.clone();

        // Advance 2 plies -> returns exact 2 actions
        let a2 = s.uci_to_action("h0g2").unwrap();
        s.step_in_place(a2);
        moves.push("h0g2".to_string());
        let a3 = s.uci_to_action("h9g7").unwrap();
        s.step_in_place(a3);
        moves.push("h9g7".to_string());
        assert_eq!(
            derive_delta_actions(Some(&tracked_state), &tracked_moves, &s, &moves),
            Some(vec![a2, a3])
        );

        // Advance another 2 plies (simulating a forced intermediate ply without updating cursor)
        let a4 = s.uci_to_action("e3e4").unwrap();
        assert!(s.legal_actions(EVAL_MAX_MOVES).contains(&a4));
        s.step_in_place(a4);
        moves.push("e3e4".to_string());
        let a5 = s.uci_to_action("c6c5").unwrap();
        assert!(s.legal_actions(EVAL_MAX_MOVES).contains(&a5));
        s.step_in_place(a5);
        moves.push("c6c5".to_string());
        assert_eq!(
            derive_delta_actions(Some(&tracked_state), &tracked_moves, &s, &moves),
            Some(vec![a2, a3, a4, a5])
        );

        // Prefix mismatch or state mismatch must fall back cleanly to None (cold reset)
        let mut bad_moves = moves.clone();
        bad_moves[0] = "h2e2".to_string();
        assert!(derive_delta_actions(Some(&tracked_state), &tracked_moves, &s, &bad_moves).is_none());
        assert!(
            derive_delta_actions(Some(&tracked_state), &tracked_moves, &tracked_state, &moves)
                .is_none()
        );
        assert!(
            derive_delta_actions(Some(&tracked_state), &tracked_moves, &tracked_state, &tracked_moves)
                .is_none()
        );
    }

    #[test]
    fn test_stateful_ladder_reuse_hits_within_game_and_resets_across_games() {
        let mut eval_fn = |n: usize, _toks: &[u8], legal: &[u8]| -> Result<(Vec<f32>, Vec<f32>)> {
            let mut lp = vec![ILLEGAL_LOG_PI; n * N_ACTIONS];
            for b in 0..n {
                for a in 0..N_ACTIONS {
                    if legal[b * N_ACTIONS + a] != 0 {
                        lp[b * N_ACTIONS + a] = -(a as f32) * 0.001;
                    }
                }
            }
            Ok((lp, vec![0.1f32; n]))
        };

        let mut searcher = StatefulGumbelSearcher::new(
            GameKind::Xiangqi,
            EVAL_MAX_MOVES,
            0.0,
            MAX_CONSIDERED_ACTIONS,
            C_VISIT,
            C_SCALE,
            true,
            false,
        );

        let mut s = XiangqiState::initial();
        let mut moves: Vec<String> = Vec::new();
        let g0 = GameState::Xiangqi(Box::new(s.clone()));
        let (a0, hit0) = searcher
            .search_turn(&g0, &[], 129, false, 0, &mut eval_fn)
            .unwrap();
        assert!(!hit0);
        let tracked_state0 = s.clone();
        let tracked_moves0 = moves.clone();

        let m0 = s.action_to_uci(a0).unwrap();
        s.step_in_place(a0);
        moves.push(m0);
        let opp0 = *s.legal_actions(EVAL_MAX_MOVES).first().unwrap();
        let m1 = s.action_to_uci(opp0).unwrap();
        s.step_in_place(opp0);
        moves.push(m1);

        let delta1 = derive_delta_actions(Some(&tracked_state0), &tracked_moves0, &s, &moves)
            .expect("delta over 2 plies should succeed");
        assert_eq!(delta1, vec![a0, opp0]);
        let g1 = GameState::Xiangqi(Box::new(s.clone()));
        let (_a1, hit1) = searcher
            .search_turn(&g1, &delta1, 129, false, 0, &mut eval_fn)
            .unwrap();
        assert!(hit1, "second turn in same game should hit subtree reuse");

        let tracked_state1 = Some(s.clone());
        let tracked_moves1 = moves.clone();
        searcher.reset();
        assert!(!searcher.has_tree());
        let fresh = XiangqiState::initial();
        let fresh_moves: Vec<String> = Vec::new();
        assert!(
            derive_delta_actions(tracked_state1.as_ref(), &tracked_moves1, &fresh, &fresh_moves)
                .is_none()
        );
        let gf = GameState::Xiangqi(Box::new(fresh));
        let (_af, hit_new) = searcher
            .search_turn(&gf, &[], 129, false, 0, &mut eval_fn)
            .unwrap();
        assert!(!hit_new, "first turn after new_game reset must start cold");
    }
}
