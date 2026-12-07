//! Multi-checkpoint async-coalescing CUDA inference pool for the native Xiangqi public ladder.
//!
//! Concurrent game worker threads drive `RustGumbelForest` and submit root/leaf evaluation waves
//! into a single dedicated CUDA thread (`tengen-infer`), maximizing batch size across games with
//! zero Python/GIL overhead and exact sparse legal-mask evaluation caching.

use super::uci::LadderPlayer;
use anyhow::{anyhow, bail, ensure, Context, Result};
use std::collections::{HashMap, VecDeque};
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{mpsc, Arc, Condvar, Mutex, RwLock};
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant};
use tengen_games::{
    xiangqi::{XiangqiState, N_ACTIONS, N_CELLS},
    GameKind, GameState, RustGumbelForest, StatefulGumbelSearcher,
};
use tengen_infer::{Backend, Batch, DeviceInfo, Inference, NetworkChanged, OutOfMemory, Precision};

const EVAL_MAX_MOVES: u16 = 0;
const EVAL_TAU: f32 = 1.0;
const MAX_CONSIDERED_ACTIONS: usize = 16;
const C_VISIT: f64 = 50.0;
const C_SCALE: f64 = 1.0;
const ILLEGAL_LOG_PI: f32 = -1e9;

const MAX_INFER_BATCH: usize = 256;
const MAX_RESIDENT_SLOTS: usize = 6;
const COALESCE_WAIT: Duration = Duration::from_micros(120);
const EVAL_CACHE_SHARDS: usize = 16;
const MAX_SPARSE_CACHE_ENTRIES: usize = 512_000;
const MAX_MOVE_CACHE_ENTRIES: usize = 16_384;

type EvalReply = Result<(Vec<f32>, Vec<f32>)>;

struct EvalRequest {
    n: usize,
    tokens: Vec<u8>,
    legal: Vec<u8>,
    reply: mpsc::SyncSender<EvalReply>,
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
    order: VecDeque<String>,
    controls: VecDeque<ControlMsg>,
    total_rows: usize,
    total_reqs: usize,
    closed: bool,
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

struct GpuWorkerState {
    device_index: usize,
    paths: HashMap<String, PathBuf>,
    resident: Option<GpuResident>,
}

impl GpuWorkerState {
    fn new(device_index: usize) -> Self {
        Self {
            device_index,
            paths: HashMap::new(),
            resident: None,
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
        let infer = tengen_infer::open(Backend::Cuda, self.device_index, &path)
            .with_context(|| format!("Failed to open native CUDA weights for {ckpt_key}"))?;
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

    fn run_batch(&mut self, ckpt_key: &str, tokens: &[u8], legal: &[u8], n: usize) -> EvalReply {
        self.ensure_loaded(ckpt_key)?;
        let res = self.resident.as_mut().expect("resident model loaded");
        let out = res.infer.run(&Batch { n, tokens, legal }, EVAL_TAU)?;
        Ok((out.log_pi, out.value))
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
        self.0.queue.1.notify_one();
    }
}

impl InferPool {
    pub fn open_cuda(device_index: usize, abort: Arc<AtomicBool>) -> Result<Arc<Self>> {
        let device_info = tengen_infer::probe(Backend::Cuda, device_index)
            .with_context(|| format!("Failed to probe CUDA device {device_index}"))?;
        let queue = Arc::new((Mutex::new(SharedQueue::default()), Condvar::new()));
        let in_flight_searches = Arc::new(AtomicUsize::new(0));
        let eval_cache = Arc::new(SparseEvalCache::new(MAX_SPARSE_CACHE_ENTRIES));
        let move_cache = Arc::new(Mutex::new(MoveCache::new(MAX_MOVE_CACHE_ENTRIES)));

        let q_clone = Arc::clone(&queue);
        let in_flight_clone = Arc::clone(&in_flight_searches);
        let abort_clone = Arc::clone(&abort);
        let handle = thread::Builder::new()
            .name("tengen-ladder-gpu".into())
            .spawn(move || gpu_worker_loop(device_index, q_clone, in_flight_clone, abort_clone))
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
            handle: Mutex::new(Some(handle)),
        }))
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
    /// (16 shards, exact orientation) and coalescing misses on the GPU thread.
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
        let mut miss_indices = Vec::new();
        let mut miss_tokens = Vec::new();
        let mut miss_legal = Vec::new();
        // Zero-alloc within-wave deduplication keyed by (tokens, legal_count, legal_hash).
        let mut dup_map: HashMap<([u8; N_CELLS], u16, u64), usize> = HashMap::new();
        let mut dup_targets: Vec<(usize, usize)> = Vec::new();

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
                let first_leg =
                    &miss_legal[first_miss_pos * N_ACTIONS..(first_miss_pos + 1) * N_ACTIONS];
                if first_leg == leg {
                    dup_targets.push((i, first_miss_pos));
                    continue;
                }
            } else {
                let miss_pos = miss_indices.len();
                dup_map.insert(dedup_key, miss_pos);
            }
            miss_indices.push(i);
            miss_tokens.extend_from_slice(&tok_arr);
            miss_legal.extend_from_slice(leg);
        }

        let n_misses = miss_indices.len();
        if n_misses > 0 {
            let mut gpu_lp = Vec::with_capacity(n_misses * N_ACTIONS);
            let mut gpu_val = Vec::with_capacity(n_misses);
            for chunk_start in (0..n_misses).step_by(MAX_INFER_BATCH) {
                let chunk_end = (chunk_start + MAX_INFER_BATCH).min(n_misses);
                let chunk_n = chunk_end - chunk_start;
                let (lp, val) = self.submit_gpu(
                    ckpt_key,
                    chunk_n,
                    miss_tokens[chunk_start * N_CELLS..chunk_end * N_CELLS].to_vec(),
                    miss_legal[chunk_start * N_ACTIONS..chunk_end * N_ACTIONS].to_vec(),
                )?;
                gpu_lp.extend_from_slice(&lp);
                gpu_val.extend_from_slice(&val);
            }

            for (miss_pos, &orig_idx) in miss_indices.iter().enumerate() {
                let lp_src = &gpu_lp[miss_pos * N_ACTIONS..(miss_pos + 1) * N_ACTIONS];
                let leg_src = &miss_legal[miss_pos * N_ACTIONS..(miss_pos + 1) * N_ACTIONS];
                let v_src = gpu_val[miss_pos];
                let dst = &mut log_pi_out[orig_idx * N_ACTIONS..(orig_idx + 1) * N_ACTIONS];
                for a in 0..N_ACTIONS {
                    if leg_src[a] != 0 {
                        dst[a] = lp_src[a];
                    }
                }
                value_out[orig_idx] = v_src;
                let mut tok_arr = [0u8; N_CELLS];
                tok_arr.copy_from_slice(&miss_tokens[miss_pos * N_CELLS..(miss_pos + 1) * N_CELLS]);
                self.eval_cache
                    .insert(ckpt_id, tok_arr, leg_src, lp_src, v_src);
            }
            for (orig_idx, first_miss_pos) in dup_targets {
                let lp_src = &gpu_lp[first_miss_pos * N_ACTIONS..(first_miss_pos + 1) * N_ACTIONS];
                let leg_src = &miss_legal[first_miss_pos * N_ACTIONS..(first_miss_pos + 1) * N_ACTIONS];
                let dst = &mut log_pi_out[orig_idx * N_ACTIONS..(orig_idx + 1) * N_ACTIONS];
                for a in 0..N_ACTIONS {
                    if leg_src[a] != 0 {
                        dst[a] = lp_src[a];
                    }
                }
                value_out[orig_idx] = gpu_val[first_miss_pos];
            }
        }

        Ok((log_pi_out, value_out))
    }

    fn submit_gpu(
        &self,
        ckpt_key: &str,
        n: usize,
        tokens: Vec<u8>,
        legal: Vec<u8>,
    ) -> EvalReply {
        ensure!(
            !self.abort.load(Ordering::Relaxed),
            "GPU inference aborted"
        );
        let (tx, rx) = mpsc::sync_channel(1);
        {
            let (lock, cv) = &*self.queue;
            let mut q = lock.lock().unwrap();
            ensure!(!q.closed, "GPU inference pool is shut down");
            let key = ckpt_key.to_string();
            let was_empty = {
                let entry = q.by_ckpt.entry(key.clone()).or_default();
                let empty = entry.is_empty();
                entry.push_back(EvalRequest {
                    n,
                    tokens,
                    legal,
                    reply: tx,
                });
                empty
            };
            if was_empty {
                q.order.push_back(key);
            }
            q.total_rows += n;
            q.total_reqs += 1;
            cv.notify_one();
        }
        rx.recv().context("GPU thread dropped eval reply")?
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

fn gpu_worker_loop(
    device_index: usize,
    queue: Arc<(Mutex<SharedQueue>, Condvar)>,
    in_flight_searches: Arc<AtomicUsize>,
    abort: Arc<AtomicBool>,
) {
    let mut state = GpuWorkerState::new(device_index);
    let mut preferred_ckpt: Option<String> = None;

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
                    let target = (in_flight.max(1) * 16).min(MAX_INFER_BATCH);
                    if in_flight > 1 && q.total_reqs < in_flight && q.total_rows < target {
                        let deadline = Instant::now() + COALESCE_WAIT;
                        let (guard, _) = cv
                            .wait_timeout_while(
                                q,
                                deadline.saturating_duration_since(Instant::now()),
                                |q| {
                                    let cur_in_flight = in_flight_searches.load(Ordering::Acquire);
                                    let cur_target =
                                        (cur_in_flight.max(1) * 16).min(MAX_INFER_BATCH);
                                    q.controls.is_empty()
                                        && cur_in_flight > 1
                                        && q.total_reqs < cur_in_flight
                                        && q.total_rows < cur_target
                                        && !q.closed
                                        && !abort.load(Ordering::Relaxed)
                                },
                            )
                            .unwrap();
                        q = guard;
                    }
                    break;
                }
                let (guard, _) = cv
                    .wait_timeout(q, Duration::from_millis(200))
                    .unwrap();
                q = guard;
            }

            let mut controls = Vec::new();
            while let Some(c) = q.controls.pop_front() {
                controls.push(c);
            }

            let mut picked_key = None;
            if let Some(pref) = &preferred_ckpt {
                if q.by_ckpt.get(pref).is_some_and(|d| !d.is_empty()) {
                    picked_key = Some(pref.clone());
                }
            }
            if picked_key.is_none() {
                while let Some(k) = q.order.pop_front() {
                    if q.by_ckpt.get(&k).is_some_and(|d| !d.is_empty()) {
                        picked_key = Some(k);
                        break;
                    }
                }
            }

            let mut reqs = Vec::new();
            if let Some(ref key) = picked_key {
                let mut rows = 0usize;
                let mut has_more = false;
                if let Some(deq) = q.by_ckpt.get_mut(key) {
                    while let Some(front) = deq.front() {
                        if rows > 0 && rows + front.n > MAX_INFER_BATCH {
                            break;
                        }
                        let req = deq.pop_front().unwrap();
                        rows += req.n;
                        reqs.push(req);
                    }
                    has_more = !deq.is_empty();
                }
                q.total_rows -= rows;
                q.total_reqs = q.total_reqs.saturating_sub(reqs.len());
                if has_more {
                    q.order.push_back(key.clone());
                }
            }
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

        if let Some(key) = ckpt_key {
            if batch_reqs.is_empty() {
                continue;
            }
            preferred_ckpt = Some(key.clone());
            let total_n: usize = batch_reqs.iter().map(|r| r.n).sum();
            let mut tokens = Vec::with_capacity(total_n * N_CELLS);
            let mut legal = Vec::with_capacity(total_n * N_ACTIONS);
            for r in &batch_reqs {
                tokens.extend_from_slice(&r.tokens);
                legal.extend_from_slice(&r.legal);
            }
            match state.run_batch(&key, &tokens, &legal, total_n) {
                Ok((lp, val)) => {
                    let mut off = 0usize;
                    for r in batch_reqs {
                        let next = off + r.n;
                        let r_lp = lp[off * N_ACTIONS..next * N_ACTIONS].to_vec();
                        let r_val = val[off..next].to_vec();
                        let _ = r.reply.send(Ok((r_lp, r_val)));
                        off = next;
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
}

/// Neural-network ladder player for a specific `(ckpt_key, evals)` backed by the shared `InferPool`.
pub struct NativeNetworkPlayer {
    pool: Arc<InferPool>,
    ckpt_key: String,
    evals: usize,
    leaf_tokens: Vec<u8>,
    leaf_legal: Vec<u8>,
    searcher: Option<StatefulGumbelSearcher>,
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
    pub fn new(pool: Arc<InferPool>, ckpt_key: String, evals: usize) -> Self {
        Self::with_tree_reuse(pool, ckpt_key, evals, true)
    }

    pub fn with_tree_reuse(
        pool: Arc<InferPool>,
        ckpt_key: String,
        evals: usize,
        tree_reuse: bool,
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
            s.set_ladder_fast_search(32, 0.0);
            s
        });
        Self {
            pool,
            ckpt_key,
            evals,
            leaf_tokens: Vec::new(),
            leaf_legal: Vec::new(),
            searcher,
            tracked_state: None,
            tracked_moves: Vec::new(),
        }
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
            let mut best_a = acts[0];
            let mut best_v = f32::NEG_INFINITY;
            for &a in &acts {
                let v = root_lp[a];
                if v > best_v {
                    best_v = v;
                    best_a = a;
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
