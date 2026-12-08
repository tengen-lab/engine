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
use std::sync::{mpsc, Arc, Condvar, Mutex};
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
const COALESCE_WAIT: Duration = Duration::from_micros(800);
const MAX_SPARSE_CACHE_ENTRIES: usize = 120_000;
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
    closed: bool,
}

#[derive(Clone)]
struct CachedEval {
    indices: Vec<u16>,
    log_pi: Vec<f32>,
    value: f32,
}

struct PerCkptSparseCache {
    map: HashMap<[u8; N_CELLS], CachedEval>,
    fifo: VecDeque<[u8; N_CELLS]>,
}

struct SparseEvalCache {
    max_entries: usize,
    total_entries: usize,
    by_ckpt: HashMap<String, PerCkptSparseCache>,
    global_fifo: VecDeque<(String, [u8; N_CELLS])>,
}

impl SparseEvalCache {
    fn new(max_entries: usize) -> Self {
        Self {
            max_entries,
            total_entries: 0,
            by_ckpt: HashMap::new(),
            global_fifo: VecDeque::with_capacity(max_entries.min(16_384)),
        }
    }

    fn get(&self, ckpt_key: &str, tokens: &[u8], legal: &[u8]) -> Option<&CachedEval> {
        if self.max_entries == 0 || tokens.len() != N_CELLS {
            return None;
        }
        let per = self.by_ckpt.get(ckpt_key)?;
        let mut key_tokens = [0u8; N_CELLS];
        key_tokens.copy_from_slice(tokens);
        let cached = per.map.get(&key_tokens)?;
        let legal_count = legal.iter().filter(|&&b| b != 0).count();
        if cached.indices.len() != legal_count {
            return None;
        }
        if !cached.indices.iter().all(|&a| legal[a as usize] != 0) {
            return None;
        }
        Some(cached)
    }

    fn insert(&mut self, ckpt_key: &str, tokens: &[u8], legal: &[u8], log_pi: &[f32], value: f32) {
        if self.max_entries == 0 || tokens.len() != N_CELLS {
            return;
        }
        let mut key_tokens = [0u8; N_CELLS];
        key_tokens.copy_from_slice(tokens);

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
        let per = self
            .by_ckpt
            .entry(ckpt_key.to_string())
            .or_insert_with(|| PerCkptSparseCache {
                map: HashMap::new(),
                fifo: VecDeque::new(),
            });
        if per.map.insert(key_tokens, entry).is_none() {
            per.fifo.push_back(key_tokens);
            self.global_fifo.push_back((ckpt_key.to_string(), key_tokens));
            self.total_entries += 1;
            while self.total_entries > self.max_entries {
                if let Some((old_ckpt, old_tok)) = self.global_fifo.pop_front() {
                    if let Some(old_per) = self.by_ckpt.get_mut(&old_ckpt) {
                        if old_per.map.remove(&old_tok).is_some() {
                            self.total_entries -= 1;
                        }
                        if old_per.fifo.front() == Some(&old_tok) {
                            old_per.fifo.pop_front();
                        }
                    }
                } else {
                    break;
                }
            }
        }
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
    active_games: Arc<AtomicUsize>,
    abort: Arc<AtomicBool>,
    eval_cache: Arc<Mutex<SparseEvalCache>>,
    move_cache: Arc<Mutex<MoveCache>>,
    handle: Mutex<Option<JoinHandle<()>>>,
}

impl InferPool {
    pub fn open_cuda(device_index: usize, abort: Arc<AtomicBool>) -> Result<Arc<Self>> {
        let device_info = tengen_infer::probe(Backend::Cuda, device_index)
            .with_context(|| format!("Failed to probe CUDA device {device_index}"))?;
        let queue = Arc::new((Mutex::new(SharedQueue::default()), Condvar::new()));
        let active_games = Arc::new(AtomicUsize::new(0));
        let eval_cache = Arc::new(Mutex::new(SparseEvalCache::new(MAX_SPARSE_CACHE_ENTRIES)));
        let move_cache = Arc::new(Mutex::new(MoveCache::new(MAX_MOVE_CACHE_ENTRIES)));

        let q_clone = Arc::clone(&queue);
        let active_clone = Arc::clone(&active_games);
        let abort_clone = Arc::clone(&abort);
        let handle = thread::Builder::new()
            .name("tengen-ladder-gpu".into())
            .spawn(move || gpu_worker_loop(device_index, q_clone, active_clone, abort_clone))
            .context("Failed to spawn GPU batcher thread")?;

        Ok(Arc::new(Self {
            device_info,
            precision_label: Mutex::new("fp16".into()),
            queue,
            active_games,
            abort,
            eval_cache,
            move_cache,
            handle: Mutex::new(Some(handle)),
        }))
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
    /// and coalescing misses on the GPU thread.
    pub fn eval_wave(
        &self,
        ckpt_key: &str,
        n: usize,
        tokens: &[u8],
        legal: &[u8],
    ) -> Result<(Vec<f32>, Vec<f32>)> {
        ensure!(tokens.len() == n * N_CELLS, "tokens length mismatch");
        ensure!(legal.len() == n * N_ACTIONS, "legal length mismatch");

        let mut log_pi_out = vec![ILLEGAL_LOG_PI; n * N_ACTIONS];
        let mut value_out = vec![0.0f32; n];
        let mut miss_indices = Vec::new();
        let mut miss_tokens = Vec::new();
        let mut miss_legal = Vec::new();
        // Deduplicate identical positions within this wave before sending to GPU.
        let mut dup_map: HashMap<([u8; N_CELLS], Vec<u16>), usize> = HashMap::new();
        let mut dup_targets: Vec<(usize, usize)> = Vec::new();

        {
            let cache = self.eval_cache.lock().unwrap();
            for i in 0..n {
                let tok = &tokens[i * N_CELLS..(i + 1) * N_CELLS];
                let leg = &legal[i * N_ACTIONS..(i + 1) * N_ACTIONS];
                if let Some(hit) = cache.get(ckpt_key, tok, leg) {
                    let row = &mut log_pi_out[i * N_ACTIONS..(i + 1) * N_ACTIONS];
                    for (&a, &v) in hit.indices.iter().zip(&hit.log_pi) {
                        row[a as usize] = v;
                    }
                    value_out[i] = hit.value;
                } else {
                    let mut tok_arr = [0u8; N_CELLS];
                    tok_arr.copy_from_slice(tok);
                    let leg_idx: Vec<u16> = leg
                        .iter()
                        .enumerate()
                        .filter_map(|(a, &m)| (m != 0).then_some(a as u16))
                        .collect();
                    let dedup_key = (tok_arr, leg_idx);
                    if let Some(&first_miss_pos) = dup_map.get(&dedup_key) {
                        dup_targets.push((i, first_miss_pos));
                    } else {
                        let miss_pos = miss_indices.len();
                        dup_map.insert(dedup_key, miss_pos);
                        miss_indices.push(i);
                        miss_tokens.extend_from_slice(tok);
                        miss_legal.extend_from_slice(leg);
                    }
                }
            }
        }

        if !miss_indices.is_empty() {
            let mut gpu_lp = Vec::with_capacity(miss_indices.len() * N_ACTIONS);
            let mut gpu_val = Vec::with_capacity(miss_indices.len());
            for chunk_start in (0..miss_indices.len()).step_by(MAX_INFER_BATCH) {
                let chunk_end = (chunk_start + MAX_INFER_BATCH).min(miss_indices.len());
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

            {
                let mut cache = self.eval_cache.lock().unwrap();
                for (miss_pos, &orig_idx) in miss_indices.iter().enumerate() {
                    let lp_src = &gpu_lp[miss_pos * N_ACTIONS..(miss_pos + 1) * N_ACTIONS];
                    let v_src = gpu_val[miss_pos];
                    log_pi_out[orig_idx * N_ACTIONS..(orig_idx + 1) * N_ACTIONS]
                        .copy_from_slice(lp_src);
                    value_out[orig_idx] = v_src;
                    let tok = &miss_tokens[miss_pos * N_CELLS..(miss_pos + 1) * N_CELLS];
                    let leg = &miss_legal[miss_pos * N_ACTIONS..(miss_pos + 1) * N_ACTIONS];
                    cache.insert(ckpt_key, tok, leg, lp_src, v_src);
                }
            }
            for (orig_idx, first_miss_pos) in dup_targets {
                let src_idx = miss_indices[first_miss_pos];
                let lp_copy = log_pi_out[src_idx * N_ACTIONS..(src_idx + 1) * N_ACTIONS].to_vec();
                log_pi_out[orig_idx * N_ACTIONS..(orig_idx + 1) * N_ACTIONS]
                    .copy_from_slice(&lp_copy);
                value_out[orig_idx] = value_out[src_idx];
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
    active_games: Arc<AtomicUsize>,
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
                    let active = active_games.load(Ordering::Relaxed);
                    if active <= 1 {
                        break;
                    }
                    let target = (active * 4).min(MAX_INFER_BATCH);
                    if q.total_rows >= target {
                        break;
                    }
                    let deadline = Instant::now() + COALESCE_WAIT;
                    let (guard, _) = cv
                        .wait_timeout_while(q, deadline.saturating_duration_since(Instant::now()), |q| {
                            q.controls.is_empty()
                                && q.total_rows < target
                                && !q.closed
                                && !abort.load(Ordering::Relaxed)
                        })
                        .unwrap();
                    q = guard;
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
        pool.active_games.fetch_add(1, Ordering::Relaxed);
        let searcher = tree_reuse.then(|| {
            StatefulGumbelSearcher::new(
                GameKind::Xiangqi,
                EVAL_MAX_MOVES,
                0.0,
                MAX_CONSIDERED_ACTIONS,
                C_VISIT,
                C_SCALE,
                true,
                false,
            )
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

impl Drop for NativeNetworkPlayer {
    fn drop(&mut self) {
        self.pool.active_games.fetch_sub(1, Ordering::Relaxed);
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
        let mut cache = SparseEvalCache::new(4);
        let tokens = [1u8; N_CELLS];
        let mut legal_a = vec![0u8; N_ACTIONS];
        legal_a[10] = 1;
        legal_a[20] = 1;
        let mut lp = vec![ILLEGAL_LOG_PI; N_ACTIONS];
        lp[10] = -0.3;
        lp[20] = -1.2;

        cache.insert("run:r1", &tokens, &legal_a, &lp, 0.25);
        assert!(cache.get("run:r1", &tokens, &legal_a).is_some());

        // Same canonical tokens but different legal mask (e.g. repetition ban) must NOT hit!
        let mut legal_b = vec![0u8; N_ACTIONS];
        legal_b[10] = 1;
        assert!(cache.get("run:r1", &tokens, &legal_b).is_none());

        let mut legal_c = vec![0u8; N_ACTIONS];
        legal_c[10] = 1;
        legal_c[21] = 1;
        assert!(cache.get("run:r1", &tokens, &legal_c).is_none());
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
