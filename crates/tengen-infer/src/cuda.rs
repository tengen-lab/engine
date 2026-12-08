use anyhow::{ensure, Result};
use half::f16;
use std::{collections::HashMap, ffi::c_void, path::Path, sync::Arc};
use tengen_games::xiangqi::get_move_table;

use crate::{
    cuda_driver::{Buffer, ContextHandle, GraphExec, PinnedBuffer, Stream},
    model::{validate, BoardSpec, Model, Op, PolicyHead},
    Batch, DeviceInfo, Inference, Output, Precision,
};

#[cfg(test)]
mod tests;

const INITIAL_SCRATCH_CHUNK: usize = 16;
const MAX_CHUNK: usize = 256;
// Long-sequence boards (e.g. 15x15 Gomoku, seq ~230) already saturate SMs at B=64 (~14.7k tokens,
// above Xiangqi B=128 ~12.2k tokens); larger chunks spill activations out of L2 and 4x scratch VRAM.
const MAX_LONG_SEQ_CHUNK: usize = 64;

fn max_chunk(spec: BoardSpec) -> usize {
    if spec.n_cells > 112 {
        MAX_LONG_SEQ_CHUNK
    } else {
        MAX_CHUNK
    }
}

struct DeviceWeights {
    float: Buffer,
    half: Buffer,
}
impl DeviceWeights {
    fn new(ctx: &Arc<ContextHandle>, weights: &[f32]) -> Result<Self> {
        let float = ctx.allocate(4 * weights.len())?;
        let half = ctx.allocate(2 * weights.len())?;
        ctx.upload(float.ptr, weights)?;
        let packed: Vec<_> = weights.iter().copied().map(f16::from_f32).collect();
        ctx.upload(half.ptr, &packed)?;
        Ok(Self { float, half })
    }
}

struct Scratch {
    // Nonoverlapping activation lifetimes reuse the same device storage.
    capacity: usize,
    _buffer: Buffer,
    slots: Vec<u64>,
    tokens: u64,
    legal: u64,
    tau: u64,
    out_value: u64,
    out_draw: u64,
}
impl Scratch {
    fn new(ctx: &Arc<ContextHandle>, m: &Model, half: &[bool], capacity: usize) -> Result<Self> {
        let mut bytes = 0;
        let mut reserve_per_row = |size: usize| {
            let start = bytes;
            bytes += (size * capacity).next_multiple_of(256);
            start as u64
        };
        let mut sizes = vec![0; m.sizes.len()];
        for (i, node) in m.nodes.iter().enumerate() {
            let elem_bytes = if i == m.logits || i == m.wdl {
                4
            } else if half[i] {
                2
            } else {
                4
            };
            let node_bytes = node.rows * node.cols * elem_bytes;
            sizes[m.slots[i]] = sizes[m.slots[i]].max(node_bytes);
        }
        let offsets: Vec<_> = sizes.into_iter().map(&mut reserve_per_row).collect();
        let tokens_off = reserve_per_row(m.spec.n_cells);
        let legal_off = reserve_per_row(m.spec.n_actions);
        let out_value_off = reserve_per_row(4);
        let out_draw_off = reserve_per_row(4);
        let tau_off = {
            let start = bytes;
            bytes += 256;
            start as u64
        };
        let buffer = ctx.allocate(bytes)?;
        let base = buffer.ptr;
        Ok(Self {
            capacity,
            _buffer: buffer,
            slots: offsets.into_iter().map(|o| base + o).collect(),
            tokens: base + tokens_off,
            legal: base + legal_off,
            tau: base + tau_off,
            out_value: base + out_value_off,
            out_draw: base + out_draw_off,
        })
    }
}

struct PinnedIo {
    buf: PinnedBuffer,
    tokens_off: usize,
    legal_off: usize,
    tau_off: usize,
    log_pi_off: usize,
    value_off: usize,
    draw_off: usize,
}
impl PinnedIo {
    fn new(ctx: &Arc<ContextHandle>, spec: BoardSpec, capacity: usize) -> Result<Self> {
        let mut off = 0usize;
        let mut alloc = |bytes: usize| {
            let start = off;
            off += bytes.next_multiple_of(64);
            start
        };
        let tokens_off = alloc(capacity * spec.n_cells);
        let legal_off = alloc(capacity * spec.n_actions);
        let tau_off = alloc(4);
        let log_pi_off = alloc(capacity * spec.n_actions * 4);
        let value_off = alloc(capacity * 4);
        let draw_off = alloc(capacity * 4);
        let buf = ctx.alloc_pinned(off)?;
        Ok(Self {
            buf,
            tokens_off,
            legal_off,
            tau_off,
            log_pi_off,
            value_off,
            draw_off,
        })
    }
}

fn bucket_n(n: usize) -> usize {
    if n <= 16 {
        n
    } else if n <= 64 {
        n.next_multiple_of(4)
    } else {
        n.next_multiple_of(16)
    }
}

pub(crate) struct Cuda {
    ctx: Arc<ContextHandle>,
    model: Model,
    fuse: bool,
    graphs: HashMap<(usize, usize), GraphExec>,
    weights: Vec<DeviceWeights>,
    active: usize,
    half: Vec<bool>,
    moves: Option<Buffer>,
    kernels: HashMap<&'static str, *mut c_void>,
    stream: Stream,
    io: PinnedIo,
    scratch: Option<Scratch>,
    stream_poisoned: bool,
}
// Module function handles belong to our private context and are used only with that context current.
unsafe impl Send for Cuda {}

fn grid(n: usize, block: usize) -> [u32; 3] {
    [n.div_ceil(block) as u32, 1, 1]
}

fn load_kernels(ctx: &ContextHandle) -> Result<HashMap<&'static str, *mut c_void>> {
    let common = ctx.module("actor", include_str!("../kernels/actor.ptx"))?;
    let mut kernels = HashMap::new();
    for name in [
        "embed",
        "rms",
        "narrow_linear",
        "slice_rows",
        "residual",
        "residual_rms",
        "modulate",
        "activation",
        "rope",
        "attention",
        "depthwise",
        "ray",
        "pool",
        "policy_log_softmax",
        "place_policy_log_softmax",
        "wdl_finish",
    ] {
        kernels.insert(name, ctx.kernel(common, name)?);
    }
    if ctx.sm >= 80 {
        let m80 = ctx.module("gemm_sm80", include_str!("../kernels/gemm_sm80.ptx"))?;
        for name in [
            "sm80_small_gemm",
            "sm80_gemm",
            "sm80_wide_gemm",
            "sm80_tall_gemm",
            "sm80_large_gemm",
        ] {
            kernels.insert(name, ctx.kernel(m80, name)?);
        }
        let m75 = ctx.module("gemm", include_str!("../kernels/gemm.ptx"))?;
        for name in ["tiled_attention", "tiled_attention_full", "tiled_attention_256"] {
            kernels.insert(name, ctx.kernel(m75, name)?);
        }
    } else if ctx.sm >= 75 {
        let m75 = ctx.module("gemm", include_str!("../kernels/gemm.ptx"))?;
        for name in [
            "gemm",
            "wide_gemm",
            "tiled_attention",
            "tiled_attention_full",
            "tiled_attention_256",
        ] {
            kernels.insert(name, ctx.kernel(m75, name)?);
        }
    } else {
        let m60 = ctx.module("simt", include_str!("../kernels/simt.ptx"))?;
        kernels.insert("simt", ctx.kernel(m60, "simt")?);
    }
    Ok(kernels)
}

pub(crate) fn probe(index: usize) -> Result<DeviceInfo> {
    let ctx = ContextHandle::create(index)?;
    let _bound = ctx.enter()?;
    load_kernels(&ctx)?;
    Ok(ctx.info.clone())
}

impl Cuda {
    pub fn open(device: usize, path: &Path) -> Result<Self> {
        Self::open_with_fusion(
            device,
            path,
            std::env::var("TENGEN_CUDA_NO_FUSE").as_deref() != Ok("1"),
        )
    }

    fn open_with_fusion(device: usize, path: &Path, fuse: bool) -> Result<Self> {
        let ctx = ContextHandle::create(device)?;
        let bound = ctx.enter()?;
        // Compute weight-derived rotation angles in float32 before packing matrix operands.
        let mut model = Model::load(path, Precision::Float16, Precision::Float32, fuse)?;
        require_supported(&model)?;
        let kernels = load_kernels(&ctx)?;
        let weights = DeviceWeights::new(&ctx, &model.weights)?;
        model.weights = Vec::new();
        let moves = match model.spec.policy_head {
            PolicyHead::MoveTable => {
                let table = get_move_table();
                let indices: Vec<_> = table
                    .src
                    .iter()
                    .zip(&table.dst)
                    .flat_map(|(&s, &d)| [s, d])
                    .collect();
                let buf = ctx.allocate(2 * indices.len())?;
                ctx.upload(buf.ptr, &indices)?;
                Some(buf)
            }
            PolicyHead::Place => None,
        };
        let mut linear_only = vec![true; model.nodes.len()];
        for node in &model.nodes {
            if !matches!(node.op, Op::Linear { .. }) {
                for &input in &node.inputs {
                    linear_only[input] = false;
                }
            }
        }
        let mut half = Vec::with_capacity(model.nodes.len());
        for (i, node) in model.nodes.iter().enumerate() {
            // Fold the input cast of linear layers into the producer, preserving FP32 outer residuals.
            half.push(match node.op {
                Op::Norm { low, .. } => low || linear_only[i],
                Op::Slice { .. } => half[node.inputs[0]] || linear_only[i],
                Op::Residual { low, .. } => low,
                Op::Embed { .. } | Op::Pool | Op::Policy | Op::PlacePolicy => false,
                _ => i != model.wdl,
            });
        }
        let stream = ctx.stream()?;
        let io = PinnedIo::new(&ctx, model.spec, max_chunk(model.spec))?;
        let scratch = Some(Scratch::new(&ctx, &model, &half, INITIAL_SCRATCH_CHUNK)?);
        drop(bound);
        Ok(Self {
            ctx,
            model,
            fuse,
            weights: vec![weights],
            active: 0,
            half,
            moves,
            kernels,
            stream,
            io,
            scratch,
            stream_poisoned: false,
            graphs: HashMap::new(),
        })
    }

    fn record_graph(&self, s: &Scratch, slot: usize, b_n: usize) -> Result<GraphExec> {
        let ctx = &self.ctx;
        let model = &self.model;
        let spec = model.spec;
        let active = &self.weights[slot];
        let f = |idx: usize| active.float.ptr + 4 * idx as u64;
        let h = |idx: usize| active.half.ptr + 2 * idx as u64;
        const THREADS: [u32; 3] = [256, 1, 1];
        const WARPS: [u32; 3] = [32, 4, 1];
        let stream_h = self.stream.handle;
        ctx.begin_capture(&self.stream)?;
        let capture_body = (|| -> Result<()> {
            macro_rules! launch {
                ($name:expr,$grid:expr,$block:expr,$shared:expr; $($x:expr),*)=>{
                    ctx.launch_on(stream_h,$name,self.kernels[$name],$grid,$block,$shared,[$(($x) as u64),*])?
                };
            }
            let host = self.io.buf.ptr;
            let tiled_attention = |dest: u64,
                                   input: u64,
                                   r: usize,
                                   c: usize,
                                   heads: usize,
                                   weights: [u64; 4]|
             -> Result<()> {
                let (name, grid) = if b_n >= 8 && r <= 96 {
                    ("tiled_attention_full", [b_n as u32, heads as u32, 1])
                } else if r <= 112 {
                    (
                        "tiled_attention",
                        [b_n as u32, heads as u32, r.div_ceil(32) as u32],
                    )
                } else {
                    // Put Q-tiles on blockIdx.x and batch on blockIdx.z so all Q-tiles of a board
                    // co-schedule while that board's QKV tensor is hot in L2 cache.
                    (
                        "tiled_attention_256",
                        [r.div_ceil(16) as u32, heads as u32, b_n as u32],
                    )
                };
                let [q, k, angles, dw] = weights;
                launch!(name,grid,[256,1,1],0;dest,input,b_n,r,c,heads,q,k,angles,dw,spec.rows,spec.cols);
                Ok(())
            };
            for (dst, offset, bytes) in [
                (s.tokens, self.io.tokens_off, b_n * spec.n_cells),
                (s.legal, self.io.legal_off, b_n * spec.n_actions),
                (s.tau, self.io.tau_off, 4),
            ] {
                // PinnedIo has a fixed address. Scratch replacements discard the captured graph.
                unsafe { ctx.upload_async_raw(&self.stream, dst, host.add(offset), bytes)? };
            }
            let mut nodes = model.nodes.iter().enumerate();
            while let Some((i, node)) = nodes.next() {
                let out = s.slots[model.slots[i]];
                let inp = |j: usize| s.slots[model.slots[node.inputs[j]]];
                let src = |j: usize| &model.nodes[node.inputs[j]];
                let (r, c) = (node.rows, node.cols);
                let rows = b_n * r;
                let len = rows * c;
                let g = grid(len, 256);
                match node.op {
                    Op::Embed {
                        token,
                        pos,
                        rule_cls,
                    } => {
                        launch!("embed",g,THREADS,0;out,s.tokens,f(token),f(pos),rule_cls.map_or(0,f),b_n,r,c,spec.n_cells,spec.n_piece_types)
                    }
                    Op::Norm { gain, low } => {
                        launch!("rms",grid(rows,4),WARPS,0;out,inp(0),f(gain),rows,c,low,self.half[i])
                    }
                    Op::Linear { w, bias } => {
                        let k = src(0).cols;
                        // Projecting register/CLS rows for ray must not change its GEMM variant.
                        let dispatch_rows = match model.nodes.get(i + 1) {
                            Some(ray) if matches!(ray.op, Op::Ray { .. }) && ray.inputs == [i] => {
                                b_n * ray.rows
                            }
                            _ => rows,
                        };
                        if c % 8 != 0 || k % 8 != 0 {
                            launch!("narrow_linear",[rows as u32,c.div_ceil(4) as u32,1],WARPS,0;out,inp(0),h(w),bias.map_or(0,f),rows,c,k,self.half[i]);
                        } else if ctx.sm >= 80 {
                            let b_u64 = bias.map_or(0, h);
                            if dispatch_rows <= 192 {
                                launch!("sm80_small_gemm",[rows.div_ceil(32) as u32,c.div_ceil(64) as u32,1],[128,1,1],0;out,inp(0),h(w),b_u64,rows,c,k);
                            } else if dispatch_rows < 512 && c < 512 {
                                launch!("sm80_gemm",[rows.div_ceil(64) as u32,c.div_ceil(64) as u32,1],[128,1,1],0;out,inp(0),h(w),b_u64,rows,c,k);
                            } else if dispatch_rows < 512 {
                                launch!("sm80_wide_gemm",[rows.div_ceil(64) as u32,c.div_ceil(128) as u32,1],[128,1,1],0;out,inp(0),h(w),b_u64,rows,c,k);
                            } else if c < 512 {
                                launch!("sm80_tall_gemm",[rows.div_ceil(128) as u32,c.div_ceil(64) as u32,1],[128,1,1],0;out,inp(0),h(w),b_u64,rows,c,k);
                            } else {
                                launch!("sm80_large_gemm",[rows.div_ceil(128) as u32,c.div_ceil(128) as u32,1],[128,1,1],0;out,inp(0),h(w),b_u64,rows,c,k);
                            }
                        } else if ctx.sm >= 75 && c >= 512 {
                            launch!("wide_gemm",[rows.div_ceil(64) as u32,c.div_ceil(128) as u32,1],[128,1,1],0;out,inp(0),h(w),bias.map_or(0,h),rows,c,k);
                        } else if ctx.sm >= 75 {
                            launch!("gemm",[rows.div_ceil(64) as u32,c.div_ceil(64) as u32,1],[128,1,1],0;out,inp(0),h(w),bias.map_or(0,h),rows,c,k);
                        } else {
                            launch!("simt",[rows.div_ceil(128) as u32,c.div_ceil(128) as u32,1],[256,1,1],0;out,inp(0),h(w),bias.map_or(0,h),rows,c,k);
                        }
                    }
                    Op::Slice { start } => {
                        launch!("slice_rows",g,THREADS,0;out,inp(0),len,src(0).rows,r,c,start,self.half[node.inputs[0]],self.half[i])
                    }
                    Op::Residual {
                        start,
                        low,
                        modulated,
                    } => {
                        if let Some(gain) = model.residual_norm_gain(i).filter(|_| self.fuse) {
                            let (next, _) = nodes.next().unwrap();
                            let norm = s.slots[model.slots[next]];
                            launch!("residual_rms",grid(rows,4),WARPS,0;out,norm,inp(0),inp(1),f(gain),rows,r,c,start,src(1).rows);
                        } else {
                            launch!("residual",g,THREADS,0;out,inp(0),inp(1),if modulated{inp(2)}else{0},len,r,c,start,src(1).rows,low);
                        }
                    }
                    Op::Modulate { gain } => {
                        launch!("modulate",grid(rows,4),WARPS,0;out,inp(0),inp(1),f(gain),rows,r,c)
                    }
                    Op::Silu | Op::SwiGlu => {
                        launch!("activation",[c.div_ceil(256) as u32,rows as u32,1],[128,1,1],0;out,inp(0),rows,c,matches!(node.op,Op::SwiGlu))
                    }
                    Op::Rope {
                        q,
                        k,
                        angles,
                        heads,
                    } => {
                        if let Some(dw) = model
                            .rope_attention_depthwise_weight(i)
                            .filter(|_| self.fuse && ctx.sm >= 75 && r <= 112)
                        {
                            let (last, _) = nodes.nth(1).unwrap();
                            tiled_attention(
                                s.slots[model.slots[last]],
                                inp(0),
                                r,
                                c / 3,
                                heads,
                                [f(q), f(k), f(angles), f(dw)],
                            )?;
                        } else {
                            launch!("rope",grid(rows*heads,4),WARPS,0;out,inp(0),f(q),f(k),f(angles),rows,r,c/3,heads,spec.n_cells);
                        }
                    }
                    Op::Attention { heads } if ctx.sm >= 75 => {
                        if let Some(dw) = model
                            .attention_depthwise_weight(i)
                            .filter(|_| self.fuse)
                        {
                            let (last, _) = nodes.next().unwrap();
                            tiled_attention(
                                s.slots[model.slots[last]],
                                inp(0),
                                r,
                                c,
                                heads,
                                [0, 0, 0, f(dw)],
                            )?;
                        } else {
                            tiled_attention(out, inp(0), r, c, heads, [0; 4])?;
                        }
                    }
                    Op::Attention { heads } => {
                        launch!("attention",[b_n as u32,heads as u32,1],[32,8,1],2*r*(c/heads)*2;out,inp(0),b_n,r,c,heads)
                    }
                    Op::Depthwise { w } => {
                        launch!("depthwise",g,THREADS,0;out,inp(0),inp(1),f(w),len,r,c,spec.rows,spec.cols)
                    }
                    Op::Ray { groups, start } => {
                        let lines = spec.rows + spec.cols - 1;
                        let scan_len = b_n * lines * c;
                        launch!("ray",grid(scan_len,256),THREADS,0;out,inp(0),scan_len,c,groups,src(0).rows,start,spec.rows,spec.cols)
                    }
                    Op::Pool => launch!("pool",g,THREADS,0;out,inp(0),len,c/2,spec.n_cells),
                    Op::Policy => {
                        let d_head = src(0).cols / 2;
                        let moves_ptr = self.moves.as_ref().expect("move table buffer").ptr;
                        launch!("policy_log_softmax",[b_n as u32,1,1],THREADS,0;out,inp(0),s.legal,moves_ptr,s.tau,c,d_head,spec.n_cells)
                    }
                    Op::PlacePolicy => {
                        launch!("place_policy_log_softmax",[b_n as u32,1,1],THREADS,0;out,inp(0),s.legal,s.tau,c)
                    }
                }
            }
            launch!("wdl_finish",grid(b_n,64),[64,1,1],0;s.out_value,s.out_draw,s.slots[model.slots[model.wdl]],b_n);
            for (offset, src, elements) in [
                (
                    self.io.log_pi_off,
                    s.slots[model.slots[model.logits]],
                    b_n * spec.n_actions,
                ),
                (self.io.value_off, s.out_value, b_n),
                (self.io.draw_off, s.out_draw, b_n),
            ] {
                unsafe {
                    ctx.download_async_raw(&self.stream, host.add(offset), src, 4 * elements)?
                };
            }
            Ok(())
        })();
        if let Err(err) = capture_body {
            let _ = ctx.end_capture_and_instantiate(&self.stream);
            return Err(err);
        }
        ctx.end_capture_and_instantiate(&self.stream)
    }

    fn forward_into(
        &mut self,
        n: usize,
        tokens: &[u8],
        legal: &[u8],
        tau: f32,
        out: &mut Output,
    ) -> Result<()> {
        ensure!(
            !self.stream_poisoned,
            "CUDA stream poisoned by prior unsynchronized error"
        );
        let chunk_cap = max_chunk(self.model.spec);
        let b_n = bucket_n(n);
        debug_assert!(b_n <= chunk_cap);
        if self.scratch.as_ref().map_or(true, |s| b_n > s.capacity) {
            if self.scratch.is_some() {
                if let Err(err) = self.stream.sync() {
                    self.stream_poisoned = true;
                    self.graphs.clear();
                    self.scratch = None;
                    return Err(err);
                }
                self.graphs.clear();
                self.scratch = None;
            }
            let cap = b_n.max(INITIAL_SCRATCH_CHUNK).min(chunk_cap);
            self.scratch = Some(Scratch::new(&self.ctx, &self.model, &self.half, cap)?);
        }

        let active_slot = self.active;
        // Ensure CUDA graph exists before queuing work on the stream.
        if !self.graphs.contains_key(&(active_slot, b_n)) {
            let exec = {
                let s = self.scratch.as_ref().expect("scratch initialized");
                self.record_graph(s, active_slot, b_n)?
            };
            self.graphs.insert((active_slot, b_n), exec);
        }

        let spec = self.model.spec;
        let buf = unsafe { self.io.buf.as_slice_mut() };
        let staged_tokens = &mut buf[self.io.tokens_off..self.io.tokens_off + b_n * spec.n_cells];
        staged_tokens[..tokens.len()].copy_from_slice(tokens);
        staged_tokens[tokens.len()..].fill(0);
        let staged_legal = &mut buf[self.io.legal_off..self.io.legal_off + b_n * spec.n_actions];
        staged_legal[..legal.len()].copy_from_slice(legal);
        staged_legal[legal.len()..].fill(0);
        buf[self.io.tau_off..self.io.tau_off + 4].copy_from_slice(&tau.to_ne_bytes());

        let launch = self
            .ctx
            .launch_graph(&self.stream, &self.graphs[&(active_slot, b_n)]);
        if let Err(err) = self.stream.sync() {
            self.stream_poisoned = true;
            self.graphs.clear();
            self.scratch = None;
            return Err(err);
        }
        launch?;

        // The completed graph wrote whole, aligned f32 arrays at these pinned offsets.
        let values = |offset, len| unsafe {
            std::slice::from_raw_parts(self.io.buf.ptr.add(offset).cast::<f32>(), len)
        };
        out.log_pi
            .extend_from_slice(values(self.io.log_pi_off, legal.len()));
        out.value.extend_from_slice(values(self.io.value_off, n));
        out.draw.extend_from_slice(values(self.io.draw_off, n));
        Ok(())
    }
}
fn require_supported(m: &Model) -> Result<()> {
    for n in &m.nodes {
        if let Op::Attention { heads } = n.op {
            ensure!(
                n.cols / heads == 32,
                crate::UnsupportedNetwork("CUDA attention requires a 32-channel head".into())
            );
            ensure!(
                n.rows <= 256,
                crate::UnsupportedNetwork(format!(
                    "CUDA attention supports sequence length up to 256, got {}",
                    n.rows
                ))
            );
        }
    }
    Ok(())
}
impl Inference for Cuda {
    fn load(&mut self, weights: &Path) -> Result<()> {
        let next = self.model.replacement_weights(weights)?;
        let ctx = self.ctx.clone();
        let _bound = ctx.enter()?;
        // Allocate and upload replacement weights before tearing down the live weights/graphs.
        let packed = DeviceWeights::new(&ctx, &next)?;
        self.stream.sync()?;
        self.graphs.clear();
        self.weights.clear();
        self.weights.push(packed);
        self.active = 0;
        Ok(())
    }
    fn load_slot(&mut self, weights: &Path) -> Result<usize> {
        let next = self.model.replacement_weights(weights)?;
        let ctx = self.ctx.clone();
        let _bound = ctx.enter()?;
        let packed = DeviceWeights::new(&ctx, &next)?;
        self.weights.push(packed);
        Ok(self.weights.len() - 1)
    }
    fn select_slot(&mut self, slot: usize) -> Result<()> {
        ensure!(
            slot < self.weights.len(),
            "weight slot {slot} out of range (loaded {})",
            self.weights.len()
        );
        self.active = slot;
        Ok(())
    }
    fn clear_slots(&mut self) {
        if self.weights.len() > 1 {
            let ctx = self.ctx.clone();
            let _bound = ctx.enter();
            let _ = self.stream.sync();
            self.graphs.retain(|&(slot, _), _| slot == 0);
            self.weights.truncate(1);
        }
        self.active = 0;
    }
    fn run(&mut self, batch: &Batch, tau: f32) -> Result<Output> {
        let mut out = Output::default();
        self.run_into(batch, tau, &mut out)?;
        Ok(out)
    }
    fn run_into(&mut self, batch: &Batch, tau: f32, out: &mut Output) -> Result<()> {
        let spec = self.model.spec;
        out.clear();
        validate(spec, batch, tau)?;
        let ctx = self.ctx.clone();
        let _bound = ctx.enter()?;
        out.log_pi.reserve(batch.legal.len());
        out.value.reserve(batch.n);
        out.draw.reserve(batch.n);
        let chunk_cap = max_chunk(spec);
        for start in (0..batch.n).step_by(chunk_cap) {
            let n = (batch.n - start).min(chunk_cap);
            let end = start + n;
            if let Err(err) = self.forward_into(
                n,
                &batch.tokens[start * spec.n_cells..end * spec.n_cells],
                &batch.legal[start * spec.n_actions..end * spec.n_actions],
                tau,
                out,
            ) {
                out.clear();
                return Err(err);
            }
        }
        Ok(())
    }
    fn precision(&self) -> Precision {
        Precision::Float16
    }
    fn device(&self) -> DeviceInfo {
        self.ctx.info.clone()
    }
}
