use anyhow::{ensure, Result};
use std::path::Path;
use tengen_games::xiangqi::get_move_table;

use crate::model::{finish, rounded, validate, Model, Op};
use crate::{Batch, DeviceInfo, Inference, Output, Precision};

pub(crate) struct Cpu {
    model: Model,
    extra: Vec<Vec<f32>>,
    active: usize,
}

fn silu(x: f32) -> f32 {
    x / (1.0 + (-x).exp())
}

impl Cpu {
    pub(crate) fn new(model: Model) -> Self {
        Self {
            model,
            extra: Vec::new(),
            active: 0,
        }
    }

    fn active_weights(&self) -> &[f32] {
        if self.active == 0 {
            &self.model.weights
        } else {
            &self.extra[self.active - 1]
        }
    }

    // Evaluate one position at a time. The device check samples at most four roots.
    fn position(&self, tokens: &[u8], legal: &[u8], scratch: &mut [Vec<f32>]) {
        let m = &self.model;
        let spec = m.spec;
        let p = m.precision;
        let cast = |x| rounded(x, p);
        let w = self.active_weights();
        for (i, node) in m.nodes.iter().enumerate() {
            let slot = m.slots[i];
            let mut buffer = std::mem::take(&mut scratch[slot]);
            let (r, c) = (node.rows, node.cols);
            let out = &mut buffer[..r * c];
            let input = |j: usize| {
                let n = node.inputs[j];
                &scratch[m.slots[n]][..m.nodes[n].rows * m.nodes[n].cols]
            };
            match node.op {
                Op::Embed {
                    token,
                    pos,
                    rule_cls,
                } => {
                    out.copy_from_slice(&w[pos..pos + r * c]);
                    if let Some(rc) = rule_cls {
                        let rule_id = (tokens[0] as usize) / spec.n_piece_types;
                        for j in 0..c {
                            out[j] += w[rc + rule_id * c + j];
                        }
                    }
                    for (row, &t) in tokens.iter().enumerate() {
                        let base = (t as usize) % spec.n_piece_types;
                        for j in 0..c {
                            out[(row + 1) * c + j] += w[token + base * c + j];
                        }
                    }
                }
                Op::Norm { gain, low } => {
                    for (row, dst) in input(0).chunks_exact(c).zip(out.chunks_exact_mut(c)) {
                        let inv = (row.iter().map(|x| x * x).sum::<f32>() / c as f32 + 1e-6)
                            .sqrt()
                            .recip();
                        for j in 0..c {
                            dst[j] = if low {
                                cast(cast(row[j] * inv) * cast(w[gain + j]))
                            } else {
                                row[j] * inv * w[gain + j]
                            };
                        }
                    }
                }
                Op::Linear { w: offset, bias } => {
                    let k = m.nodes[node.inputs[0]].cols;
                    let a = input(0);
                    let temp;
                    let a = if p == Precision::Float32 {
                        a
                    } else {
                        temp = a.iter().map(|&v| cast(v)).collect::<Vec<_>>();
                        &temp
                    };
                    // Rows of both matrices are contiguous. The state dict stores W as [out, in].
                    unsafe {
                        matrixmultiply::sgemm(
                            r,
                            k,
                            c,
                            1.0,
                            a.as_ptr(),
                            k as isize,
                            1,
                            w[offset..].as_ptr(),
                            1,
                            k as isize,
                            0.,
                            out.as_mut_ptr(),
                            c as isize,
                            1,
                        );
                    }
                    for row in out.chunks_exact_mut(c) {
                        for (j, v) in row.iter_mut().enumerate() {
                            let b = bias.map_or(0., |idx| cast(w[idx + j]));
                            *v = cast(*v + b);
                        }
                    }
                }
                Op::Slice { start } => out.copy_from_slice(&input(0)[start * c..(start + r) * c]),
                Op::Residual {
                    start,
                    low,
                    modulated,
                } => {
                    out.copy_from_slice(input(0));
                    let ctl = if modulated { Some(input(2)) } else { None };
                    for (j, &v) in input(1).iter().enumerate() {
                        let delta = ctl.map_or(v, |ctl| cast(cast(1. + ctl[2 * c + j % c]) * v));
                        let x = &mut out[start * c + j];
                        *x = if low { cast(*x + delta) } else { *x + delta };
                    }
                }
                Op::Modulate { gain } => {
                    let ctl = input(1);
                    for (row, dst) in input(0).chunks_exact(c).zip(out.chunks_exact_mut(c)) {
                        let inv = (row.iter().map(|x| x * x).sum::<f32>() / c as f32 + 1e-6)
                            .sqrt()
                            .recip();
                        for j in 0..c {
                            dst[j] = row[j] * inv * w[gain + j] * cast(1. + ctl[j]) + ctl[c + j];
                        }
                    }
                }
                Op::Silu => {
                    for (y, &x) in out.iter_mut().zip(input(0)) {
                        *y = cast(silu(x));
                    }
                }
                Op::SwiGlu => {
                    for (uv, dst) in input(0).chunks_exact(2 * c).zip(out.chunks_exact_mut(c)) {
                        for j in 0..c {
                            dst[j] = cast(cast(silu(uv[j])) * uv[c + j]);
                        }
                    }
                }
                Op::Rope {
                    q,
                    k,
                    angles,
                    heads,
                } => {
                    let d = c / 3;
                    let dh = d / heads;
                    out.copy_from_slice(input(0));
                    for row in 0..r {
                        for (part, gain) in [q, k].into_iter().enumerate() {
                            for h in 0..heads {
                                let idx = row * c + part * d + h * dh;
                                let v = &mut out[idx..idx + dh];
                                let inv = (v.iter().map(|x| x * x).sum::<f32>() / dh as f32 + 1e-6)
                                    .sqrt()
                                    .recip();
                                for (j, y) in v.iter_mut().enumerate() {
                                    *y = cast(cast(*y * inv) * cast(w[gain + j]));
                                }
                                if (1..=spec.n_cells).contains(&row) {
                                    for j in 0..dh / 2 {
                                        let t = angles + (row - 1) * d + h * dh + 2 * j;
                                        let (a, b) = (v[j], v[j + dh / 2]);
                                        v[j] = cast(cast(a * w[t]) - cast(b * w[t + 1]));
                                        v[j + dh / 2] = cast(cast(a * w[t + 1]) + cast(b * w[t]));
                                    }
                                }
                            }
                        }
                    }
                }
                Op::Attention { heads } => {
                    let qkv = input(0);
                    let dh = c / heads;
                    let scale = (dh as f32).sqrt().recip();
                    let mut scores = vec![0.; r];
                    for row in 0..r {
                        for h in 0..heads {
                            let query = &qkv[row * 3 * c + h * dh..][..dh];
                            for (j, s) in scores.iter_mut().enumerate() {
                                let key = &qkv[j * 3 * c + c + h * dh..][..dh];
                                *s = query.iter().zip(key).map(|(q, k)| q * k).sum::<f32>() * scale;
                            }
                            let max = scores.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                            let mut denom = 0.;
                            for v in &mut scores {
                                *v = (*v - max).exp();
                                denom += *v;
                            }
                            let dst = &mut out[row * c + h * dh..][..dh];
                            dst.fill(0.);
                            for (j, &s) in scores.iter().enumerate() {
                                let values = &qkv[j * 3 * c + 2 * c + h * dh..][..dh];
                                for (y, &v) in dst.iter_mut().zip(values) {
                                    *y += (s / denom) * v;
                                }
                            }
                            for v in dst {
                                *v = cast(*v);
                            }
                        }
                    }
                }
                Op::Depthwise { w: offset } => {
                    out.copy_from_slice(input(0));
                    let qkv = input(1);
                    for cell in 0..spec.n_cells {
                        for ch in 0..c {
                            let mut sum = 0.;
                            for kr in 0..3 {
                                for kc in 0..3 {
                                    let rr = (cell / spec.cols + kr).wrapping_sub(1);
                                    let cc = (cell % spec.cols + kc).wrapping_sub(1);
                                    if rr < spec.rows && cc < spec.cols {
                                        sum += qkv[((rr * spec.cols + cc + 1) * 3 + 2) * c + ch]
                                            * w[offset + ch * 9 + kr * 3 + kc];
                                    }
                                }
                            }
                            let y = &mut out[(cell + 1) * c + ch];
                            *y = cast(*y + cast(sum));
                        }
                    }
                }
                Op::Ray { groups, start } => {
                    let width = groups * 8;
                    let stride = 2 * c + width;
                    let vgd = &input(0)[start * stride..];
                    let dirs = [
                        (0, 1),
                        (0, -1),
                        (1, 0),
                        (-1, 0),
                        (1, 1),
                        (-1, -1),
                        (1, -1),
                        (-1, 1),
                    ];
                    for cell in 0..spec.n_cells {
                        for ch in 0..c {
                            let group = ch / (c / width);
                            let (dr, dc) = dirs[group / groups];
                            let (mut rr, mut cc) = (
                                (cell / spec.cols) as i32 - dr,
                                (cell % spec.cols) as i32 - dc,
                            );
                            let (mut sum, mut factor) = (0., 1.);
                            while (0..spec.rows as i32).contains(&rr)
                                && (0..spec.cols as i32).contains(&cc)
                            {
                                let prev = rr as usize * spec.cols + cc as usize;
                                sum += factor * vgd[prev * stride + ch];
                                factor /= 1. + (-vgd[prev * stride + 2 * c + group]).exp();
                                rr -= dr;
                                cc -= dc;
                            }
                            let j = cell * c + ch;
                            out[j] = cast(cast(sum) * cast(silu(vgd[cell * stride + c + ch])));
                        }
                    }
                }
                Op::Pool => {
                    let d = c / 2;
                    let a = input(0);
                    for j in 0..d {
                        let col = a[j..].iter().step_by(d);
                        out[j] = col.clone().sum::<f32>() / spec.n_cells as f32;
                        out[d + j] = col.copied().fold(f32::NEG_INFINITY, f32::max);
                    }
                }
                Op::Policy => {
                    let qk = input(0);
                    let stride = m.nodes[node.inputs[0]].cols;
                    let d = stride / 2;
                    let table = get_move_table();
                    let scale = (d as f32).sqrt().recip();
                    for (j, y) in out.iter_mut().enumerate() {
                        if legal[j] == 0 {
                            *y = f32::NEG_INFINITY;
                            continue;
                        }
                        let a = table.src[j] as usize * stride;
                        let b = table.dst[j] as usize * stride + d;
                        *y = qk[a..a + d]
                            .iter()
                            .zip(&qk[b..b + d])
                            .map(|(a, b)| a * b)
                            .sum::<f32>()
                            * scale;
                    }
                }
                Op::PlacePolicy => {
                    let u = input(0);
                    for (j, y) in out.iter_mut().enumerate() {
                        *y = if legal[j] == 0 {
                            f32::NEG_INFINITY
                        } else {
                            u[j]
                        };
                    }
                }
            }
            scratch[slot] = buffer;
        }
    }
}

impl Inference for Cpu {
    fn load(&mut self, path: &Path) -> Result<()> {
        let next = self.model.replacement_weights(path)?;
        self.extra.clear();
        self.model.weights = next;
        self.active = 0;
        Ok(())
    }

    fn load_slot(&mut self, path: &Path) -> Result<usize> {
        let next = self.model.replacement_weights(path)?;
        self.extra.push(next);
        Ok(self.extra.len())
    }

    fn select_slot(&mut self, slot: usize) -> Result<()> {
        ensure!(
            slot <= self.extra.len(),
            "weight slot {slot} out of range (loaded {})",
            self.extra.len() + 1
        );
        self.active = slot;
        Ok(())
    }

    fn clear_slots(&mut self) {
        self.extra.clear();
        self.active = 0;
    }

    fn run(&mut self, batch: &Batch, tau: f32) -> Result<Output> {
        let m = &self.model;
        let spec = m.spec;
        validate(spec, batch, tau)?;
        let mut scratch = m.sizes.iter().map(|&n| vec![0.; n]).collect::<Vec<_>>();
        let mut logits = Vec::with_capacity(batch.legal.len());
        let mut wdl = Vec::with_capacity(3 * batch.n);
        for (t, mask) in batch
            .tokens
            .chunks_exact(spec.n_cells)
            .zip(batch.legal.chunks_exact(spec.n_actions))
        {
            self.position(t, mask, &mut scratch);
            logits.extend_from_slice(&scratch[m.slots[m.logits]][..spec.n_actions]);
            wdl.extend_from_slice(&scratch[m.slots[m.wdl]][..3]);
        }
        Ok(finish(spec, logits, &wdl, batch.legal, tau))
    }

    fn precision(&self) -> Precision {
        self.model.precision
    }
    fn device(&self) -> DeviceInfo {
        DeviceInfo {
            name: "CPU".into(),
            memory_bytes: 0,
            uuid: String::new(),
            driver_version: String::new(),
        }
    }
}
