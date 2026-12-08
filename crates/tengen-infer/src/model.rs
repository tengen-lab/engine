use anyhow::{bail, ensure, Context, Result};
use half::{bf16, f16};
use safetensors::{Dtype, SafeTensors};
use serde::Deserialize;
use std::path::Path;
use tengen_games::{gomoku15, xiangqi};

use crate::{Batch, Output, Precision, UnsupportedNetwork};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum PolicyHead {
    MoveTable,
    Place,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct BoardSpec {
    pub name: &'static str,
    pub rows: usize,
    pub cols: usize,
    pub n_cells: usize,
    pub n_actions: usize,
    pub n_piece_types: usize,
    /// `0` for single-rule games without `rule_cls_emb` (accepting config `0` or `1`); `> 1` for
    /// multi-rule games with `rule_cls_emb.weight` of shape `[rule_cond_modes, d_model]`.
    pub rule_cond_modes: usize,
    pub policy_head: PolicyHead,
}

impl BoardSpec {
    pub const XIANGQI: Self = Self {
        name: "xiangqi",
        rows: xiangqi::ROWS,
        cols: xiangqi::COLS,
        n_cells: xiangqi::N_CELLS,
        n_actions: xiangqi::N_ACTIONS,
        n_piece_types: 15,
        rule_cond_modes: 0,
        policy_head: PolicyHead::MoveTable,
    };

    pub const GOMOKU15_MULTIRULE: Self = Self {
        name: "gomoku15_multirule",
        rows: gomoku15::ROWS,
        cols: gomoku15::COLS,
        n_cells: gomoku15::N_CELLS,
        n_actions: gomoku15::N_ACTIONS,
        n_piece_types: 3,
        rule_cond_modes: 4,
        policy_head: PolicyHead::Place,
    };

    pub fn from_game(game: &str) -> Result<Self> {
        match game {
            "xiangqi" => Ok(Self::XIANGQI),
            "gomoku15_multirule" => Ok(Self::GOMOKU15_MULTIRULE),
            other => bail!("unsupported game={other} (expected xiangqi or gomoku15_multirule)"),
        }
    }

    pub fn max_token(self) -> usize {
        self.n_piece_types * self.rule_cond_modes.max(1)
    }

    pub fn action_mode_name(self) -> &'static str {
        match self.policy_head {
            PolicyHead::MoveTable => "move_table",
            PolicyHead::Place => "place",
        }
    }
}

#[derive(Deserialize, PartialEq)]
pub(crate) struct Config {
    arch: String,
    d_model: usize,
    n_heads: usize,
    depth: usize,
    n_outer_override: usize,
    d_inner_override: usize,
    ffn_hidden_override: usize,
    cond_mode: String,
    cond_start_layer: usize,
    cond_norm: bool,
    edge_dist_k: usize,
    pos_mode: String,
    stem_mode: String,
    loop_mid_iters: usize,
    value_bins: usize,
}

pub(crate) fn rounded(x: f32, p: Precision) -> f32 {
    match p {
        Precision::Float32 => x,
        Precision::Float16 => f16::from_f32(x).to_f32(),
        Precision::BFloat16 => bf16::from_f32(x).to_f32(),
    }
}

pub(crate) enum Op {
    Embed {
        token: usize,
        pos: usize,
        rule_cls: Option<usize>,
    },
    Norm {
        gain: usize,
        low: bool,
    },
    Linear {
        w: usize,
        bias: Option<usize>,
    },
    Slice {
        start: usize,
    },
    Residual {
        start: usize,
        low: bool,
        modulated: bool,
    },
    Modulate {
        gain: usize,
    },
    Silu,
    SwiGlu,
    Rope {
        q: usize,
        k: usize,
        angles: usize,
        heads: usize,
    },
    Attention {
        heads: usize,
    },
    Depthwise {
        w: usize,
    },
    Ray {
        groups: usize,
        start: usize,
    },
    Pool,
    Policy,
    PlacePolicy,
}

pub(crate) struct Node {
    pub op: Op,
    pub inputs: Vec<usize>,
    pub rows: usize,
    pub cols: usize,
}

pub(crate) struct Model {
    pub spec: BoardSpec,
    pub config: Config,
    registers: usize,
    pub precision: Precision,
    angle_precision: Precision,
    pub weights: Vec<f32>,
    parameters: Vec<Parameter>,
    pub nodes: Vec<Node>,
    pub wdl: usize,
    pub logits: usize,
    pub slots: Vec<usize>,
    pub sizes: Vec<usize>,
}

struct Builder<'a> {
    tensors: SafeTensors<'a>,
    model: Model,
    project_full_ray: bool,
}

#[derive(Clone)]
enum ConcatPart {
    Tensor { key: String, shape: Vec<usize> },
    Zeros(usize),
}

enum Parameter {
    Tensor {
        key: String,
        shape: Vec<usize>,
        linear: bool,
    },
    Concat {
        parts: Vec<ConcatPart>,
        linear: bool,
    },
    Position {
        spec: BoardSpec,
        d: usize,
        max: usize,
        registers: usize,
    },
    Angles {
        spec: BoardSpec,
        key: String,
        heads: usize,
        dh: usize,
    },
}
fn read(tensors: &SafeTensors, key: &str, shape: &[usize]) -> Result<Vec<f32>> {
    let t = tensors
        .tensor(key)
        .with_context(|| format!("missing weight {key}"))?;
    ensure!(
        t.shape() == shape && t.dtype() == Dtype::BF16,
        "{key}: expected BF16 {shape:?}, got {:?} {:?}",
        t.dtype(),
        t.shape()
    );
    Ok(t.data()
        .chunks_exact(2)
        .map(|x| f32::from_bits((u16::from_le_bytes([x[0], x[1]]) as u32) << 16))
        .collect())
}
impl Parameter {
    fn append(
        &self,
        tensors: &SafeTensors,
        linear_precision: Precision,
        angle_precision: Precision,
        buffer: &mut Vec<f32>,
    ) -> Result<usize> {
        let data = match self {
            Self::Tensor { key, shape, linear } => {
                let mut data = read(tensors, key, shape)?;
                if *linear && linear_precision == Precision::Float16 {
                    for v in &mut data {
                        *v = rounded(*v, linear_precision);
                        ensure!(v.is_finite(), "weight {key} overflows float16");
                    }
                }
                data
            }
            Self::Concat { parts, linear } => {
                let mut data = Vec::new();
                for part in parts {
                    match part {
                        ConcatPart::Tensor { key, shape } => {
                            let mut chunk = read(tensors, key, shape)?;
                            if *linear && linear_precision == Precision::Float16 {
                                for v in &mut chunk {
                                    *v = rounded(*v, linear_precision);
                                    ensure!(v.is_finite(), "weight {key} overflows float16");
                                }
                            }
                            data.extend(chunk);
                        }
                        ConcatPart::Zeros(len) => data.resize(data.len() + len, 0.0),
                    }
                }
                data
            }
            &Self::Position {
                spec,
                d,
                max,
                registers,
            } => {
                let mut pos = read(tensors, "cls_token", &[1, 1, d])?;
                let edges = ["top", "bot", "left", "right"]
                    .map(|s| read(tensors, &format!("pos_emb.e_{s}.weight"), &[max + 1, d]))
                    .into_iter()
                    .collect::<Result<Vec<_>>>()?;
                for i in 0..spec.n_cells {
                    let r = i / spec.cols;
                    let c = i % spec.cols;
                    let idx = [r, spec.rows - 1 - r, c, spec.cols - 1 - c].map(|v| v.min(max) * d);
                    pos.extend((0..d).map(|j| {
                        edges[0][idx[0] + j]
                            + edges[1][idx[1] + j]
                            + edges[2][idx[2] + j]
                            + edges[3][idx[3] + j]
                    }));
                }
                pos.extend(read(tensors, "registers", &[1, registers, d])?);
                pos
            }
            Self::Angles {
                spec,
                key,
                heads,
                dh,
            } => {
                let p = angle_precision;
                let (heads, dh) = (*heads, *dh);
                let d = heads * dh;
                let freqs = read(tensors, key, &[heads, dh / 2, 2])?;
                let mut angles = Vec::with_capacity(spec.n_cells * d);
                let r_center = 0.5 * (spec.rows - 1) as f32;
                let c_center = 0.5 * (spec.cols - 1) as f32;

                for cell in 0..spec.n_cells {
                    let r = cell / spec.cols;
                    let c = cell % spec.cols;
                    for pair in freqs.chunks_exact(2) {
                        let a = rounded(
                            (r as f32 - r_center) * rounded(pair[0], p)
                                + (c as f32 - c_center) * rounded(pair[1], p),
                            p,
                        );
                        angles.extend([rounded(a.cos(), p), rounded(a.sin(), p)]);
                    }
                }
                angles
            }
        };
        buffer.resize(buffer.len().next_multiple_of(8), 0.);
        let start = buffer.len();
        buffer.extend(data);
        Ok(start)
    }
}
impl Builder<'_> {
    fn parameter(&mut self, source: Parameter) -> Result<usize> {
        let offset = source.append(
            &self.tensors,
            self.model.precision,
            self.model.angle_precision,
            &mut self.model.weights,
        )?;
        self.model.parameters.push(source);
        Ok(offset)
    }
    fn weight(&mut self, key: &str, shape: &[usize]) -> Result<usize> {
        self.parameter(Parameter::Tensor {
            key: key.into(),
            shape: shape.into(),
            linear: false,
        })
    }
    fn op(&mut self, op: Op, inputs: &[usize], rows: usize, cols: usize) -> usize {
        self.model.nodes.push(Node {
            op,
            inputs: inputs.into(),
            rows,
            cols,
        });
        self.model.nodes.len() - 1
    }

    fn shape(&self, x: usize) -> (usize, usize) {
        let t = &self.model.nodes[x];
        (t.rows, t.cols)
    }

    fn norm(&mut self, x: usize, key: &str, low: bool) -> Result<usize> {
        let (r, c) = self.shape(x);
        let gain = self.weight(&format!("{key}.weight"), &[c])?;
        Ok(self.op(Op::Norm { gain, low }, &[x], r, c))
    }

    fn linear(&mut self, x: usize, key: &str, out: usize, with_bias: bool) -> Result<usize> {
        let (r, k) = self.shape(x);
        let w = self.parameter(Parameter::Tensor {
            key: format!("{key}.weight"),
            shape: vec![out, k],
            linear: true,
        })?;
        let bias = if with_bias {
            Some(self.parameter(Parameter::Tensor {
                key: format!("{key}.bias"),
                shape: vec![out],
                linear: true,
            })?)
        } else {
            None
        };
        Ok(self.op(Op::Linear { w, bias }, &[x], r, out))
    }

    fn slice(&mut self, x: usize, start: usize, rows: usize) -> usize {
        self.op(Op::Slice { start }, &[x], rows, self.shape(x).1)
    }

    fn embedding(&mut self) -> Result<usize> {
        let spec = self.model.spec;
        let d = self.model.config.d_model;
        let max = self.model.config.edge_dist_k;
        let token = self.weight("token_emb.weight", &[spec.n_piece_types, d])?;
        let rule_cls = if spec.rule_cond_modes > 1 {
            Some(self.weight("rule_cls_emb.weight", &[spec.rule_cond_modes, d])?)
        } else {
            None
        };
        let regs = self.tensors.tensor("registers")?.shape().to_vec();
        ensure!(regs.len() == 3, "invalid register shape {regs:?}");
        let rows = 1 + spec.n_cells + regs[1];
        let pos = self.parameter(Parameter::Position {
            spec,
            d,
            max,
            registers: regs[1],
        })?;
        Ok(self.op(Op::Embed { token, pos, rule_cls }, &[], rows, d))
    }

    fn attention(&mut self, x: usize, key: &str) -> Result<usize> {
        let spec = self.model.spec;
        let (rows, d) = self.shape(x);
        let heads = self.model.config.n_heads;
        let dh = d / heads;
        let qkv = self.linear(x, &format!("{key}.qkv"), 3 * d, false)?;
        let q = self.weight(&format!("{key}.q_norm.weight"), &[dh])?;
        let k = self.weight(&format!("{key}.k_norm.weight"), &[dh])?;
        let angles = self.parameter(Parameter::Angles {
            spec,
            key: format!("{key}.freqs"),
            heads,
            dh,
        })?;
        let rot = self.op(
            Op::Rope {
                q,
                k,
                angles,
                heads,
            },
            &[qkv],
            rows,
            3 * d,
        );
        let att = self.op(Op::Attention { heads }, &[rot], rows, d);
        let w = self.weight(&format!("{key}.v_dwconv.weight"), &[d, 1, 3, 3])?;
        let combined = self.op(Op::Depthwise { w }, &[att, qkv], rows, d);
        self.linear(combined, &format!("{key}.proj"), d, false)
    }

    fn ray(&mut self, x: usize, key: &str) -> Result<usize> {
        let n_cells = self.model.spec.n_cells;
        let (source, start) = if self.project_full_ray {
            (x, 1)
        } else {
            (self.slice(x, 1, n_cells), 0)
        };
        let (rows, d) = self.shape(source);
        let width = self
            .tensors
            .tensor(&format!("{key}.w_a.bias"))?
            .data()
            .len()
            / 2;
        ensure!(
            width > 0 && width % 8 == 0 && d % width == 0,
            "invalid ray gate width {width}"
        );
        // Fuse v_proj [d, d], out_gate [d, d], and w_a [width, d] into one TensorCore GEMM.
        let w = self.parameter(Parameter::Concat {
            parts: vec![
                ConcatPart::Tensor {
                    key: format!("{key}.v_proj.weight"),
                    shape: vec![d, d],
                },
                ConcatPart::Tensor {
                    key: format!("{key}.out_gate.weight"),
                    shape: vec![d, d],
                },
                ConcatPart::Tensor {
                    key: format!("{key}.w_a.weight"),
                    shape: vec![width, d],
                },
            ],
            linear: true,
        })?;
        let bias = self.parameter(Parameter::Concat {
            parts: vec![
                ConcatPart::Zeros(2 * d),
                ConcatPart::Tensor {
                    key: format!("{key}.w_a.bias"),
                    shape: vec![width],
                },
            ],
            linear: true,
        })?;
        let vgd = self.op(
            Op::Linear {
                w,
                bias: Some(bias),
            },
            &[source],
            rows,
            2 * d + width,
        );
        let mixed = self.op(
            Op::Ray {
                groups: width / 8,
                start,
            },
            &[vgd],
            n_cells,
            d,
        );
        self.linear(mixed, &format!("{key}.o_proj"), d, false)
    }

    fn build(&mut self) -> Result<()> {
        let mut x = self.embedding()?;
        let (s, d) = self.shape(x);
        let inner = self.model.config.d_inner_override;
        let hidden = self.model.config.ffn_hidden_override;
        for i in 0..self.model.config.n_outer_override {
            let block = format!("outer_blocks.{i}");
            let mut conditioning = None;
            let norm = if i >= self.model.config.cond_start_layer {
                let cls = self.slice(x, 0, 1);
                let h = (d / 2).clamp(32, 128);
                let fc = self.linear(cls, &format!("{block}.cond_mod.fc1"), h, true)?;
                let fc = self.op(Op::Silu, &[fc], 1, h);
                let ctl = self.linear(fc, &format!("{block}.cond_mod.fc2"), 3 * d, true)?;
                conditioning = Some(ctl);
                let gain = self.weight(&format!("{block}.pre_norm.weight"), &[d])?;
                self.op(Op::Modulate { gain }, &[x, ctl], s, d)
            } else {
                self.norm(x, &format!("{block}.pre_norm"), false)?
            };
            let mut u = self.linear(norm, &format!("{block}.down_proj"), inner, false)?;
            for j in 0..3 {
                let key = format!("{block}.inner{j}");
                let norm = self.norm(u, &format!("{key}.norm1"), true)?;
                let mixer = format!("{key}.attn");
                let (delta, start) = if j == 1 {
                    (self.ray(norm, &mixer)?, 1)
                } else {
                    (self.attention(norm, &mixer)?, 0)
                };
                u = self.op(
                    Op::Residual {
                        start,
                        low: true,
                        modulated: false,
                    },
                    &[u, delta],
                    s,
                    inner,
                );
                let n = self.norm(u, &format!("{key}.norm2"), true)?;
                let uv = self.linear(n, &format!("{key}.ffn.w13"), 2 * hidden, false)?;
                let act = self.op(Op::SwiGlu, &[uv], s, hidden);
                let delta = self.linear(act, &format!("{key}.ffn.w2"), inner, false)?;
                u = self.op(
                    Op::Residual {
                        start: 0,
                        low: true,
                        modulated: false,
                    },
                    &[u, delta],
                    s,
                    inner,
                );
            }
            let norm = self.norm(u, &format!("{block}.post_norm"), true)?;
            let up = self.linear(norm, &format!("{block}.up_proj"), d, false)?;
            let mut xs = vec![x, up];
            xs.extend(conditioning);
            x = self.op(
                Op::Residual {
                    start: 0,
                    low: false,
                    modulated: conditioning.is_some(),
                },
                &xs,
                s,
                d,
            );
        }
        let spec = self.model.spec;
        let cells = self.slice(x, 1, spec.n_cells);
        let pool = self.op(Op::Pool, &[cells], 1, 2 * d);
        let pool = self.norm(pool, "cls_pool.norm", false)?;
        let hidden = (d / 4).max(16);
        let pool = self.linear(pool, "cls_pool.down", hidden, false)?;
        let pool = self.op(Op::Silu, &[pool], 1, hidden);
        let pool = self.linear(pool, "cls_pool.up", d, false)?;
        let cls = self.slice(x, 0, 1);
        let cls = self.op(
            Op::Residual {
                start: 0,
                low: false,
                modulated: false,
            },
            &[cls, pool],
            1,
            d,
        );
        let cls = self.norm(cls, "final_norm", false)?;
        self.model.wdl = self.linear(cls, "v_head", 3, true)?;
        let cells = self.norm(cells, "final_norm", false)?;
        match spec.policy_head {
            PolicyHead::MoveTable => {
                // Fuse move_q [d, d] and move_k [d, d] into one [2*d, d] TensorCore GEMM.
                let qk_w = self.parameter(Parameter::Concat {
                    parts: vec![
                        ConcatPart::Tensor {
                            key: "move_q.weight".into(),
                            shape: vec![d, d],
                        },
                        ConcatPart::Tensor {
                            key: "move_k.weight".into(),
                            shape: vec![d, d],
                        },
                    ],
                    linear: true,
                })?;
                let qk_b = self.parameter(Parameter::Concat {
                    parts: vec![
                        ConcatPart::Tensor {
                            key: "move_q.bias".into(),
                            shape: vec![d],
                        },
                        ConcatPart::Tensor {
                            key: "move_k.bias".into(),
                            shape: vec![d],
                        },
                    ],
                    linear: true,
                })?;
                let qk = self.op(
                    Op::Linear {
                        w: qk_w,
                        bias: Some(qk_b),
                    },
                    &[cells],
                    spec.n_cells,
                    2 * d,
                );
                self.model.logits = self.op(Op::Policy, &[qk], 1, spec.n_actions);
            }
            PolicyHead::Place => {
                let raw_u = self.linear(cells, "place_head", 1, true)?;
                self.model.logits = self.op(Op::PlacePolicy, &[raw_u], 1, spec.n_actions);
            }
        }
        Ok(())
    }
}

fn read_checkpoint(bytes: &[u8]) -> Result<(BoardSpec, Config, usize, SafeTensors<'_>)> {
    let (_, meta) = SafeTensors::read_metadata(bytes)?;
    let meta = meta.metadata().as_ref().context("missing actor metadata")?;
    ensure!(
        meta.get("format").is_some_and(|s| s == "tengen-actor-1"),
        "unsupported weight format"
    );
    let game = meta.get("game").context("missing game")?;
    let spec = BoardSpec::from_game(game)?;
    let raw: serde_json::Value =
        serde_json::from_str(meta.get("config").context("missing config")?)?;
    // PBBVWConfig omits optional BoardTransformer constructor arguments when the defaults apply.
    use serde_json::json;
    for (key, expected) in [
        ("arch", json!("u_dw_ray")),
        ("agg_mode", json!("softmax")),
        ("geom_mode", json!("rope_2d")),
        ("pos_mode", json!("edge_dist")),
        ("stem_mode", json!("none")),
        ("cond_mode", json!("sc_ada")),
        ("cond_norm", json!(false)),
        ("value_bins", json!(3)),
        ("loop_mid_iters", json!(1)),
        ("use_cls_pool", json!(true)),
        ("slot2_full_tokens", json!(false)),
        ("slot2", json!("ray")),
        ("inner_v_dwconv", json!(true)),
        ("static_decay", json!(false)),
        ("action_mode", json!(spec.action_mode_name())),
    ] {
        if let Some(actual) = raw.get(key).filter(|v| !v.is_null()) {
            ensure!(
                actual == &expected,
                UnsupportedNetwork(format!("unsupported {key}={actual} (expected {expected})"))
            );
        }
    }
    if let Some(v) = raw.get("rule_cond_modes").filter(|v| !v.is_null()) {
        if spec.rule_cond_modes <= 1 {
            ensure!(
                matches!(v.as_u64(), Some(0 | 1)),
                UnsupportedNetwork(format!("unsupported rule_cond_modes={v} (expected 0 or 1)"))
            );
        } else {
            ensure!(
                v.as_u64() == Some(spec.rule_cond_modes as u64),
                UnsupportedNetwork(format!(
                    "unsupported rule_cond_modes={v} (expected {})",
                    spec.rule_cond_modes
                ))
            );
        }
    }
    for (key, base) in [
        ("d_outer_override", "d_model"),
        ("n_heads_override", "n_heads"),
    ] {
        if let Some(v) = raw.get(key).filter(|v| !v.is_null()) {
            ensure!(
                Some(v) == raw.get(base),
                UnsupportedNetwork(format!(
                    "unsupported {key}={v} (expected {base}={})",
                    raw[base]
                ))
            );
        }
    }
    let tensors = SafeTensors::deserialize(bytes)?;
    let stored = tensors
        .tensor("registers")?
        .shape()
        .get(1)
        .copied()
        .context("invalid registers shape")?;
    if let Some(v) = raw.get("n_registers").filter(|v| !v.is_null()) {
        ensure!(
            v.as_u64().and_then(|n| usize::try_from(n).ok()) == Some(stored),
            "n_registers={v} differs from the registers tensor"
        );
    }
    ensure!(
        stored <= 16,
        UnsupportedNetwork(format!("unsupported n_registers={stored}, maximum is 16"))
    );
    let cfg: Config = serde_json::from_value(raw)?;
    ensure!(
        meta.get("arm").is_some_and(|s| !s.is_empty()),
        "missing arm"
    );
    for (name, tensor) in tensors.iter() {
        if tensor.dtype() == Dtype::BF16 {
            let finite = tensor
                .data()
                .chunks_exact(2)
                .all(|v| u16::from_le_bytes([v[0], v[1]]) & 0x7f80 != 0x7f80);
            ensure!(finite, "weight {name} contains a non-finite BF16 value");
        } else {
            use Dtype::*;
            ensure!(
                matches!(
                    tensor.dtype(),
                    BOOL | I8 | U8 | I16 | U16 | I32 | U32 | I64 | U64
                ),
                "weight {name} has dtype {:?}; floating weights must be BF16",
                tensor.dtype()
            );
        }
    }
    Ok((spec, cfg, stored, tensors))
}
impl Model {
    pub fn replacement_weights(&self, path: &Path) -> Result<Vec<f32>> {
        let bytes =
            std::fs::read(path).with_context(|| format!("reading weights {}", path.display()))?;
        let (spec, cfg, registers, tensors) = read_checkpoint(&bytes)?;
        ensure!(
            spec == self.spec && cfg == self.config && registers == self.registers,
            crate::NetworkChanged
        );
        let mut weights = Vec::new();
        for param in &self.parameters {
            param.append(&tensors, self.precision, self.angle_precision, &mut weights)?;
        }
        Ok(weights)
    }
    pub fn load(
        path: &Path,
        precision: Precision,
        angle_precision: Precision,
        project_full_ray: bool,
    ) -> Result<Self> {
        let bytes =
            std::fs::read(path).with_context(|| format!("reading weights {}", path.display()))?;
        let (spec, cfg, registers, tensors) = read_checkpoint(&bytes)?;
        ensure!(
            cfg.n_outer_override > 0 && cfg.depth > 0,
            "invalid depth or n_outer_override"
        );
        ensure!(
            cfg.n_outer_override <= 32 && cfg.depth == 3 * cfg.n_outer_override,
            UnsupportedNetwork(format!(
                "unsupported depth={} with n_outer_override={}",
                cfg.depth, cfg.n_outer_override
            ))
        );
        ensure!(
            cfg.d_model > 0
                && cfg.d_inner_override > 0
                && cfg.ffn_hidden_override > 0
                && cfg.n_heads > 0,
            "invalid zero network dimension"
        );
        ensure!(
            cfg.d_model <= 2048 && cfg.d_inner_override <= 2048 && cfg.ffn_hidden_override <= 8192 && cfg.edge_dist_k <= 90,
            UnsupportedNetwork(format!("unsupported network dimensions: d_model={}, d_inner_override={}, ffn_hidden_override={}, edge_dist_k={}", cfg.d_model, cfg.d_inner_override, cfg.ffn_hidden_override, cfg.edge_dist_k))
        );
        ensure!(
            cfg.n_heads <= 64 && cfg.d_inner_override % (2 * cfg.n_heads) == 0,
            UnsupportedNetwork(format!(
                "unsupported n_heads={} for d_inner_override={}",
                cfg.n_heads, cfg.d_inner_override
            ))
        );
        let mut builder = Builder {
            tensors,
            project_full_ray,
            model: Self {
                spec,
                config: cfg,
                registers,
                precision,
                angle_precision,
                weights: vec![],
                parameters: vec![],
                nodes: vec![],
                wdl: 0,
                logits: 0,
                slots: vec![],
                sizes: vec![],
            },
        };
        builder.build()?;
        let mut m = builder.model;
        let len = m.nodes.len();
        let mut last: Vec<_> = (0..len).collect();
        for (i, op) in m.nodes.iter().enumerate() {
            for &arg in &op.inputs {
                last[arg] = i;
            }
        }
        // Both writes in a fused launch overlap every read, including shorter ray deltas.
        for (i, node) in m.nodes.iter().enumerate() {
            if m.residual_norm_gain(i).is_some() || m.attention_depthwise_weight(i).is_some() {
                for &arg in &node.inputs {
                    last[arg] = last[arg].max(i + 1);
                }
            }
        }
        last[m.wdl] = len;
        let mut busy = Vec::<usize>::new();
        for (i, node) in m.nodes.iter().enumerate() {
            let elements = node.rows * node.cols;
            let available = busy
                .iter()
                .enumerate()
                .filter(|&(_, end)| *end < i)
                .min_by_key(|&(s, _)| m.sizes[s].abs_diff(elements))
                .map(|(s, _)| s);
            let slot = available.unwrap_or_else(|| {
                busy.push(0);
                m.sizes.push(0);
                busy.len() - 1
            });
            busy[slot] = last[i];
            m.sizes[slot] = m.sizes[slot].max(elements);
            m.slots.push(slot);
        }
        Ok(m)
    }

    pub fn residual_norm_gain(&self, i: usize) -> Option<usize> {
        let res = &self.nodes[i];
        let norm = self.nodes.get(i + 1)?;
        match (&res.op, &norm.op) {
            (
                Op::Residual {
                    low: true,
                    modulated: false,
                    ..
                },
                Op::Norm { low: true, gain },
            ) if norm.inputs == [i]
                && (res.rows, res.cols) == (norm.rows, norm.cols)
                && res.cols % 2 == 0 =>
            {
                Some(*gain)
            }
            _ => None,
        }
    }

    pub fn rope_attention_depthwise_weight(&self, i: usize) -> Option<usize> {
        let rope = &self.nodes[i];
        let Op::Rope { heads, .. } = rope.op else {
            return None;
        };
        let &[qkv] = rope.inputs.as_slice() else {
            return None;
        };
        let att = self.nodes.get(i + 1)?;
        let dw = self.nodes.get(i + 2)?;
        let Op::Depthwise { w } = dw.op else {
            return None;
        };
        // QKV is already live through the depthwise node, so its output cannot alias our input.
        (matches!(att.op, Op::Attention { heads: h } if h == heads)
            && att.inputs == [i]
            && dw.inputs == [i + 1, qkv]
            && (rope.rows, rope.cols) == (att.rows, 3 * att.cols)
            && (att.rows, att.cols) == (dw.rows, dw.cols)
            && !self.nodes[i + 3..]
                .iter()
                .any(|n| n.inputs.contains(&i) || n.inputs.contains(&(i + 1))))
        .then_some(w)
    }

    pub fn attention_depthwise_weight(&self, i: usize) -> Option<usize> {
        let att = &self.nodes[i];
        let Op::Attention { heads } = att.op else {
            return None;
        };
        let &[rot] = att.inputs.as_slice() else {
            return None;
        };
        let rope = self.nodes.get(rot)?;
        let Op::Rope { heads: rope_heads, .. } = rope.op else {
            return None;
        };
        let &[qkv] = rope.inputs.as_slice() else {
            return None;
        };
        let dw = self.nodes.get(i + 1)?;
        let Op::Depthwise { w } = dw.op else {
            return None;
        };
        // `rope` copies V untouched into `rot`, so `tiled_attention_256` can read V from `rot`
        // directly when fusing Attention + Depthwise without repeating K RoPE across Q tiles.
        (rope_heads == heads
            && dw.inputs == [i, qkv]
            && (rope.rows, rope.cols) == (att.rows, 3 * att.cols)
            && (att.rows, att.cols) == (dw.rows, dw.cols)
            && !self.nodes[i + 2..].iter().any(|n| n.inputs.contains(&i)))
        .then_some(w)
    }
}

pub(crate) fn validate(spec: BoardSpec, batch: &Batch, tau: f32) -> Result<()> {
    ensure!(tau.is_finite() && tau > 0.0, "temperature must be positive");
    ensure!(
        batch.n.checked_mul(spec.n_cells) == Some(batch.tokens.len())
            && batch.n.checked_mul(spec.n_actions) == Some(batch.legal.len()),
        "invalid {} batch dimensions",
        spec.name
    );
    let max_token = spec.max_token();
    ensure!(
        batch.tokens.iter().all(|&x| (x as usize) < max_token),
        "invalid {} piece token",
        spec.name
    );
    ensure!(
        batch
            .legal
            .chunks_exact(spec.n_actions)
            .all(|row| row.iter().any(|&v| v != 0)),
        "position has no legal moves"
    );
    Ok(())
}

pub(crate) fn finish(
    spec: BoardSpec,
    mut logits: Vec<f32>,
    wdl: &[f32],
    mask: &[u8],
    tau: f32,
) -> Output {
    for (row, legal) in logits
        .chunks_exact_mut(spec.n_actions)
        .zip(mask.chunks_exact(spec.n_actions))
    {
        let raw_max = row
            .iter()
            .zip(legal)
            .filter(|(_, m)| **m != 0)
            .map(|(v, _)| *v)
            .fold(f32::NEG_INFINITY, f32::max);
        let sum: f32 = row
            .iter()
            .zip(legal)
            .filter(|(_, m)| **m != 0)
            .map(|(v, _)| ((*v - raw_max) / tau).exp())
            .sum();
        let log_z = sum.ln();
        for (v, &m) in row.iter_mut().zip(legal) {
            *v = if m != 0 {
                (*v - raw_max) / tau - log_z
            } else {
                f32::NEG_INFINITY
            };
        }
    }
    let mut value = Vec::with_capacity(wdl.len() / 3);
    let mut draw = Vec::with_capacity(wdl.len() / 3);
    for l in wdl.chunks_exact(3) {
        let max = l[0].max(l[1]).max(l[2]);
        let loss = (l[0] - max).exp();
        let tie = (l[1] - max).exp();
        let win = (l[2] - max).exp();
        let sum = loss + tie + win;
        value.push((win - loss) / sum);
        draw.push(tie / sum);
    }
    Output {
        log_pi: logits,
        value,
        draw,
    }
}
