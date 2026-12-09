use anyhow::{anyhow, bail, ensure, Result};
use fastrand::Rng;
use rayon::prelude::*;
use serde_json::{json, Value};
use std::path::Path;
use std::time::Instant;
use tengen_games::{gomoku15, xiangqi, GameKind, GameState, RustGumbelForest};
use tengen_infer::{Batch, Inference, Output};

pub mod eval;
pub mod npy_npz;
mod opening;
mod records;
pub use opening::RegretPool;
use records::{Game, Step};

const MAX_INFERENCE_BATCH: usize = 256;

#[derive(Clone, Copy, Debug)]
pub(crate) struct OpeningConfig {
    pub n_rules: u8,
    pub balanced_prob: f64,
    pub random_prob: f64,
    pub max_plies: usize,
    pub box_margin: usize,
    pub rgsc_prob: f64,
}

#[derive(Clone, Copy, Debug)]
pub(crate) struct GameSpec {
    pub name: &'static str,
    pub kind: GameKind,
    pub rows: usize,
    pub cols: usize,
    pub n_cells: usize,
    pub n_actions: usize,
    pub limit: u16,
    pub komi: f64,
    pub opening: OpeningConfig,
}

impl GameSpec {
    pub const XIANGQI: Self = Self {
        name: "xiangqi",
        kind: GameKind::Xiangqi,
        rows: xiangqi::ROWS,
        cols: xiangqi::COLS,
        n_cells: xiangqi::N_CELLS,
        n_actions: xiangqi::N_ACTIONS,
        limit: 400,
        komi: 0.0,
        opening: OpeningConfig {
            n_rules: 1,
            balanced_prob: 0.35,
            random_prob: 0.15,
            max_plies: 2,
            box_margin: 0,
            rgsc_prob: 0.15,
        },
    };

    pub const GOMOKU15_MULTIRULE: Self = Self {
        name: "gomoku15_multirule",
        kind: GameKind::Gomoku15,
        rows: gomoku15::ROWS,
        cols: gomoku15::COLS,
        n_cells: gomoku15::N_CELLS,
        n_actions: gomoku15::N_ACTIONS,
        limit: 225,
        komi: 0.0,
        opening: OpeningConfig {
            n_rules: 3,
            balanced_prob: 0.60,
            random_prob: 0.0,
            max_plies: 4,
            box_margin: 3,
            rgsc_prob: 0.15,
        },
    };

    pub fn from_name(game: &str) -> Result<Self> {
        match game {
            "xiangqi" => Ok(Self::XIANGQI),
            "gomoku15_multirule" => Ok(Self::GOMOKU15_MULTIRULE),
            other => bail!("unsupported native selfplay game={other}"),
        }
    }
}

#[derive(serde::Deserialize)]
pub struct DeviceCheckRule {
    pub sample_count: usize,
    pub outliers_to_fail: usize,
}

pub static DEVICE_CHECK: std::sync::LazyLock<DeviceCheckRule> = std::sync::LazyLock::new(|| {
    serde_json::from_str(include_str!("../../../data/device_check.json"))
        .expect("bundled device check rule")
});

pub struct Task<'a> {
    pub game: &'a str,
    pub actor: &'a str,
    pub epoch: i64,
    pub round: i64,
    pub seq: u64,
    pub width: usize,
    pub depth: usize,
    pub parallel: usize,
    pub full_evals: usize,
    pub fast_evals: usize,
    pub max_considered_actions: usize,
    pub target: usize,
    pub estimated_cost: Option<f64>,
    pub seed: u64,
    /// Write the root network outputs of every full search into the shard (lease `root_outputs`).
    pub root_outputs: bool,
}

pub struct Shard {
    pub meta: Value,
    pub samples: Vec<RootSample>,
    pub average_length: f64,
    pub average_batch: f64,
    pub publish_sec: f64,
    pub inference_sec: f64,
    pub average_inference_batch: f64,
}

#[derive(Clone)]
pub struct RootSample {
    pub tokens: Vec<u8>,
    pub legal: Vec<u8>,
    pub tau: f32,
    pub log_pi: Vec<f32>,
    pub value: f32,
    pub draw: f32,
}

struct Evaluator<'a> {
    spec: GameSpec,
    model: &'a mut dyn Inference,
    calls: usize,
    rows: usize,
    elapsed: std::time::Duration,
}

impl Evaluator<'_> {
    fn run(&mut self, batch: &Batch, tau: f32, stage: &str) -> Result<Output> {
        let mut out = Output::default();
        self.run_into(batch, tau, stage, &mut out)?;
        Ok(out)
    }

    /// Evaluate `batch` into `out`, reusing its buffers (backends that implement
    /// `Inference::run_into` write in place). Chunking, call accounting, shape and finiteness
    /// checks are identical to `run`.
    fn run_into(&mut self, batch: &Batch, tau: f32, stage: &str, out: &mut Output) -> Result<()> {
        if batch.n > MAX_INFERENCE_BATCH {
            out.log_pi.clear();
            out.value.clear();
            out.draw.clear();
            out.log_pi.reserve(batch.legal.len());
            out.value.reserve(batch.n);
            out.draw.reserve(batch.n);
            let mut part = Output::default();
            for first in (0..batch.n).step_by(MAX_INFERENCE_BATCH) {
                let end = (first + MAX_INFERENCE_BATCH).min(batch.n);
                self.run_into(
                    &Batch {
                        n: end - first,
                        tokens: &batch.tokens[first * self.spec.n_cells..end * self.spec.n_cells],
                        legal: &batch.legal[first * self.spec.n_actions..end * self.spec.n_actions],
                    },
                    tau,
                    stage,
                    &mut part,
                )?;
                out.log_pi.extend_from_slice(&part.log_pi);
                out.value.extend_from_slice(&part.value);
                out.draw.extend_from_slice(&part.draw);
            }
            return Ok(());
        }
        self.calls += 1;
        self.rows += batch.n;
        let start = Instant::now();
        self.model.run_into(batch, tau, out)?;
        self.elapsed += start.elapsed();
        ensure!(
            out.log_pi.len() == batch.legal.len()
                && out.value.len() == batch.n
                && out.draw.len() == batch.n,
            "device_self_check_failed invalid {stage} output shape in batch {}",
            self.calls
        );
        for (field, index) in [
            ("value", out.value.iter().position(|v| !v.is_finite())),
            ("draw", out.draw.iter().position(|v| !v.is_finite())),
            (
                "log_pi",
                out.log_pi
                    .iter()
                    .zip(batch.legal)
                    .position(|(v, &m)| m != 0 && !v.is_finite()),
            ),
        ] {
            if let Some(index) = index {
                anyhow::bail!("device_self_check_failed nonfinite {field} in {stage} batch {} ({} rows, index {index})",self.calls,batch.n);
            }
        }
        Ok(())
    }
}

struct Reservoir {
    spec: GameSpec,
    rows: Vec<RootSample>,
    seen: usize,
    rng: Rng,
}

impl Reservoir {
    fn observe(&mut self, batch: &Batch, tau: f32, out: &Output) {
        let n_cells = self.spec.n_cells;
        let n_actions = self.spec.n_actions;
        for i in 0..batch.n {
            self.seen += 1;
            let j = if self.seen <= DEVICE_CHECK.sample_count {
                self.seen - 1
            } else {
                self.rng.usize(..self.seen)
            };
            if j >= DEVICE_CHECK.sample_count {
                continue;
            }
            let actions = i * n_actions..(i + 1) * n_actions;
            let row = RootSample {
                tokens: batch.tokens[i * n_cells..(i + 1) * n_cells].to_vec(),
                legal: batch.legal[actions.clone()].to_vec(),
                tau,
                log_pi: out.log_pi[actions].to_vec(),
                value: out.value[i],
                draw: out.draw[i],
            };
            if j == self.rows.len() {
                self.rows.push(row);
            } else {
                self.rows[j] = row;
            }
        }
    }
}

fn sample(weights: impl Iterator<Item = f64> + Clone, rng: &mut Rng) -> Option<usize> {
    let mut ticket = weights.clone().sum::<f64>() * rng.f64();
    weights.enumerate().find_map(|(i, w)| {
        ticket -= w;
        (ticket < 0.).then_some(i)
    })
}

fn encode(spec: GameSpec, states: &[&GameState]) -> (Vec<u8>, Vec<u8>) {
    let mut tokens = vec![0; states.len() * spec.n_cells];
    let mut legal = vec![0; states.len() * spec.n_actions];
    tokens
        .par_chunks_mut(spec.n_cells)
        .zip(legal.par_chunks_mut(spec.n_actions))
        .zip(states)
        .for_each(|((t, m), s)| {
            s.encode_tokens_into(t);
            s.legal_mask_into(spec.limit, m);
        });
    (tokens, legal)
}

struct Slot {
    state: GameState,
    game: Game,
}

struct Turn {
    action: usize,
    step: Step,
}

fn sparse<T: Copy>(n_actions: usize, values: &[T], legal: &[u8], i: usize) -> Vec<T> {
    let range = i * n_actions..(i + 1) * n_actions;
    values[range.clone()]
        .iter()
        .zip(&legal[range])
        .filter_map(|(&p, &m)| (m != 0).then_some(p))
        .collect()
}

#[allow(clippy::too_many_arguments)]
fn turns(
    spec: GameSpec,
    model: &mut Evaluator,
    buffers: &mut TurnBuffers,
    states: &[&GameState],
    full: bool,
    evals: usize,
    max_considered_actions: usize,
    root_outputs: bool,
    samples: &mut Reservoir,
    rng: &mut Rng,
    tick: &mut impl FnMut(usize) -> Result<()>,
) -> Result<Vec<Turn>> {
    if states.is_empty() {
        return Ok(vec![]);
    }
    let (tokens, legal) = encode(spec, states);
    let root = Batch {
        n: states.len(),
        tokens: &tokens,
        legal: &legal,
    };
    let search = full || evals > 1;
    let tau = if search { 1. } else { 0.25 };
    // Root and leaf outputs live in separate persistent buffers: the root output must stay
    // intact through every leaf wave below (it seeds the forest and feeds the shard targets).
    let TurnBuffers {
        out_root,
        out_leaf,
        leaf_tokens,
        leaf_legal,
    } = buffers;
    model.run_into(&root, tau, if full { "full root" } else { "fast root" }, out_root)?;
    let output: &Output = out_root;
    samples.observe(&root, tau, output);
    tick(states.len())?;
    if !search {
        let seeds: Vec<_> = states.iter().map(|_| rng.u64(..)).collect();
        return states
            .par_iter()
            .zip(output.log_pi.par_chunks_exact(spec.n_actions))
            .zip(legal.par_chunks_exact(spec.n_actions))
            .zip(seeds)
            .zip(output.value.par_iter().copied())
            .map(|((((state, lp), mask), seed), raw)| {
                let mut rng = Rng::with_seed(seed);
                let action = sample_fast_action(state, spec, lp, mask, &mut rng)?;
                Ok(Turn {
                    action,
                    step: Step {
                        raw,
                        ..Step::default()
                    },
                })
            })
            .collect();
    }
    let roots = states.iter().map(|s| (*s).clone()).collect();
    let mut forest = RustGumbelForest::new(
        spec.kind,
        roots,
        &output.log_pi,
        &output.value,
        spec.limit,
        spec.komi,
        evals,
        max_considered_actions,
        50.,
        1.,
        full,
        true,
        false,
        rng.u64(..),
    );
    while let Some(n) = forest.next_pending_into(leaf_tokens, leaf_legal) {
        model.run_into(
            &Batch {
                n,
                tokens: leaf_tokens,
                legal: leaf_legal,
            },
            1.,
            "leaf",
            out_leaf,
        )?;
        forest.apply_evals(&out_leaf.log_pi, &out_leaf.value);
        tick(n)?;
    }
    if !full {
        let seeds: Vec<_> = states.iter().map(|_| rng.u64(..)).collect();
        let (actions, pi, _, _) = forest.finish();
        return Ok(forest
            .tree_edges()
            .into_par_iter()
            .zip(legal.par_chunks_exact(spec.n_actions))
            .zip(pi.par_chunks_exact(spec.n_actions))
            .zip(seeds)
            .enumerate()
            .map(|(i, ((((edges, root_q), mask), pi_row), seed))| {
                let mut rng = Rng::with_seed(seed);
                let action = sample_fast_search_action(pi_row, mask, actions[i], &mut rng);
                Turn {
                    action,
                    step: Step {
                        full: false,
                        edges,
                        root_q,
                        raw: output.value[i],
                        ..Step::default()
                    },
                }
            })
            .collect());
    }
    let intra = forest.intra_for_shard(rng.u64(..));
    let (actions, pi, values, _) = forest.finish();
    Ok(forest
        .tree_edges()
        .into_par_iter()
        .zip(intra)
        .enumerate()
        .map(
            |(i, ((edges, root_q), (node, weight, intra_policy)))| Turn {
                action: actions[i],
                step: Step {
                    full: true,
                    edges,
                    root_q,
                    intra: node,
                    policy: sparse(spec.n_actions, &pi, &legal, i)
                        .into_iter()
                        .map(|p| p as f32)
                        .collect(),
                    intra_policy,
                    value: values[i] as f32,
                    weight,
                    raw: output.value[i],
                    // Copied only for a format-4 shard, the one place they are written.
                    draw: if root_outputs { output.draw[i] } else { 0. },
                    log_pi: if root_outputs {
                        sparse(spec.n_actions, &output.log_pi, &legal, i)
                    } else {
                        Vec::new()
                    },
                },
            },
        )
        .collect())
}

/// Sample a fast micro-search move (`n_evals_fast > 1`) from the search-completed policy at `tau=0.25`,
/// matching `pb_bvw.py::collect_gumbel_selfplay_batch` and falling back to `fallback` when degenerate.
fn sample_fast_search_action(
    pi: &[f64],
    mask: &[u8],
    fallback: usize,
    rng: &mut Rng,
) -> usize {
    const TAU: f64 = 0.25;
    let mut max_scaled = f64::NEG_INFINITY;
    let mut count = 0usize;
    for (&p, &m) in pi.iter().zip(mask) {
        if m != 0 && p > 0.0 && p.is_finite() {
            max_scaled = max_scaled.max(p.ln() / TAU);
            count += 1;
        }
    }
    if count <= 1 {
        return fallback;
    }
    let mut weights = pi.iter().zip(mask).enumerate().filter_map(|(i, (&p, &m))| {
        (m != 0 && p > 0.0 && p.is_finite()).then(|| (i, ((p.ln() / TAU) - max_scaled).exp()))
    });
    sample(weights.clone().map(|(_, w)| w), rng)
        .and_then(|idx| weights.nth(idx))
        .map_or(fallback, |(a, _)| a)
}

/// Sample an M=1 fast move restricted to the universal 1-ply rule-admissible set D(s),
/// subtracting the max admissible log-probability before exponentiating to prevent FP32 underflow
/// when D(s) excludes a high-logit losing move.
fn sample_fast_action(
    state: &GameState,
    spec: GameSpec,
    lp: &[f32],
    mask: &[u8],
    rng: &mut Rng,
) -> Result<usize> {
    let mut d_mask = vec![0u8; spec.n_actions];
    let n_adm = state.admissible_fast_mask_into(spec.limit, spec.komi, mask, &mut d_mask);
    if n_adm == 0 {
        anyhow::bail!("empty fast policy");
    }
    let mut max_lp = f32::NEG_INFINITY;
    for (i, &m) in d_mask.iter().enumerate() {
        if m != 0 && lp[i] > max_lp {
            max_lp = lp[i];
        }
    }
    if !max_lp.is_finite() {
        anyhow::bail!("empty fast policy");
    }
    let mut admissible_weights = lp
        .iter()
        .enumerate()
        .filter(|(i, _)| d_mask[*i] != 0)
        .map(|(i, &p)| (i, f64::from(p - max_lp).exp()));
    sample(admissible_weights.clone().map(|(_, w)| w), rng)
        .and_then(|i| admissible_weights.nth(i))
        .ok_or_else(|| anyhow!("empty fast policy"))
        .map(|(a, _)| a)
}

/// Inference buffers reused across every `turns` call of one `play` run.
#[derive(Default)]
struct TurnBuffers {
    out_root: Output,
    out_leaf: Output,
    leaf_tokens: Vec<u8>,
    leaf_legal: Vec<u8>,
}

struct ActiveSlot {
    slot: Slot,
    want_full: bool,
}

#[allow(clippy::too_many_arguments)]
fn step_and_collect(
    spec: GameSpec,
    mut active: Vec<ActiveSlot>,
    indices: &[usize],
    chosen: Vec<Turn>,
    task: &Task,
    pool: &mut RegretPool,
    rng: &mut Rng,
    games: &mut Vec<Game>,
    rows: &mut usize,
    plies: &mut usize,
) -> Vec<ActiveSlot> {
    let mut results: Vec<Option<Turn>> = (0..active.len()).map(|_| None).collect();
    for (&i, t) in indices.iter().zip(chosen) {
        results[i] = Some(t);
    }
    let ends: Vec<Option<f32>> = active
        .par_iter_mut()
        .zip(results)
        .map(|(a, turn_opt)| {
            let Some(turn) = turn_opt else {
                return None;
            };
            a.slot.state.step_in_place(turn.action);
            a.slot.game.moves.push(turn.action as u16);
            a.slot.game.rounds.push(task.round);
            a.slot.game.steps.push(turn.step);
            a.slot.state.terminal_value(spec.limit, spec.komi)
        })
        .collect();

    let mut live = Vec::with_capacity(active.len());
    for (i, (mut a, end)) in active.into_iter().zip(ends).enumerate() {
        let stepped = indices.binary_search(&i).is_ok();
        if let Some(tv) = end {
            let mut g = a.slot.game;
            g.result = tv as i8;
            pool.finished(&g);
            *rows += g.steps.iter().filter(|s| s.full).count();
            *plies += g.moves.len();
            games.push(g);
        } else {
            if stepped {
                a.want_full = rng.f64() < 0.25;
            }
            live.push(a);
        }
    }
    live
}

pub fn play(
    path: &Path,
    task: &Task,
    model: &mut dyn Inference,
    pool: &mut RegretPool,
    mut progress: impl FnMut(usize, usize) -> Result<()>,
) -> Result<Shard> {
    let spec = GameSpec::from_name(task.game)?;
    ensure!(
        task.parallel > 0
            && task.target > 0
            && task.full_evals > 0
            && task.fast_evals > 0
            && task.max_considered_actions >= 2,
        "self-play budgets must be positive and max_considered_actions >= 2"
    );
    let precision = model.precision();
    let mut model = Evaluator {
        spec,
        model,
        calls: 0,
        rows: 0,
        elapsed: Default::default(),
    };
    let mut rng = Rng::with_seed(task.seed);
    let mut reservoir = Reservoir {
        spec,
        rows: vec![],
        seen: 0,
        rng: Rng::new(),
    };
    let mut buffers = TurnBuffers::default();
    let mut cost = task.estimated_cost.filter(|v| *v > 0.);
    let cold = cost.is_none();
    // Conservative full-game ply upper bound per cold game prevents a short lucky first game from
    // exploding Cohort 2 before 4+ completed games stabilize the empirical mean.
    let worst_game_evals =
        ((f64::from(spec.limit) * (task.fast_evals as f64 + 0.30 * task.full_evals as f64)) + 44.0)
            .ceil() as usize;
    let (mut evals, mut roots, mut steps, mut batches, mut rows, mut plies) = (0, 0, 0, 0, 0, 0);
    let mut games = Vec::new();
    while evals < task.target {
        let rem = task.target - evals;
        let safe_upper = (rem / worst_game_evals.max(1)).max(1);
        let mut wanted = cost.map_or(safe_upper, |e| {
            ((rem as f64 / e).round_ties_even() as usize).max(1)
        });
        if cold && games.len() < 4 {
            wanted = wanted.min(safe_upper.max(2));
        }
        let count = wanted
            .min(task.parallel)
            .min((65_536usize.saturating_sub(rows)) / usize::from(spec.limit));
        if count == 0 {
            break;
        }
        progress(evals, games.len())?;
        let (opened, opening_cost) =
            opening::cohort(spec, count, pool, &mut model, task.round, &mut rng)?;
        evals += opening_cost;
        roots += opening_cost;
        let mut slots: Vec<ActiveSlot> = opened
            .into_iter()
            .map(|slot| ActiveSlot {
                slot,
                want_full: rng.f64() < 0.25,
            })
            .collect();

        // Advance fast-ply slots in batched waves inside each cohort so full searches coalesce cleanly.
        while !slots.is_empty() {
            for _ in 0..12 {
                let fast_idx: Vec<usize> = slots
                    .iter()
                    .enumerate()
                    .filter_map(|(i, a)| (!a.want_full).then_some(i))
                    .collect();
                let full_cnt = slots.len() - fast_idx.len();
                if fast_idx.is_empty()
                    || (full_cnt >= 32 && fast_idx.len() * 8 < full_cnt)
                    || (full_cnt > 0 && fast_idx.len() <= 2 && slots.len() >= 16)
                {
                    break;
                }
                batches += 1;
                steps += fast_idx.len();
                roots += fast_idx.len();
                let states: Vec<_> = fast_idx.iter().map(|&i| &slots[i].slot.state).collect();
                let chosen = turns(
                    spec,
                    &mut model,
                    &mut buffers,
                    &states,
                    false,
                    task.fast_evals,
                    task.max_considered_actions,
                    task.root_outputs,
                    &mut reservoir,
                    &mut rng,
                    &mut |n| {
                        evals += n;
                        progress(evals, games.len())
                    },
                )?;
                slots = step_and_collect(
                    spec,
                    slots,
                    &fast_idx,
                    chosen,
                    task,
                    pool,
                    &mut rng,
                    &mut games,
                    &mut rows,
                    &mut plies,
                );
                if slots.is_empty() {
                    break;
                }
            }

            let full_idx: Vec<usize> = slots
                .iter()
                .enumerate()
                .filter_map(|(i, a)| a.want_full.then_some(i))
                .collect();
            if !full_idx.is_empty() {
                batches += 1;
                steps += full_idx.len();
                roots += full_idx.len();
                let states: Vec<_> = full_idx.iter().map(|&i| &slots[i].slot.state).collect();
                let chosen = turns(
                    spec,
                    &mut model,
                    &mut buffers,
                    &states,
                    true,
                    task.full_evals,
                    task.max_considered_actions,
                    task.root_outputs,
                    &mut reservoir,
                    &mut rng,
                    &mut |n| {
                        evals += n;
                        progress(evals, games.len())
                    },
                )?;
                slots = step_and_collect(
                    spec,
                    slots,
                    &full_idx,
                    chosen,
                    task,
                    pool,
                    &mut rng,
                    &mut games,
                    &mut rows,
                    &mut plies,
                );
            }
        }

        cost = Some(evals as f64 / games.len() as f64);
        if !cold && count == wanted {
            break;
        }
    }
    progress(evals, games.len())?;
    // Schema 4 is schema 3 plus the `root_outputs` member; readers that only know 3 must not be given it.
    let schema = if task.root_outputs { 4 } else { 3 };
    let meta = json!({"schema_version":schema,"epoch":task.epoch,"actor_id":task.actor,"seq":task.seq,
        "model_round":task.round,"model_rounds":[task.round],"game_name":spec.name,"arch":"u_dw_ray",
        "d_model":task.width,"depth":task.depth,"continual":true,"tau_play":0.25,"evals":evals,
        "root_evals":roots,"rows":rows,"n_trajs_added":games.len()});
    let average_length = plies as f64 / games.len() as f64;
    let start = Instant::now();
    records::write(path, &meta, games, precision, task.root_outputs)?;
    Ok(Shard {
        meta,
        samples: reservoir.rows,
        average_length,
        inference_sec: model.elapsed.as_secs_f64(),
        average_inference_batch: model.rows as f64 / model.calls as f64,
        average_batch: steps as f64 / batches as f64,
        publish_sec: start.elapsed().as_secs_f64(),
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use tengen_infer::Uniform;

    #[test]
    fn run_into_reuses_buffers_and_matches_run_across_chunks() -> Result<()> {
        let spec = GameSpec::XIANGQI;
        let mut states = vec![GameState::Xiangqi(Box::new(
            tengen_games::xiangqi::XiangqiState::initial(),
        ))];
        while states.len() < MAX_INFERENCE_BATCH + 45 {
            let mut next = states[states.len() - 1].clone();
            let acts = next.legal_actions(spec.limit);
            next.step_in_place(acts[states.len() % acts.len()]);
            if next.terminal_value(spec.limit, spec.komi).is_some() {
                next = states[0].clone();
            }
            states.push(next);
        }
        let refs: Vec<&GameState> = states.iter().collect();
        let (tokens, legal) = encode(spec, &refs);
        let batch = Batch {
            n: refs.len(),
            tokens: &tokens,
            legal: &legal,
        };
        let mut uniform = Uniform;
        let mut model = Evaluator {
            spec,
            model: &mut uniform,
            calls: 0,
            rows: 0,
            elapsed: Default::default(),
        };
        let fresh = model.run(&batch, 1., "leaf")?;
        assert_eq!((model.calls, model.rows), (2, batch.n));
        // A dirty, larger buffer is fully overwritten (cleared, then refilled chunk by chunk).
        let mut reused = Output {
            log_pi: vec![7.0; 3 * batch.legal.len()],
            value: vec![7.0; 3 * batch.n],
            draw: vec![7.0; 3 * batch.n],
        };
        model.run_into(&batch, 1., "leaf", &mut reused)?;
        assert_eq!((model.calls, model.rows), (4, 2 * batch.n));
        assert_eq!(reused.log_pi, fresh.log_pi);
        assert_eq!(reused.value, fresh.value);
        assert_eq!(reused.draw, fresh.draw);
        let small = Batch {
            n: 3,
            tokens: &tokens[..3 * spec.n_cells],
            legal: &legal[..3 * spec.n_actions],
        };
        model.run_into(&small, 1., "leaf", &mut reused)?;
        assert_eq!(reused.log_pi.len(), 3 * spec.n_actions);
        assert_eq!(reused.log_pi[..], fresh.log_pi[..3 * spec.n_actions]);
        assert_eq!(reused.value.len(), 3);
        Ok(())
    }

    #[test]
    fn cold_start_bounds_cohort_overshoot_across_budgets() -> Result<()> {
        let dir = tempfile::tempdir()?;
        for full_evals in [4usize, 16usize] {
            let shard_path = dir.path().join(format!("cold_{full_evals}.npz"));
            let task = Task {
                game: "xiangqi",
                actor: "test",
                epoch: 0,
                round: 0,
                seq: 0,
                width: 32,
                depth: 3,
                parallel: 256,
                full_evals,
                fast_evals: 1,
                max_considered_actions: 16,
                target: 4096,
                estimated_cost: None,
                seed: 1,
                root_outputs: false,
            };
            let mut pool = RegretPool::default();
            let mut model = Uniform;
            let shard = play(&shard_path, &task, &mut model, &mut pool, |_, _| Ok(()))?;
            let used = shard.meta["evals"].as_u64().unwrap();
            assert!(used >= 4096, "full_evals={full_evals}: expected >= target evals, got {used}");
            assert!(
                used < 6500,
                "full_evals={full_evals}: cold calibration should prevent large overshoot on target=4096, got {used}"
            );
        }
        Ok(())
    }

    #[test]
    fn gomoku_openings_cover_all_rules_and_respect_box_margin() -> Result<()> {
        let spec = GameSpec::GOMOKU15_MULTIRULE;
        let mut uniform = Uniform;
        let mut model = Evaluator {
            spec,
            model: &mut uniform,
            calls: 0,
            rows: 0,
            elapsed: Default::default(),
        };
        let mut pool = RegretPool::default();
        let mut rng = Rng::with_seed(99);
        let (slots, cost) = opening::cohort(spec, 60, &mut pool, &mut model, 1, &mut rng)?;
        assert!(cost > 0);
        let mut seen_rules = [false; 3];
        let mut seen_initial = false;
        let mut seen_balanced = false;
        for slot in &slots {
            assert!(slot.game.rule < 3, "invalid rule {}", slot.game.rule);
            seen_rules[slot.game.rule as usize] = true;
            assert_ne!(slot.game.source, 1, "gomoku random_prob is 0");
            if slot.game.source == 0 {
                seen_initial = true;
                assert!(slot.game.moves.is_empty());
            } else if slot.game.source == 2 {
                seen_balanced = true;
                assert!((1..=4).contains(&slot.game.moves.len()));
                for &mv in &slot.game.moves {
                    let r = usize::from(mv) / spec.cols;
                    let c = usize::from(mv) % spec.cols;
                    assert!(
                        (3..12).contains(&r) && (3..12).contains(&c),
                        "opening move ({r},{c}) fell outside box_margin=3"
                    );
                }
            }
        }
        assert!(seen_rules.iter().all(|&x| x), "expected all 3 rules sampled: {seen_rules:?}");
        assert!(seen_initial && seen_balanced);
        Ok(())
    }

    #[test]
    fn gomoku_selfplay_produces_valid_shard_and_reservoir_samples() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let shard_path = dir.path().join("gomoku_sp.npz");
        let task = Task {
            game: "gomoku15_multirule",
            actor: "test",
            epoch: 0,
            round: 2,
            seq: 7,
            width: 320,
            depth: 9,
            parallel: 8,
            full_evals: 8,
            fast_evals: 1,
            max_considered_actions: 16,
            target: 600,
            estimated_cost: None,
            seed: 42,
            root_outputs: true,
        };
        let mut pool = RegretPool::default();
        let mut model = Uniform;
        let shard = play(&shard_path, &task, &mut model, &mut pool, |_, _| Ok(()))?;
        assert_eq!(shard.meta["game_name"], "gomoku15_multirule");
        assert_eq!(shard.meta["schema_version"], 4);
        assert!(shard.meta["n_trajs_added"].as_u64().unwrap() > 0);
        assert!(!shard.samples.is_empty());
        for s in &shard.samples {
            assert_eq!(s.tokens.len(), gomoku15::N_CELLS);
            assert_eq!(s.legal.len(), gomoku15::N_ACTIONS);
            assert_eq!(s.log_pi.len(), gomoku15::N_ACTIONS);
        }
        Ok(())
    }

    #[test]
    fn fast_move_filters_1ply_forfeit_without_underflow() -> Result<()> {
        let mut xq = xiangqi::XiangqiState::from_fen("5k3/9/9/9/2p6/2r6/C8/N2NB4/9/C3K4 b - - 0 1")
            .map_err(|e| anyhow!(e))?;
        for uci in ["c4a4", "a3d3", "a4c4", "d3a3", "c4a4", "a3d3", "a4c4"] {
            let a = xq.uci_to_action(uci).map_err(|e| anyhow!(e))?;
            xq.step_in_place(a);
        }
        let forfeit = xq.uci_to_action("d3a3").map_err(|e| anyhow!(e))?;
        let state = GameState::Xiangqi(Box::new(xq));
        let spec = GameSpec::XIANGQI;
        let mut mask = vec![0u8; spec.n_actions];
        let _ = state.legal_mask_into(spec.limit, &mut mask);
        let safe_acts: Vec<usize> = mask
            .iter()
            .enumerate()
            .filter_map(|(i, &m)| (m != 0 && i != forfeit).then_some(i))
            .collect();
        assert!(safe_acts.len() >= 2);
        let a_hi = safe_acts[0];
        let a_lo = safe_acts[1];
        // Forfeit dominates raw policy (lp = -1e-6); remaining safe moves are <= -120 (FP32 exp underflow).
        let mut lp = vec![-200.0_f32; spec.n_actions];
        lp[forfeit] = -1e-6;
        lp[a_hi] = -120.0;
        lp[a_lo] = -124.0;
        let mut rng = Rng::with_seed(12345);
        let mut cnt_hi = 0usize;
        let mut cnt_lo = 0usize;
        let draws = 2000;
        for _ in 0..draws {
            let chosen = sample_fast_action(&state, spec, &lp, &mask, &mut rng)?;
            assert_ne!(chosen, forfeit, "avoidable 1-ply self-forfeit must never be sampled");
            if chosen == a_hi {
                cnt_hi += 1;
            } else if chosen == a_lo {
                cnt_lo += 1;
            }
        }
        // True ratio is 1 / (1 + exp(-4)) ≈ 98.20% on a_hi vs 1.80% on a_lo.
        assert_eq!(cnt_hi + cnt_lo, draws);
        let frac_hi = cnt_hi as f64 / draws as f64;
        assert!(
            (0.965..=0.995).contains(&frac_hi),
            "expected ~98.2% on a_hi (not uniform fallback), got {frac_hi:.4}"
        );
        Ok(())
    }

    #[test]
    fn fast_micro_search_and_root_width_produce_valid_fast_trees() -> Result<()> {
        let dir = tempfile::tempdir()?;
        for (game, width, depth, target) in [
            ("xiangqi", 32, 3, 800usize),
            ("gomoku15_multirule", 320, 9, 600usize),
        ] {
            let shard_path = dir.path().join(format!("{game}_fast4_k8.npz"));
            let task = Task {
                game,
                actor: "test",
                epoch: 0,
                round: 1,
                seq: 1,
                width,
                depth,
                parallel: 8,
                full_evals: 16,
                fast_evals: 4,
                max_considered_actions: 8,
                target,
                estimated_cost: None,
                seed: 7,
                root_outputs: true,
            };
            let mut pool = RegretPool::default();
            let mut model = Uniform;
            let shard = play(&shard_path, &task, &mut model, &mut pool, |_, _| Ok(()))?;
            assert!(shard.meta["evals"].as_u64().unwrap() >= target as u64);
            assert!(shard.meta["n_trajs_added"].as_u64().unwrap() > 0);
            // Every reservoir sample must use tau=1.0 when fast_evals > 1.
            assert!(!shard.samples.is_empty());
            assert!(shard.samples.iter().all(|s| s.tau == 1.0));

            let mut archive = zip::ZipArchive::new(std::fs::File::open(&shard_path)?)?;
            let mut steps_raw = Vec::new();
            std::io::Read::read_to_end(&mut archive.by_name("steps.npy")?, &mut steps_raw)?;
            let header = u16::from_le_bytes([steps_raw[8], steps_raw[9]]) as usize;
            let steps = &steps_raw[10 + header..];
            let mut fast_with_edges = 0usize;
            for step in steps.chunks_exact(30) {
                let mode = step[0];
                let n_edges = u32::from_le_bytes(step[2..6].try_into().unwrap()) as usize;
                let intra = u32::from_le_bytes(step[6..10].try_into().unwrap()) as usize;
                let pi_size = u32::from_le_bytes(step[10..14].try_into().unwrap()) as usize;
                let intra_size = u32::from_le_bytes(step[14..18].try_into().unwrap()) as usize;
                if mode == 0 {
                    assert_eq!((intra, pi_size, intra_size), (0, 0, 0));
                    if n_edges > 0 {
                        fast_with_edges += 1;
                    }
                }
            }
            assert!(fast_with_edges > 0, "{game}: expected fast micro-search steps with tree edges");
        }
        Ok(())
    }
}
