use anyhow::{anyhow, ensure, Result};
use fastrand::Rng;
use rayon::prelude::*;
use serde_json::{json, Value};
use std::path::Path;
use std::time::Instant;
use tengen_games::{
    xiangqi::{N_ACTIONS, N_CELLS},
    GameKind, GameState, RustGumbelForest,
};
use tengen_infer::{Batch, Inference, Output};

pub mod eval;
pub mod npy_npz;
mod opening;
mod records;
pub use opening::RegretPool;
use records::{Game, Step};

const LIMIT: u16 = 400;
const MAX_INFERENCE_BATCH: usize = 256;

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
    pub actor: &'a str,
    pub epoch: i64,
    pub round: i64,
    pub seq: u64,
    pub width: usize,
    pub depth: usize,
    pub parallel: usize,
    pub full_evals: usize,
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
    model: &'a mut dyn Inference,
    calls: usize,
    rows: usize,
    elapsed: std::time::Duration,
}

impl Evaluator<'_> {
    fn run(&mut self, batch: &Batch, tau: f32, stage: &str) -> Result<Output> {
        if batch.n > MAX_INFERENCE_BATCH {
            let mut combined = Output {
                log_pi: Vec::with_capacity(batch.legal.len()),
                value: Vec::with_capacity(batch.n),
                draw: Vec::with_capacity(batch.n),
            };
            for first in (0..batch.n).step_by(MAX_INFERENCE_BATCH) {
                let end = (first + MAX_INFERENCE_BATCH).min(batch.n);
                let out = self.run(
                    &Batch {
                        n: end - first,
                        tokens: &batch.tokens[first * N_CELLS..end * N_CELLS],
                        legal: &batch.legal[first * N_ACTIONS..end * N_ACTIONS],
                    },
                    tau,
                    stage,
                )?;
                combined.log_pi.extend(out.log_pi);
                combined.value.extend(out.value);
                combined.draw.extend(out.draw);
            }
            return Ok(combined);
        }
        self.calls += 1;
        self.rows += batch.n;
        let start = Instant::now();
        let out = self.model.run(batch, tau)?;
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
        Ok(out)
    }
}

struct Reservoir {
    rows: Vec<RootSample>,
    seen: usize,
    rng: Rng,
}

impl Reservoir {
    fn observe(&mut self, batch: &Batch, tau: f32, out: &Output) {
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
            let actions = i * N_ACTIONS..(i + 1) * N_ACTIONS;
            let row = RootSample {
                tokens: batch.tokens[i * N_CELLS..(i + 1) * N_CELLS].to_vec(),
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

fn encode(states: &[&GameState]) -> (Vec<u8>, Vec<u8>) {
    let mut tokens = vec![0; states.len() * N_CELLS];
    let mut legal = vec![0; states.len() * N_ACTIONS];
    tokens
        .par_chunks_mut(N_CELLS)
        .zip(legal.par_chunks_mut(N_ACTIONS))
        .zip(states)
        .for_each(|((t, m), s)| {
            s.encode_tokens_into(t);
            s.legal_mask_into(LIMIT, m);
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

fn sparse<T: Copy>(values: &[T], legal: &[u8], i: usize) -> Vec<T> {
    let range = i * N_ACTIONS..(i + 1) * N_ACTIONS;
    values[range.clone()]
        .iter()
        .zip(&legal[range])
        .filter_map(|(&p, &m)| (m != 0).then_some(p))
        .collect()
}

#[allow(clippy::too_many_arguments)]
fn turns(
    model: &mut Evaluator,
    states: &[&GameState],
    full: bool,
    full_evals: usize,
    root_outputs: bool,
    samples: &mut Reservoir,
    rng: &mut Rng,
    tick: &mut impl FnMut(usize) -> Result<()>,
) -> Result<Vec<Turn>> {
    if states.is_empty() {
        return Ok(vec![]);
    }
    let (tokens, legal) = encode(states);
    let root = Batch {
        n: states.len(),
        tokens: &tokens,
        legal: &legal,
    };
    let tau = if full { 1. } else { 0.25 };
    let output = model.run(&root, tau, if full { "full root" } else { "fast root" })?;
    samples.observe(&root, tau, &output);
    tick(states.len())?;
    if !full {
        let seeds: Vec<_> = states.iter().map(|_| rng.u64(..)).collect();
        return output
            .log_pi
            .par_chunks_exact(N_ACTIONS)
            .zip(legal.par_chunks_exact(N_ACTIONS))
            .zip(seeds)
            .zip(output.value)
            .map(|(((lp, mask), seed), raw)| {
                let mut rng = Rng::with_seed(seed);
                let mut legal_weights = lp
                    .iter()
                    .enumerate()
                    .filter(|(i, _)| mask[*i] != 0)
                    .map(|(i, p)| (i, p.exp() as f64));
                let action = sample(legal_weights.clone().map(|(_, w)| w), &mut rng)
                    .and_then(|i| legal_weights.nth(i))
                    .ok_or_else(|| anyhow!("empty fast policy"))?
                    .0;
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
        GameKind::Xiangqi,
        roots,
        &output.log_pi,
        &output.value,
        LIMIT,
        7.,
        full_evals,
        16,
        50.,
        1.,
        true,
        true,
        false,
        rng.u64(..),
    );
    let (mut tokens, mut leaf_legal) = (Vec::new(), Vec::new());
    while let Some(n) = forest.next_pending_into(&mut tokens, &mut leaf_legal) {
        let leaf = model.run(
            &Batch {
                n,
                tokens: &tokens,
                legal: &leaf_legal,
            },
            1.,
            "leaf",
        )?;
        forest.apply_evals(&leaf.log_pi, &leaf.value);
        tick(n)?;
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
                    policy: sparse(&pi, &legal, i)
                        .into_iter()
                        .map(|p| p as f32)
                        .collect(),
                    intra_policy,
                    value: values[i] as f32,
                    weight,
                    raw: output.value[i],
                    // Copied only for a format-4 shard, the one place they are written.
                    draw: if root_outputs { output.draw[i] } else { 0. },
                    log_pi: if root_outputs { sparse(&output.log_pi, &legal, i) } else { Vec::new() },
                },
            },
        )
        .collect())
}

struct ActiveSlot {
    slot: Slot,
    want_full: bool,
    evals_spent: usize,
}

#[allow(clippy::too_many_arguments)]
fn step_and_collect(
    active: Vec<ActiveSlot>,
    indices: &[usize],
    chosen: Vec<Turn>,
    task: &Task,
    pool: &mut RegretPool,
    rng: &mut Rng,
    games: &mut Vec<Game>,
    rows: &mut usize,
    plies: &mut usize,
    finished_evals: &mut usize,
) -> Vec<ActiveSlot> {
    let mut results: Vec<Option<Turn>> = (0..active.len()).map(|_| None).collect();
    for (&i, t) in indices.iter().zip(chosen) {
        results[i] = Some(t);
    }
    let mut active = active;
    let ends: Vec<Option<f32>> = active
        .par_iter_mut()
        .zip(results)
        .map(|(a, turn_opt)| {
            let Some(turn) = turn_opt else {
                return None;
            };
            a.evals_spent += 1 + if turn.step.full { task.full_evals } else { 0 };
            a.slot.state.step_in_place(turn.action);
            a.slot.game.moves.push(turn.action as u16);
            a.slot.game.rounds.push(task.round);
            a.slot.game.steps.push(turn.step);
            a.slot.state.terminal_value(LIMIT, 7.)
        })
        .collect();

    let mut live = Vec::with_capacity(active.len());
    for (i, (mut a, end)) in active.into_iter().zip(ends).enumerate() {
        let stepped = indices.binary_search(&i).is_ok();
        if let Some(tv) = end {
            let mut g = a.slot.game;
            g.result = tv as i8;
            pool.finished(&g);
            let full_cnt = g.steps.iter().filter(|s| s.full).count();
            *finished_evals += a.evals_spent;
            *rows += full_cnt;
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
    ensure!(
        task.parallel > 0 && task.target > 0 && task.full_evals > 0,
        "self-play budgets must be positive"
    );
    let precision = model.precision();
    let mut model = Evaluator {
        model,
        calls: 0,
        rows: 0,
        elapsed: Default::default(),
    };
    let mut rng = Rng::with_seed(task.seed);
    let mut reservoir = Reservoir {
        rows: vec![],
        seen: 0,
        rng: Rng::new(),
    };
    let initial_prior = if task.estimated_cost.is_none() && task.target >= 4096 {
        let avg_evals_per_ply = 0.25 * (task.full_evals as f64 + 1.0) + 0.75;
        Some((100.0 * avg_evals_per_ply).max(32.0))
    } else {
        None
    };
    let prior_cost = task.estimated_cost.filter(|v| *v > 0.).or(initial_prior);
    let (mut evals, mut finished_evals, mut roots, mut steps, mut batches, mut rows, mut plies) =
        (0, 0, 0, 0, 0, 0, 0);
    let mut games: Vec<Game> = Vec::new();
    let mut slots: Vec<ActiveSlot> = Vec::new();
    let min_refill = (task.parallel / 8).clamp(4, 24);

    let calc_to_spawn = |active: &[ActiveSlot],
                         evals_done: usize,
                         fin_games: usize,
                         fin_evals: usize,
                         rows_done: usize|
     -> usize {
        if evals_done >= task.target {
            return 0;
        }
        let row_cap_total = 65_536usize.saturating_sub(rows_done) / usize::from(LIMIT);
        let room = task
            .parallel
            .saturating_sub(active.len())
            .min(row_cap_total.saturating_sub(active.len()));
        if room == 0 {
            return 0;
        }
        let n_started = fin_games + active.len();
        let active_spent: f64 = active.iter().map(|a| a.evals_spent as f64).sum();
        let m_ref: Option<f64> = if fin_games > 0
            && fin_evals > 0
            && (active.is_empty() || (fin_games >= 12 && fin_games * 2 >= active.len()))
        {
            let obs = fin_evals as f64 / fin_games as f64;
            let raw_lb = (fin_evals as f64 + active_spent) / n_started.max(1) as f64;
            let emp = raw_lb.max(obs);
            Some(if active.len() * 2 > fin_games {
                prior_cost.map_or(emp, |p| emp.max(p * 0.85))
            } else {
                emp
            })
        } else {
            prior_cost
        };
        let desired_additional = if let Some(m) = m_ref {
            let in_flight_rem: f64 = active
                .iter()
                .map(|a| {
                    let s = a.evals_spent as f64;
                    (m.max(s) + 0.25 * s) - s
                })
                .sum();
            let e = if n_started > 0 && (active.is_empty() || fin_games >= 12) {
                ((fin_evals as f64 + active_spent + in_flight_rem) / n_started as f64).max(1.0)
            } else {
                m.max(1.0)
            };
            let rem_budget = (task.target - evals_done) as f64;
            let net = ((rem_budget - in_flight_rem).max(0.0) / e).round_ties_even() as usize;
            if active.is_empty() {
                net.max(1)
            } else {
                net
            }
        } else if active.is_empty() {
            1
        } else {
            0
        };
        desired_additional.min(room)
    };

    let spawn_slots = |count: usize,
                       pool: &mut RegretPool,
                       model: &mut Evaluator,
                       rng: &mut Rng,
                       evals: &mut usize,
                       roots: &mut usize,
                       slots: &mut Vec<ActiveSlot>|
     -> Result<()> {
        let (new_slots, opening_cost) =
            opening::cohort(count, pool, model, task.round, rng)?;
        *evals += opening_cost;
        *roots += opening_cost;
        let per_slot_open = opening_cost / count.max(1);
        for (idx, sl) in new_slots.into_iter().enumerate() {
            let wf = rng.f64() < 0.25;
            slots.push(ActiveSlot {
                slot: sl,
                want_full: wf,
                evals_spent: per_slot_open + usize::from(idx < opening_cost % count.max(1)),
            });
        }
        Ok(())
    };

    loop {
        let to_spawn = calc_to_spawn(&slots, evals, games.len(), finished_evals, rows);
        if to_spawn > 0 && (slots.is_empty() || to_spawn >= min_refill) {
            progress(evals, games.len())?;
            spawn_slots(
                to_spawn,
                pool,
                &mut model,
                &mut rng,
                &mut evals,
                &mut roots,
                &mut slots,
            )?;
        }
        if slots.is_empty() {
            break;
        }

        // Advance fast-ply slots in batched waves so full-search slots coalesce into wide GPU batches.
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
                &mut model,
                &states,
                false,
                task.full_evals,
                task.root_outputs,
                &mut reservoir,
                &mut rng,
                &mut |n| {
                    evals += n;
                    progress(evals, games.len())
                },
            )?;
            slots = step_and_collect(
                slots,
                &fast_idx,
                chosen,
                task,
                pool,
                &mut rng,
                &mut games,
                &mut rows,
                &mut plies,
                &mut finished_evals,
            );
            let spawn_now = calc_to_spawn(&slots, evals, games.len(), finished_evals, rows);
            if spawn_now >= min_refill {
                spawn_slots(
                    spawn_now,
                    pool,
                    &mut model,
                    &mut rng,
                    &mut evals,
                    &mut roots,
                    &mut slots,
                )?;
            }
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
                &mut model,
                &states,
                true,
                task.full_evals,
                task.root_outputs,
                &mut reservoir,
                &mut rng,
                &mut |n| {
                    evals += n;
                    progress(evals, games.len())
                },
            )?;
            slots = step_and_collect(
                slots,
                &full_idx,
                chosen,
                task,
                pool,
                &mut rng,
                &mut games,
                &mut rows,
                &mut plies,
                &mut finished_evals,
            );
        }
    }
    progress(evals, games.len())?;
    // Schema 4 is schema 3 plus the `root_outputs` member; readers that only know 3 must not be given it.
    let schema = if task.root_outputs { 4 } else { 3 };
    let meta = json!({"schema_version":schema,"epoch":task.epoch,"actor_id":task.actor,"seq":task.seq,
        "model_round":task.round,"model_rounds":[task.round],"game_name":"xiangqi","arch":"u_dw_ray",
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
