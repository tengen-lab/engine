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

pub mod npy_npz;
mod opening;
mod records;
pub use opening::RegretPool;
use records::{Game, Step};

const LIMIT: u16 = 400;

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
}

pub struct Shard {
    pub meta: Value,
    pub samples: Vec<RootSample>,
    pub average_length: f64,
    pub average_batch: f64,
    pub publish_sec: f64,
}

pub struct RootSample {
    pub tokens: Vec<u8>,
    pub legal: Vec<u8>,
    pub tau: f32,
    pub log_pi: Vec<f32>,
    pub value: f32,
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

fn turns(
    model: &mut dyn Inference,
    states: &[&GameState],
    full: bool,
    full_evals: usize,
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
    let output = model.run(&root, tau)?;
    samples.observe(&root, tau, &output);
    tick(states.len())?;
    if !full {
        let seeds: Vec<_> = states.iter().map(|_| rng.u64(..)).collect();
        return output
            .log_pi
            .par_chunks_exact(N_ACTIONS)
            .zip(seeds)
            .zip(output.value)
            .map(|((lp, seed), raw)| {
                let mut rng = Rng::with_seed(seed);
                let mut legal_weights = lp
                    .iter()
                    .enumerate()
                    .filter(|(_, v)| v.is_finite())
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
    while let Some((n, tokens, legal)) = forest.next_pending_batch() {
        let leaf = model.run(
            &Batch {
                n,
                tokens: &tokens,
                legal: &legal,
            },
            1.,
        )?;
        forest.apply_evals(&leaf.log_pi, &leaf.value);
        tick(n)?;
    }
    let (_, masks, intra_pi, weights, _, _, nodes) = forest
        .extract_intra_tree_samples(2, rng.u64(..), "prop")
        .map_err(|e| anyhow!(e))?;
    let (actions, pi, values, _, _, _) = forest.finish_with_stats();
    Ok(forest
        .tree_edges()
        .into_par_iter()
        .enumerate()
        .map(|(i, (edges, root_q))| Turn {
            action: actions[i],
            step: Step {
                full: true,
                edges,
                root_q,
                intra: nodes[i],
                policy: sparse(&pi, &legal, i)
                    .into_iter()
                    .map(|p| p as f32)
                    .collect(),
                intra_policy: if nodes[i] == 0 {
                    vec![]
                } else {
                    sparse(&intra_pi, &masks, i)
                },
                value: values[i] as f32,
                weight: weights[i],
                raw: output.value[i],
            },
        })
        .collect())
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
    let mut rng = Rng::with_seed(task.seed);
    let mut reservoir = Reservoir {
        rows: vec![],
        seen: 0,
        rng: Rng::with_seed(rng.u64(..)),
    };
    let mut cost = task.estimated_cost.filter(|v| *v > 0.);
    let cold = cost.is_none();
    let (mut evals, mut roots, mut steps, mut batches, mut rows, mut plies) = (0, 0, 0, 0, 0, 0);
    let mut games = Vec::new();
    while evals < task.target {
        let wanted = cost.map_or(1, |e| {
            (((task.target - evals) as f64 / e).round_ties_even() as usize).max(1)
        });
        let count = wanted
            .min(task.parallel)
            .min((65_536 - rows) / usize::from(LIMIT));
        if count == 0 {
            break;
        }
        let mut slots = Vec::with_capacity(count);
        for _ in 0..count {
            progress(evals, games.len())?;
            let (slot, opening_cost) = opening::open(pool, model, task.round, &mut rng)?;
            evals += opening_cost;
            roots += opening_cost;
            slots.push(slot);
        }
        while !slots.is_empty() {
            batches += 1;
            steps += slots.len();
            roots += slots.len();
            let (full, fast): (Vec<_>, Vec<_>) = (0..slots.len()).partition(|_| rng.f64() < 0.25);
            let mut chosen: Vec<Option<Turn>> = (0..slots.len()).map(|_| None).collect();
            for (indices, is_full) in [(&full, true), (&fast, false)] {
                let states: Vec<_> = indices.iter().map(|&i| &slots[i].state).collect();
                let results = turns(
                    model,
                    &states,
                    is_full,
                    task.full_evals,
                    &mut reservoir,
                    &mut rng,
                    &mut |n| {
                        evals += n;
                        progress(evals, games.len())
                    },
                )?;
                for (&i, turn) in indices.iter().zip(results) {
                    chosen[i] = Some(turn);
                }
            }
            let ends: Vec<_> = slots
                .par_iter_mut()
                .zip(chosen)
                .map(|(slot, turn)| {
                    let turn = turn.unwrap();
                    slot.state.step_in_place(turn.action);
                    slot.game.moves.push(turn.action as u16);
                    slot.game.rounds.push(task.round);
                    slot.game.steps.push(turn.step);
                    slot.state.terminal_value(LIMIT, 7.)
                })
                .collect();
            let mut live = Vec::with_capacity(slots.len());
            for (slot, end) in slots.into_iter().zip(ends) {
                if let Some(tv) = end {
                    let mut g = slot.game;
                    g.result = tv as i8;
                    pool.finished(&g);
                    rows += g.steps.iter().filter(|s| s.full).count();
                    plies += g.moves.len();
                    games.push(g);
                } else {
                    live.push(slot);
                }
            }
            slots = live;
        }
        cost = Some(evals as f64 / games.len() as f64);
        if !cold && count == wanted {
            break;
        }
    }
    progress(evals, games.len())?;
    let meta = json!({"schema_version":3,"epoch":task.epoch,"actor_id":task.actor,"seq":task.seq,
        "model_round":task.round,"model_rounds":[task.round],"game_name":"xiangqi","arch":"u_dw_ray",
        "d_model":task.width,"depth":task.depth,"continual":true,"tau_play":0.25,"evals":evals,
        "root_evals":roots,"rows":rows,"n_trajs_added":games.len()});
    let average_length = plies as f64 / games.len() as f64;
    let start = Instant::now();
    records::write(path, &meta, games, model.precision())?;
    Ok(Shard {
        meta,
        samples: reservoir.rows,
        average_length,
        average_batch: steps as f64 / batches as f64,
        publish_sec: start.elapsed().as_secs_f64(),
    })
}
