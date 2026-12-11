use anyhow::{anyhow, ensure, Context, Result};
use fastrand::Rng;
use rayon::prelude::*;
use serde::Deserialize;
use serde_json::{json, Value};
use std::collections::HashMap;
use std::sync::LazyLock;
use tengen_games::{
    gomoku15::{self, Gomoku15State},
    xiangqi::XiangqiState,
    GameKind, GameState, RustGumbelForest,
};
use tengen_infer::{Batch, Inference};

use crate::{Evaluator, GameSpec, Reservoir, RootSample, MAX_INFERENCE_BATCH};

const EVAL_MAX_MOVES: u16 = 0;
const EVAL_TAU: f32 = 1.0;
const MAX_CONSIDERED_ACTIONS: usize = 16;
const C_VISIT: f64 = 50.0;
const C_SCALE: f64 = 1.0;
const MAX_SAMPLE_GAMES: usize = 6;
const WILSON_Z: f64 = 1.6448536;

#[derive(Deserialize)]
struct LadderFile {
    version: i64,
    games: HashMap<String, LadderGameSpec>,
}

#[derive(Deserialize)]
struct LadderGameSpec {
    our_evals: usize,
    pairs: usize,
    rows_key: String,
    #[serde(default)]
    skip_external_with_internal_pairs: bool,
}

#[derive(Deserialize)]
struct OpeningsFile {
    openings: Vec<OpeningRow>,
}

#[derive(Deserialize)]
struct OpeningRow {
    moves: Vec<String>,
}

#[derive(Deserialize)]
struct GomokuOpeningsFile {
    openings: Vec<GomokuOpeningRow>,
}

#[derive(Deserialize)]
struct GomokuOpeningRow {
    moves: Vec<usize>,
}

struct PreparedOpening {
    state: XiangqiState,
    moves: Vec<usize>,
    coords: Vec<String>,
}

struct PreparedProbeOpening {
    state: GameState,
    plies: usize,
}

static LADDER: LazyLock<LadderFile> = LazyLock::new(|| {
    serde_json::from_str(include_str!("../../../data/external_eval_ladder.json"))
        .expect("bundled external_eval_ladder.json")
});

fn parse_openings(raw: &str) -> Vec<PreparedOpening> {
    let parsed: OpeningsFile = serde_json::from_str(raw).expect("bundled xiangqi openings json");
    parsed
        .openings
        .into_iter()
        .map(|row| {
            let mut state = XiangqiState::initial();
            let mut moves = Vec::with_capacity(row.moves.len());
            let mut coords = Vec::with_capacity(row.moves.len());
            for uci in &row.moves {
                let action = state
                    .uci_to_action(uci)
                    .unwrap_or_else(|e| panic!("invalid opening move {uci}: {e}"));
                let coord = state
                    .action_to_uci(action)
                    .unwrap_or_else(|e| panic!("invalid opening action {action}: {e}"));
                moves.push(action);
                coords.push(coord);
                state = state.step_clone(action);
            }
            PreparedOpening {
                state,
                moves,
                coords,
            }
        })
        .collect()
}

fn parse_gomoku_openings(rule: u8, raw: &str) -> Vec<PreparedProbeOpening> {
    let parsed: GomokuOpeningsFile =
        serde_json::from_str(raw).expect("bundled gomoku15 openings json");
    parsed
        .openings
        .into_iter()
        .map(|row| {
            let state = Gomoku15State::from_moves(rule, &row.moves)
                .unwrap_or_else(|e| panic!("invalid gomoku opening for rule={rule}: {e}"));
            PreparedProbeOpening {
                state: GameState::Gomoku15(state),
                plies: row.moves.len(),
            }
        })
        .collect()
}

static OPENINGS_50: LazyLock<Vec<PreparedOpening>> = LazyLock::new(|| {
    parse_openings(include_str!("../../../data/xiangqi_balanced_eval_50.json"))
});

static OPENINGS_124: LazyLock<Vec<PreparedOpening>> = LazyLock::new(|| {
    parse_openings(include_str!("../../../data/xiangqi_ladder_openings_124.json"))
});

static GOMOKU_OPENINGS_FREESTYLE: LazyLock<Vec<PreparedProbeOpening>> = LazyLock::new(|| {
    parse_gomoku_openings(
        gomoku15::RULE_FREESTYLE,
        include_str!("../../../data/gomoku15_eval_freestyle_50.json"),
    )
});

static GOMOKU_OPENINGS_STANDARD: LazyLock<Vec<PreparedProbeOpening>> = LazyLock::new(|| {
    parse_gomoku_openings(
        gomoku15::RULE_STANDARD,
        include_str!("../../../data/gomoku15_eval_standard_50.json"),
    )
});

static GOMOKU_OPENINGS_RENJU: LazyLock<Vec<PreparedProbeOpening>> = LazyLock::new(|| {
    parse_gomoku_openings(
        gomoku15::RULE_RENJU,
        include_str!("../../../data/gomoku15_eval_renju_50.json"),
    )
});

/// Default per-move evaluation budget for `game` from `data/external_eval_ladder.json`.
pub fn default_eval_budget(game: &str) -> Result<usize> {
    Ok(LADDER
        .games
        .get(game)
        .with_context(|| format!("unknown eval ladder game={game}"))?
        .our_evals)
}

/// Default pairs per opponent for `game` from `data/external_eval_ladder.json`.
pub fn default_eval_pairs(game: &str) -> Result<usize> {
    Ok(LADDER
        .games
        .get(game)
        .with_context(|| format!("unknown eval ladder game={game}"))?
        .pairs)
}

/// Whether `game` skips external engine games when opponents carry explicit `pairs`.
pub fn skips_external_with_pairs(game: &str) -> bool {
    LADDER
        .games
        .get(game)
        .is_some_and(|spec| spec.skip_external_with_internal_pairs)
}

pub struct EvalOpponentSpec {
    pub milestone: i64,
    pub sha256: String,
    pub pairs: Option<usize>,
    pub slot: usize,
}

pub struct InternalEvalTask<'a> {
    pub run_id: &'a str,
    pub milestone: i64,
    pub our_evals: usize,
    pub max_considered_actions: usize,
    pub opponents: &'a [EvalOpponentSpec],
}

pub struct InternalEvalOutput {
    pub report: Value,
    pub current_samples: Vec<RootSample>,
    pub opponent_samples: Vec<Vec<RootSample>>,
    pub total_evals: usize,
    pub total_games: usize,
    pub avg_game_length: f64,
    pub inference_sec: f64,
    pub average_inference_batch: f64,
}

pub struct BudgetProbeTask<'a> {
    pub game: &'a str,
    pub from_evals: usize,
    pub to_evals: usize,
    pub max_considered_actions: usize,
    pub pairs: usize,
}

pub struct BudgetProbeOutput {
    pub games: usize,
    pub pairs: usize,
    pub wins: usize,
    pub draws: usize,
    pub losses: usize,
    pub score: f64,
    pub paired_se: Option<f64>,
    pub paired_lcb95: Option<f64>,
    pub wilson_lcb95: f64,
    pub total_evals: usize,
    pub inference_sec: f64,
    pub average_inference_batch: f64,
}

pub(crate) struct PairedStats {
    pub mean: Option<f64>,
    pub paired_se: Option<f64>,
    pub paired_lcb95: Option<f64>,
    pub paired_lcb95_normal: Option<f64>,
    pub paired_lcb95_conservative: Option<f64>,
}

pub(crate) fn wilson_one_sided_lcb(wins_eq: f64, n_games: usize) -> f64 {
    if n_games == 0 {
        return 0.0;
    }
    let p = (wins_eq / n_games as f64).clamp(0.0, 1.0);
    let n = n_games as f64;
    let z2 = WILSON_Z * WILSON_Z;
    let denom = 1.0 + z2 / n;
    let center = p + z2 / (2.0 * n);
    let rad = WILSON_Z * ((p * (1.0 - p) + z2 / (4.0 * n)) / n).sqrt();
    let lcb = (center - rad) / denom;
    if lcb <= 0.0 {
        0.0
    } else {
        lcb
    }
}

fn hoeffding_lcb95(scores: &[f64]) -> Option<f64> {
    let n = scores.len();
    if n == 0 {
        return None;
    }
    for &x in scores {
        if !x.is_finite() || x < -1e-9 || x > 1.0 + 1e-9 {
            return None;
        }
    }
    let mean = scores.iter().copied().sum::<f64>() / n as f64;
    let rad = (-(0.05_f64.ln()) / (2.0 * n as f64)).sqrt();
    let v = (mean - rad).clamp(0.0, 1.0);
    Some(if v == 0.0 { 0.0 } else { v })
}

/// Matches NumPy's `pairwise_sum_DOUBLE` (8-way unrolled base case for `n <= 128`) so
/// `paired_se` / `paired_lcb95` serialize bit-identically to `idea30_kit.paired_stats_full`
/// under `hub_verify_eval.equal()`.
fn numpy_pairwise_sum(xs: &[f64]) -> f64 {
    let n = xs.len();
    if n == 0 {
        return 0.0;
    }
    if n < 8 {
        return xs.iter().copied().sum();
    }
    if n <= 128 {
        let mut r = [xs[0], xs[1], xs[2], xs[3], xs[4], xs[5], xs[6], xs[7]];
        let mut i = 8;
        while i + 8 <= n {
            for k in 0..8 {
                r[k] += xs[i + k];
            }
            i += 8;
        }
        let mut s = ((r[0] + r[1]) + (r[2] + r[3])) + ((r[4] + r[5]) + (r[6] + r[7]));
        while i < n {
            s += xs[i];
            i += 1;
        }
        return s;
    }
    let m = (n / 2) & !7;
    numpy_pairwise_sum(&xs[..m]) + numpy_pairwise_sum(&xs[m..])
}

pub(crate) fn paired_stats_full(scores: &[f64]) -> PairedStats {
    let n = scores.len();
    if n == 0 {
        return PairedStats {
            mean: None,
            paired_se: None,
            paired_lcb95: None,
            paired_lcb95_normal: None,
            paired_lcb95_conservative: None,
        };
    }
    let mean = numpy_pairwise_sum(scores) / n as f64;
    let cons = hoeffding_lcb95(scores);
    if n < 2 {
        return PairedStats {
            mean: Some(mean),
            paired_se: None,
            paired_lcb95: None,
            paired_lcb95_normal: None,
            paired_lcb95_conservative: cons,
        };
    }
    let sq: Vec<f64> = scores
        .iter()
        .map(|&x| {
            let d = x - mean;
            d * d
        })
        .collect();
    let var = numpy_pairwise_sum(&sq) / (n - 1) as f64;
    let se = var.sqrt() / (n as f64).sqrt();
    let lcb95 = mean - WILSON_Z * se;
    PairedStats {
        mean: Some(mean),
        paired_se: Some(se),
        paired_lcb95: Some(lcb95),
        paired_lcb95_normal: Some(lcb95),
        paired_lcb95_conservative: cons,
    }
}

fn encode_eval(spec: GameSpec, states: &[&GameState]) -> (Vec<u8>, Vec<u8>) {
    let mut tokens = vec![0u8; states.len() * spec.n_cells];
    let mut legal = vec![0u8; states.len() * spec.n_actions];
    tokens
        .par_chunks_mut(spec.n_cells)
        .zip(legal.par_chunks_mut(spec.n_actions))
        .zip(states)
        .for_each(|((t, m), s)| {
            s.encode_tokens_into(t);
            s.legal_mask_into(EVAL_MAX_MOVES, m);
        });
    (tokens, legal)
}

fn state_cache_key(state: &GameState) -> Vec<u8> {
    match state {
        GameState::Xiangqi(s) => s.to_bytes(),
        GameState::Gomoku15(s) => s.to_bytes(),
        other => panic!("unsupported eval state {other:?}"),
    }
}

struct EvalAgent {
    spec: GameSpec,
    slot: usize,
    budget_evals: usize,
    max_considered_actions: usize,
    cache: HashMap<Vec<u8>, usize>,
    reservoir: Reservoir,
}

impl EvalAgent {
    fn new(
        spec: GameSpec,
        slot: usize,
        budget_evals: usize,
        max_considered_actions: usize,
        seed: u64,
    ) -> Self {
        Self {
            spec,
            slot,
            budget_evals,
            max_considered_actions,
            cache: HashMap::new(),
            reservoir: Reservoir {
                spec,
                rows: Vec::new(),
                seen: 0,
                rng: Rng::with_seed(seed),
            },
        }
    }

    fn select_actions(
        &mut self,
        evaluator: &mut Evaluator<'_>,
        states: &[&GameState],
        mut on_evals: impl FnMut(usize) -> Result<()>,
    ) -> Result<Vec<usize>> {
        if states.is_empty() {
            return Ok(Vec::new());
        }
        let mut results: Vec<Option<usize>> = vec![None; states.len()];
        let mut keys: Vec<Option<Vec<u8>>> = vec![None; states.len()];
        let mut uncached_indices: Vec<usize> = Vec::new();
        let mut seen_in_batch: HashMap<Vec<u8>, usize> = HashMap::new();

        for (i, state) in states.iter().enumerate() {
            let key = state_cache_key(state);
            if let Some(&act) = self.cache.get(&key) {
                results[i] = Some(act);
                continue;
            }
            if let Some(&first_i) = seen_in_batch.get(&key) {
                // Resolved after the first occurrence is searched.
                keys[i] = Some(key);
                let _ = first_i;
                continue;
            }
            let acts = state.legal_actions(EVAL_MAX_MOVES);
            ensure!(
                !acts.is_empty(),
                "non-terminal {} state has no legal moves",
                self.spec.name
            );
            if acts.len() == 1 {
                let act = acts[0];
                self.cache.insert(key, act);
                results[i] = Some(act);
                continue;
            }
            seen_in_batch.insert(key.clone(), i);
            keys[i] = Some(key);
            uncached_indices.push(i);
        }

        if !uncached_indices.is_empty() {
            evaluator.model.select_slot(self.slot)?;
            let mut leaf_tokens = Vec::new();
            let mut leaf_legal = Vec::new();

            for chunk_indices in uncached_indices.chunks(MAX_INFERENCE_BATCH) {
                let chunk_states: Vec<&GameState> =
                    chunk_indices.iter().map(|&i| states[i]).collect();
                let (tokens, legal) = encode_eval(self.spec, &chunk_states);
                let root_batch = Batch {
                    n: chunk_states.len(),
                    tokens: &tokens,
                    legal: &legal,
                };
                let root_out = evaluator.run(&root_batch, EVAL_TAU, "eval_root")?;
                self.reservoir.observe(&root_batch, EVAL_TAU, &root_out);
                on_evals(chunk_states.len())?;

                let best_actions: Vec<usize> = if self.budget_evals <= 1 {
                    root_out
                        .log_pi
                        .chunks_exact(self.spec.n_actions)
                        .zip(legal.chunks_exact(self.spec.n_actions))
                        .enumerate()
                        .map(|(row_i, (lp, mask))| {
                            let mut d_mask = vec![0u8; self.spec.n_actions];
                            chunk_states[row_i].admissible_fast_mask_into(
                                EVAL_MAX_MOVES,
                                self.spec.komi,
                                mask,
                                &mut d_mask,
                            );
                            let mut best_a = 0usize;
                            let mut best_v = f32::NEG_INFINITY;
                            let mut found = false;
                            for (a, (&v, &m)) in lp.iter().zip(&d_mask).enumerate() {
                                if m != 0 && (!found || v > best_v) {
                                    best_v = v;
                                    best_a = a;
                                    found = true;
                                }
                            }
                            best_a
                        })
                        .collect()
                } else {
                    let roots = chunk_states.iter().map(|s| (*s).clone()).collect();
                    let mut forest = RustGumbelForest::new(
                        self.spec.kind,
                        roots,
                        &root_out.log_pi,
                        &root_out.value,
                        EVAL_MAX_MOVES,
                        self.spec.komi,
                        self.budget_evals,
                        self.max_considered_actions,
                        C_VISIT,
                        C_SCALE,
                        false,
                        true,
                        false,
                        0,
                    );
                    while let Some(n) = forest.next_pending_into(&mut leaf_tokens, &mut leaf_legal) {
                        let leaf_out = evaluator.run(
                            &Batch {
                                n,
                                tokens: &leaf_tokens,
                                legal: &leaf_legal,
                            },
                            EVAL_TAU,
                            "eval_leaf",
                        )?;
                        forest.apply_evals(&leaf_out.log_pi, &leaf_out.value);
                        on_evals(n)?;
                    }
                    let (actions, _, _, _) = forest.finish();
                    actions
                };

                for (&idx, action) in chunk_indices.iter().zip(best_actions) {
                    let key = keys[idx].take().unwrap();
                    self.cache.insert(key, action);
                    results[idx] = Some(action);
                }
            }
        }

        let mut out = Vec::with_capacity(states.len());
        for (i, slot) in results.into_iter().enumerate() {
            if let Some(act) = slot {
                out.push(act);
            } else {
                let key = keys[i].as_ref().expect("duplicate key missing");
                let act = *self
                    .cache
                    .get(key)
                    .ok_or_else(|| anyhow!("missing cached action for duplicate batch state"))?;
                out.push(act);
            }
        }
        Ok(out)
    }
}

struct InternalGameSlot {
    opp_idx: usize,
    opening_id: usize,
    game_in_tier: usize,
    state: GameState,
    opening_len: usize,
    moves: Vec<usize>,
    coords: Vec<String>,
    our_is_black: bool,
    result: Option<f32>,
}

fn xiangqi_state(state: &GameState) -> &XiangqiState {
    match state {
        GameState::Xiangqi(s) => s,
        other => panic!("expected xiangqi state, got {other:?}"),
    }
}

/// Play a pure-internal Xiangqi milestone evaluation using resident weight slots on `model`.
///
/// Uses lockstep full-batch scheduling: all our-side turns are advanced together (up to 160
/// games per batch), aligning phases so every opponent then advances all of its games (up to
/// `2 * pairs` games per batch) before handing all games back to our side.
pub fn play_internal_eval(
    task: &InternalEvalTask<'_>,
    model: &mut dyn Inference,
    mut progress: impl FnMut(usize, usize) -> Result<()>,
) -> Result<InternalEvalOutput> {
    ensure!(task.our_evals > 0, "eval_mcts_evals must be positive");
    ensure!(
        task.max_considered_actions >= 2,
        "max_considered_actions must be >= 2"
    );
    ensure!(!task.opponents.is_empty(), "internal eval requires opponents");

    let spec = &LADDER.games["xiangqi"];
    let openings = &*OPENINGS_50;
    let default_pairs = spec.pairs;

    let mut games: Vec<InternalGameSlot> = Vec::new();
    let mut our_turn: Vec<usize> = Vec::new();
    let mut opp_turn: Vec<Vec<usize>> = vec![Vec::new(); task.opponents.len()];
    let mut opp_game_ranges: Vec<(usize, usize)> = Vec::with_capacity(task.opponents.len());
    let mut done = 0usize;

    for (opp_idx, opp) in task.opponents.iter().enumerate() {
        let pairs = opp.pairs.unwrap_or(default_pairs);
        ensure!(
            pairs >= 1 && pairs <= openings.len(),
            "Invalid pair count {pairs} for opponent r{}",
            opp.milestone
        );
        let start = games.len();
        for (i, opening) in openings[..pairs].iter().enumerate() {
            let term = opening.state.terminal_value(EVAL_MAX_MOVES);
            for side in 0..2 {
                let game_in_tier = 2 * i + side;
                let first = game_in_tier % 2 == 0;
                let our_is_black = first == (opening.moves.len() % 2 == 0);
                let idx = games.len();
                let mut slot = InternalGameSlot {
                    opp_idx,
                    opening_id: i,
                    game_in_tier,
                    state: GameState::Xiangqi(Box::new(opening.state.clone())),
                    opening_len: opening.moves.len(),
                    moves: opening.moves.clone(),
                    coords: opening.coords.clone(),
                    our_is_black,
                    result: None,
                };
                if let Some(tv) = term {
                    let black_to_move = slot.moves.len() % 2 == 0;
                    slot.result = Some(if black_to_move == slot.our_is_black {
                        tv
                    } else {
                        -tv
                    });
                    done += 1;
                } else {
                    let ours = (slot.moves.len() % 2 == 0) == slot.our_is_black;
                    if ours {
                        our_turn.push(idx);
                    } else {
                        opp_turn[opp_idx].push(idx);
                    }
                }
                games.push(slot);
            }
        }
        opp_game_ranges.push((start, games.len()));
    }

    let mut evaluator = Evaluator {
        spec: GameSpec::XIANGQI,
        model,
        calls: 0,
        rows: 0,
        elapsed: Default::default(),
    };
    let mut current_agent = EvalAgent::new(
        GameSpec::XIANGQI,
        0,
        task.our_evals,
        task.max_considered_actions,
        0x9e37_79b9_7f4a_7c15,
    );
    let mut opp_agents: Vec<EvalAgent> = task
        .opponents
        .iter()
        .enumerate()
        .map(|(i, opp)| {
            EvalAgent::new(
                GameSpec::XIANGQI,
                opp.slot,
                task.our_evals,
                task.max_considered_actions,
                0x9e37_79b9_7f4a_7c16 + i as u64,
            )
        })
        .collect();

    let mut total_evals = 0usize;

    while !our_turn.is_empty() || opp_turn.iter().any(|v| !v.is_empty()) {
        if !our_turn.is_empty() {
            let batch = std::mem::take(&mut our_turn);
            let states: Vec<&GameState> = batch.iter().map(|&idx| &games[idx].state).collect();
            let actions = current_agent.select_actions(&mut evaluator, &states, |n| {
                total_evals += n;
                progress(total_evals, done)
            })?;
            let prev_done = done;
            for (idx, action) in batch.into_iter().zip(actions) {
                let slot = &mut games[idx];
                let coord = xiangqi_state(&slot.state)
                    .action_to_uci(action)
                    .map_err(|e| anyhow!("invalid action {action}: {e}"))?;
                slot.coords.push(coord);
                slot.moves.push(action);
                slot.state.step_in_place(action);
                if let Some(tv) = slot.state.terminal_value(EVAL_MAX_MOVES, 0.0) {
                    let black_to_move = slot.moves.len() % 2 == 0;
                    slot.result = Some(if black_to_move == slot.our_is_black {
                        tv
                    } else {
                        -tv
                    });
                    done += 1;
                } else {
                    opp_turn[slot.opp_idx].push(idx);
                }
            }
            if done != prev_done {
                progress(total_evals, done)?;
            }
        }

        for opp_idx in 0..task.opponents.len() {
            if opp_turn[opp_idx].is_empty() {
                continue;
            }
            let batch = std::mem::take(&mut opp_turn[opp_idx]);
            let states: Vec<&GameState> = batch.iter().map(|&idx| &games[idx].state).collect();
            let actions = opp_agents[opp_idx].select_actions(&mut evaluator, &states, |n| {
                total_evals += n;
                progress(total_evals, done)
            })?;
            let prev_done = done;
            for (idx, action) in batch.into_iter().zip(actions) {
                let slot = &mut games[idx];
                let coord = xiangqi_state(&slot.state)
                    .action_to_uci(action)
                    .map_err(|e| anyhow!("invalid action {action}: {e}"))?;
                slot.coords.push(coord);
                slot.moves.push(action);
                slot.state.step_in_place(action);
                if let Some(tv) = slot.state.terminal_value(EVAL_MAX_MOVES, 0.0) {
                    let black_to_move = slot.moves.len() % 2 == 0;
                    slot.result = Some(if black_to_move == slot.our_is_black {
                        tv
                    } else {
                        -tv
                    });
                    done += 1;
                } else {
                    our_turn.push(idx);
                }
            }
            if done != prev_done {
                progress(total_evals, done)?;
            }
        }
    }

    let game_id_prefix = format!("{}_m{}", task.run_id, task.milestone);
    let mut internal_rows = Vec::with_capacity(task.opponents.len());
    let mut game_records = Vec::with_capacity(games.len());
    let mut total_moves_all = 0usize;

    for (tier, ((start, end), opp)) in opp_game_ranges.iter().zip(task.opponents).enumerate() {
        let slice = &games[*start..*end];
        let count = slice.len();
        let mut points = Vec::with_capacity(count);
        let mut lengths = Vec::with_capacity(count);
        let mut wins = 0usize;
        let mut draws = 0usize;
        let mut losses = 0usize;
        let opponent_label = format!("Checkpoint r{}", opp.milestone);

        for slot in slice {
            let res = slot.result.expect("all games finished");
            let pt = if res > 0.0 {
                wins += 1;
                1.0
            } else if res < 0.0 {
                losses += 1;
                0.0
            } else {
                draws += 1;
                0.5
            };
            points.push(pt);
            lengths.push(slot.moves.len() - slot.opening_len);
            total_moves_all += slot.moves.len();

            let result_str = if res > 0.5 {
                "win"
            } else if res < -0.5 {
                "loss"
            } else {
                "draw"
            };
            game_records.push(json!({
                "game_id": format!("{game_id_prefix}_t{tier}_g{}", slot.game_in_tier),
                "opponent": opponent_label,
                "rule": "standard",
                "result": result_str,
                "tengen_color": if slot.our_is_black { "black" } else { "white" },
                "moves": slot.moves,
                "moves_uci": slot.coords,
                "tier": tier,
                "opening_id": slot.opening_id,
            }));
        }

        let opening_scores: Vec<f64> = points
            .chunks_exact(2)
            .map(|pair| (pair[0] + pair[1]) / 2.0)
            .collect();
        let stats = paired_stats_full(&opening_scores);
        let points_sum: f64 = points.iter().copied().sum();
        let score = points_sum / count as f64;
        let mean_plies = lengths.iter().copied().sum::<usize>() as f64 / count as f64;

        internal_rows.push(json!({
            "opponent_milestone": opp.milestone,
            "opponent_sha256": opp.sha256,
            "weights": "raw",
            "our_evals": task.our_evals,
            "opponent_evals": task.our_evals,
            "games": count,
            "pairs": opening_scores.len(),
            "wins": wins,
            "draws": draws,
            "losses": losses,
            "score": score,
            "opening_scores": opening_scores,
            "wilson_lcb95": wilson_one_sided_lcb(points_sum, count),
            "mean_plies": mean_plies,
            "paired_se": stats.paired_se,
            "paired_lcb95": stats.paired_lcb95,
            "paired_lcb95_normal": stats.paired_lcb95_normal,
            "paired_lcb95_conservative": stats.paired_lcb95_conservative,
        }));
    }

    let mut sample_games = Vec::new();
    let mut sampled_opponents = std::collections::HashSet::new();
    for g in &game_records {
        let opp = g["opponent"].as_str().unwrap_or("");
        if sampled_opponents.contains(opp) {
            continue;
        }
        sample_games.push(json!({
            "game_id": g["game_id"],
            "opponent": g["opponent"],
            "rule": g["rule"],
            "result": g["result"],
            "tengen_color": g["tengen_color"],
            "moves": g["moves"],
            "moves_uci": g["moves_uci"],
        }));
        sampled_opponents.insert(opp.to_owned());
        if sample_games.len() == MAX_SAMPLE_GAMES {
            break;
        }
    }

    let mut report = serde_json::Map::new();
    report.insert("milestone".into(), json!(task.milestone));
    report.insert("game".into(), json!("xiangqi"));
    report.insert("ladder_version".into(), json!(LADDER.version));
    report.insert("engine".into(), Value::Null);
    report.insert("games_played".into(), json!(0));
    report.insert("wins".into(), json!(0));
    report.insert("draws".into(), json!(0));
    report.insert("losses".into(), json!(0));
    report.insert("win_rate".into(), Value::Null);
    report.insert("elo_estimate".into(), Value::Null);
    report.insert(spec.rows_key.clone(), json!([]));
    report.insert("internal_rows".into(), Value::Array(internal_rows));
    report.insert("games".into(), Value::Array(game_records));
    report.insert("sample_games".into(), Value::Array(sample_games));
    if task.max_considered_actions != MAX_CONSIDERED_ACTIONS {
        report.insert(
            "max_considered_actions".into(),
            json!(task.max_considered_actions),
        );
    }

    let total_games = games.len();
    let avg_game_length = if total_games > 0 {
        total_moves_all as f64 / total_games as f64
    } else {
        0.0
    };
    let average_inference_batch = if evaluator.calls > 0 {
        evaluator.rows as f64 / evaluator.calls as f64
    } else {
        0.0
    };

    Ok(InternalEvalOutput {
        report: Value::Object(report),
        current_samples: current_agent.reservoir.rows,
        opponent_samples: opp_agents
            .into_iter()
            .map(|a| a.reservoir.rows)
            .collect(),
        total_evals,
        total_games,
        avg_game_length,
        inference_sec: evaluator.elapsed.as_secs_f64(),
        average_inference_batch,
    })
}

struct ProbeGameSlot {
    state: GameState,
    plies: usize,
    next_is_black: bool,
    result: Option<f32>,
}

/// Play a same-model horizontal budget probe (`to_evals` vs `from_evals`) on slot 0.
pub fn play_budget_probe(
    task: &BudgetProbeTask<'_>,
    model: &mut dyn Inference,
    mut progress: impl FnMut(usize, usize) -> Result<()>,
) -> Result<BudgetProbeOutput> {
    let spec = GameSpec::from_name(task.game)?;
    ensure!(
        task.from_evals > 0 && task.to_evals > 0 && task.from_evals != task.to_evals,
        "Expected distinct positive budgets, got from={}, to={}",
        task.from_evals,
        task.to_evals
    );
    ensure!(
        task.max_considered_actions >= 2,
        "max_considered_actions must be >= 2"
    );
    ensure!(task.pairs >= 1, "eval_budget_probe pairs must be >= 1");

    let openings: Vec<(GameState, usize)> = match spec.kind {
        GameKind::Xiangqi => {
            let suite = if task.pairs > 50 {
                &*OPENINGS_124
            } else {
                &*OPENINGS_50
            };
            ensure!(
                task.pairs <= suite.len(),
                "Requested {} openings for xiangqi budget probe, only {} available",
                task.pairs,
                suite.len()
            );
            suite[..task.pairs]
                .iter()
                .map(|o| (GameState::Xiangqi(Box::new(o.state.clone())), o.moves.len()))
                .collect()
        }
        GameKind::Gomoku15 => {
            let suites = [
                ("freestyle", &*GOMOKU_OPENINGS_FREESTYLE),
                ("standard", &*GOMOKU_OPENINGS_STANDARD),
                ("renju", &*GOMOKU_OPENINGS_RENJU),
            ];
            let total_avail: usize = suites.iter().map(|(_, s)| s.len()).sum();
            ensure!(
                task.pairs <= total_avail,
                "Requested {} pairs for {}, only {} available",
                task.pairs,
                spec.name,
                total_avail
            );
            let base = task.pairs / suites.len();
            let rem = task.pairs % suites.len();
            let mut selected = Vec::with_capacity(task.pairs);
            for (idx, (rule_name, suite)) in suites.into_iter().enumerate() {
                let take = base + usize::from(idx < rem);
                ensure!(
                    take <= suite.len(),
                    "Requested {take} openings for {}/{rule_name}, only {} available",
                    spec.name,
                    suite.len()
                );
                for o in &suite[..take] {
                    selected.push((o.state.clone(), o.plies));
                }
            }
            selected
        }
        _ => unreachable!(),
    };

    let mut games: Vec<ProbeGameSlot> = Vec::with_capacity(2 * task.pairs);
    let mut next_turn: Vec<usize> = Vec::new();
    let mut curr_turn: Vec<usize> = Vec::new();
    let mut done = 0usize;

    for (state, plies) in openings {
        let term = state.terminal_value(EVAL_MAX_MOVES, spec.komi);
        for side in 0..2 {
            let first = side == 0;
            let next_is_black = first == (plies % 2 == 0);
            let idx = games.len();
            let mut slot = ProbeGameSlot {
                state: state.clone(),
                plies,
                next_is_black,
                result: None,
            };
            if let Some(tv) = term {
                let black_to_move = slot.plies % 2 == 0;
                slot.result = Some(if black_to_move == slot.next_is_black {
                    tv
                } else {
                    -tv
                });
                done += 1;
            } else if (slot.plies % 2 == 0) == slot.next_is_black {
                next_turn.push(idx);
            } else {
                curr_turn.push(idx);
            }
            games.push(slot);
        }
    }

    let mut evaluator = Evaluator {
        spec,
        model,
        calls: 0,
        rows: 0,
        elapsed: Default::default(),
    };
    let mut agent_next = EvalAgent::new(
        spec,
        0,
        task.to_evals,
        task.max_considered_actions,
        0x517c_c1b7_2722_0a95,
    );
    let mut agent_curr = EvalAgent::new(
        spec,
        0,
        task.from_evals,
        task.max_considered_actions,
        0x517c_c1b7_2722_0a96,
    );
    let mut total_evals = 0usize;

    while !next_turn.is_empty() || !curr_turn.is_empty() {
        if !next_turn.is_empty() {
            let batch = std::mem::take(&mut next_turn);
            let states: Vec<&GameState> = batch.iter().map(|&idx| &games[idx].state).collect();
            let actions = agent_next.select_actions(&mut evaluator, &states, |n| {
                total_evals += n;
                progress(total_evals, done)
            })?;
            let prev_done = done;
            for (idx, action) in batch.into_iter().zip(actions) {
                let slot = &mut games[idx];
                slot.state.step_in_place(action);
                slot.plies += 1;
                if let Some(tv) = slot.state.terminal_value(EVAL_MAX_MOVES, spec.komi) {
                    let black_to_move = slot.plies % 2 == 0;
                    slot.result = Some(if black_to_move == slot.next_is_black {
                        tv
                    } else {
                        -tv
                    });
                    done += 1;
                } else {
                    curr_turn.push(idx);
                }
            }
            if done != prev_done {
                progress(total_evals, done)?;
            }
        }
        if !curr_turn.is_empty() {
            let batch = std::mem::take(&mut curr_turn);
            let states: Vec<&GameState> = batch.iter().map(|&idx| &games[idx].state).collect();
            let actions = agent_curr.select_actions(&mut evaluator, &states, |n| {
                total_evals += n;
                progress(total_evals, done)
            })?;
            let prev_done = done;
            for (idx, action) in batch.into_iter().zip(actions) {
                let slot = &mut games[idx];
                slot.state.step_in_place(action);
                slot.plies += 1;
                if let Some(tv) = slot.state.terminal_value(EVAL_MAX_MOVES, spec.komi) {
                    let black_to_move = slot.plies % 2 == 0;
                    slot.result = Some(if black_to_move == slot.next_is_black {
                        tv
                    } else {
                        -tv
                    });
                    done += 1;
                } else {
                    next_turn.push(idx);
                }
            }
            if done != prev_done {
                progress(total_evals, done)?;
            }
        }
    }

    let mut wins = 0usize;
    let mut draws = 0usize;
    let mut losses = 0usize;
    let mut points = Vec::with_capacity(games.len());
    for slot in &games {
        let res = slot.result.expect("all probe games finished");
        let pt = if res > 0.0 {
            wins += 1;
            1.0
        } else if res < 0.0 {
            losses += 1;
            0.0
        } else {
            draws += 1;
            0.5
        };
        points.push(pt);
    }
    let opening_scores: Vec<f64> = points
        .chunks_exact(2)
        .map(|pair| (pair[0] + pair[1]) / 2.0)
        .collect();
    let stats = paired_stats_full(&opening_scores);
    let points_sum: f64 = points.iter().copied().sum();
    let count = points.len();
    let average_inference_batch = if evaluator.calls > 0 {
        evaluator.rows as f64 / evaluator.calls as f64
    } else {
        0.0
    };

    Ok(BudgetProbeOutput {
        games: count,
        pairs: opening_scores.len(),
        wins,
        draws,
        losses,
        score: stats.mean.unwrap_or(0.0),
        paired_se: stats.paired_se,
        paired_lcb95: stats.paired_lcb95,
        wilson_lcb95: wilson_one_sided_lcb(points_sum, count),
        total_evals,
        inference_sec: evaluator.elapsed.as_secs_f64(),
        average_inference_batch,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::Path;
    use tengen_infer::{DeviceInfo, Output, Precision};

    struct MultiSlotUniform {
        slots: usize,
        active: usize,
        slot_calls: Vec<usize>,
    }

    impl MultiSlotUniform {
        fn new(opponents: usize) -> Self {
            Self {
                slots: 1 + opponents,
                active: 0,
                slot_calls: vec![0; 1 + opponents],
            }
        }
    }

    impl Inference for MultiSlotUniform {
        fn load(&mut self, _weights: &Path) -> Result<()> {
            Ok(())
        }
        fn load_slot(&mut self, _weights: &Path) -> Result<usize> {
            self.slots += 1;
            self.slot_calls.push(0);
            Ok(self.slots - 1)
        }
        fn select_slot(&mut self, slot: usize) -> Result<()> {
            ensure!(slot < self.slots, "bad slot {slot}");
            self.active = slot;
            Ok(())
        }
        fn clear_slots(&mut self) {
            self.slots = 1;
            self.active = 0;
        }
        fn run(&mut self, batch: &Batch, tau: f32) -> Result<Output> {
            self.slot_calls[self.active] += batch.n;
            tengen_infer::Uniform.run(batch, tau)
        }
        fn precision(&self) -> Precision {
            Precision::Float32
        }
        fn device(&self) -> DeviceInfo {
            tengen_infer::Uniform.device()
        }
    }

    #[test]
    fn openings_parse_cleanly() {
        assert_eq!(OPENINGS_50.len(), 50);
        assert_eq!(OPENINGS_124.len(), 124);
        assert_eq!(GOMOKU_OPENINGS_FREESTYLE.len(), 50);
        assert_eq!(GOMOKU_OPENINGS_STANDARD.len(), 50);
        assert_eq!(GOMOKU_OPENINGS_RENJU.len(), 50);
        assert_eq!(default_eval_budget("xiangqi").unwrap(), 64);
        assert_eq!(default_eval_pairs("xiangqi").unwrap(), 20);
        assert!(skips_external_with_pairs("xiangqi"));
        assert_eq!(default_eval_budget("gomoku15_multirule").unwrap(), 64);
        assert_eq!(default_eval_pairs("gomoku15_multirule").unwrap(), 20);
        assert!(!skips_external_with_pairs("gomoku15_multirule"));
    }

    #[test]
    fn internal_eval_report_shape_and_slots() -> Result<()> {
        let mut model = MultiSlotUniform::new(2);
        let opponents = vec![
            EvalOpponentSpec {
                milestone: 100,
                sha256: "a".repeat(64),
                pairs: Some(1),
                slot: 1,
            },
            EvalOpponentSpec {
                milestone: 200,
                sha256: "b".repeat(64),
                pairs: Some(1),
                slot: 2,
            },
        ];
        let task = InternalEvalTask {
            run_id: "run_test",
            milestone: 300,
            our_evals: 2,
            max_considered_actions: 16,
            opponents: &opponents,
        };
        let out = play_internal_eval(&task, &mut model, |_, _| Ok(()))?;
        assert_eq!(out.total_games, 4);
        assert!(out.total_evals > 0);
        assert!(!out.current_samples.is_empty());
        assert_eq!(out.opponent_samples.len(), 2);
        assert!(out.opponent_samples.iter().all(|s| !s.is_empty()));
        assert!(model.slot_calls.iter().all(|&c| c > 0));

        let r = &out.report;
        assert_eq!(r["milestone"], 300);
        assert_eq!(r["game"], "xiangqi");
        assert_eq!(r["ladder_version"], 3);
        assert!(r["engine"].is_null());
        assert_eq!(r["games_played"], 0);
        assert!(r["win_rate"].is_null());
        assert!(r["elo_estimate"].is_null());
        assert_eq!(r["pikafish_rows"].as_array().unwrap().len(), 0);
        assert_eq!(r["internal_rows"].as_array().unwrap().len(), 2);
        assert_eq!(r["games"].as_array().unwrap().len(), 4);
        assert_eq!(r["sample_games"].as_array().unwrap().len(), 2);
        assert!(r.get("max_considered_actions").is_none());

        let task_k8 = InternalEvalTask {
            run_id: "run_test",
            milestone: 300,
            our_evals: 2,
            max_considered_actions: 8,
            opponents: &opponents,
        };
        let out_k8 = play_internal_eval(&task_k8, &mut model, |_, _| Ok(()))?;
        assert_eq!(out_k8.report["max_considered_actions"], 8);
        Ok(())
    }

    #[test]
    fn budget_probe_runs_with_distinct_budgets() -> Result<()> {
        let mut model = MultiSlotUniform::new(0);
        let out = play_budget_probe(
            &BudgetProbeTask {
                game: "xiangqi",
                from_evals: 1,
                to_evals: 2,
                max_considered_actions: 8,
                pairs: 2,
            },
            &mut model,
            |_, _| Ok(()),
        )?;
        assert_eq!(out.games, 4);
        assert_eq!(out.pairs, 2);
        assert_eq!(out.wins + out.draws + out.losses, 4);
        assert!(out.paired_se.is_some());
        assert!(out.paired_lcb95.is_some());
        assert!(out.total_evals > 0);
        Ok(())
    }

    #[test]
    fn gomoku_budget_probe_runs_across_all_three_rules() -> Result<()> {
        let mut model = MultiSlotUniform::new(0);
        let out = play_budget_probe(
            &BudgetProbeTask {
                game: "gomoku15_multirule",
                from_evals: 1,
                to_evals: 2,
                max_considered_actions: 16,
                pairs: 4,
            },
            &mut model,
            |_, _| Ok(()),
        )?;
        assert_eq!(out.games, 8);
        assert_eq!(out.pairs, 4);
        assert_eq!(out.wins + out.draws + out.losses, 8);
        assert!(out.paired_se.is_some());
        assert!(out.paired_lcb95.is_some());
        assert!(out.total_evals > 0);
        assert!(
            play_budget_probe(
                &BudgetProbeTask {
                    game: "gomoku15_multirule",
                    from_evals: 1,
                    to_evals: 2,
                    max_considered_actions: 16,
                    pairs: 151,
                },
                &mut model,
                |_, _| Ok(()),
            )
            .is_err()
        );
        Ok(())
    }

    #[test]
    fn paired_stats_matches_numpy_pairwise_sum_rounding() {
        // n=10 case where linear sum differs from NumPy's 8-way pairwise_sum_DOUBLE by 1 ULP.
        let scores = [0.5, 0.25, 0.75, 1.0, 0.0, 0.5, 1.0, 0.75, 0.25, 0.5];
        let st = paired_stats_full(&scores);
        assert_eq!(
            serde_json::to_string(&st.paired_se.unwrap()).unwrap(),
            "0.10408329997330663"
        );
        let single = paired_stats_full(&[0.5]);
        assert!(single.paired_se.is_none());
        assert!(single.paired_lcb95.is_none());
        assert!(single.paired_lcb95_conservative.is_some());

        // n=131 exercises recursive NumPy pairwise_sum split alignment (`(n / 2) & !7`).
        let mut s131 = vec![1.0; 131];
        s131[0] = 0.5;
        s131[1] = 0.5;
        let st131 = paired_stats_full(&s131);
        assert_eq!(
            serde_json::to_string(&st131.paired_lcb95.unwrap()).unwrap(),
            "0.9835220985755718"
        );
    }

    #[test]
    fn gomoku_budget_one_takes_immediate_winning_move() -> Result<()> {
        // Freestyle Black has four-in-a-row on (7,3..=6): both 107=(7,2) and 112=(7,7) win immediately.
        let st = GameState::Gomoku15(
            Gomoku15State::from_moves(
                gomoku15::RULE_FREESTYLE,
                &[108, 0, 109, 1, 110, 2, 111, 15],
            )
            .unwrap(),
        );
        let mut model = MultiSlotUniform::new(0);
        let mut evaluator = Evaluator {
            spec: GameSpec::GOMOKU15_MULTIRULE,
            model: &mut model,
            calls: 0,
            rows: 0,
            elapsed: Default::default(),
        };
        let mut agent = EvalAgent::new(GameSpec::GOMOKU15_MULTIRULE, 0, 1, 16, 1);
        let acts = agent.select_actions(&mut evaluator, &[&st], |_| Ok(()))?;
        assert_eq!(acts, vec![107]);
        Ok(())
    }
}
