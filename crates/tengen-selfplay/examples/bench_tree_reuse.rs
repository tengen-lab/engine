//! Paired iso-new-evals Xiangqi benchmark comparing PB-Gumbel cross-move subtree reuse vs cold search.

use anyhow::{bail, ensure, Context, Result};
use serde::Deserialize;
use serde_json::json;
use std::{
    env, fs,
    path::{Path, PathBuf},
    sync::Arc,
    time::Instant,
};
use tengen_games::{
    xiangqi::{XiangqiState, N_ACTIONS, N_CELLS},
    GameKind, GameState, RootInit, RustGumbelForest,
};
use tengen_infer::{open, reference, Backend, Batch, Inference, Precision};

const EVAL_MAX_MOVES: u16 = 0;
const EVAL_TAU: f32 = 1.0;
const MAX_CONSIDERED_ACTIONS: usize = 16;
const C_VISIT: f64 = 50.0;
const C_SCALE: f64 = 1.0;
const MAX_INFER_CHUNK: usize = 256;

#[derive(Deserialize)]
struct OpeningsFile {
    openings: Vec<OpeningRow>,
}

#[derive(Deserialize)]
struct OpeningRow {
    moves: Vec<String>,
}

struct CliArgs {
    weights: PathBuf,
    openings: PathBuf,
    pairs: usize,
    evals: Vec<usize>,
    device: usize,
    max_plies: usize,
    cpu: bool,
}

fn parse_args() -> Result<CliArgs> {
    let mut weights: Option<PathBuf> = None;
    let mut openings = PathBuf::from("data/xiangqi_ladder_openings_124.json");
    let mut pairs = 62usize;
    let mut evals = vec![32usize, 129usize];
    let mut device = 0usize;
    let mut max_plies = 300usize;
    let mut cpu = false;

    let mut it = env::args().skip(1);
    while let Some(arg) = it.next() {
        match arg.as_str() {
            "--weights" => {
                let v = it.next().context("--weights requires a path")?;
                weights = Some(PathBuf::from(v));
            }
            "--openings" => {
                let v = it.next().context("--openings requires a path")?;
                openings = PathBuf::from(v);
            }
            "--pairs" => {
                let v = it.next().context("--pairs requires an integer")?;
                pairs = v.parse().context("invalid --pairs")?;
            }
            "--evals" => {
                let v = it.next().context("--evals requires a comma-separated list")?;
                evals = v
                    .split(',')
                    .filter(|s| !s.trim().is_empty())
                    .map(|s| s.trim().parse::<usize>())
                    .collect::<std::result::Result<Vec<_>, _>>()
                    .context("invalid --evals")?;
            }
            "--device" => {
                let v = it.next().context("--device requires an integer")?;
                device = v.parse().context("invalid --device")?;
            }
            "--max-plies" => {
                let v = it.next().context("--max-plies requires an integer")?;
                max_plies = v.parse().context("invalid --max-plies")?;
            }
            "--cpu" => {
                cpu = true;
            }
            "--help" | "-h" => {
                println!(
                    "Usage: bench_tree_reuse --weights <PATH> [--openings <PATH>] [--pairs 62] [--evals 32,129] [--device 0] [--max-plies 300] [--cpu]"
                );
                std::process::exit(0);
            }
            other => bail!("unknown argument: {other}"),
        }
    }

    let weights = weights.context("--weights is required")?;
    ensure!(pairs > 0, "--pairs must be > 0");
    ensure!(!evals.is_empty(), "--evals must not be empty");
    ensure!(
        evals.iter().all(|&e| e >= 1),
        "--evals budgets must be >= 1"
    );
    Ok(CliArgs {
        weights,
        openings,
        pairs,
        evals,
        device,
        max_plies,
        cpu,
    })
}

fn load_openings(path: &Path, count: usize) -> Result<Vec<Vec<usize>>> {
    let raw = fs::read_to_string(path)
        .with_context(|| format!("failed to read openings {}", path.display()))?;
    let parsed: OpeningsFile = serde_json::from_str(&raw)?;
    ensure!(
        parsed.openings.len() >= count,
        "requested {count} pairs, but {} only has {} openings",
        path.display(),
        parsed.openings.len()
    );
    parsed.openings[..count]
        .iter()
        .map(|row| {
            let mut st = XiangqiState::initial();
            let mut acts = Vec::with_capacity(row.moves.len());
            for uci in &row.moves {
                let a = st
                    .uci_to_action(uci)
                    .map_err(|e| anyhow::anyhow!("invalid opening move {uci:?}: {e}"))?;
                ensure!(
                    st.legal_actions(EVAL_MAX_MOVES).contains(&a),
                    "illegal opening move {uci:?}"
                );
                st.step_in_place(a);
                acts.push(a);
            }
            Ok(acts)
        })
        .collect()
}

fn eval_chunked(
    infer: &mut dyn Inference,
    n: usize,
    tokens: &[u8],
    legal: &[u8],
) -> Result<(Vec<f32>, Vec<f32>)> {
    if n == 0 {
        return Ok((Vec::new(), Vec::new()));
    }
    ensure!(tokens.len() == n * N_CELLS, "token batch size mismatch");
    ensure!(legal.len() == n * N_ACTIONS, "legal batch size mismatch");
    let mut log_pi = Vec::with_capacity(n * N_ACTIONS);
    let mut value = Vec::with_capacity(n);
    for start in (0..n).step_by(MAX_INFER_CHUNK) {
        let end = (start + MAX_INFER_CHUNK).min(n);
        let batch = Batch {
            n: end - start,
            tokens: &tokens[start * N_CELLS..end * N_CELLS],
            legal: &legal[start * N_ACTIONS..end * N_ACTIONS],
        };
        let out = infer.run(&batch, EVAL_TAU)?;
        log_pi.extend_from_slice(&out.log_pi);
        value.extend_from_slice(&out.value);
    }
    Ok((log_pi, value))
}

fn elo_diff(score: f64) -> f64 {
    let p = score.clamp(1e-6, 1.0 - 1e-6);
    -400.0 * ((1.0 / p) - 1.0).log10()
}

#[derive(Default)]
struct ReuseTracker {
    last_forest: Option<(Arc<RustGumbelForest>, usize)>,
    pending_actions: Vec<usize>,
    turns_searched: usize,
    hits: usize,
    misses: usize,
    saved_root_evals: usize,
    inherited_visits: usize,
    inherited_nodes: usize,
    new_nn_evals: usize,
}

#[derive(Default)]
struct ColdTracker {
    turns_searched: usize,
    new_nn_evals: usize,
}

struct BenchGame {
    state: XiangqiState,
    warm_is_red: bool,
    red_to_move: bool,
    plies_since_opening: usize,
    warm_score: Option<f64>,
    max_ply_draw: bool,
    warm: ReuseTracker,
    cold: ColdTracker,
}

fn run_budget(
    infer: &mut dyn Inference,
    openings: &[Vec<usize>],
    budget_evals: usize,
    max_plies: usize,
) -> Result<serde_json::Value> {
    let started = Instant::now();
    let pairs = openings.len();
    let mut games = Vec::with_capacity(pairs * 2);
    for opening in openings {
        let mut init_state = XiangqiState::initial();
        for &a in opening {
            init_state.step_in_place(a);
        }
        let red_to_move = opening.len().is_multiple_of(2);
        let init_term = init_state.terminal_value(EVAL_MAX_MOVES);
        for warm_is_red in [true, false] {
            let warm_score = init_term.map(|tv| {
                let warm_tv = if red_to_move == warm_is_red { tv } else { -tv };
                0.5 + 0.5 * (warm_tv as f64)
            });
            games.push(BenchGame {
                state: init_state.clone(),
                warm_is_red,
                red_to_move,
                plies_since_opening: 0,
                warm_score,
                max_ply_draw: false,
                warm: ReuseTracker::default(),
                cold: ColdTracker::default(),
            });
        }
    }

    enum PreparedTurn {
        Forced(usize),
        WarmLowHit(usize),
        NeedsColdRoot { is_warm: bool },
        WarmTree { is_warm: bool, sub: tengen_games::ExtractedSubtree },
    }

    loop {
        let active_ids: Vec<usize> = games
            .iter()
            .enumerate()
            .filter_map(|(idx, g)| g.warm_score.is_none().then_some(idx))
            .collect();
        if active_ids.is_empty() {
            break;
        }

        let mut prepared = Vec::with_capacity(active_ids.len());
        let mut cold_root_games = Vec::new();
        let mut cold_tokens = Vec::new();
        let mut cold_legal = Vec::new();

        for &gid in &active_ids {
            let g = &mut games[gid];
            let acts = g.state.legal_actions(EVAL_MAX_MOVES);
            ensure!(!acts.is_empty(), "non-terminal game {gid} has 0 legal moves");
            let is_warm_turn = g.red_to_move == g.warm_is_red;
            if acts.len() == 1 {
                prepared.push(PreparedTurn::Forced(acts[0]));
                continue;
            }
            if is_warm_turn {
                let expected = GameState::Xiangqi(Box::new(g.state.clone()));
                let sub_opt = if !g.warm.pending_actions.is_empty() {
                    g.warm
                        .last_forest
                        .as_ref()
                        .and_then(|(f, t_idx)| f.extract_subtree(*t_idx, &g.warm.pending_actions, Some(&expected)))
                } else {
                    None
                };
                g.warm.last_forest = None;
                g.warm.pending_actions.clear();
                g.warm.turns_searched += 1;

                if let Some(sub) = sub_opt {
                    g.warm.hits += 1;
                    g.warm.saved_root_evals += 1;
                    g.warm.inherited_visits += sub.root_visits_sum();
                    g.warm.inherited_nodes += sub.node_count();
                    if budget_evals <= 1 {
                        prepared.push(PreparedTurn::WarmLowHit(sub.best_admissible_logit_action()));
                    } else {
                        prepared.push(PreparedTurn::WarmTree { is_warm: true, sub });
                    }
                    continue;
                }
                g.warm.misses += 1;
            } else {
                g.cold.turns_searched += 1;
            }

            let off_tok = cold_tokens.len();
            cold_tokens.resize(off_tok + N_CELLS, 0);
            g.state
                .encode_tokens_into(&mut cold_tokens[off_tok..off_tok + N_CELLS]);
            let off_leg = cold_legal.len();
            cold_legal.resize(off_leg + N_ACTIONS, 0);
            g.state
                .legal_mask_into(EVAL_MAX_MOVES, &mut cold_legal[off_leg..off_leg + N_ACTIONS]);
            cold_root_games.push(gid);
            prepared.push(PreparedTurn::NeedsColdRoot {
                is_warm: is_warm_turn,
            });
        }

        let (cold_lp, cold_val) = eval_chunked(
            infer,
            cold_root_games.len(),
            &cold_tokens,
            &cold_legal,
        )?;
        let mut cold_pos_map = vec![usize::MAX; games.len()];
        for (ci, &gid) in cold_root_games.iter().enumerate() {
            cold_pos_map[gid] = ci;
        }

        let mut chosen_actions = vec![None; active_ids.len()];
        let mut forest_items: Vec<(usize, bool, usize)> = Vec::new();
        let mut root_inits: Vec<RootInit<'_>> = Vec::new();

        for (slot, (&gid, item)) in active_ids.iter().zip(prepared.iter()).enumerate() {
            match item {
                PreparedTurn::Forced(act) | PreparedTurn::WarmLowHit(act) => {
                    chosen_actions[slot] = Some(*act);
                }
                PreparedTurn::WarmTree { .. } => {}
                PreparedTurn::NeedsColdRoot { is_warm } => {
                    let ci = cold_pos_map[gid];
                    if budget_evals <= 1 {
                        let lp = &cold_lp[ci * N_ACTIONS..(ci + 1) * N_ACTIONS];
                        let mask = &cold_legal[ci * N_ACTIONS..(ci + 1) * N_ACTIONS];
                        let mut best_a = 0usize;
                        let mut best_v = f32::NEG_INFINITY;
                        let mut found = false;
                        for a in 0..N_ACTIONS {
                            if mask[a] != 0 && (!found || lp[a] > best_v) {
                                best_v = lp[a];
                                best_a = a;
                                found = true;
                            }
                        }
                        if *is_warm {
                            games[gid].warm.new_nn_evals += 1;
                        } else {
                            games[gid].cold.new_nn_evals += 1;
                        }
                        chosen_actions[slot] = Some(best_a);
                    } else {
                        let t_idx = root_inits.len();
                        root_inits.push(RootInit::Cold {
                            state: GameState::Xiangqi(Box::new(games[gid].state.clone())),
                            logits: &cold_lp[ci * N_ACTIONS..(ci + 1) * N_ACTIONS],
                            v_raw: cold_val[ci],
                        });
                        forest_items.push((slot, *is_warm, t_idx));
                    }
                }
            }
        }

        // Now move out `WarmTree` subtrees in a second pass so `root_inits` can own them without cloning.
        for (slot, (gid, item)) in active_ids.iter().zip(prepared.into_iter()).enumerate() {
            if let PreparedTurn::WarmTree { is_warm, sub } = item {
                let t_idx = root_inits.len();
                root_inits.push(RootInit::Warm(sub));
                forest_items.push((slot, is_warm, t_idx));
                let _ = gid;
            }
        }

        if !root_inits.is_empty() {
            let mut forest = RustGumbelForest::new_with_subtrees(
                GameKind::Xiangqi,
                root_inits,
                EVAL_MAX_MOVES,
                0.0,
                budget_evals,
                MAX_CONSIDERED_ACTIONS,
                C_VISIT,
                C_SCALE,
                false,
                true,
                false,
                0,
            );
            let mut leaf_tokens = Vec::new();
            let mut leaf_legal = Vec::new();
            while let Some(n) = forest.next_pending_into(&mut leaf_tokens, &mut leaf_legal) {
                let (lp, val) = eval_chunked(infer, n, &leaf_tokens, &leaf_legal)?;
                forest.apply_evals(&lp, &val);
            }
            let (actions, _, _, _) = forest.finish();
            let forest_arc = Arc::new(forest);
            for (slot, is_warm, t_idx) in forest_items {
                let gid = active_ids[slot];
                let used = forest_arc.tree_nn_evals_used(t_idx);
                ensure!(
                    used <= budget_evals,
                    "tree {t_idx} exceeded new NN eval budget: {used} > {budget_evals}"
                );
                if is_warm {
                    games[gid].warm.new_nn_evals += used;
                    games[gid].warm.last_forest = Some((Arc::clone(&forest_arc), t_idx));
                    games[gid].warm.pending_actions.clear();
                } else {
                    games[gid].cold.new_nn_evals += used;
                }
                chosen_actions[slot] = Some(actions[t_idx]);
            }
        }

        for (slot, &gid) in active_ids.iter().enumerate() {
            let chosen = chosen_actions[slot].expect("each active game must select a move");
            let g = &mut games[gid];
            g.state.step_in_place(chosen);
            g.red_to_move = !g.red_to_move;
            g.plies_since_opening += 1;
            if g.warm.last_forest.is_some() {
                g.warm.pending_actions.push(chosen);
            }
            if let Some(tv) = g.state.terminal_value(EVAL_MAX_MOVES) {
                let warm_tv = if g.red_to_move == g.warm_is_red { tv } else { -tv };
                g.warm_score = Some(0.5 + 0.5 * (warm_tv as f64));
                g.warm.last_forest = None;
            } else if g.plies_since_opening >= max_plies {
                g.warm_score = Some(0.5);
                g.max_ply_draw = true;
                g.warm.last_forest = None;
            }
        }
    }

    let mut wins = 0usize;
    let mut draws = 0usize;
    let mut losses = 0usize;
    let mut max_ply_draws = 0usize;
    let mut pair_scores = Vec::with_capacity(pairs);

    let mut total_warm_turns = 0usize;
    let mut total_hits = 0usize;
    let mut total_misses = 0usize;
    let mut total_saved_root_evals = 0usize;
    let mut total_inherited_visits = 0usize;
    let mut total_inherited_nodes = 0usize;
    let mut total_warm_evals = 0usize;
    let mut total_cold_turns = 0usize;
    let mut total_cold_evals = 0usize;

    for pair in games.chunks_exact(2) {
        let s0 = pair[0].warm_score.unwrap();
        let s1 = pair[1].warm_score.unwrap();
        for g in pair {
            let sc = g.warm_score.unwrap();
            if sc > 0.75 {
                wins += 1;
            } else if sc < 0.25 {
                losses += 1;
            } else {
                draws += 1;
            }
            if g.max_ply_draw {
                max_ply_draws += 1;
            }
            total_warm_turns += g.warm.turns_searched;
            total_hits += g.warm.hits;
            total_misses += g.warm.misses;
            total_saved_root_evals += g.warm.saved_root_evals;
            total_inherited_visits += g.warm.inherited_visits;
            total_inherited_nodes += g.warm.inherited_nodes;
            total_warm_evals += g.warm.new_nn_evals;
            total_cold_turns += g.cold.turns_searched;
            total_cold_evals += g.cold.new_nn_evals;
        }
        pair_scores.push(0.5 * (s0 + s1));
    }

    let mean = pair_scores.iter().sum::<f64>() / (pairs as f64);
    let elo = elo_diff(mean);
    let elo_ci95 = if pairs >= 2 {
        let var = pair_scores
            .iter()
            .map(|&x| (x - mean) * (x - mean))
            .sum::<f64>()
            / ((pairs - 1) as f64);
        let paired_se = (var / (pairs as f64)).sqrt();
        let elo_low = elo_diff((mean - 1.96 * paired_se).clamp(1e-6, 1.0 - 1e-6));
        let elo_high = elo_diff((mean + 1.96 * paired_se).clamp(1e-6, 1.0 - 1e-6));
        json!([(elo_low * 10.0).round() / 10.0, (elo_high * 10.0).round() / 10.0])
    } else {
        serde_json::Value::Null
    };

    let hit_rate = if total_warm_turns > 0 {
        (total_hits as f64) / (total_warm_turns as f64)
    } else {
        0.0
    };
    let avg_inherited_visits_on_hit = if total_hits > 0 {
        (total_inherited_visits as f64) / (total_hits as f64)
    } else {
        0.0
    };
    let avg_inherited_nodes_on_hit = if total_hits > 0 {
        (total_inherited_nodes as f64) / (total_hits as f64)
    } else {
        0.0
    };
    let warm_avg_new_evals_per_turn = if total_warm_turns > 0 {
        (total_warm_evals as f64) / (total_warm_turns as f64)
    } else {
        0.0
    };
    let cold_avg_new_evals_per_turn = if total_cold_turns > 0 {
        (total_cold_evals as f64) / (total_cold_turns as f64)
    } else {
        0.0
    };

    Ok(json!({
        "eval_budget": budget_evals,
        "pairs": pairs,
        "games": pairs * 2,
        "wins": wins,
        "draws": draws,
        "losses": losses,
        "max_ply_draws": max_ply_draws,
        "score_pct": (mean * 10000.0).round() / 100.0,
        "elo_diff": (elo * 10.0).round() / 10.0,
        "elo_ci95": elo_ci95,
        "warm_turns": total_warm_turns,
        "cold_turns": total_cold_turns,
        "hits": total_hits,
        "misses": total_misses,
        "hit_rate_pct": (hit_rate * 10000.0).round() / 100.0,
        "avg_inherited_visits_on_hit": (avg_inherited_visits_on_hit * 100.0).round() / 100.0,
        "avg_inherited_nodes_on_hit": (avg_inherited_nodes_on_hit * 100.0).round() / 100.0,
        "saved_root_evals": total_saved_root_evals,
        "warm_avg_new_evals_per_turn": (warm_avg_new_evals_per_turn * 100.0).round() / 100.0,
        "cold_avg_new_evals_per_turn": (cold_avg_new_evals_per_turn * 100.0).round() / 100.0,
        "elapsed_sec": (started.elapsed().as_secs_f64() * 100.0).round() / 100.0,
    }))
}

fn main() -> Result<()> {
    let args = parse_args()?;
    let openings = load_openings(&args.openings, args.pairs)?;
    let mut infer: Box<dyn Inference> = if args.cpu {
        reference(&args.weights, Precision::Float32)?
    } else {
        open(Backend::Cuda, args.device, &args.weights)?
    };
    let mut results = Vec::with_capacity(args.evals.len());
    for &budget in &args.evals {
        let row = run_budget(&mut *infer, &openings, budget, args.max_plies)?;
        let ci_str = match (row["elo_ci95"][0].as_f64(), row["elo_ci95"][1].as_f64()) {
            (Some(lo), Some(hi)) => format!("[{lo:+.1}, {hi:+.1}]"),
            _ => "[n/a]".to_string(),
        };
        eprintln!(
            "evals={budget:>4} | {}/{}/{} | score={:.2}% | elo={:+.1} {ci_str} | hit={:.2}% | inh_v={:.2} | warm_evals={:.2} cold_evals={:.2} | {:.1}s",
            row["wins"],
            row["draws"],
            row["losses"],
            row["score_pct"].as_f64().unwrap_or(0.0),
            row["elo_diff"].as_f64().unwrap_or(0.0),
            row["hit_rate_pct"].as_f64().unwrap_or(0.0),
            row["avg_inherited_visits_on_hit"].as_f64().unwrap_or(0.0),
            row["warm_avg_new_evals_per_turn"].as_f64().unwrap_or(0.0),
            row["cold_avg_new_evals_per_turn"].as_f64().unwrap_or(0.0),
            row["elapsed_sec"].as_f64().unwrap_or(0.0),
        );
        results.push(row);
    }
    println!("{}", serde_json::to_string_pretty(&results)?);
    Ok(())
}
