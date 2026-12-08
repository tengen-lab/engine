//! Hub-free native ladder benchmark: \`InferPool\` + \`NativeNetworkPlayer\` on the bundled 124
//! ladder openings.
//!
//! Throughput mode plays `--games` self-games per evaluation budget with the configured search
//! options. `--elo-vs-ref` instead plays `--pairs` colour-swapped opening pairs of the configured
//! options against an independent reference config (default: exact single-leaf `new-evals`, 1 leaf
//! per wave, smart pruning off) and reports W/D/L plus paired-variance Elo.
//!
//! \`\`\`text
//! cargo build --release --example bench_ladder
//! target/release/examples/bench_ladder --weights model.bin --evals 129,1025 --gpu-workers 8 \
//!     --reuse-budget-mode total-nodes --max-leaves-per-wave 16 --elo-vs-ref --pairs 62
//! \`\`\`
//!
//! \`--mock\` swaps the CUDA network for a deterministic CPU hash network, which smoke-tests the
//! harness on machines without a GPU (timings are then meaningless).

// Compile the ladder modules straight from the binary crate's sources (it has no lib target).
#[allow(dead_code)]
#[path = "../src/ladder_native"]
mod ladder_native {
    pub mod infer_pool;
    pub mod uci;
}

use anyhow::{anyhow, ensure, Context, Result};
use clap::Parser;
use ladder_native::infer_pool::{
    parse_cuda_device_ordinal, parse_reuse_budget_mode, reuse_budget_mode_label,
    validate_smart_pruning_factor, InferPool, InferenceOpener, LadderSearchParams,
    NativeNetworkPlayer, PoolStatsSnapshot,
};
use ladder_native::uci::{play_game, LadderPlayer};
use serde::Deserialize;
use serde_json::json;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::thread;
use std::time::Instant;
use tengen_games::xiangqi::XiangqiState;
use tengen_games::{ReuseBudgetMode, ReuseStats, SearchOptions};
use tengen_infer::{Batch, DeviceInfo, Inference, Output, Precision};

const OPENINGS_JSON: &str = include_str!("../../../data/xiangqi_ladder_openings_124.json");
const CKPT_KEY: &str = "bench";

#[derive(Parser, Debug)]
#[command(name = "bench_ladder", about = "Native ladder search/inference benchmark (no Hub)")]
struct Args {
    /// Network weights file (required unless --mock)
    #[arg(long)]
    weights: Option<PathBuf>,
    /// Use a deterministic CPU hash network instead of CUDA (harness smoke test)
    #[arg(long, default_value_t = false)]
    mock: bool,
    /// CUDA device (cuda / cuda:<idx>)
    #[arg(long, default_value = "cuda:0")]
    device: String,
    /// Comma-separated evaluation budgets
    #[arg(long, default_value = "129,1025")]
    evals: String,
    /// Tree-reuse budget accounting: new-evals | total-nodes
    #[arg(long, default_value = "new-evals", value_parser = parse_mode_arg)]
    reuse_budget_mode: ReuseBudgetMode,
    /// Maximum leaves gathered per search wave (>= 1)
    #[arg(long, default_value_t = 32)]
    max_leaves_per_wave: usize,
    /// Root smart-pruning factor (0 disables; otherwise >= 1.0)
    #[arg(long, default_value_t = 0.0)]
    smart_pruning_factor: f64,
    /// Concurrent games sharing the inference pool
    #[arg(long, default_value_t = 8)]
    gpu_workers: usize,
    /// Games per budget in throughput mode
    #[arg(long, default_value_t = 32)]
    games: usize,
    /// Colour-swapped opening pairs per budget with --elo-vs-ref
    #[arg(long, default_value_t = 16)]
    pairs: usize,
    /// Play the configured options against the reference config and report W/D/L + Elo
    #[arg(long, default_value_t = false)]
    elo_vs_ref: bool,
    /// Reference player tree-reuse budget mode for --elo-vs-ref: new-evals | total-nodes
    #[arg(long, default_value = "new-evals", value_parser = parse_mode_arg)]
    ref_reuse_budget_mode: ReuseBudgetMode,
    /// Reference player max leaves per wave for --elo-vs-ref (>= 1)
    #[arg(long, default_value_t = 1)]
    ref_max_leaves_per_wave: usize,
    /// Reference player smart-pruning factor for --elo-vs-ref (0 disables; otherwise >= 1.0)
    #[arg(long, default_value_t = 0.0)]
    ref_smart_pruning_factor: f64,
}

fn parse_mode_arg(raw: &str) -> Result<ReuseBudgetMode, String> {
    parse_reuse_budget_mode(raw).map_err(|e| e.to_string())
}

#[derive(Deserialize)]
struct OpeningsFile {
    openings: Vec<OpeningRow>,
}

#[derive(Deserialize)]
struct OpeningRow {
    moves: Vec<String>,
}

/// Deterministic CPU stand-in for a network (hash of the board), used by \`--mock\`.
struct HashNet;

fn mix64(mut z: u64) -> u64 {
    z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    z ^ (z >> 31)
}

impl Inference for HashNet {
    fn load(&mut self, _weights: &Path) -> Result<()> {
        Ok(())
    }

    fn run(&mut self, batch: &Batch, _tau: f32) -> Result<Output> {
        let n = batch.n;
        let actions = if n == 0 { 0 } else { batch.legal.len() / n };
        let cells = if n == 0 { 0 } else { batch.tokens.len() / n };
        let mut out = Output {
            log_pi: vec![f32::NEG_INFINITY; batch.legal.len()],
            value: vec![0.0; n],
            draw: vec![0.0; n],
        };
        for b in 0..n {
            let mut h = 0x5eed_u64;
            for &t in &batch.tokens[b * cells..(b + 1) * cells] {
                h = mix64(h ^ u64::from(t));
            }
            out.value[b] = ((h % 1000) as f32 / 1000.0 - 0.5) * 0.6;
            for a in 0..actions {
                if batch.legal[b * actions + a] != 0 {
                    out.log_pi[b * actions + a] = -((mix64(h ^ a as u64) % 4096) as f32) / 1024.0;
                }
            }
        }
        Ok(out)
    }

    fn precision(&self) -> Precision {
        Precision::Float32
    }

    fn device(&self) -> DeviceInfo {
        mock_device()
    }

    fn load_slot(&mut self, _weights: &Path) -> Result<usize> {
        Ok(1)
    }

    fn select_slot(&mut self, _slot: usize) -> Result<()> {
        Ok(())
    }
}

fn mock_device() -> DeviceInfo {
    DeviceInfo {
        name: "mock-hash-cpu".into(),
        memory_bytes: 0,
        uuid: String::new(),
        driver_version: String::new(),
    }
}

/// Records wall time of every move it makes.
struct TimedPlayer {
    inner: NativeNetworkPlayer,
    move_ms: Vec<f64>,
}

impl LadderPlayer for TimedPlayer {
    fn new_game(&mut self) -> Result<()> {
        self.inner.new_game()
    }

    fn best_move(&mut self, state: &XiangqiState, moves: &[String]) -> Result<Option<String>> {
        let started = Instant::now();
        let mv = self.inner.best_move(state, moves);
        self.move_ms.push(started.elapsed().as_secs_f64() * 1e3);
        mv
    }
}

#[derive(Default)]
struct SideTotals {
    move_ms: Vec<f64>,
    reuse: ReuseStats,
}

impl SideTotals {
    fn absorb(&mut self, player: TimedPlayer) {
        self.move_ms.extend(player.move_ms);
        if let Some(s) = player.inner.reuse_stats() {
            self.reuse.hits += s.hits;
            self.reuse.misses += s.misses;
            self.reuse.saved_root_evals += s.saved_root_evals;
            self.reuse.inherited_visits += s.inherited_visits;
            self.reuse.inherited_nodes += s.inherited_nodes;
            self.reuse.actual_nn_evals += s.actual_nn_evals;
        }
    }

    fn summary(&mut self) -> serde_json::Value {
        self.move_ms.sort_by(f64::total_cmp);
        let n = self.move_ms.len();
        let mean = if n == 0 {
            0.0
        } else {
            self.move_ms.iter().sum::<f64>() / n as f64
        };
        let r = &self.reuse;
        let turns = r.hits + r.misses;
        json!({
            "moves": n,
            "ms_per_move": round3(mean),
            "p10_ms_per_move": round3(percentile(&self.move_ms, 0.10)),
            "p50_ms_per_move": round3(percentile(&self.move_ms, 0.50)),
            "p90_ms_per_move": round3(percentile(&self.move_ms, 0.90)),
            "reuse": {
                "hits": r.hits,
                "misses": r.misses,
                "hit_rate": round3(if turns == 0 { 0.0 } else { r.hits as f64 / turns as f64 }),
                "inherited_visits": r.inherited_visits,
                "inherited_nodes": r.inherited_nodes,
                "saved_root_evals": r.saved_root_evals,
                "actual_nn_evals": r.actual_nn_evals,
                "nn_evals_per_search": round3(if turns == 0 { 0.0 } else { r.actual_nn_evals as f64 / turns as f64 }),
            },
        })
    }
}

fn percentile(sorted: &[f64], q: f64) -> f64 {
    if sorted.is_empty() {
        return 0.0;
    }
    let idx = ((sorted.len() - 1) as f64 * q).round() as usize;
    sorted[idx.min(sorted.len() - 1)]
}

fn round3(x: f64) -> f64 {
    (x * 1000.0).round() / 1000.0
}

/// Elo difference for pair-mean scores and its 95% half-width using between-pair variance
/// (eliminating Red/Black first-mover color skew from the CI).
fn elo_from_pair_scores(pair_scores: &[f64]) -> (f64, f64, f64) {
    let n_pairs = pair_scores.len() as f64;
    if pair_scores.is_empty() {
        return (0.5, 0.0, f64::INFINITY);
    }
    let s = pair_scores.iter().sum::<f64>() / n_pairs;
    let total_games = 2.0 * n_pairs;
    let sc = s.clamp(0.5 / total_games, 1.0 - 0.5 / total_games);
    let elo = -400.0 * (1.0 / sc - 1.0).log10();
    let var_pair = pair_scores
        .iter()
        .map(|&p| (p - s).powi(2))
        .sum::<f64>()
        / n_pairs;
    let se = (var_pair / n_pairs).sqrt();
    let slope = 400.0 / (std::f64::consts::LN_10 * sc * (1.0 - sc));
    (s, elo, 1.96 * se * slope)
}

fn pair_scores_from_games(pairs: &[(f64, f64)]) -> Vec<f64> {
    pairs
        .iter()
        .map(|&(red, black)| 0.5 * (red + black))
        .collect()
}

fn opening_index_for_game(game_idx: usize, elo: bool, num_openings: usize) -> usize {
    let idx = if elo { game_idx / 2 } else { game_idx };
    idx % num_openings
}

fn build_search_options(
    reuse_budget_mode: ReuseBudgetMode,
    max_leaves_per_wave: usize,
    smart_pruning_factor: f64,
) -> Result<SearchOptions> {
    ensure!(max_leaves_per_wave >= 1, "max_leaves_per_wave must be >= 1");
    validate_smart_pruning_factor(smart_pruning_factor)?;
    let params = LadderSearchParams {
        reuse_budget_mode,
        max_leaves_per_wave,
        smart_pruning_factor,
    };
    params.validate()?;
    Ok(params.search_options())
}

fn open_pool(args: &Args) -> Result<Arc<InferPool>> {
    let abort = Arc::new(AtomicBool::new(false));
    let pool = if args.mock {
        let opener: InferenceOpener =
            Arc::new(|_p: &Path| Ok(Box::new(HashNet) as Box<dyn Inference>));
        InferPool::open_with_backend(mock_device(), opener, abort)?
    } else {
        let idx = parse_cuda_device_ordinal(&args.device)?
            .ok_or_else(|| anyhow!("bench_ladder needs a CUDA --device (or --mock)"))?;
        InferPool::open_cuda(idx, abort)?
    };
    let weights = match (&args.weights, args.mock) {
        (Some(w), _) => w.clone(),
        (None, true) => PathBuf::from("mock"),
        (None, false) => unreachable!("validated in main"),
    };
    pool.register_checkpoint(CKPT_KEY.into(), weights)?;
    Ok(pool)
}

struct BudgetRun {
    evals: usize,
    wall_secs: f64,
    games: usize,
    stats: PoolStatsSnapshot,
    test: SideTotals,
    reference: SideTotals,
    /// Test player's (wins, draws, losses) in --elo-vs-ref mode.
    wdl: (usize, usize, usize),
    /// Per-pair mean score `(s_red + s_black) / 2.0` in --elo-vs-ref mode.
    pair_scores: Vec<f64>,
}

#[derive(Default)]
struct RunAccum {
    test: SideTotals,
    reference: SideTotals,
    wdl: (usize, usize, usize),
    pair_games: Vec<[Option<f64>; 2]>,
}

fn run_budget(
    args: &Args,
    openings: &[Vec<String>],
    evals: usize,
    test_opts: SearchOptions,
    ref_opts: SearchOptions,
) -> Result<BudgetRun> {
    let pool = open_pool(args)?;
    let games = if args.elo_vs_ref { 2 * args.pairs } else { args.games };
    let next = Arc::new(AtomicUsize::new(0));
    let totals = Arc::new(Mutex::new(RunAccum {
        pair_games: if args.elo_vs_ref {
            vec![[None; 2]; args.pairs]
        } else {
            Vec::new()
        },
        ..RunAccum::default()
    }));
    let elo = args.elo_vs_ref;
    let started = Instant::now();
    let before = pool.stats();
    let workers = args.gpu_workers.clamp(1, games.max(1));
    let mut handles = Vec::with_capacity(workers);
    for _ in 0..workers {
        let pool = Arc::clone(&pool);
        let next = Arc::clone(&next);
        let totals = Arc::clone(&totals);
        let openings = openings.to_vec();
        handles.push(thread::spawn(move || -> Result<()> {
            let mk = |opts: SearchOptions| TimedPlayer {
                inner: NativeNetworkPlayer::with_search_options(
                    Arc::clone(&pool),
                    CKPT_KEY.into(),
                    evals,
                    true,
                    opts,
                ),
                move_ms: Vec::new(),
            };
            let mut test = mk(test_opts);
            let mut other = mk(if elo { ref_opts } else { test_opts });
            let mut wdl = (0usize, 0usize, 0usize);
            let mut local_pair_scores = Vec::new();
            loop {
                let g = next.fetch_add(1, Ordering::Relaxed);
                if g >= games {
                    break;
                }
                let opening = &openings[opening_index_for_game(g, elo, openings.len())];
                let test_is_red = !elo || g % 2 == 0;
                let outcome = if test_is_red {
                    play_game(&mut test, &mut other, opening)?
                } else {
                    play_game(&mut other, &mut test, opening)?
                };
                let test_score = if test_is_red {
                    outcome.red_score
                } else {
                    1.0 - outcome.red_score
                };
                if elo {
                    local_pair_scores.push((g / 2, g % 2, test_score));
                }
                if test_score > 0.75 {
                    wdl.0 += 1;
                } else if test_score < 0.25 {
                    wdl.2 += 1;
                } else {
                    wdl.1 += 1;
                }
            }
            let mut t = totals.lock().unwrap();
            t.test.absorb(test);
            if elo {
                t.reference.absorb(other);
                for (pair_idx, slot, score) in local_pair_scores {
                    t.pair_games[pair_idx][slot] = Some(score);
                }
            } else {
                t.test.absorb(other);
            }
            t.wdl.0 += wdl.0;
            t.wdl.1 += wdl.1;
            t.wdl.2 += wdl.2;
            Ok(())
        }));
    }
    for h in handles {
        h.join().map_err(|_| anyhow!("bench worker panicked"))??;
    }
    let wall_secs = started.elapsed().as_secs_f64();
    let stats = pool.stats().since(&before);
    pool.shutdown();
    let accum = Arc::try_unwrap(totals)
        .map_err(|_| anyhow!("bench totals still shared"))?
        .into_inner()
        .unwrap();
    let pair_pairs: Vec<(f64, f64)> = accum
        .pair_games
        .into_iter()
        .map(|[red, black]| (red.expect("red pair game"), black.expect("black pair game")))
        .collect();
    let pair_scores = pair_scores_from_games(&pair_pairs);
    Ok(BudgetRun {
        evals,
        wall_secs,
        games,
        stats,
        test: accum.test,
        reference: accum.reference,
        wdl: accum.wdl,
        pair_scores,
    })
}

fn main() -> Result<()> {
    let args = Args::parse();
    ensure!(
        args.mock || args.weights.is_some(),
        "--weights <PATH> is required (or pass --mock for a CPU smoke test)"
    );
    let test_opts = build_search_options(
        args.reuse_budget_mode,
        args.max_leaves_per_wave,
        args.smart_pruning_factor,
    )?;
    let ref_opts = build_search_options(
        args.ref_reuse_budget_mode,
        args.ref_max_leaves_per_wave,
        args.ref_smart_pruning_factor,
    )?;
    let mut evals = Vec::new();
    for item in args.evals.split(',').map(str::trim).filter(|s| !s.is_empty()) {
        let v: usize = item
            .parse()
            .with_context(|| format!("invalid --evals entry {item:?}"))?;
        ensure!(v >= 1, "--evals entries must be >= 1");
        evals.push(v);
    }
    ensure!(!evals.is_empty(), "--evals needs at least one budget");
    ensure!(
        if args.elo_vs_ref { args.pairs > 0 } else { args.games > 0 },
        "need at least one game (--games / --pairs)"
    );
    let openings: Vec<Vec<String>> = serde_json::from_str::<OpeningsFile>(OPENINGS_JSON)
        .context("bundled ladder openings")?
        .openings
        .into_iter()
        .map(|o| o.moves)
        .collect();

    println!(
        "{:>6} {:>6} {:>9} {:>9} {:>9} {:>10} {:>9} {:>8} {:>8}  {}",
        "evals", "games", "ms/move", "p10_ms", "p50_ms", "moves/s", "avg_batch", "cache_hit", "reuse_hit", "result"
    );
    let mut results = Vec::new();
    for &budget in &evals {
        let mut run = run_budget(&args, &openings, budget, test_opts, ref_opts)?;
        let test_summary = run.test.summary();
        let all_moves =
            test_summary["moves"].as_u64().unwrap_or(0) + run.reference.move_ms.len() as u64;
        let moves_per_sec = all_moves as f64 / run.wall_secs.max(1e-9);
        let mut row = json!({
            "evals": run.evals,
            "games": run.games,
            "wall_secs": round3(run.wall_secs),
            "moves_per_sec": round3(moves_per_sec),
            "ms_per_move": test_summary["ms_per_move"],
            "p10_ms_per_move": test_summary["p10_ms_per_move"],
            "p50_ms_per_move": test_summary["p50_ms_per_move"],
            "p90_ms_per_move": test_summary["p90_ms_per_move"],
            "avg_gpu_batch": round3(run.stats.avg_gpu_batch()),
            "avg_gpu_batch_us": round3(run.stats.avg_gpu_batch_us()),
            "cache_hit_rate": round3(run.stats.cache_hit_rate()),
            "pool": {
                "cache_hits": run.stats.cache_hits,
                "cache_misses": run.stats.cache_misses,
                "dedup_hits": run.stats.dedup_hits,
                "gpu_batches": run.stats.gpu_batches,
                "gpu_rows": run.stats.gpu_rows,
                "gpu_busy_ms": run.stats.gpu_busy_us / 1000,
                "coalesce_wait_ms": run.stats.coalesce_wait_us / 1000,
            },
            "search": {
                "reuse_budget_mode": reuse_budget_mode_label(test_opts.reuse_budget_mode),
                "max_leaves_per_wave": test_opts.max_leaves_per_wave,
                "smart_pruning_factor": test_opts.smart_pruning_factor,
            },
            "test": test_summary,
        });
        let mut result_label = String::from("-");
        if args.elo_vs_ref {
            let (w, d, l) = run.wdl;
            let (score, elo, ci) = elo_from_pair_scores(&run.pair_scores);
            result_label = format!("W{w}/D{d}/L{l} elo {elo:+.1} ±{ci:.1}");
            row["elo_vs_ref"] = json!({
                "wins": w, "draws": d, "losses": l,
                "score": round3(score),
                "elo_diff": round3(elo),
                "elo_ci95": round3(ci),
                "reference": {
                    "reuse_budget_mode": reuse_budget_mode_label(ref_opts.reuse_budget_mode),
                    "max_leaves_per_wave": ref_opts.max_leaves_per_wave,
                    "smart_pruning_factor": ref_opts.smart_pruning_factor,
                },
            });
            row["reference"] = run.reference.summary();
        }
        println!(
            "{:>6} {:>6} {:>9.2} {:>9.2} {:>9.2} {:>10.1} {:>9.1} {:>8.3} {:>8.3}  {}",
            budget,
            run.games,
            row["ms_per_move"].as_f64().unwrap_or(0.0),
            row["p10_ms_per_move"].as_f64().unwrap_or(0.0),
            row["p50_ms_per_move"].as_f64().unwrap_or(0.0),
            moves_per_sec,
            run.stats.avg_gpu_batch(),
            run.stats.cache_hit_rate(),
            row["test"]["reuse"]["hit_rate"].as_f64().unwrap_or(0.0),
            result_label
        );
        results.push(row);
    }
    println!("{}", serde_json::to_string_pretty(&results)?);
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_opening_index_advances_per_game_in_throughput_mode() {
        let indices: Vec<usize> = (0..6).map(|g| opening_index_for_game(g, false, 4)).collect();
        assert_eq!(indices, vec![0, 1, 2, 3, 0, 1]);

        let paired: Vec<usize> = (0..6).map(|g| opening_index_for_game(g, true, 4)).collect();
        assert_eq!(paired, vec![0, 0, 1, 1, 2, 2]);
    }

    #[test]
    fn test_elo_from_pair_scores_distinct_ci_for_zero_and_mixed_variance() {
        let (s0, elo0, ci0) = elo_from_pair_scores(&[0.5, 0.5]);
        let (s1, elo1, ci1) = elo_from_pair_scores(&[1.0, 0.0]);
        assert!((s0 - 0.5).abs() < 1e-12 && (s1 - 0.5).abs() < 1e-12);
        assert!(elo0.abs() < 1e-12 && elo1.abs() < 1e-12);
        assert_eq!(ci0, 0.0);
        assert!(ci1 > 100.0);

        // Identical W1/D2/L1 totals have different paired CIs depending on opening variance.
        let flat_split = pair_scores_from_games(&[(1.0, 0.0), (0.5, 0.5)]);
        let skewed_split = pair_scores_from_games(&[(1.0, 0.5), (0.0, 0.5)]);
        let (_, _, ci_flat) = elo_from_pair_scores(&flat_split);
        let (_, _, ci_skewed) = elo_from_pair_scores(&skewed_split);
        assert_eq!(ci_flat, 0.0);
        assert!(ci_skewed > 50.0);
    }

    #[test]
    fn test_build_search_options_validation() {
        assert!(build_search_options(ReuseBudgetMode::NewEvals, 0, 0.0).is_err());
        assert!(build_search_options(ReuseBudgetMode::NewEvals, 1, 0.5).is_err());
        let ok = build_search_options(ReuseBudgetMode::TotalVisits, 1, 0.0).unwrap();
        assert_eq!(ok.reuse_budget_mode, ReuseBudgetMode::TotalVisits);
        assert_eq!(ok.max_leaves_per_wave, 1);
        assert_eq!(ok.smart_pruning_factor, 0.0);
    }
}
