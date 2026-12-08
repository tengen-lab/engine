//! Offline Xiangqi diagnostics (no Hub):
//! 1. `divergence-rollout`: replay real fast-move 1-ply self-forfeit roots, sample the replacement
//!    move under Proposal D (tau=0.25 on D(s)), and continue under normal self-play (p_full=0.25,
//!    M=97, limit=400) to measure real rescue rate (W+D)/n and score (W+0.5D)/n.
//! 2. `cold-roots`: evaluate sealed midgame/endgame roots at M=129 and M=1025 across 5 cold-start
//!    arms (Gumbel K=16/w32/c50 baseline, K=32/w32/c50, K=16/w1/c50, K=16/w1/c20, and PUCT c=1.5/w1
//!    with FPU=V(s) matched to exact per-root NN evals of serial Gumbel).

use anyhow::{anyhow, bail, ensure, Context, Result};
use serde::Deserialize;
use serde_json::json;
use std::{
    env, fs,
    path::{Path, PathBuf},
    time::Instant,
};
use tengen_games::{
    xiangqi::{XiangqiState, N_ACTIONS, N_CELLS},
    GameKind, GameState, ReuseBudgetMode, RootInit, RustGumbelForest, SearchOptions,
};
use tengen_infer::{open, reference, Backend, Batch, Inference, Precision};

const MAX_INFER_CHUNK: usize = 256;
const SELFPLAY_LIMIT: u16 = 400;
const LADDER_LIMIT: u16 = 0;
const BOUND_EPS: f64 = 1e-9;

#[derive(Deserialize)]
struct DivergenceRoot {
    id: String,
    moves: Vec<String>,
    forfeit_uci: String,
    #[serde(default)]
    source: String,
}

#[derive(Deserialize)]
struct ColdRoot {
    id: String,
    moves: Vec<String>,
}

fn replay_uci(moves: &[String], limit: u16) -> Result<XiangqiState> {
    let mut st = XiangqiState::initial();
    for uci in moves {
        let a = st
            .uci_to_action(uci)
            .map_err(|e| anyhow!("invalid move {uci:?}: {e}"))?;
        ensure!(
            st.is_legal_action(a) && st.terminal_value(limit).is_none(),
            "illegal or post-terminal move {uci:?} at ply {}",
            st.ply
        );
        st.step_in_place(a);
    }
    ensure!(
        st.terminal_value(limit).is_none(),
        "root state is already terminal at ply {}",
        st.ply
    );
    Ok(st)
}

fn eval_chunked(
    infer: &mut dyn Inference,
    n: usize,
    tokens: &[u8],
    legal: &[u8],
    tau: f32,
) -> Result<(Vec<f32>, Vec<f32>)> {
    if n == 0 {
        return Ok((Vec::new(), Vec::new()));
    }
    let mut log_pi = Vec::with_capacity(n * N_ACTIONS);
    let mut value = Vec::with_capacity(n);
    for start in (0..n).step_by(MAX_INFER_CHUNK) {
        let end = (start + MAX_INFER_CHUNK).min(n);
        let batch = Batch {
            n: end - start,
            tokens: &tokens[start * N_CELLS..end * N_CELLS],
            legal: &legal[start * N_ACTIONS..end * N_ACTIONS],
        };
        let out = infer.run(&batch, tau)?;
        log_pi.extend_from_slice(&out.log_pi);
        value.extend_from_slice(&out.value);
    }
    Ok((log_pi, value))
}

fn sample_weighted(weights: &[f64], rng: &mut fastrand::Rng) -> Option<usize> {
    let total: f64 = weights.iter().sum();
    if !(total > 0.0 && total.is_finite()) {
        return None;
    }
    let mut target = rng.f64() * total;
    for (i, &w) in weights.iter().enumerate() {
        target -= w;
        if target <= 0.0 {
            return Some(i);
        }
    }
    weights.len().checked_sub(1)
}

fn sample_fast_admissible(
    st: &XiangqiState,
    limit: u16,
    lp: &[f32],
    legal: &[u8],
    rng: &mut fastrand::Rng,
) -> Result<usize> {
    let mut d_mask = [0u8; N_ACTIONS];
    let n_adm = st.admissible_fast_mask_into(limit, legal, &mut d_mask);
    ensure!(n_adm > 0, "empty admissible mask");
    let mut max_lp = f32::NEG_INFINITY;
    for a in 0..N_ACTIONS {
        if d_mask[a] != 0 && lp[a] > max_lp {
            max_lp = lp[a];
        }
    }
    ensure!(max_lp.is_finite(), "non-finite admissible log_pi");
    let mut acts = Vec::with_capacity(n_adm);
    let mut weights = Vec::with_capacity(n_adm);
    for a in 0..N_ACTIONS {
        if d_mask[a] != 0 {
            acts.push(a);
            weights.push(f64::from(lp[a] - max_lp).exp());
        }
    }
    let idx = sample_weighted(&weights, rng).ok_or_else(|| anyhow!("failed to sample fast move"))?;
    Ok(acts[idx])
}

fn classify_terminal_reason(st: &XiangqiState, limit: u16) -> &'static str {
    if st.legal_actions(limit).is_empty() {
        if st.terminal_value(limit) == Some(-1.0) && st.ply < limit && st.rule60 < 120 {
            return "mate_or_stalemate";
        }
    }
    if st.ply >= limit {
        return "max_moves";
    }
    if st.rule60 >= 120 {
        return "rule60";
    }
    match st.terminal_value(limit) {
        Some(v) if v.abs() < 0.5 => "rep_draw",
        Some(_) => "rep_or_mate",
        None => "non_terminal",
    }
}

fn run_divergence_rollout(
    infer: &mut dyn Inference,
    roots_path: &Path,
    rollouts_per_root: usize,
    full_evals: usize,
    seed: u64,
) -> Result<serde_json::Value> {
    let started = Instant::now();
    let raw = fs::read_to_string(roots_path)
        .with_context(|| format!("failed reading {}", roots_path.display()))?;
    let roots: Vec<DivergenceRoot> = serde_json::from_str(&raw)?;
    ensure!(!roots.is_empty(), "roots JSON is empty");

    struct Slot {
        root_idx: usize,
        state: XiangqiState,
        offender_stm: u8,
        replacement_uci: String,
        want_full: bool,
        plies_played: usize,
        score_offender: Option<f64>,
        term_reason: &'static str,
    }

    let mut base_states = Vec::with_capacity(roots.len());
    let mut forfeit_acts = Vec::with_capacity(roots.len());
    for r in &roots {
        let st = replay_uci(&r.moves, SELFPLAY_LIMIT)?;
        let fa = st
            .uci_to_action(&r.forfeit_uci)
            .map_err(|e| anyhow!("root {} invalid forfeit {}: {e}", r.id, r.forfeit_uci))?;
        let tv = st.step_clone(fa).terminal_value(SELFPLAY_LIMIT);
        ensure!(
            tv.is_some_and(|v| v > 0.5),
            "root {} move {} is not a 1-ply self-forfeit (tv={tv:?})",
            r.id,
            r.forfeit_uci
        );
        let mut leg = [0u8; N_ACTIONS];
        let mut adm = [0u8; N_ACTIONS];
        let _ = st.legal_mask_into(SELFPLAY_LIMIT, &mut leg);
        let n_adm = st.admissible_fast_mask_into(SELFPLAY_LIMIT, &leg, &mut adm);
        ensure!(
            n_adm > 0 && adm[fa] == 0,
            "root {} Proposal D did not filter avoidable forfeit {}",
            r.id,
            r.forfeit_uci
        );
        base_states.push(st);
        forfeit_acts.push(fa);
    }

    // Evaluate all base roots once at tau=0.25 for the diverged fast ply.
    let mut tokens = vec![0u8; base_states.len() * N_CELLS];
    let mut legal = vec![0u8; base_states.len() * N_ACTIONS];
    for (i, st) in base_states.iter().enumerate() {
        st.encode_tokens_into(&mut tokens[i * N_CELLS..(i + 1) * N_CELLS]);
        st.legal_mask_into(SELFPLAY_LIMIT, &mut legal[i * N_ACTIONS..(i + 1) * N_ACTIONS]);
    }
    let (base_lp, _) = eval_chunked(infer, base_states.len(), &tokens, &legal, 0.25)?;

    let mut rng = fastrand::Rng::with_seed(seed);
    let mut slots = Vec::with_capacity(roots.len() * rollouts_per_root);
    let mut total_evals = base_states.len();
    for (ri, st) in base_states.iter().enumerate() {
        let lp = &base_lp[ri * N_ACTIONS..(ri + 1) * N_ACTIONS];
        let leg = &legal[ri * N_ACTIONS..(ri + 1) * N_ACTIONS];
        for _ in 0..rollouts_per_root {
            let act = sample_fast_admissible(st, SELFPLAY_LIMIT, lp, leg, &mut rng)?;
            ensure!(act != forfeit_acts[ri], "sampled filtered forfeit move");
            let rep_uci = st.action_to_uci(act).unwrap_or_else(|_| format!("{act}"));
            let nxt = st.step_clone(act);
            let offender_stm = st.stm;
            let (score_opt, reason) = if let Some(tv) = nxt.terminal_value(SELFPLAY_LIMIT) {
                let off_tv = if nxt.stm == offender_stm { tv } else { -tv };
                (Some(0.5 + 0.5 * f64::from(off_tv)), classify_terminal_reason(&nxt, SELFPLAY_LIMIT))
            } else {
                (None, "")
            };
            slots.push(Slot {
                root_idx: ri,
                state: nxt,
                offender_stm,
                replacement_uci: rep_uci,
                want_full: rng.f64() < 0.25,
                plies_played: 1,
                score_offender: score_opt,
                term_reason: reason,
            });
        }
    }

    // Continue all live rollouts under exact native self-play policy (p_full=0.25, M=full_evals, limit=400).
    let mut leaf_tokens = Vec::new();
    let mut leaf_legal = Vec::new();
    loop {
        let mut fast_idxs = Vec::new();
        let mut full_idxs = Vec::new();
        for (i, sl) in slots.iter().enumerate() {
            if sl.score_offender.is_none() {
                if sl.want_full {
                    full_idxs.push(i);
                } else {
                    fast_idxs.push(i);
                }
            }
        }
        if fast_idxs.is_empty() && full_idxs.is_empty() {
            break;
        }
        if !fast_idxs.is_empty() {
            let n = fast_idxs.len();
            let mut toks = vec![0u8; n * N_CELLS];
            let mut leg = vec![0u8; n * N_ACTIONS];
            for (k, &si) in fast_idxs.iter().enumerate() {
                slots[si].state.encode_tokens_into(&mut toks[k * N_CELLS..(k + 1) * N_CELLS]);
                slots[si].state.legal_mask_into(SELFPLAY_LIMIT, &mut leg[k * N_ACTIONS..(k + 1) * N_ACTIONS]);
            }
            let (lp_all, _) = eval_chunked(infer, n, &toks, &leg, 0.25)?;
            total_evals += n;
            for (k, &si) in fast_idxs.iter().enumerate() {
                let act = sample_fast_admissible(
                    &slots[si].state,
                    SELFPLAY_LIMIT,
                    &lp_all[k * N_ACTIONS..(k + 1) * N_ACTIONS],
                    &leg[k * N_ACTIONS..(k + 1) * N_ACTIONS],
                    &mut rng,
                )?;
                slots[si].state.step_in_place(act);
                slots[si].plies_played += 1;
                if let Some(tv) = slots[si].state.terminal_value(SELFPLAY_LIMIT) {
                    let off_tv = if slots[si].state.stm == slots[si].offender_stm { tv } else { -tv };
                    slots[si].score_offender = Some(0.5 + 0.5 * f64::from(off_tv));
                    slots[si].term_reason = classify_terminal_reason(&slots[si].state, SELFPLAY_LIMIT);
                } else {
                    slots[si].want_full = rng.f64() < 0.25;
                }
            }
        }
        if !full_idxs.is_empty() {
            let n = full_idxs.len();
            let mut toks = vec![0u8; n * N_CELLS];
            let mut leg = vec![0u8; n * N_ACTIONS];
            let mut gs = Vec::with_capacity(n);
            for (k, &si) in full_idxs.iter().enumerate() {
                slots[si].state.encode_tokens_into(&mut toks[k * N_CELLS..(k + 1) * N_CELLS]);
                slots[si].state.legal_mask_into(SELFPLAY_LIMIT, &mut leg[k * N_ACTIONS..(k + 1) * N_ACTIONS]);
                gs.push(GameState::Xiangqi(Box::new(slots[si].state.clone())));
            }
            let (root_lp, root_v) = eval_chunked(infer, n, &toks, &leg, 1.0)?;
            total_evals += n;
            let mut forest = RustGumbelForest::new(
                GameKind::Xiangqi,
                gs,
                &root_lp,
                &root_v,
                SELFPLAY_LIMIT,
                0.0,
                full_evals,
                16,
                50.0,
                1.0,
                true,
                true,
                false,
                rng.u64(..),
            );
            while let Some(m) = forest.next_pending_into(&mut leaf_tokens, &mut leaf_legal) {
                let (llp, lv) = eval_chunked(infer, m, &leaf_tokens, &leaf_legal, 1.0)?;
                forest.apply_evals(&llp, &lv);
                total_evals += m;
            }
            let (actions, _, _, _) = forest.finish();
            for (k, &si) in full_idxs.iter().enumerate() {
                slots[si].state.step_in_place(actions[k]);
                slots[si].plies_played += 1;
                if let Some(tv) = slots[si].state.terminal_value(SELFPLAY_LIMIT) {
                    let off_tv = if slots[si].state.stm == slots[si].offender_stm { tv } else { -tv };
                    slots[si].score_offender = Some(0.5 + 0.5 * f64::from(off_tv));
                    slots[si].term_reason = classify_terminal_reason(&slots[si].state, SELFPLAY_LIMIT);
                } else {
                    slots[si].want_full = rng.f64() < 0.25;
                }
            }
        }
    }

    let mut per_root_json = Vec::with_capacity(roots.len());
    let mut root_rescue_means = Vec::with_capacity(roots.len());
    let mut root_score_means = Vec::with_capacity(roots.len());
    let mut total_w = 0usize;
    let mut total_d = 0usize;
    let mut total_l = 0usize;
    for (ri, r) in roots.iter().enumerate() {
        let mut w = 0usize;
        let mut d = 0usize;
        let mut l = 0usize;
        let mut reps = Vec::new();
        for sl in slots.iter().filter(|s| s.root_idx == ri) {
            let sc = sl.score_offender.unwrap();
            if sc > 0.75 {
                w += 1;
            } else if sc < 0.25 {
                l += 1;
            } else {
                d += 1;
            }
            reps.push(json!({
                "rep_uci": sl.replacement_uci,
                "score": sc,
                "plies": sl.plies_played,
                "reason": sl.term_reason,
            }));
        }
        total_w += w;
        total_d += d;
        total_l += l;
        let n_r = (w + d + l) as f64;
        root_rescue_means.push((w + d) as f64 / n_r);
        root_score_means.push((w as f64 + 0.5 * d as f64) / n_r);
        per_root_json.push(json!({
            "id": r.id,
            "source": r.source,
            "forfeit_uci": r.forfeit_uci,
            "wins": w,
            "draws": d,
            "losses": l,
            "rollouts": reps,
        }));
    }
    let n_roots = roots.len() as f64;
    let rescue_mean = root_rescue_means.iter().sum::<f64>() / n_roots;
    let score_mean = root_score_means.iter().sum::<f64>() / n_roots;
    let cluster_se = |xs: &[f64], mean: f64| -> f64 {
        if xs.len() < 2 {
            return 0.0;
        }
        let var = xs.iter().map(|&x| (x - mean) * (x - mean)).sum::<f64>() / ((xs.len() - 1) as f64);
        (var / xs.len() as f64).sqrt()
    };
    let rescue_se = cluster_se(&root_rescue_means, rescue_mean);
    let score_se = cluster_se(&root_score_means, score_mean);

    Ok(json!({
        "mode": "divergence-rollout",
        "roots": roots.len(),
        "rollouts_per_root": rollouts_per_root,
        "total_rollouts": slots.len(),
        "wins": total_w,
        "draws": total_d,
        "losses": total_l,
        "rescue_non_loss_rate": (rescue_mean * 10000.0).round() / 10000.0,
        "rescue_se_clustered": (rescue_se * 10000.0).round() / 10000.0,
        "score_mean": (score_mean * 10000.0).round() / 10000.0,
        "score_se_clustered": (score_se * 10000.0).round() / 10000.0,
        "total_nn_evals": total_evals,
        "elapsed_sec": (started.elapsed().as_secs_f64() * 100.0).round() / 100.0,
        "per_root": per_root_json,
    }))
}

// =============================================================================
// Standard serial PUCT (wave=1, FPU=V(s), exact proof bounds, matched NN budget)
// =============================================================================

struct PuctNode {
    state: XiangqiState,
    is_terminal: bool,
    v_raw: f64,
    l: f64,
    u: f64,
    acts: Vec<usize>,
    logits: Vec<f64>,
    priors: Vec<f64>,
    visits: Vec<usize>,
    q_sum: Vec<f64>,
    l_child: Vec<f64>,
    u_child: Vec<f64>,
    children: Vec<Option<usize>>,
}

struct PuctTree {
    nodes: Vec<PuctNode>,
    nn_budget: usize,
    nn_used: usize,
    sims_used: usize,
    max_sims: usize,
    c_puct: f64,
    done: bool,
}

fn puct_admissible(node: &PuctNode) -> Vec<bool> {
    let k_len = node.acts.len();
    if k_len == 0 {
        return Vec::new();
    }
    if node.l >= node.u - BOUND_EPS {
        let mut adm: Vec<bool> = (0..k_len)
            .map(|k| node.l_child[k] >= node.u - BOUND_EPS)
            .collect();
        if !adm.iter().any(|&b| b) {
            let best_l = node.l_child.iter().copied().fold(f64::NEG_INFINITY, f64::max);
            for k in 0..k_len {
                adm[k] = node.l_child[k] >= best_l - BOUND_EPS;
            }
        }
        return adm;
    }
    let mut adm = vec![false; k_len];
    let mut any_not_lost = false;
    for k in 0..k_len {
        if node.u_child[k] >= node.l - BOUND_EPS {
            adm[k] = true;
            if node.u_child[k] > -1.0 + BOUND_EPS {
                any_not_lost = true;
            }
        }
    }
    if any_not_lost {
        for k in 0..k_len {
            if adm[k] && node.u_child[k] <= -1.0 + BOUND_EPS {
                adm[k] = false;
            }
        }
    }
    if !adm.iter().any(|&b| b) {
        let best_u = node.u_child.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        for k in 0..k_len {
            adm[k] = node.u_child[k] >= best_u - BOUND_EPS;
        }
    }
    adm
}

fn make_puct_node(st: XiangqiState, lp: &[f32], v_raw: f32) -> PuctNode {
    let acts = st.legal_actions(LADDER_LIMIT);
    let k_len = acts.len();
    let mut logits = Vec::with_capacity(k_len);
    let mut max_l = f64::NEG_INFINITY;
    for &a in &acts {
        let l = f64::from(lp[a]);
        if l > max_l {
            max_l = l;
        }
        logits.push(l);
    }
    let mut priors = Vec::with_capacity(k_len);
    let mut p_sum = 0.0;
    for &l in &logits {
        let e = (l - max_l).exp();
        priors.push(e);
        p_sum += e;
    }
    if p_sum > 0.0 {
        for p in &mut priors {
            *p /= p_sum;
        }
    } else if k_len > 0 {
        let inv = 1.0 / (k_len as f64);
        for p in &mut priors {
            *p = inv;
        }
    }
    PuctNode {
        state: st,
        is_terminal: false,
        v_raw: f64::from(v_raw),
        l: -1.0,
        u: 1.0,
        acts,
        logits,
        priors,
        visits: vec![0; k_len],
        q_sum: vec![0.0; k_len],
        l_child: vec![-1.0; k_len],
        u_child: vec![1.0; k_len],
        children: vec![None; k_len],
    }
}

fn puct_backup(tree: &mut PuctTree, path: &[(usize, usize)], mut leaf_v: f64) {
    for &(ni, edge_k) in path.iter().rev() {
        leaf_v = -leaf_v;
        let child_idx = tree.nodes[ni].children[edge_k].unwrap();
        let (cl, cu) = (tree.nodes[child_idx].l, tree.nodes[child_idx].u);
        let nd = &mut tree.nodes[ni];
        nd.visits[edge_k] += 1;
        nd.q_sum[edge_k] += leaf_v;
        nd.l_child[edge_k] = -cu;
        nd.u_child[edge_k] = -cl;
        nd.l = nd.l_child.iter().copied().fold(-1.0_f64, f64::max);
        nd.u = nd.u_child.iter().copied().fold(-1.0_f64, f64::max);
    }
    if tree.nodes[0].l >= tree.nodes[0].u - BOUND_EPS {
        tree.done = true;
    }
}

fn puct_select_edge(nd: &PuctNode, c_puct: f64) -> usize {
    let adm = puct_admissible(nd);
    let total_n: usize = nd.visits.iter().sum();
    let sqrt_n = (total_n.max(1) as f64).sqrt();
    let mut best_k = 0usize;
    let mut best_score = f64::NEG_INFINITY;
    let mut found = false;
    for k in 0..nd.acts.len() {
        if !adm[k] {
            continue;
        }
        let nk = nd.visits[k];
        let q = if nk > 0 {
            (nd.q_sum[k] / (nk as f64)).clamp(nd.l_child[k], nd.u_child[k])
        } else {
            nd.v_raw.clamp(nd.l_child[k], nd.u_child[k])
        };
        let sc = q + c_puct * nd.priors[k] * sqrt_n / ((1 + nk) as f64);
        let better = if !found {
            true
        } else if (sc - best_score).abs() > 1e-12 {
            sc > best_score
        } else if (nd.priors[k] - nd.priors[best_k]).abs() > 1e-12 {
            nd.priors[k] > nd.priors[best_k]
        } else {
            nd.acts[k] < nd.acts[best_k]
        };
        if better {
            found = true;
            best_score = sc;
            best_k = k;
        }
    }
    best_k
}

fn puct_best_action(tree: &PuctTree) -> usize {
    let root = &tree.nodes[0];
    let adm = puct_admissible(root);
    if root.l >= root.u - BOUND_EPS {
        let mut best_k = 0usize;
        let mut best_l = f64::NEG_INFINITY;
        let mut found = false;
        for k in 0..root.acts.len() {
            if adm[k] && (!found || root.logits[k] > best_l) {
                found = true;
                best_l = root.logits[k];
                best_k = k;
            }
        }
        return root.acts[best_k];
    }
    let mut best_k = 0usize;
    let mut found = false;
    for k in 0..root.acts.len() {
        if !adm[k] {
            continue;
        }
        let better = if !found {
            true
        } else if root.visits[k] != root.visits[best_k] {
            root.visits[k] > root.visits[best_k]
        } else if (root.priors[k] - root.priors[best_k]).abs() > 1e-12 {
            root.priors[k] > root.priors[best_k]
        } else {
            root.acts[k] < root.acts[best_k]
        };
        if better {
            found = true;
            best_k = k;
        }
    }
    root.acts[best_k]
}

fn run_puct_batch(
    infer: &mut dyn Inference,
    states: &[XiangqiState],
    nn_budgets: &[usize],
    c_puct: f64,
) -> Result<(Vec<usize>, Vec<usize>, Vec<usize>, f64)> {
    let started = Instant::now();
    let n = states.len();
    let mut root_tokens = vec![0u8; n * N_CELLS];
    let mut root_legal = vec![0u8; n * N_ACTIONS];
    for (i, st) in states.iter().enumerate() {
        st.encode_tokens_into(&mut root_tokens[i * N_CELLS..(i + 1) * N_CELLS]);
        st.legal_mask_into(LADDER_LIMIT, &mut root_legal[i * N_ACTIONS..(i + 1) * N_ACTIONS]);
    }
    let (root_lp, root_v) = eval_chunked(infer, n, &root_tokens, &root_legal, 1.0)?;
    let mut trees: Vec<PuctTree> = (0..n)
        .map(|i| {
            let b = nn_budgets[i].max(1);
            let nd = make_puct_node(
                states[i].clone(),
                &root_lp[i * N_ACTIONS..(i + 1) * N_ACTIONS],
                root_v[i],
            );
            let done = b <= 1 || nd.acts.len() <= 1;
            PuctTree {
                nodes: vec![nd],
                nn_budget: b,
                nn_used: 1,
                sims_used: 1,
                max_sims: b.saturating_mul(4).max(16),
                c_puct,
                done,
            }
        })
        .collect();

    loop {
        let mut pending: Vec<(usize, Vec<(usize, usize)>, XiangqiState)> = Vec::new();
        for (ti, tree) in trees.iter_mut().enumerate() {
            while !tree.done && tree.nn_used < tree.nn_budget && tree.sims_used < tree.max_sims {
                let mut cur = 0usize;
                let mut path: Vec<(usize, usize)> = Vec::new();
                let mut hit_leaf: Option<XiangqiState> = None;
                let mut hit_term: Option<f64> = None;
                loop {
                    if tree.nodes[cur].is_terminal {
                        hit_term = Some(tree.nodes[cur].v_raw);
                        break;
                    }
                    let k = puct_select_edge(&tree.nodes[cur], tree.c_puct);
                    path.push((cur, k));
                    if let Some(c_idx) = tree.nodes[cur].children[k] {
                        cur = c_idx;
                    } else {
                        let act = tree.nodes[cur].acts[k];
                        let child_st = tree.nodes[cur].state.step_clone(act);
                        if let Some(tv) = child_st.terminal_value(LADDER_LIMIT) {
                            let c_idx = tree.nodes.len();
                            tree.nodes.push(PuctNode {
                                state: child_st,
                                is_terminal: true,
                                v_raw: f64::from(tv),
                                l: f64::from(tv),
                                u: f64::from(tv),
                                acts: Vec::new(),
                                logits: Vec::new(),
                                priors: Vec::new(),
                                visits: Vec::new(),
                                q_sum: Vec::new(),
                                l_child: Vec::new(),
                                u_child: Vec::new(),
                                children: Vec::new(),
                            });
                            tree.nodes[cur].children[k] = Some(c_idx);
                            hit_term = Some(f64::from(tv));
                        } else {
                            hit_leaf = Some(child_st);
                        }
                        break;
                    }
                }
                tree.sims_used += 1;
                if let Some(tv) = hit_term {
                    puct_backup(tree, &path, tv);
                } else if let Some(leaf_st) = hit_leaf {
                    pending.push((ti, path, leaf_st));
                    break;
                }
            }
        }
        if pending.is_empty() {
            break;
        }
        let m = pending.len();
        let mut l_tok = vec![0u8; m * N_CELLS];
        let mut l_leg = vec![0u8; m * N_ACTIONS];
        for (idx, (_, _, st)) in pending.iter().enumerate() {
            st.encode_tokens_into(&mut l_tok[idx * N_CELLS..(idx + 1) * N_CELLS]);
            st.legal_mask_into(LADDER_LIMIT, &mut l_leg[idx * N_ACTIONS..(idx + 1) * N_ACTIONS]);
        }
        let (llp, lv) = eval_chunked(infer, m, &l_tok, &l_leg, 1.0)?;
        for (idx, (ti, path, leaf_st)) in pending.into_iter().enumerate() {
            let tree = &mut trees[ti];
            let &(parent_idx, edge_k) = path.last().unwrap();
            let c_idx = tree.nodes.len();
            let nd = make_puct_node(leaf_st, &llp[idx * N_ACTIONS..(idx + 1) * N_ACTIONS], lv[idx]);
            tree.nodes.push(nd);
            tree.nodes[parent_idx].children[edge_k] = Some(c_idx);
            tree.nn_used += 1;
            puct_backup(tree, &path, f64::from(lv[idx]));
        }
    }

    let elapsed = started.elapsed().as_secs_f64();
    let actions = trees.iter().map(puct_best_action).collect();
    let nn_used = trees.iter().map(|t| t.nn_used).collect();
    let sims_used = trees.iter().map(|t| t.sims_used).collect();
    Ok((actions, nn_used, sims_used, elapsed))
}

fn run_gumbel_cold_arm(
    infer: &mut dyn Inference,
    states: &[XiangqiState],
    budget: usize,
    max_considered: usize,
    wave: usize,
    c_visit: f64,
) -> Result<(Vec<usize>, Vec<usize>, f64)> {
    let started = Instant::now();
    let n = states.len();
    let mut root_tokens = vec![0u8; n * N_CELLS];
    let mut root_legal = vec![0u8; n * N_ACTIONS];
    for (i, st) in states.iter().enumerate() {
        st.encode_tokens_into(&mut root_tokens[i * N_CELLS..(i + 1) * N_CELLS]);
        st.legal_mask_into(LADDER_LIMIT, &mut root_legal[i * N_ACTIONS..(i + 1) * N_ACTIONS]);
    }
    let (root_lp, root_v) = eval_chunked(infer, n, &root_tokens, &root_legal, 1.0)?;
    let root_inits: Vec<RootInit<'_>> = states
        .iter()
        .enumerate()
        .map(|(i, st)| RootInit::Cold {
            state: GameState::Xiangqi(Box::new(st.clone())),
            logits: &root_lp[i * N_ACTIONS..(i + 1) * N_ACTIONS],
            v_raw: root_v[i],
        })
        .collect();
    let opts = SearchOptions {
        reuse_budget_mode: ReuseBudgetMode::NewEvals,
        max_leaves_per_wave: wave,
        smart_pruning_factor: 0.0,
    };
    let mut forest = RustGumbelForest::new_with_subtrees_opts(
        GameKind::Xiangqi,
        root_inits,
        LADDER_LIMIT,
        0.0,
        budget,
        max_considered,
        c_visit,
        1.0,
        false,
        true,
        false,
        0,
        opts,
    );
    let mut leaf_tokens = Vec::new();
    let mut leaf_legal = Vec::new();
    while let Some(m) = forest.next_pending_into(&mut leaf_tokens, &mut leaf_legal) {
        let (llp, lv) = eval_chunked(infer, m, &leaf_tokens, &leaf_legal, 1.0)?;
        forest.apply_evals(&llp, &lv);
    }
    let (actions, _, _, _) = forest.finish();
    let nn_used: Vec<usize> = (0..n).map(|i| forest.tree_nn_evals_used(i)).collect();
    Ok((actions, nn_used, started.elapsed().as_secs_f64()))
}

fn run_cold_roots(
    infer: &mut dyn Inference,
    roots_path: &Path,
    budgets: &[usize],
) -> Result<serde_json::Value> {
    let raw = fs::read_to_string(roots_path)
        .with_context(|| format!("failed reading {}", roots_path.display()))?;
    let roots: Vec<ColdRoot> = serde_json::from_str(&raw)?;
    ensure!(!roots.is_empty(), "cold roots JSON is empty");

    let mut states = Vec::with_capacity(roots.len());
    for r in &roots {
        states.push(replay_uci(&r.moves, LADDER_LIMIT)?);
    }

    // Compute raw policy ranking and raw value once per root (tau=1.0).
    let n = states.len();
    let mut root_tokens = vec![0u8; n * N_CELLS];
    let mut root_legal = vec![0u8; n * N_ACTIONS];
    for (i, st) in states.iter().enumerate() {
        st.encode_tokens_into(&mut root_tokens[i * N_CELLS..(i + 1) * N_CELLS]);
        st.legal_mask_into(LADDER_LIMIT, &mut root_legal[i * N_ACTIONS..(i + 1) * N_ACTIONS]);
    }
    let (root_lp, root_v) = eval_chunked(infer, n, &root_tokens, &root_legal, 1.0)?;

    let mut root_meta = Vec::with_capacity(n);
    for (i, st) in states.iter().enumerate() {
        let lp = &root_lp[i * N_ACTIONS..(i + 1) * N_ACTIONS];
        let mut ranked: Vec<(f32, usize)> = st
            .legal_actions(LADDER_LIMIT)
            .into_iter()
            .map(|a| (lp[a], a))
            .collect();
        ranked.sort_by(|a, b| b.0.total_cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
        let ranked_ucis: Vec<String> = ranked
            .iter()
            .map(|&(_, a)| st.action_to_uci(a).unwrap_or_else(|_| format!("{a}")))
            .collect();
        root_meta.push(json!({
            "id": roots[i].id,
            "ply": st.ply,
            "n_legal": ranked.len(),
            "root_v_raw": (f64::from(root_v[i]) * 10000.0).round() / 10000.0,
            "raw_policy_ranked_ucis": ranked_ucis,
            "moves": roots[i].moves,
        }));
    }

    let mut budget_results = Vec::new();
    for &budget in budgets {
        let mut arms_out = Vec::new();
        let gumbel_specs: &[(&str, usize, usize, f64)] = &[
            ("gumbel_k16_w32_c50", 16, 32, 50.0),
            ("gumbel_k32_w32_c50", 32, 32, 50.0),
            ("gumbel_k16_w1_c50", 16, 1, 50.0),
            ("gumbel_k16_w1_c20", 16, 1, 20.0),
        ];
        let mut serial_nn_budgets: Vec<usize> = vec![budget; n];
        for &(name, k, wave, c_visit) in gumbel_specs {
            let (acts, nn_used, secs) =
                run_gumbel_cold_arm(infer, &states, budget, k, wave, c_visit)?;
            if name == "gumbel_k16_w1_c50" {
                serial_nn_budgets = nn_used.clone();
            }
            let ucis: Vec<String> = states
                .iter()
                .zip(&acts)
                .map(|(st, &a)| st.action_to_uci(a).unwrap_or_else(|_| format!("{a}")))
                .collect();
            let nn_sum: usize = nn_used.iter().sum();
            eprintln!(
                "[cold-roots] budget={budget:>4} arm={name:<20} nn_avg={:.1} elapsed={:.2}s",
                nn_sum as f64 / n as f64,
                secs
            );
            arms_out.push(json!({
                "arm": name,
                "chosen_ucis": ucis,
                "nn_used": nn_used,
                "nn_total": nn_sum,
                "elapsed_sec": (secs * 100.0).round() / 100.0,
            }));
        }
        // Standard PUCT matched to exact per-root NN eval budget of serial Gumbel (gumbel_k16_w1_c50).
        let (puct_acts, puct_nn, puct_sims, puct_secs) =
            run_puct_batch(infer, &states, &serial_nn_budgets, 1.5)?;
        let puct_ucis: Vec<String> = states
            .iter()
            .zip(&puct_acts)
            .map(|(st, &a)| st.action_to_uci(a).unwrap_or_else(|_| format!("{a}")))
            .collect();
        let puct_nn_sum: usize = puct_nn.iter().sum();
        eprintln!(
            "[cold-roots] budget={budget:>4} arm={:<20} nn_avg={:.1} elapsed={:.2}s",
            "puct_c15_w1_fpu_v",
            puct_nn_sum as f64 / n as f64,
            puct_secs
        );
        arms_out.push(json!({
            "arm": "puct_c15_w1_fpu_v",
            "chosen_ucis": puct_ucis,
            "nn_used": puct_nn,
            "sims_used": puct_sims,
            "nn_total": puct_nn_sum,
            "elapsed_sec": (puct_secs * 100.0).round() / 100.0,
        }));
        budget_results.push(json!({
            "budget": budget,
            "arms": arms_out,
        }));
    }

    Ok(json!({
        "mode": "cold-roots",
        "n_roots": n,
        "roots": root_meta,
        "budgets": budget_results,
    }))
}

fn main() -> Result<()> {
    let mut it = env::args().skip(1);
    let mode = it.next().ok_or_else(|| {
        anyhow!("Usage: bench_search_scaling <divergence-rollout|cold-roots> --weights <PATH> --roots-json <PATH> [--device 0] [--cpu] ...")
    })?;
    let mut weights: Option<PathBuf> = None;
    let mut roots_json: Option<PathBuf> = None;
    let mut out_path: Option<PathBuf> = None;
    let mut device = 0usize;
    let mut cpu = false;
    let mut rollouts_per_root = 4usize;
    let mut full_evals = 97usize;
    let mut seed = 42u64;
    let mut budgets = vec![129usize, 1025usize];

    while let Some(arg) = it.next() {
        match arg.as_str() {
            "--weights" => weights = Some(PathBuf::from(it.next().context("--weights value")?)),
            "--roots-json" => roots_json = Some(PathBuf::from(it.next().context("--roots-json value")?)),
            "--out" => out_path = Some(PathBuf::from(it.next().context("--out value")?)),
            "--device" => device = it.next().context("--device value")?.parse()?,
            "--cpu" => cpu = true,
            "--rollouts-per-root" => rollouts_per_root = it.next().context("--rollouts-per-root")?.parse()?,
            "--full-evals" => full_evals = it.next().context("--full-evals")?.parse()?,
            "--seed" => seed = it.next().context("--seed")?.parse()?,
            "--budgets" => {
                budgets = it
                    .next()
                    .context("--budgets value")?
                    .split(',')
                    .filter(|s| !s.trim().is_empty())
                    .map(|s| s.trim().parse::<usize>())
                    .collect::<std::result::Result<Vec<_>, _>>()?;
            }
            other => bail!("unknown argument: {other}"),
        }
    }
    let weights = weights.context("--weights is required")?;
    let roots_json = roots_json.context("--roots-json is required")?;
    let mut infer: Box<dyn Inference> = if cpu {
        reference(&weights, Precision::Float32)?
    } else {
        open(Backend::Cuda, device, &weights)?
    };
    let report = match mode.as_str() {
        "divergence-rollout" => {
            run_divergence_rollout(&mut *infer, &roots_json, rollouts_per_root, full_evals, seed)?
        }
        "cold-roots" => run_cold_roots(&mut *infer, &roots_json, &budgets)?,
        other => bail!("unknown mode {other:?}; expected divergence-rollout or cold-roots"),
    };
    let text = serde_json::to_string_pretty(&report)?;
    if let Some(p) = out_path {
        fs::write(&p, &text)?;
    } else {
        println!("{text}");
    }
    Ok(())
}
