use std::collections::HashMap;
use rayon::prelude::*;

use crate::fe_search::{GameKind, GameState};

const BOUND_EPS: f64 = 1e-6;

#[inline]
fn node_backup_value(node: &GNode, use_pb: bool) -> f64 {
    let raw_mean = node.node_v_sum / (node.node_n.max(1) as f64);
    if use_pb {
        if node.l >= node.u - BOUND_EPS {
            0.5 * (node.l + node.u)
        } else {
            raw_mean.clamp(node.l, node.u)
        }
    } else {
        raw_mean
    }
}

#[inline(always)]
fn hash_mix(mut h: u64, x: u64) -> u64 {
    h ^= x.wrapping_mul(0x9e37_79b9_7f4a_7c15);
    h = h.rotate_left(27).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    h ^ (h >> 31)
}

fn state_hash(st: &GameState) -> u64 {
    match st {
        GameState::Othello8(s) => {
            let h = hash_mix(0x1111_2222_3333_4444u64, s.me);
            hash_mix(h, s.opp)
        }
        GameState::Gomoku15(s) => {
            let mut h = hash_mix(0x2222_3333_4444_5555u64, ((s.rule as u64) << 8) | (s.to_move as u64));
            let mut i = 0usize;
            while i < s.stones.len() {
                let mut word = 0u64;
                let end = (i + 8).min(s.stones.len());
                for j in i..end {
                    word |= (s.stones[j] as u64) << ((j - i) * 8);
                }
                h = hash_mix(h, word);
                i += 8;
            }
            h
        }
        GameState::Go9(s) => {
            let mut h = hash_mix(0x3333_4444_5555_6666u64, s.me as u64);
            h = hash_mix(h, (s.me >> 64) as u64);
            h = hash_mix(h, s.opp as u64);
            h = hash_mix(h, (s.opp >> 64) as u64);
            let flags = (s.is_black as u64) | ((s.consec_passes as u64) << 1);
            hash_mix(h, flags)
        }
        GameState::Xiangqi(s) => {
            let h = hash_mix(0x4444_5555_6666_7777u64, s.key);
            hash_mix(h, ((s.rule60 as u64) << 16) | (s.ply as u64))
        }
    }
}

fn states_dag_equiv(a: &GameState, b: &GameState, a_acts: &[usize], b_acts: &[usize]) -> bool {
    match (a, b) {
        (GameState::Othello8(x), GameState::Othello8(y)) => x.me == y.me && x.opp == y.opp,
        (GameState::Gomoku15(x), GameState::Gomoku15(y)) => {
            x.rule == y.rule && x.to_move == y.to_move && x.stones == y.stones
        }
        (GameState::Go9(x), GameState::Go9(y)) => {
            x.me == y.me
                && x.opp == y.opp
                && x.is_black == y.is_black
                && x.consec_passes == y.consec_passes
                && a_acts == b_acts
        }
        _ => false,
    }
}

#[derive(Clone)]
struct GNode {
    state: GameState,
    is_terminal: bool,
    v_raw: f64,
    node_v_sum: f64,
    node_n: usize,
    l: f64,
    u: f64,
    acts: Vec<usize>,
    logits: Vec<f64>,
    pi_prior: Vec<f64>,
    q_sum: Vec<f64>,
    visits: Vec<usize>,
    l_child: Vec<f64>,
    u_child: Vec<f64>,
    children: Vec<Option<usize>>,
}

struct GumbelTree {
    nodes: Vec<GNode>,
    gumbels: Vec<f64>,
    active_edges: Vec<usize>,
    phase_target: usize,
    phases_left: usize,
    sims_used: usize,
    nn_evals_used: usize,
    max_considered: usize,
    c_visit: f64,
    c_scale: f64,
    n_evals_per_root: usize,
    use_proof_bounds: bool,
    use_dag: bool,
    tt: HashMap<u64, Vec<usize>>,
    dag_hits: usize,
}

#[derive(Clone)]
struct GumbelPending {
    tree_idx: usize,
    path: Vec<(usize, usize)>,
    state: GameState,
}

fn splitmix64(x: &mut u64) -> u64 {
    *x = x.wrapping_add(0x9e37_79b9_7f4a_7c15);
    let mut z = *x;
    z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    z ^ (z >> 31)
}

fn sample_gumbel(rng_state: &mut u64) -> f64 {
    let r = splitmix64(rng_state);
    // Strict open interval (0, 1) to avoid ln(0)
    let u = (((r >> 11) as f64) + 0.5) / ((1u64 << 53) as f64);
    -(-u.ln()).ln()
}

fn softmax_slice(logits: &[f64]) -> Vec<f64> {
    if logits.is_empty() {
        return Vec::new();
    }
    let m = logits.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let mut out = Vec::with_capacity(logits.len());
    let mut s = 0.0;
    for &x in logits {
        let w = (x - m).exp();
        out.push(w);
        s += w;
    }
    let inv = if s > 0.0 { 1.0 / s } else { 1.0 };
    for v in &mut out {
        *v *= inv;
    }
    out
}

fn admissible_gumbel_edges(node: &GNode) -> Vec<bool> {
    let k_len = node.acts.len();
    if k_len == 0 {
        return Vec::new();
    }
    if node.l >= node.u - BOUND_EPS {
        let mut adm: Vec<bool> = (0..k_len)
            .map(|k| node.l_child[k] >= node.u - BOUND_EPS)
            .collect();
        if !adm.iter().any(|&b| b) {
            let best_l = node
                .l_child
                .iter()
                .copied()
                .fold(f64::NEG_INFINITY, f64::max);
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
        let best_u = node
            .u_child
            .iter()
            .copied()
            .fold(f64::NEG_INFINITY, f64::max);
        for k in 0..k_len {
            adm[k] = node.u_child[k] >= best_u - BOUND_EPS;
        }
    }
    adm
}

fn compute_v_mix_and_completed(
    node: &GNode,
    c_visit: f64,
    c_scale: f64,
    use_proof_bounds: bool,
) -> (f64, Vec<f64>, Vec<f64>) {
    let k_len = node.acts.len();
    if k_len == 0 {
        let v_out = if use_proof_bounds {
            node.v_raw.clamp(node.l, node.u)
        } else {
            node.v_raw
        };
        return (v_out, Vec::new(), Vec::new());
    }

    if use_proof_bounds && node.l >= node.u - BOUND_EPS {
        let adm = admissible_gumbel_edges(node);
        let mut imp_logits = vec![-1e9f64; k_len];
        for k in 0..k_len {
            if adm[k] {
                imp_logits[k] = node.logits[k];
            }
        }
        let mut pi_imp = softmax_slice(&imp_logits);
        let mut p_sum = 0.0;
        for k in 0..k_len {
            if !adm[k] {
                pi_imp[k] = 0.0;
            } else {
                p_sum += pi_imp[k];
            }
        }
        if p_sum > 0.0 {
            for k in 0..k_len {
                if adm[k] {
                    pi_imp[k] /= p_sum;
                }
            }
        } else {
            let n_adm = adm.iter().filter(|&&b| b).count().max(1);
            let inv = 1.0 / (n_adm as f64);
            for k in 0..k_len {
                pi_imp[k] = if adm[k] { inv } else { 0.0 };
            }
        }
        let sq = vec![0.0; k_len];
        return (node.l, pi_imp, sq);
    }

    let sum_n: usize = node.visits.iter().sum();
    let max_n: usize = node.visits.iter().copied().max().unwrap_or(0);
    let mut sum_pi_q = 0.0;
    let mut sum_pi_visited = 0.0;
    for k in 0..k_len {
        let nk = node.visits[k];
        if nk > 0 {
            let mut qk = node.q_sum[k] / (nk as f64);
            if use_proof_bounds {
                qk = qk.clamp(node.l_child[k], node.u_child[k]);
            }
            sum_pi_q += node.pi_prior[k] * qk;
            sum_pi_visited += node.pi_prior[k];
        }
    }
    let mut v_mix = if sum_n > 0 && sum_pi_visited > 1e-12 {
        let v_visited = sum_pi_q / sum_pi_visited;
        (node.v_raw + (sum_n as f64) * v_visited) / ((1 + sum_n) as f64)
    } else {
        node.v_raw
    };
    if use_proof_bounds {
        v_mix = v_mix.clamp(node.l, node.u);
    }

    let adm = if use_proof_bounds {
        Some(admissible_gumbel_edges(node))
    } else {
        None
    };

    let scale = (c_visit + (max_n as f64)) * c_scale;
    let mut sigma_q = Vec::with_capacity(k_len);
    let mut imp_logits = Vec::with_capacity(k_len);
    for k in 0..k_len {
        let nk = node.visits[k];
        let qk = if nk > 0 {
            let qv = node.q_sum[k] / (nk as f64);
            if use_proof_bounds {
                qv.clamp(node.l_child[k], node.u_child[k])
            } else {
                qv
            }
        } else if use_proof_bounds {
            v_mix.clamp(node.l_child[k], node.u_child[k])
        } else {
            v_mix
        };
        // Scale zero-sum Q in [-1, 1] -> [0, 1] per Danihelka et al. (2022)
        let sq = scale * (0.5 * (qk + 1.0));
        sigma_q.push(sq);
        let ok = adm.as_ref().map_or(true, |a| a[k]);
        imp_logits.push(if ok { node.logits[k] + sq } else { -1e9 });
    }
    let mut pi_imp = softmax_slice(&imp_logits);
    if let Some(adm_v) = adm {
        let mut s = 0.0;
        for k in 0..k_len {
            if !adm_v[k] {
                pi_imp[k] = 0.0;
            } else {
                s += pi_imp[k];
            }
        }
        if s > 0.0 {
            for k in 0..k_len {
                if adm_v[k] {
                    pi_imp[k] /= s;
                }
            }
        } else {
            let n_adm = adm_v.iter().filter(|&&b| b).count().max(1);
            let inv = 1.0 / (n_adm as f64);
            for k in 0..k_len {
                pi_imp[k] = if adm_v[k] { inv } else { 0.0 };
            }
        }
    }
    (v_mix, pi_imp, sigma_q)
}

fn select_non_root_edge(
    node: &GNode,
    c_visit: f64,
    c_scale: f64,
    use_proof_bounds: bool,
) -> usize {
    let (_, pi_imp, _) = compute_v_mix_and_completed(node, c_visit, c_scale, use_proof_bounds);
    let sum_n: usize = node.visits.iter().sum();
    let denom = (1 + sum_n) as f64;
    let adm = if use_proof_bounds {
        Some(admissible_gumbel_edges(node))
    } else {
        None
    };

    let mut best_k = 0usize;
    let mut best_sc = f64::NEG_INFINITY;
    let mut found_unsolved = false;

    for k in 0..node.acts.len() {
        let is_adm = adm.as_ref().map_or(true, |a| a[k]);
        if !is_adm {
            continue;
        }
        let solved = use_proof_bounds && node.l_child[k] >= node.u_child[k] - BOUND_EPS;
        if solved {
            continue;
        }
        let sc = pi_imp[k] - (node.visits[k] as f64) / denom;
        if !found_unsolved || sc > best_sc {
            best_sc = sc;
            best_k = k;
            found_unsolved = true;
        }
    }
    if found_unsolved {
        return best_k;
    }

    // Fallback: all admissible edges are already solved, pick best admissible edge
    for k in 0..node.acts.len() {
        let is_adm = adm.as_ref().map_or(true, |a| a[k]);
        if !is_adm {
            continue;
        }
        let sc = pi_imp[k] - (node.visits[k] as f64) / denom;
        if sc > best_sc {
            best_sc = sc;
            best_k = k;
        }
    }
    best_k
}

fn backup_path(nodes: &mut [GNode], path: &[(usize, usize)], leaf_val: f64) {
    // leaf_val is from leaf child's own turn-to-move perspective; immediate parent receives -leaf_val
    let mut val = -leaf_val;
    for &(node_idx, edge_idx) in path.iter().rev() {
        let nd = &mut nodes[node_idx];
        nd.q_sum[edge_idx] += val;
        nd.visits[edge_idx] += 1;
        nd.node_v_sum += val;
        nd.node_n += 1;
        val = -val;
    }
}

fn backup_bounds_path(nodes: &mut [GNode], path: &[(usize, usize)], child_l: f64, child_u: f64) {
    let mut lo_edge = (-child_u).clamp(-1.0, 1.0);
    let mut hi_edge = (-child_l).clamp(-1.0, 1.0);
    for &(node_idx, edge_idx) in path.iter().rev() {
        let nd = &mut nodes[node_idx];
        nd.l_child[edge_idx] = nd.l_child[edge_idx].max(lo_edge);
        nd.u_child[edge_idx] = nd.u_child[edge_idx].min(hi_edge);
        let best_l = nd
            .l_child
            .iter()
            .copied()
            .fold(f64::NEG_INFINITY, f64::max)
            .clamp(-1.0, 1.0);
        let best_u = nd
            .u_child
            .iter()
            .copied()
            .fold(f64::NEG_INFINITY, f64::max)
            .clamp(-1.0, 1.0);
        nd.l = nd.l.max(best_l);
        nd.u = nd.u.min(best_u);
        lo_edge = (-nd.u).clamp(-1.0, 1.0);
        hi_edge = (-nd.l).clamp(-1.0, 1.0);
    }
}

fn init_halving_schedule(tree: &mut GumbelTree) {
    let root = &tree.nodes[0];
    let k_len = root.acts.len();
    let sim_budget = tree.n_evals_per_root.saturating_sub(1);
    if sim_budget == 0 || k_len <= 1 {
        tree.active_edges.clear();
        tree.phase_target = 0;
        tree.phases_left = 0;
        return;
    }
    let cap_m = k_len
        .min(tree.max_considered)
        .min(((sim_budget + 1) / 2).max(2))
        .min(k_len);
    let mut ranked: Vec<(f64, usize)> = (0..k_len)
        .map(|k| (tree.gumbels[k] + root.logits[k], k))
        .collect();
    ranked.sort_by(|a, b| b.0.total_cmp(&a.0));
    ranked.truncate(cap_m);
    tree.active_edges = ranked.into_iter().map(|(_, k)| k).collect();

    let mut p = 0usize;
    let mut m = tree.active_edges.len();
    while m > 1 {
        p += 1;
        m = (m + 1) / 2;
    }
    tree.phases_left = p.max(1);
    let per = (sim_budget / (tree.phases_left * tree.active_edges.len())).max(1);
    tree.phase_target = per;
}

fn prune_and_refill_active(tree: &mut GumbelTree) {
    if !tree.use_proof_bounds {
        return;
    }
    let root = &tree.nodes[0];
    let used = if tree.use_dag {
        tree.nn_evals_used
    } else {
        tree.sims_used
    };
    if root.acts.len() <= 1
        || tree.phases_left == 0
        || root.l >= root.u - BOUND_EPS
        || used >= tree.n_evals_per_root
    {
        tree.active_edges.clear();
        return;
    }
    let orig_len = tree.active_edges.len();
    if orig_len == 0 {
        return;
    }
    let adm = admissible_gumbel_edges(root);
    tree.active_edges
        .retain(|&k| adm[k] && root.l_child[k] < root.u_child[k] - BOUND_EPS);

    if tree.active_edges.len() < orig_len {
        let mut in_active = vec![false; root.acts.len()];
        for &k in &tree.active_edges {
            in_active[k] = true;
        }
        let mut cands: Vec<(u8, f64, usize)> = (0..root.acts.len())
            .filter(|&k| !in_active[k] && adm[k] && root.l_child[k] < root.u_child[k] - BOUND_EPS)
            .map(|k| {
                // Prefer fresh unvisited admissible actions first, then highest Gumbel + logit
                let fresh = if root.visits[k] == 0 { 0u8 } else { 1u8 };
                (fresh, tree.gumbels[k] + root.logits[k], k)
            })
            .collect();
        cands.sort_by(|a, b| a.0.cmp(&b.0).then_with(|| b.1.total_cmp(&a.1)));
        let need = orig_len - tree.active_edges.len();
        for (_, _, k) in cands.into_iter().take(need) {
            tree.active_edges.push(k);
        }
        if !tree.active_edges.is_empty() {
            let min_v = tree
                .active_edges
                .iter()
                .map(|&k| root.visits[k])
                .min()
                .unwrap_or(0);
            tree.phase_target = tree.phase_target.max(min_v + 1);
        }
    }
}

fn advance_phase_if_needed(tree: &mut GumbelTree) {
    prune_and_refill_active(tree);
    if tree.active_edges.is_empty() {
        return;
    }
    let root = &tree.nodes[0];
    let all_done = tree
        .active_edges
        .iter()
        .all(|&k| root.visits[k] >= tree.phase_target);
    if !all_done {
        return;
    }
    let used = if tree.use_dag {
        tree.nn_evals_used
    } else {
        tree.sims_used
    };
    if used >= tree.n_evals_per_root || (tree.use_dag && tree.sims_used >= tree.n_evals_per_root * 3) {
        return;
    }
    let rem_budget = tree.n_evals_per_root - used;
    if tree.active_edges.len() > 1 {
        let max_n = root.visits.iter().copied().max().unwrap_or(0);
        let scale = (tree.c_visit + (max_n as f64)) * tree.c_scale;
        let mut scored: Vec<(f64, usize)> = tree
            .active_edges
            .iter()
            .map(|&k| {
                let nk = root.visits[k];
                let qk = if nk > 0 {
                    let qv = root.q_sum[k] / (nk as f64);
                    if tree.use_proof_bounds {
                        qv.clamp(root.l_child[k], root.u_child[k])
                    } else {
                        qv
                    }
                } else if tree.use_proof_bounds {
                    root.v_raw.clamp(root.l_child[k], root.u_child[k])
                } else {
                    root.v_raw
                };
                let sq = scale * (0.5 * (qk + 1.0));
                (tree.gumbels[k] + root.logits[k] + sq, k)
            })
            .collect();
        scored.sort_by(|a, b| b.0.total_cmp(&a.0));
        let keep = (scored.len() / 2).max(1);
        scored.truncate(keep);
        tree.active_edges = scored.into_iter().map(|(_, k)| k).collect();
    }
    if tree.phases_left > 1 {
        tree.phases_left -= 1;
    }
    let m_act = tree.active_edges.len().max(1);
    let min_v = tree
        .active_edges
        .iter()
        .map(|&k| root.visits[k])
        .min()
        .unwrap_or(0);
    let add_per = (rem_budget / (tree.phases_left.max(1) * m_act)).max(1);
    tree.phase_target = min_v + add_per;
}

pub struct RustGumbelForest {
    pub kind: GameKind,
    pub max_moves: u16,
    pub komi: f64,
    pub n_evals_per_root: usize,
    trees: Vec<GumbelTree>,
    pending: Vec<GumbelPending>,
    pub total_evals: usize,
    wave_iters: usize,
    max_iters: usize,
}

impl RustGumbelForest {
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        kind: GameKind,
        roots: Vec<GameState>,
        logits_root: &[f32],
        v_root: &[f32],
        max_moves: u16,
        komi: f64,
        n_evals_per_root: usize,
        max_considered_actions: usize,
        c_visit: f64,
        c_scale: f64,
        add_gumbel: bool,
        use_proof_bounds: bool,
        use_dag: bool,
        seed: u64,
    ) -> Self {
        let n_trees = roots.len();
        let n_acts = kind.n_actions();
        let mut trees = Vec::with_capacity(n_trees);
        for (i, st) in roots.into_iter().enumerate() {
            let acts = st.legal_actions(max_moves);
            let l_slice = &logits_root[i * n_acts..(i + 1) * n_acts];
            let logits: Vec<f64> = acts.iter().map(|&a| l_slice[a] as f64).collect();
            let pi_prior = softmax_slice(&logits);
            let n_a = acts.len();
            let mut rng_state =
                seed ^ ((i as u64).wrapping_add(1).wrapping_mul(0x9e37_79b9_7f4a_7c15));
            let gumbels: Vec<f64> = if add_gumbel {
                (0..n_a).map(|_| sample_gumbel(&mut rng_state)).collect()
            } else {
                vec![0.0; n_a]
            };
            let term_opt = st.terminal_value(max_moves, komi);
            let root = if let Some(tv_f32) = term_opt {
                let tv = tv_f32 as f64;
                GNode {
                    state: st,
                    is_terminal: true,
                    v_raw: tv,
                    node_v_sum: tv,
                    node_n: 1,
                    l: tv,
                    u: tv,
                    acts: Vec::new(),
                    logits: Vec::new(),
                    pi_prior: Vec::new(),
                    q_sum: Vec::new(),
                    visits: Vec::new(),
                    l_child: Vec::new(),
                    u_child: Vec::new(),
                    children: Vec::new(),
                }
            } else {
                let v_r = if use_proof_bounds {
                    (v_root[i] as f64).clamp(-1.0, 1.0)
                } else {
                    v_root[i] as f64
                };
                GNode {
                    state: st,
                    is_terminal: false,
                    v_raw: v_r,
                    node_v_sum: v_r,
                    node_n: 1,
                    l: if n_a == 0 { v_r } else { -1.0 },
                    u: if n_a == 0 { v_r } else { 1.0 },
                    acts,
                    logits,
                    pi_prior,
                    q_sum: vec![0.0; n_a],
                    visits: vec![0; n_a],
                    l_child: vec![-1.0; n_a],
                    u_child: vec![1.0; n_a],
                    children: vec![None; n_a],
                }
            };
            let mut nodes = vec![root];
            if use_proof_bounds {
                if let GameState::Gomoku15(ref gs) = nodes[0].state {
                    let mut probe = gs.clone();
                    let best_win = nodes[0]
                        .acts
                        .iter()
                        .enumerate()
                        .filter(|&(_, &a)| gs.is_immediate_win_with_probe(a, &mut probe))
                        .max_by(|&(ea, _), &(eb, _)| {
                            nodes[0].logits[ea].total_cmp(&nodes[0].logits[eb])
                        })
                        .map(|(ei, &a)| (ei, a));
                    if let Some((edge_idx, win_act)) = best_win {
                        {
                            let win_state = nodes[0].state.step_tree(win_act);
                            let c_idx = nodes.len();
                            nodes.push(GNode {
                                state: win_state,
                                is_terminal: true,
                                v_raw: -1.0,
                                node_v_sum: -1.0,
                                node_n: 1,
                                l: -1.0,
                                u: -1.0,
                                acts: Vec::new(),
                                logits: Vec::new(),
                                pi_prior: Vec::new(),
                                q_sum: Vec::new(),
                                visits: Vec::new(),
                                l_child: Vec::new(),
                                u_child: Vec::new(),
                                children: Vec::new(),
                            });
                            nodes[0].children[edge_idx] = Some(c_idx);
                            nodes[0].l_child[edge_idx] = 1.0;
                            nodes[0].u_child[edge_idx] = 1.0;
                            nodes[0].q_sum[edge_idx] += 1.0;
                            nodes[0].visits[edge_idx] += 1;
                            nodes[0].node_v_sum += 1.0;
                            nodes[0].node_n += 1;
                            nodes[0].l = 1.0;
                            nodes[0].u = 1.0;
                        }
                    }
                }
            }
            if !nodes[0].is_terminal && nodes[0].acts.len() == 1 && nodes[0].children[0].is_none() {
                let child_st = nodes[0].state.step_tree(nodes[0].acts[0]);
                if let Some(tv_f32) = child_st.terminal_value(max_moves, komi) {
                    let child_tv = tv_f32 as f64;
                    let parent_v = -child_tv;
                    let c_idx = nodes.len();
                    nodes.push(GNode {
                        state: child_st,
                        is_terminal: true,
                        v_raw: child_tv,
                        node_v_sum: child_tv,
                        node_n: 1,
                        l: child_tv,
                        u: child_tv,
                        acts: Vec::new(),
                        logits: Vec::new(),
                        pi_prior: Vec::new(),
                        q_sum: Vec::new(),
                        visits: Vec::new(),
                        l_child: Vec::new(),
                        u_child: Vec::new(),
                        children: Vec::new(),
                    });
                    nodes[0].children[0] = Some(c_idx);
                    nodes[0].v_raw = parent_v;
                    nodes[0].node_v_sum = parent_v;
                    nodes[0].node_n = 1;
                    nodes[0].l_child[0] = parent_v;
                    nodes[0].u_child[0] = parent_v;
                    nodes[0].q_sum[0] = parent_v;
                    nodes[0].visits[0] = 1;
                    nodes[0].l = parent_v;
                    nodes[0].u = parent_v;
                }
            }
            let mut tt = HashMap::new();
            if use_dag {
                tt.insert(state_hash(&nodes[0].state), vec![0]);
            }
            let mut tree = GumbelTree {
                nodes,
                gumbels,
                active_edges: Vec::new(),
                phase_target: 0,
                phases_left: 0,
                sims_used: 1,
                nn_evals_used: 1,
                max_considered: max_considered_actions.max(2),
                c_visit,
                c_scale,
                n_evals_per_root,
                use_proof_bounds,
                use_dag,
                tt,
                dag_hits: 0,
            };
            init_halving_schedule(&mut tree);
            trees.push(tree);
        }
        Self {
            kind,
            max_moves,
            komi,
            n_evals_per_root,
            trees,
            pending: Vec::new(),
            total_evals: n_trees,
            wave_iters: 0,
            max_iters: n_evals_per_root * 6 + 16,
        }
    }

    pub fn next_pending_batch(&mut self) -> Option<(usize, Vec<u8>, Vec<u8>)> {
        let (mut tokens, mut legal) = (Vec::new(), Vec::new());
        let n = self.next_pending_into(&mut tokens, &mut legal)?;
        Some((n, tokens, legal))
    }

    pub fn next_pending_into(&mut self, toks: &mut Vec<u8>, msks: &mut Vec<u8>) -> Option<usize> {
        self.pending.clear();
        let max_moves = self.max_moves;
        let komi = self.komi;

        while self.wave_iters < self.max_iters {
            self.wave_iters += 1;
            let results: Vec<(bool, Vec<GumbelPending>)> = self
                .trees
                .par_iter_mut()
                .enumerate()
                .map(|(t_idx, tree)| {
                    let used = if tree.use_dag {
                        tree.nn_evals_used
                    } else {
                        tree.sims_used
                    };
                    if used >= tree.n_evals_per_root
                        || (tree.use_dag && tree.sims_used >= tree.n_evals_per_root * 3)
                    {
                        return (false, Vec::new());
                    }
                    if tree.use_proof_bounds
                        && tree.nodes[0].l >= tree.nodes[0].u - BOUND_EPS
                    {
                        tree.active_edges.clear();
                        return (false, Vec::new());
                    }
                    advance_phase_if_needed(tree);
                    if tree.active_edges.is_empty() {
                        return (false, Vec::new());
                    }
                    let use_pb = tree.use_proof_bounds;
                    let target = tree.phase_target;
                    let c_visit = tree.c_visit;
                    let c_scale = tree.c_scale;
                    let active = tree.active_edges.clone();
                    let mut picks = Vec::new();
                    let mut budget_left = tree.n_evals_per_root - used;
                    let mut wave_dag_hits = 0usize;

                    for &root_edge in &active {
                        if budget_left == 0 {
                            break;
                        }
                        if tree.use_dag
                            && (tree.sims_used >= tree.n_evals_per_root * 3
                                || wave_dag_hits >= tree.n_evals_per_root * 2)
                        {
                            break;
                        }
                        if use_pb {
                            if tree.nodes[0].l >= tree.nodes[0].u - BOUND_EPS {
                                picks.clear();
                                tree.active_edges.clear();
                                break;
                            }
                            let adm_root = admissible_gumbel_edges(&tree.nodes[0]);
                            if !adm_root[root_edge]
                                || tree.nodes[0].l_child[root_edge]
                                    >= tree.nodes[0].u_child[root_edge] - BOUND_EPS
                            {
                                continue;
                            }
                        }
                        if tree.nodes[0].visits[root_edge] >= target {
                            continue;
                        }
                        let mut cur_node = 0usize;
                        let mut cur_edge = root_edge;
                        let mut path = Vec::new();
                        loop {
                            path.push((cur_node, cur_edge));
                            if let Some(child_idx) = tree.nodes[cur_node].children[cur_edge] {
                                if path.iter().any(|&(pn, _)| pn == child_idx) {
                                    let existing = &tree.nodes[child_idx];
                                    let v_est = node_backup_value(existing, use_pb);
                                    let el = existing.l;
                                    let eu = existing.u;
                                    backup_path(&mut tree.nodes, &path, v_est);
                                    if use_pb {
                                        backup_bounds_path(&mut tree.nodes, &path, el, eu);
                                    }
                                    tree.sims_used += 1;
                                    wave_dag_hits += 1;
                                    break;
                                }
                                if tree.nodes[child_idx].is_terminal
                                    || tree.nodes[child_idx].acts.is_empty()
                                    || (use_pb && tree.nodes[child_idx].l >= tree.nodes[child_idx].u - BOUND_EPS)
                                {
                                    let tv = if use_pb && tree.nodes[child_idx].l >= tree.nodes[child_idx].u - BOUND_EPS {
                                        0.5 * (tree.nodes[child_idx].l + tree.nodes[child_idx].u)
                                    } else {
                                        tree.nodes[child_idx].v_raw
                                    };
                                    backup_path(&mut tree.nodes, &path, tv);
                                    if use_pb {
                                        let cl = tree.nodes[child_idx].l;
                                        let cu = tree.nodes[child_idx].u;
                                        backup_bounds_path(&mut tree.nodes, &path, cl, cu);
                                    }
                                    tree.sims_used += 1;
                                    if !tree.use_dag {
                                        budget_left = budget_left.saturating_sub(1);
                                    } else {
                                        wave_dag_hits += 1;
                                    }
                                    break;
                                }
                                cur_node = child_idx;
                                cur_edge = select_non_root_edge(
                                    &tree.nodes[child_idx],
                                    c_visit,
                                    c_scale,
                                    use_pb,
                                );
                            } else {
                                let act = tree.nodes[cur_node].acts[cur_edge];
                                let child_state = tree.nodes[cur_node].state.step_tree(act);
                                if let Some(term) = child_state.terminal_value(max_moves, komi) {
                                    let tv = term as f64;
                                    let c_idx = tree.nodes.len();
                                    tree.nodes.push(GNode {
                                        state: child_state,
                                        is_terminal: true,
                                        v_raw: tv,
                                        node_v_sum: tv,
                                        node_n: 1,
                                        l: tv,
                                        u: tv,
                                        acts: Vec::new(),
                                        logits: Vec::new(),
                                        pi_prior: Vec::new(),
                                        q_sum: Vec::new(),
                                        visits: Vec::new(),
                                        l_child: Vec::new(),
                                        u_child: Vec::new(),
                                        children: Vec::new(),
                                    });
                                    tree.nodes[cur_node].children[cur_edge] = Some(c_idx);
                                    backup_path(&mut tree.nodes, &path, tv);
                                    if use_pb {
                                        backup_bounds_path(&mut tree.nodes, &path, tv, tv);
                                    }
                                    tree.sims_used += 1;
                                    if !tree.use_dag {
                                        budget_left = budget_left.saturating_sub(1);
                                    } else {
                                        wave_dag_hits += 1;
                                    }
                                } else {
                                    let mut dag_existing = None;
                                    if tree.use_dag {
                                        let h = state_hash(&child_state);
                                        if let Some(bucket) = tree.tt.get(&h) {
                                            let child_acts = child_state.legal_actions(max_moves);
                                            for &cand_idx in bucket {
                                                if path.iter().any(|&(pn, _)| pn == cand_idx) {
                                                    continue;
                                                }
                                                let cand = &tree.nodes[cand_idx];
                                                if states_dag_equiv(
                                                    &cand.state,
                                                    &child_state,
                                                    &cand.acts,
                                                    &child_acts,
                                                ) {
                                                    dag_existing = Some(cand_idx);
                                                    break;
                                                }
                                            }
                                        }
                                    }
                                    if let Some(existing_idx) = dag_existing {
                                        tree.nodes[cur_node].children[cur_edge] =
                                            Some(existing_idx);
                                        let existing = &tree.nodes[existing_idx];
                                        let v_est = node_backup_value(existing, use_pb);
                                        let el = existing.l;
                                        let eu = existing.u;
                                        backup_path(&mut tree.nodes, &path, v_est);
                                        if use_pb {
                                            backup_bounds_path(&mut tree.nodes, &path, el, eu);
                                        }
                                        tree.sims_used += 1;
                                        tree.dag_hits += 1;
                                        wave_dag_hits += 1;
                                    } else {
                                        picks.push(GumbelPending {
                                            tree_idx: t_idx,
                                            path,
                                            state: child_state,
                                        });
                                        budget_left = budget_left.saturating_sub(1);
                                    }
                                }
                                break;
                            }
                        }
                        if use_pb && tree.nodes[0].l >= tree.nodes[0].u - BOUND_EPS {
                            picks.clear();
                            tree.active_edges.clear();
                            break;
                        }
                    }
                    (true, picks)
                })
                .collect();

            let mut any_work = false;
            for (worked, mut picks) in results {
                any_work |= worked;
                self.pending.append(&mut picks);
            }
            if !any_work {
                return None;
            }
            if !self.pending.is_empty() {
                let n = self.pending.len();
                let n_cells = self.kind.n_cells();
                let n_acts = self.kind.n_actions();
                toks.resize(n * n_cells, 0);
                msks.resize(n * n_acts, 0);
                self.pending
                    .par_iter()
                    .zip(toks.par_chunks_mut(n_cells))
                    .zip(msks.par_chunks_mut(n_acts))
                    .for_each(|((pick, t_dst), m_dst)| {
                        pick.state.encode_tokens_into(t_dst);
                        pick.state.legal_mask_into(max_moves, m_dst);
                    });
                return Some(n);
            }
        }
        None
    }

    pub fn pending_len(&self) -> usize {
        self.pending.len()
    }

    pub fn apply_evals(&mut self, logits_flat: &[f32], v_arr: &[f32]) {
        let n_acts = self.kind.n_actions();
        let max_moves = self.max_moves;
        self.total_evals += self.pending.len();

        let pending = std::mem::take(&mut self.pending);
        for (row_idx, pick) in pending.into_iter().enumerate() {
            let tree = &mut self.trees[pick.tree_idx];
            tree.sims_used += 1;
            tree.nn_evals_used += 1;
            let (p_node, p_edge) = *pick.path.last().expect("non-empty Gumbel pending path");
            let acts = pick.state.legal_actions(max_moves);
            let l_row = &logits_flat[row_idx * n_acts..(row_idx + 1) * n_acts];
            let logits: Vec<f64> = acts.iter().map(|&a| l_row[a] as f64).collect();
            let pi_prior = softmax_slice(&logits);
            let n_a = acts.len();
            let v_val = if tree.use_proof_bounds {
                (v_arr[row_idx] as f64).clamp(-1.0, 1.0)
            } else {
                v_arr[row_idx] as f64
            };
            let c_hash = if tree.use_dag {
                Some(state_hash(&pick.state))
            } else {
                None
            };
            if let Some(h) = c_hash {
                let mut existing_hit = None;
                if let Some(bucket) = tree.tt.get(&h) {
                    for &cand_idx in bucket {
                        if pick.path.iter().any(|&(pn, _)| pn == cand_idx) {
                            continue;
                        }
                        let cand = &tree.nodes[cand_idx];
                        if states_dag_equiv(&cand.state, &pick.state, &cand.acts, &acts) {
                            existing_hit = Some(cand_idx);
                            break;
                        }
                    }
                }
                if let Some(cand_idx) = existing_hit {
                    tree.nodes[p_node].children[p_edge] = Some(cand_idx);
                    let existing = &mut tree.nodes[cand_idx];
                    if !(tree.use_proof_bounds && existing.l >= existing.u - BOUND_EPS) {
                        existing.node_v_sum += v_val;
                        existing.node_n += 1;
                    }
                    let v_est = node_backup_value(existing, tree.use_proof_bounds);
                    let el = existing.l;
                    let eu = existing.u;
                    backup_path(&mut tree.nodes, &pick.path, v_est);
                    if tree.use_proof_bounds {
                        backup_bounds_path(&mut tree.nodes, &pick.path, el, eu);
                    }
                    tree.dag_hits += 1;
                    continue;
                }
            }
            let c_idx = tree.nodes.len();
            let mut leaf_node = GNode {
                state: pick.state,
                is_terminal: false,
                v_raw: v_val,
                node_v_sum: v_val,
                node_n: 1,
                l: if n_a == 0 { v_val } else { -1.0 },
                u: if n_a == 0 { v_val } else { 1.0 },
                acts,
                logits,
                pi_prior,
                q_sum: vec![0.0; n_a],
                visits: vec![0; n_a],
                l_child: vec![-1.0; n_a],
                u_child: vec![1.0; n_a],
                children: vec![None; n_a],
            };
            let mut win_proven = false;
            let mut win_child_opt: Option<GNode> = None;
            if tree.use_proof_bounds {
                if let GameState::Gomoku15(ref gs) = leaf_node.state {
                    let mut probe = gs.clone();
                    let best_win = leaf_node
                        .acts
                        .iter()
                        .enumerate()
                        .filter(|&(_, &a)| gs.is_immediate_win_with_probe(a, &mut probe))
                        .max_by(|&(ea, _), &(eb, _)| {
                            leaf_node.logits[ea].total_cmp(&leaf_node.logits[eb])
                        })
                        .map(|(ei, &a)| (ei, a));
                    if let Some((edge_idx, win_act)) = best_win {
                        {
                            let win_state = leaf_node.state.step_tree(win_act);
                            win_child_opt = Some(GNode {
                                state: win_state,
                                is_terminal: true,
                                v_raw: -1.0,
                                node_v_sum: -1.0,
                                node_n: 1,
                                l: -1.0,
                                u: -1.0,
                                acts: Vec::new(),
                                logits: Vec::new(),
                                pi_prior: Vec::new(),
                                q_sum: Vec::new(),
                                visits: Vec::new(),
                                l_child: Vec::new(),
                                u_child: Vec::new(),
                                children: Vec::new(),
                            });
                            leaf_node.children[edge_idx] = Some(c_idx + 1);
                            leaf_node.l_child[edge_idx] = 1.0;
                            leaf_node.u_child[edge_idx] = 1.0;
                            leaf_node.q_sum[edge_idx] += 1.0;
                            leaf_node.visits[edge_idx] += 1;
                            leaf_node.node_v_sum += 1.0;
                            leaf_node.node_n += 1;
                            leaf_node.l = 1.0;
                            leaf_node.u = 1.0;
                            win_proven = true;
                        }
                    }
                }
            }
            tree.nodes.push(leaf_node);
            if let Some(wc) = win_child_opt {
                tree.nodes.push(wc);
            }
            if let Some(h) = c_hash {
                tree.tt.entry(h).or_default().push(c_idx);
            }
            tree.nodes[p_node].children[p_edge] = Some(c_idx);
            if win_proven {
                backup_path(&mut tree.nodes, &pick.path, 1.0);
                backup_bounds_path(&mut tree.nodes, &pick.path, 1.0, 1.0);
            } else {
                backup_path(&mut tree.nodes, &pick.path, v_val);
            }
        }
    }

    pub fn finish(&self) -> (Vec<usize>, Vec<f64>, Vec<f64>, usize) {
        let (best, pis, v_mix, _, evals, _) = self.finish_targets(false);
        (best, pis, v_mix, evals)
    }

    pub fn finish_with_stats(&self) -> (Vec<usize>, Vec<f64>, Vec<f64>, Vec<f64>, usize, usize) {
        self.finish_targets(true)
    }

    fn finish_targets(&self, with_work: bool) -> (Vec<usize>, Vec<f64>, Vec<f64>, Vec<f64>, usize, usize) {
        let n_trees = self.trees.len();
        let n_acts = self.kind.n_actions();
        let mut best_actions = Vec::with_capacity(n_trees);
        let mut pis = vec![0.0f64; n_trees * n_acts];
        let mut v_mixes = Vec::with_capacity(n_trees);
        let mut log_works = if with_work { Vec::with_capacity(n_trees) } else { Vec::new() };
        let mut total_dag_hits = 0usize;

        for (i, tree) in self.trees.iter().enumerate() {
            total_dag_hits += tree.dag_hits;
            let root = &tree.nodes[0];
            if root.acts.is_empty() {
                best_actions.push(0);
                let vr = if tree.use_proof_bounds {
                    root.v_raw.clamp(root.l, root.u)
                } else {
                    root.v_raw
                };
                v_mixes.push(vr);
                if with_work { log_works.push(root_ews_log_work(root, tree.nn_evals_used, tree.use_proof_bounds, &[], vr)); }
                continue;
            }
            let (v_mix, pi_imp, sigma_q) = compute_v_mix_and_completed(
                root,
                tree.c_visit,
                tree.c_scale,
                tree.use_proof_bounds,
            );
            v_mixes.push(v_mix);
            if with_work { log_works.push(root_ews_log_work(root, tree.nn_evals_used, tree.use_proof_bounds, &pi_imp, v_mix)); }
            let row = &mut pis[i * n_acts..(i + 1) * n_acts];
            for (&a, &p) in root.acts.iter().zip(pi_imp.iter()) {
                row[a] = p;
            }

            if tree.use_proof_bounds {
                let adm = admissible_gumbel_edges(root);
                if root.l >= root.u - BOUND_EPS {
                    let mut best_k = 0usize;
                    let mut best_sc = f64::NEG_INFINITY;
                    for k in 0..root.acts.len() {
                        if adm[k] {
                            let sc = root.logits[k];
                            if sc > best_sc {
                                best_sc = sc;
                                best_k = k;
                            }
                        }
                    }
                    best_actions.push(root.acts[best_k]);
                    continue;
                }
                let mut best_k = 0usize;
                let mut best_key = (0usize, f64::NEG_INFINITY);
                let mut found_in_active = false;
                if !tree.active_edges.is_empty() && tree.n_evals_per_root > 1 {
                    for &k in &tree.active_edges {
                        if !adm[k] {
                            continue;
                        }
                        let key = (root.visits[k], tree.gumbels[k] + root.logits[k] + sigma_q[k]);
                        if !found_in_active
                            || key.0 > best_key.0
                            || (key.0 == best_key.0 && key.1 > best_key.1)
                        {
                            best_key = key;
                            best_k = k;
                            found_in_active = true;
                        }
                    }
                }
                if !found_in_active {
                    for k in 0..root.acts.len() {
                        if !adm[k] {
                            continue;
                        }
                        let key = (root.visits[k], tree.gumbels[k] + root.logits[k] + sigma_q[k]);
                        if key.0 > best_key.0 || (key.0 == best_key.0 && key.1 > best_key.1) {
                            best_key = key;
                            best_k = k;
                        }
                    }
                }
                best_actions.push(root.acts[best_k]);
            } else {
                let mut best_k = 0usize;
                let mut best_key = (0usize, f64::NEG_INFINITY);
                let search_set: Vec<usize> = if !tree.active_edges.is_empty() && tree.n_evals_per_root > 1 {
                    tree.active_edges.clone()
                } else {
                    (0..root.acts.len()).collect()
                };
                for k in search_set {
                    let key = (root.visits[k], tree.gumbels[k] + root.logits[k] + sigma_q[k]);
                    if key.0 > best_key.0 || (key.0 == best_key.0 && key.1 > best_key.1) {
                        best_key = key;
                        best_k = k;
                    }
                }
                best_actions.push(root.acts[best_k]);
            }
        }
        (best_actions, pis, v_mixes, log_works, self.total_evals, total_dag_hits)
    }

    pub fn tree_edges(&self) -> Vec<(Vec<(usize, usize, usize, usize)>, Vec<f32>)> {
        self.trees.iter().map(|tree| {
            let mut edges = Vec::new();
            let mut root_q = Vec::new();
            for (parent, node) in tree.nodes.iter().enumerate() {
                for (k, child) in node.children.iter().enumerate() {
                    if let Some(child) = child {
                        let visits = node.visits[k];
                        edges.push((parent, node.acts[k], *child, visits));
                        if parent == 0 && visits > 0 {
                            let q = node.q_sum[k] / visits as f64;
                            let value = if tree.use_proof_bounds { q.clamp(node.l_child[k], node.u_child[k]) } else { q };
                            root_q.push(value as f32);
                        }
                    }
                }
            }
            (edges, root_q)
        }).collect()
    }

    pub fn extract_intra_tree_samples(
        &self,
        min_visits: usize,
        seed: u64,
        scale_mode: &str,
    ) -> Result<(Vec<u8>, Vec<u8>, Vec<f32>, Vec<f32>, Vec<u32>, Vec<u32>, Vec<usize>), String> {
        let use_prop = match scale_mode {
            "root" => false,
            "prop" => true,
            _ => {
                return Err(format!(
                    "Unsupported scale_mode: {scale_mode:?}; expected 'root' or 'prop'"
                ))
            }
        };
        let n_trees = self.trees.len();
        let n_cells = self.kind.n_cells();
        let n_acts = self.kind.n_actions();
        let min_v = min_visits.max(1);
        let mut tokens = vec![0u8; n_trees * n_cells];
        let mut masks = vec![0u8; n_trees * n_acts];
        let mut pis = vec![0.0f32; n_trees * n_acts];
        let mut weights = vec![0.0f32; n_trees];
        let mut visits = vec![0u32; n_trees];
        let mut eligible = vec![0u32; n_trees];
        let mut selected = vec![0; n_trees];
        self.sample_intra(min_v, seed, use_prop, |t_idx, node, j_star, pi_imp, weight, nj_star, count| {
            node.state
                .encode_tokens_into(&mut tokens[t_idx * n_cells..(t_idx + 1) * n_cells]);
            node.state.legal_mask_into(
                self.max_moves,
                &mut masks[t_idx * n_acts..(t_idx + 1) * n_acts],
            );
            let pi_dst = &mut pis[t_idx * n_acts..(t_idx + 1) * n_acts];
            for (&a, &p) in node.acts.iter().zip(pi_imp.iter()) {
                pi_dst[a] = p as f32;
            }
            selected[t_idx] = j_star;
            eligible[t_idx] = count as u32;
            weights[t_idx] = weight;
            visits[t_idx] = nj_star as u32;
        });
        Ok((tokens, masks, pis, weights, visits, eligible, selected))
    }

    /// Sparse policy in ascending legal-action order, matching the shard record.
    pub fn intra_for_shard(&self, seed: u64) -> Vec<(usize, f32, Vec<f32>)> {
        let mut out = vec![(0, 0.0, Vec::new()); self.trees.len()];
        self.sample_intra(2, seed, true, |i, node, selected, pi, weight, _, _| {
            let mut policy: Vec<_> = node.acts.iter().copied().zip(pi).collect();
            policy.sort_unstable_by_key(|&(action, _)| action);
            out[i] = (selected, weight, policy.into_iter().map(|(_,p)|p as f32).collect());
        });
        out
    }

    fn sample_intra(&self, min_v: usize, seed: u64, use_prop: bool,
        mut emit: impl FnMut(usize, &GNode, usize, Vec<f64>, f32, usize, usize)) {
        let mut rng = seed ^ 0x9e37_79b9_7f4a_7c15;

        for (t_idx, tree) in self.trees.iter().enumerate() {
            let n_root: usize = tree.nodes[0].visits.iter().sum();
            if n_root == 0 {
                continue;
            }
            let mut elig: Vec<(usize, usize)> = Vec::new();
            let mut s_sum: usize = 0;
            for (j, node) in tree.nodes.iter().enumerate().skip(1) {
                if node.is_terminal || node.acts.is_empty() {
                    continue;
                }
                let nj: usize = node.visits.iter().sum();
                if nj >= min_v {
                    elig.push((j, nj));
                    s_sum += nj;
                }
            }
            if elig.is_empty() || s_sum == 0 {
                continue;
            }

            let u = ((splitmix64(&mut rng) >> 11) as f64) * (1.0 / ((1u64 << 53) as f64));
            let target = u * (s_sum as f64);
            let mut acc = 0.0f64;
            let mut chosen = elig[elig.len() - 1];
            for &(j, nj) in &elig {
                acc += nj as f64;
                if acc > target {
                    chosen = (j, nj);
                    break;
                }
            }
            let (j_star, nj_star) = chosen;

            let node = &tree.nodes[j_star];
            let c_visit_eff = if use_prop {
                tree.c_visit * ((nj_star as f64) / (n_root as f64))
            } else {
                tree.c_visit
            };
            let (_, pi_imp, _) = compute_v_mix_and_completed(
                node,
                c_visit_eff,
                tree.c_scale,
                tree.use_proof_bounds,
            );
            emit(t_idx, node, j_star, pi_imp, s_sum as f32 / n_root as f32, nj_star, elig.len());
        }
    }

    pub fn extract_all_intra_tree_nodes(
        &self,
        min_visits: usize,
        scale_mode: &str,
    ) -> Result<(Vec<usize>, Vec<u8>, Vec<u8>, Vec<f32>, Vec<f32>), String> {
        let use_prop = match scale_mode {
            "root" => false,
            "prop" => true,
            _ => {
                return Err(format!(
                    "Unsupported scale_mode: {scale_mode:?}; expected 'root' or 'prop'"
                ))
            }
        };
        let n_cells = self.kind.n_cells();
        let n_acts = self.kind.n_actions();
        let min_v = min_visits.max(1);
        let mut tree_indices = Vec::new();
        let mut tokens = Vec::new();
        let mut masks = Vec::new();
        let mut pis = Vec::new();
        let mut weights = Vec::new();

        for (t_idx, tree) in self.trees.iter().enumerate() {
            let n_root: usize = tree.nodes[0].visits.iter().sum();
            if n_root == 0 {
                continue;
            }
            for node in tree.nodes.iter().skip(1) {
                if node.is_terminal || node.acts.is_empty() {
                    continue;
                }
                let nj: usize = node.visits.iter().sum();
                if nj < min_v {
                    continue;
                }
                let c_visit_eff = if use_prop {
                    tree.c_visit * ((nj as f64) / (n_root as f64))
                } else {
                    tree.c_visit
                };
                let (_, pi_imp, _) = compute_v_mix_and_completed(
                    node,
                    c_visit_eff,
                    tree.c_scale,
                    tree.use_proof_bounds,
                );
                let mut t_buf = vec![0u8; n_cells];
                let mut m_buf = vec![0u8; n_acts];
                let mut p_buf = vec![0.0f32; n_acts];
                node.state.encode_tokens_into(&mut t_buf);
                node.state.legal_mask_into(self.max_moves, &mut m_buf);
                for (&a, &p) in node.acts.iter().zip(pi_imp.iter()) {
                    p_buf[a] = p as f32;
                }
                tree_indices.push(t_idx);
                tokens.extend_from_slice(&t_buf);
                masks.extend_from_slice(&m_buf);
                pis.extend_from_slice(&p_buf);
                weights.push((nj as f32) / (n_root as f32));
            }
        }
        Ok((tree_indices, tokens, masks, pis, weights))
    }
}

fn root_ews_log_work(root: &GNode, used:usize, proof:bool, pi_imp: &[f64], v_mix: f64) -> f64 {
    if root.acts.is_empty() || (proof && root.l >= root.u - BOUND_EPS) {
        return (used as f64).ln_1p().clamp(0.0, 8.0);
    }
    let gap = (0.5 * (root.u - root.l)).clamp(0.0, 1.0);
    let mut h = 0.0f64;
    let mut v_disp = 0.0f64;
    for (k, &p) in pi_imp.iter().enumerate() {
        if p > 1e-12 {
            h -= p * p.ln();
        }
        let nk = root.visits[k];
        let qk = if nk > 0 {
            let qv = root.q_sum[k] / (nk as f64);
            if proof {
                qv.clamp(root.l_child[k], root.u_child[k])
            } else {
                qv
            }
        } else if proof {
            v_mix.clamp(root.l_child[k], root.u_child[k])
        } else {
            v_mix
        };
        v_disp += p * (qk - v_mix) * (qk - v_mix);
    }
    let eff_b = h.exp();
    let w = (used as f64) * gap + eff_b * (0.5 + 2.0 * v_disp.max(0.0).sqrt()) * gap;
    w.ln_1p().clamp(0.0, 8.0)
}

pub struct RootWitness {
    pub state: GameState,
    pub acts: Vec<usize>,
    pub visits: Vec<usize>,
    pub lower: Vec<f64>,
    pub upper: Vec<f64>,
    pub q_sum: Vec<f64>,
    pub logits: Vec<f64>,
    pub raw: f64,
}

impl RootWitness {
    pub fn targets(self, c_visit: f64, c_scale: f64, proof: bool, used: usize, pi: &[f64], vm: f64)
        -> (f64, Vec<f64>, f64)
    {
        let (value, policy, work, _) =
            self.targets_and_admissible(c_visit, c_scale, proof, used, pi, vm);
        (value, policy, work)
    }

    pub fn targets_and_admissible(
        self,
        c_visit: f64,
        c_scale: f64,
        proof: bool,
        used: usize,
        pi: &[f64],
        vm: f64,
    ) -> (f64, Vec<f64>, f64, Vec<bool>) {
        let node = GNode {
            state: self.state, is_terminal: false, v_raw: self.raw, node_v_sum: 0.0, node_n: 1,
            l: self.lower.iter().copied().fold(-1.0, f64::max),
            u: self.upper.iter().copied().fold(-1.0, f64::max),
            acts: self.acts, pi_prior: softmax_slice(&self.logits), logits: self.logits,
            q_sum: self.q_sum, visits: self.visits, l_child: self.lower, u_child: self.upper, children: Vec::new(),
        };
        let adm = if proof {
            admissible_gumbel_edges(&node)
        } else {
            Vec::new()
        };
        let (value, policy, _) = compute_v_mix_and_completed(&node, c_visit, c_scale, proof);
        let work = root_ews_log_work(&node, used, proof, pi, vm);
        (value, policy, work, adm)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::gomoku15::Gomoku15State;

    #[test]
    fn test_gumbel_gomoku15_finds_winning_move_and_valid_pi() {
        let mut s = Gomoku15State::initial();
        for k in 0..3 {
            s.step_in_place(7 * 15 + 5 + k);
            s.step_in_place(k);
        }
        s.step_in_place(7 * 15 + 8);
        s.step_in_place(2 * 15); // non-threatening 4th white stone

        let mut logits = vec![0.0f32; 225];
        logits[7 * 15 + 9] = 1.5; // inside top candidates
        logits[7 * 15 + 4] = 1.2;
        let mut forest = RustGumbelForest::new(
            GameKind::Gomoku15,
            vec![GameState::Gomoku15(s)],
            &logits,
            &[0.0f32],
            225,
            7.0,
            16,
            16,
            50.0,
            1.0,
            false,
            false,
            false,
            17,
        );
        while let Some((n, _, _)) = forest.next_pending_batch() {
            let zl = vec![0.0f32; n * 225];
            let zv = vec![0.0f32; n];
            forest.apply_evals(&zl, &zv);
        }
        let (best, pis, vmix, evals) = forest.finish();
        assert!(evals <= 16);
        assert!(best[0] == 7 * 15 + 9 || best[0] == 7 * 15 + 4);
        assert!(vmix[0] > 0.5);
        let p_sum: f64 = pis.iter().sum();
        assert!((p_sum - 1.0).abs() < 1e-6);
        assert_eq!(pis[0], 0.0); // occupied square must stay 0
        assert!(pis[best[0]] > 0.5);
    }

    #[test]
    fn test_gumbel_deterministic_eval_budget_and_depth2() {
        let s = Gomoku15State::initial();
        let logits = vec![0.0f32; 225];
        let mut forest = RustGumbelForest::new(
            GameKind::Gomoku15,
            vec![GameState::Gomoku15(s)],
            &logits,
            &[0.1f32],
            225,
            7.0,
            16,
            8,
            50.0,
            1.0,
            false,
            false,
            false,
            99,
        );
        while let Some((n, _, _)) = forest.next_pending_batch() {
            let zl = vec![0.0f32; n * 225];
            let zv = vec![0.0f32; n];
            forest.apply_evals(&zl, &zv);
        }
        let (_, pis, _, evals) = forest.finish();
        assert_eq!(evals, 16);
        assert!((pis.iter().sum::<f64>() - 1.0).abs() < 1e-6);
    }

    /// Budgets of the form 64k+1 split evenly over 16 candidates and 4 halvings; 129 and 1025 are the
    /// evaluation and public-ladder budgets, so pin their exact root visit counts.
    #[test]
    fn test_gumbel_grid_budgets_split_root_visits_evenly() {
        for (budget, expected) in [
            (129usize, [(2u32, 8usize), (6, 4), (14, 2), (30, 2)]),
            (1025, [(16, 8), (48, 4), (112, 2), (240, 2)]),
        ] {
            let mut forest = RustGumbelForest::new(
                GameKind::Gomoku15,
                vec![GameState::Gomoku15(Gomoku15State::initial())],
                &vec![0.0f32; 225],
                &[0.0f32],
                225,
                7.0,
                budget,
                16,
                50.0,
                1.0,
                true,
                false,
                false,
                7,
            );
            while let Some((n, _, _)) = forest.next_pending_batch() {
                forest.apply_evals(&vec![0.0f32; n * 225], &vec![0.0f32; n]);
            }
            let mut visits: Vec<u32> = forest.trees[0].nodes[0].visits.iter().map(|&v| v as u32).filter(|&v| v > 0).collect();
            visits.sort_unstable();
            let mut got: Vec<(u32, usize)> = Vec::new();
            for v in visits {
                match got.last_mut() {
                    Some((value, count)) if *value == v => *count += 1,
                    _ => got.push((v, 1)),
                }
            }
            assert_eq!(got, expected.to_vec(), "budget {budget}");
            let (_, _, _, evals) = forest.finish();
            assert_eq!(evals, budget);
        }
    }

    #[test]
    fn test_pb_gumbel_gomoku15_proves_win_and_stops_early() {
        let mut s = Gomoku15State::initial();
        for k in 0..3 {
            s.step_in_place(7 * 15 + 5 + k);
            s.step_in_place(k);
        }
        s.step_in_place(7 * 15 + 8);
        s.step_in_place(2 * 15);

        let mut logits = vec![-2.0f32; 225];
        logits[5] = 4.0; // bogus prior highest
        logits[7 * 15 + 9] = 3.5; // instant 5-in-a-row win (within initial 16)
        let mut forest = RustGumbelForest::new(
            GameKind::Gomoku15,
            vec![GameState::Gomoku15(s)],
            &logits,
            &[0.0f32],
            225,
            7.0,
            16,
            16,
            50.0,
            1.0,
            false,
            true,
            false,
            17,
        );
        while let Some((n, _, _)) = forest.next_pending_batch() {
            let zl = vec![0.0f32; n * 225];
            let zv = vec![0.0f32; n];
            forest.apply_evals(&zl, &zv);
        }
        let (best, pis, vmix, evals) = forest.finish();
        assert_eq!(best[0], 7 * 15 + 9);
        assert!(evals < 16);
        assert!((vmix[0] - 1.0).abs() < 1e-6);
        assert_eq!(pis[5], 0.0);
        assert!((pis[7 * 15 + 9] - 1.0).abs() < 1e-6);
    }

    #[test]
    fn test_pb_gumbel_prunes_proven_loss_and_refills_block() {
        // White has 4-in-a-row at (0,0..3); only Black's block at (0,4)=4 avoids immediate loss at ply 2.
        // Put 4 losing moves above cell 4 so initial max_considered=4 contains ZERO saving moves.
        let mut s = Gomoku15State::initial();
        let black_stones = [7 * 15 + 7, 7 * 15 + 8, 8 * 15 + 7, 9 * 15 + 9];
        for k in 0..4 {
            s.step_in_place(black_stones[k]);
            s.step_in_place(k); // White plays (0,0)..(0,3)
        }
        // Now Black to move; cell 4=(0,4) is only defense against immediate White 5-in-a-row.
        let mut logits = vec![-2.0f32; 225];
        logits[20] = 6.0;
        logits[21] = 5.5;
        logits[22] = 5.0;
        logits[23] = 4.5;
        logits[4] = 4.0; // #5, outside initial cap=4

        let mut forest = RustGumbelForest::new(
            GameKind::Gomoku15,
            vec![GameState::Gomoku15(s)],
            &logits,
            &[0.0f32],
            225,
            7.0,
            24,
            4,
            50.0,
            1.0,
            false,
            true,
            false,
            17,
        );
        while let Some((n, _, _)) = forest.next_pending_batch() {
            let mut zl = vec![-2.0f32; n * 225];
            for row in 0..n {
                zl[row * 225 + 4] = 8.0; // child prioritizes White's winning move at 4
            }
            let zv = vec![0.0f32; n];
            forest.apply_evals(&zl, &zv);
        }
        let (best, pis, _, _) = forest.finish();
        // Moves 20..23 must be proven losing (-1.0) and zeroed out, while refill discovers saving block 4!
        assert_eq!(pis[20], 0.0);
        assert_eq!(pis[21], 0.0);
        assert_eq!(pis[22], 0.0);
        assert_eq!(pis[23], 0.0);
        assert!(pis[4] > 0.0);
        assert_eq!(best[0], 4);
    }

    #[test]
    fn test_pb_gumbel_matches_vanilla_gumbel_without_proofs() {
        let s = Gomoku15State::initial();
        let mut logits = vec![0.0f32; 225];
        for i in 0..20 {
            logits[i * 10] = (i as f32) * 0.05;
        }
        let mut f_van = RustGumbelForest::new(
            GameKind::Gomoku15,
            vec![GameState::Gomoku15(s.clone())],
            &logits,
            &[0.25f32],
            225,
            7.0,
            16,
            8,
            50.0,
            1.0,
            true,
            false,
            false,
            42,
        );
        let mut f_pb = RustGumbelForest::new(
            GameKind::Gomoku15,
            vec![GameState::Gomoku15(s)],
            &logits,
            &[0.25f32],
            225,
            7.0,
            16,
            8,
            50.0,
            1.0,
            true,
            true,
            false,
            42,
        );
        while let Some((n, _, _)) = f_van.next_pending_batch() {
            let n2 = f_pb.next_pending_batch().expect("pb must emit identical batch").0;
            assert_eq!(n, n2);
            let zl = vec![0.1f32; n * 225];
            let zv = vec![-0.15f32; n];
            f_van.apply_evals(&zl, &zv);
            f_pb.apply_evals(&zl, &zv);
        }
        assert!(f_pb.next_pending_batch().is_none());
        let (b1, p1, v1, e1) = f_van.finish();
        let (b2, p2, v2, e2) = f_pb.finish();
        assert_eq!(b1, b2);
        assert_eq!(e1, e2);
        assert!((v1[0] - v2[0]).abs() < 1e-9);
        for (a, b) in p1.iter().zip(p2.iter()) {
            assert!((a - b).abs() < 1e-9);
        }
    }

    #[test]
    fn test_pb_gumbel_non_root_avoids_reexpanding_solved_child() {
        // Construct tree root with one non-terminal child whose sub-edge immediately proves, then verify second visit skips solved child
        let mut s = Gomoku15State::initial();
        for k in 0..3 {
            s.step_in_place(7 * 15 + 5 + k);
            s.step_in_place(k);
        }
        // Only 3 Black stones + 3 White stones; let's test direct select_non_root_edge filtering on a synthetic node
        let node = GNode {
            state: GameState::Gomoku15(s),
            is_terminal: false,
            v_raw: 0.0,
            node_v_sum: 0.0,
            node_n: 1,
            l: -1.0,
            u: 1.0,
            acts: vec![10, 11],
            logits: vec![5.0, 0.0], // solved edge 10 has much higher logit!
            pi_prior: softmax_slice(&[5.0, 0.0]),
            q_sum: vec![0.5, 0.0],
            visits: vec![1, 0],
            l_child: vec![0.2, -1.0],
            u_child: vec![0.2, 1.0], // edge 10 is already exact-solved at 0.2!
            children: vec![Some(1), None],
        };
        let picked = select_non_root_edge(&node, 50.0, 1.0, true);
        assert_eq!(picked, 1); // must skip solved edge 0 and visit unsolved edge 1!
    }

    #[test]
    fn test_pb_gumbel_single_legal_move_safe() {
        // Othello8 endgame with exactly 1 legal move must not divide by zero or panic
        let s = crate::othello8::Othello8State {
            me: (!0u64) ^ 1u64 ^ 2u64,
            opp: 2u64,
        };
        let n_acts = GameKind::Othello8.n_actions();
        let mut logits = vec![0.0f32; n_acts];
        logits[0] = 1.0;
        let mut forest = RustGumbelForest::new(
            GameKind::Othello8,
            vec![GameState::Othello8(s)],
            &logits,
            &[0.0f32],
            64,
            7.0,
            16,
            16,
            50.0,
            1.0,
            true,
            true,
            false,
            17,
        );
        assert!(forest.next_pending_batch().is_none());
        let (best, pis, _, evals) = forest.finish();
        assert_eq!(evals, 1);
        assert_eq!(best[0], 0);
        assert!((pis[0] - 1.0).abs() < 1e-6);
    }

    #[test]
    fn test_pb_gumbel_dag_merges_gomoku15_transposition() {
        // Play B(A) -> W(C) -> B(B) vs B(B) -> W(C) -> B(A): identical board via transposition!
        let s = Gomoku15State::initial();
        let m_a = 7 * 15 + 7;
        let m_b = 7 * 15 + 8;
        let m_c = 0usize;
        let mut logits = vec![-5.0f32; 225];
        logits[m_a] = 5.0;
        logits[m_b] = 4.9;
        let mut forest = RustGumbelForest::new(
            GameKind::Gomoku15,
            vec![GameState::Gomoku15(s)],
            &logits,
            &[0.0f32],
            225,
            7.0,
            32,
            2,
            50.0,
            1.0,
            false,
            true,
            true,
            17,
        );
        let mut wave = 0usize;
        while let Some((n, _, _)) = forest.next_pending_batch() {
            wave += 1;
            let mut zl = vec![-5.0f32; n * 225];
            for row in 0..n {
                if wave == 1 {
                    zl[row * 225 + m_c] = 8.0; // White replies m_c on both depth-1 branches
                } else {
                    // Black plays m_b after m_a, and m_a after m_b -> both reach identical depth-3 state!
                    zl[row * 225 + m_a] = 7.0;
                    zl[row * 225 + m_b] = 7.0;
                }
            }
            let zv = vec![0.1f32; n];
            forest.apply_evals(&zl, &zv);
        }
        let (_, _, _, lws, evals, dag_hits) = forest.finish_with_stats();
        assert!(dag_hits > 0, "expected transposition hit in Gomoku15 DAG");
        assert!(evals <= 32);
        assert!(lws[0].is_finite() && lws[0] >= 0.0);
    }

    #[test]
    fn test_pb_gumbel_dag_go9_cycle_and_ko_safe() {
        let s = crate::go9::Go9State::initial();
        let mut logits = vec![-2.0f32; crate::go9::N_ACTIONS];
        logits[20] = 3.0;
        logits[21] = 2.9;
        logits[crate::go9::PASS_ACTION] = 2.5;
        let mut forest = RustGumbelForest::new(
            GameKind::Go9,
            vec![GameState::Go9(s)],
            &logits,
            &[0.0f32],
            160,
            7.0,
            24,
            4,
            50.0,
            1.0,
            false,
            true,
            true,
            23,
        );
        while let Some((n, _, _)) = forest.next_pending_batch() {
            let mut zl = vec![-1.0f32; n * crate::go9::N_ACTIONS];
            for r in 0..n {
                zl[r * crate::go9::N_ACTIONS + 20] = 2.0;
                zl[r * crate::go9::N_ACTIONS + 21] = 2.0;
                zl[r * crate::go9::N_ACTIONS + crate::go9::PASS_ACTION] = 1.5;
            }
            let zv = vec![0.0f32; n];
            forest.apply_evals(&zl, &zv);
        }
        let (best, pis, vmix, lws, evals, _) = forest.finish_with_stats();
        assert!(evals <= 24);
        assert!(best[0] < crate::go9::N_ACTIONS);
        assert!(vmix[0].is_finite() && lws[0].is_finite());
        assert!((pis.iter().sum::<f64>() - 1.0).abs() < 1e-5);
    }

    #[test]
    fn test_pb_gumbel_dag_off_matches_vanilla() {
        let s = Gomoku15State::initial();
        let mut logits = vec![0.0f32; 225];
        for i in 0..16 {
            logits[i * 11] = (i as f32) * 0.08;
        }
        let mut f1 = RustGumbelForest::new(
            GameKind::Gomoku15,
            vec![GameState::Gomoku15(s.clone())],
            &logits,
            &[0.1f32],
            225,
            7.0,
            16,
            8,
            50.0,
            1.0,
            true,
            false,
            false,
            77,
        );
        let mut f2 = RustGumbelForest::new(
            GameKind::Gomoku15,
            vec![GameState::Gomoku15(s)],
            &logits,
            &[0.1f32],
            225,
            7.0,
            16,
            8,
            50.0,
            1.0,
            true,
            false,
            false,
            77,
        );
        while let Some((n, _, _)) = f1.next_pending_batch() {
            let n2 = f2.next_pending_batch().unwrap().0;
            assert_eq!(n, n2);
            let zl = vec![0.2f32; n * 225];
            let zv = vec![-0.05f32; n];
            f1.apply_evals(&zl, &zv);
            f2.apply_evals(&zl, &zv);
        }
        let (b1, p1, v1, lw1, e1, h1) = f1.finish_with_stats();
        let (b2, p2, v2, lw2, e2, h2) = f2.finish_with_stats();
        assert_eq!(h1, 0);
        assert_eq!(h2, 0);
        assert_eq!(b1, b2);
        assert_eq!(e1, e2);
        assert!((v1[0] - v2[0]).abs() < 1e-9);
        assert!((lw1[0] - lw2[0]).abs() < 1e-9);
        assert_eq!(p1, p2);
    }

    #[test]
    fn test_ews_flow_produces_dense_finite_log_work() {
        let s = crate::othello8::Othello8State::initial();
        let mut logits = vec![0.0f32; crate::othello8::N_ACTIONS];
        logits[19] = 1.0;
        let mut forest = RustGumbelForest::new(
            GameKind::Othello8,
            vec![GameState::Othello8(s)],
            &logits,
            &[0.05f32],
            64,
            7.0,
            16,
            16,
            50.0,
            1.0,
            true,
            true,
            true,
            17,
        );
        while let Some((n, _, _)) = forest.next_pending_batch() {
            let zl = vec![0.0f32; n * crate::othello8::N_ACTIONS];
            let zv = vec![0.1f32; n];
            forest.apply_evals(&zl, &zv);
        }
        let (_, _, _, lws, _, _) = forest.finish_with_stats();
        assert_eq!(lws.len(), 1);
        assert!(lws[0].is_finite() && lws[0] > 0.0 && lws[0] <= 8.0);
    }

    #[test]
    fn test_p0_01_dag_proven_transposition_backup() {
        let s = Gomoku15State::from_moves(
            crate::gomoku15::RULE_RENJU,
            &[80, 0, 100, 1, 130, 2],
        )
        .unwrap();
        let mut r_logits = vec![-12.0f32; 225];
        r_logits[51] = 1.0;
        r_logits[53] = 1.0;
        let mut forest = RustGumbelForest::new(
            GameKind::Gomoku15,
            vec![GameState::Gomoku15(s)],
            &r_logits,
            &[-1.0f32],
            225,
            7.0,
            512,
            2,
            50.0,
            1.0,
            false,
            true,
            true,
            17,
        );
        while let Some((n, toks, _)) = forest.next_pending_batch() {
            let mut zl = vec![-12.0f32; n * 225];
            let zv = vec![-1.0f32; n];
            for r in 0..n {
                let row = &toks[r * 225..(r + 1) * 225];
                // In Renju: offset 6 => Black to move, offset 9 => White to move
                let is_white = row[0] >= 9;
                if is_white {
                    zl[r * 225 + 3] = 6.0;
                } else {
                    zl[r * 225 + 51] = 6.0;
                    zl[r * 225 + 53] = 6.0;
                    zl[r * 225 + 54] = 1.0;
                }
            }
            forest.apply_evals(&zl, &zv);
        }
        let (best, pis, _, _, _, dag_hits) = forest.finish_with_stats();
        assert!(dag_hits > 0);
        // 51 avoids white winning on 3->4 (or equivalently proves better Q than polluted transposition);
        // regression against exact P0-01 counterexample where corrupted node_v_sum flipped root to 53
        assert_eq!(best[0], 51, "best={:?} p51={} p53={}", best[0], pis[51], pis[53]);
    }

    #[test]
    fn test_p2_04_terminal_root_exact_value() {
        let term_s = Gomoku15State::from_moves(
            crate::gomoku15::RULE_RENJU,
            &[110, 0, 111, 1, 112, 2, 113, 3, 114],
        )
        .unwrap();
        assert_eq!(term_s.terminal_value(), Some(-1.0));
        let logits = vec![0.0f32; 225];
        for (use_pb, use_dag) in [(true, true), (true, false), (false, true), (false, false)] {
            let forest = RustGumbelForest::new(
                GameKind::Gomoku15,
                vec![GameState::Gomoku15(term_s.clone())],
                &logits,
                &[0.75f32],
                225,
                7.0,
                16,
                4,
                50.0,
                1.0,
                false,
                use_pb,
                use_dag,
                17,
            );
            let (_, _, vmix, _, _, _) = forest.finish_with_stats();
            assert!((vmix[0] - (-1.0)).abs() < 1e-6, "use_pb={use_pb} use_dag={use_dag} got {}", vmix[0]);
        }
    }

    #[test]
    fn test_xq_p1_01_single_legal_move_terminal_exact_vmix() {
        let s = crate::xiangqi::XiangqiState::from_fen(
            "9/3rkr3/2c1ca3/9/9/9/9/9/4A4/3KC4 w - - 119 1",
        )
        .unwrap();
        let logits = vec![0.0f32; crate::xiangqi::N_ACTIONS];
        for use_pb in [true, false] {
            let mut forest = RustGumbelForest::new(
                GameKind::Xiangqi,
                vec![GameState::Xiangqi(Box::new(s.clone()))],
                &logits,
                &[0.75f32],
                400,
                0.0,
                32,
                16,
                50.0,
                1.0,
                false,
                use_pb,
                false,
                17,
            );
            while let Some((n, _, _)) = forest.next_pending_batch() {
                forest.apply_evals(
                    &vec![0.0f32; n * crate::xiangqi::N_ACTIONS],
                    &vec![0.75f32; n],
                );
            }
            let (best, _, vmix, _, evals, _) = forest.finish_with_stats();
            assert_eq!(best[0], 290);
            assert_eq!(evals, 1);
            assert!((vmix[0] - 0.0).abs() < 1e-6, "use_pb={use_pb} vmix={}", vmix[0]);
        }
    }
}
