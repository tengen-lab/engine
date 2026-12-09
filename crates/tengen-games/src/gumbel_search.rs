use std::collections::HashMap;
use rayon::prelude::*;

use crate::fe_search::{GameKind, GameState};

const BOUND_EPS: f64 = 1e-6;

/// How warm-reused root subtrees account for inherited node visits against the search budget.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum ReuseBudgetMode {
    /// Warm subtree visits are free bonus information; up to N new evaluations may run per move.
    #[default]
    NewEvals,
    /// Inherited root visits count toward the total N-node budget (matching Lc0 UCI `go nodes N`).
    /// DAG searches retain the new-evaluation budget because visits may be shared.
    TotalVisits,
}

/// Optional construction-time search controls (defaults reproduce exact baseline training/eval).
#[derive(Clone, Copy, Debug, PartialEq, Default)]
pub struct SearchOptions {
    pub reuse_budget_mode: ReuseBudgetMode,
    pub max_leaves_per_wave: usize,
    pub smart_pruning_factor: f64,
}

#[inline]
fn node_backup_value_from(node: &GNode, v_sum: f64, node_n: usize, use_pb: bool) -> f64 {
    let raw_mean = v_sum / (node_n.max(1) as f64);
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

#[inline]
fn node_backup_value(node: &GNode, use_pb: bool) -> f64 {
    node_backup_value_from(node, node.node_v_sum, node.node_n, use_pb)
}

#[inline]
fn node_real_backup_value(
    nodes: &[GNode],
    idx: usize,
    saved_q: &HashMap<usize, (usize, f64, Vec<f64>)>,
    use_pb: bool,
) -> f64 {
    let node = &nodes[idx];
    let (v_sum, node_n) = saved_q
        .get(&idx)
        .map_or((node.node_v_sum, node.node_n), |&(n, vs, _)| (vs, n));
    node_backup_value_from(node, v_sum, node_n, use_pb)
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
    reuse_budget_mode: ReuseBudgetMode,
    budget_credit: usize,
    root_q2: Vec<f64>,
    max_considered: usize,
    c_visit: f64,
    c_scale: f64,
    n_evals_per_root: usize,
    use_proof_bounds: bool,
    use_dag: bool,
    tt: HashMap<u64, Vec<usize>>,
    dag_hits: usize,
    is_warm_reused: bool,
    phase_budget_left: usize,
    eliminated: Vec<bool>,
    exhaustion_settled: bool,
    max_leaves_per_wave: usize,
    smart_pruning_factor: f64,
    smart_pruned: bool,
}

#[derive(Clone)]
pub struct ExtractedSubtree {
    pub kind: GameKind,
    pub max_moves: u16,
    pub komi: f64,
    pub use_proof_bounds: bool,
    pub use_dag: bool,
    nodes: Vec<GNode>,
}

impl ExtractedSubtree {
    pub fn node_count(&self) -> usize {
        self.nodes.len()
    }

    pub fn root_visits_sum(&self) -> usize {
        self.nodes.first().map_or(0, |r| r.visits.iter().sum())
    }

    pub fn root_state(&self) -> &GameState {
        &self.nodes[0].state
    }

    pub fn best_admissible_logit_action(&self) -> usize {
        let root = &self.nodes[0];
        let adm = if self.use_proof_bounds {
            Some(admissible_gumbel_edges(root))
        } else {
            None
        };
        let mut best_a = root.acts[0];
        let mut best_lp = f64::NEG_INFINITY;
        for (k, &a) in root.acts.iter().enumerate() {
            if adm.as_ref().map_or(true, |v| v[k]) && root.logits[k] > best_lp {
                best_lp = root.logits[k];
                best_a = a;
            }
        }
        best_a
    }

    /// Runtime structural and minimax bound consistency check (fail-closed safety guard).
    pub fn validate_invariants(&self) -> bool {
        if self.nodes.is_empty() || self.nodes[0].is_terminal || self.nodes[0].acts.is_empty() {
            return false;
        }
        if collect_postorder_acyclic(&self.nodes).is_none() {
            return false;
        }
        const EPS: f64 = 1e-6;
        for nd in &self.nodes {
            if !nd.v_raw.is_finite()
                || !nd.node_v_sum.is_finite()
                || !nd.l.is_finite()
                || !nd.u.is_finite()
            {
                return false;
            }
            if nd.is_terminal {
                if !nd.acts.is_empty() || !nd.children.is_empty() {
                    return false;
                }
                if self.use_proof_bounds && (nd.l - nd.u).abs() > EPS {
                    return false;
                }
                continue;
            }
            let k = nd.acts.len();
            if nd.logits.len() != k
                || nd.pi_prior.len() != k
                || nd.q_sum.len() != k
                || nd.visits.len() != k
                || nd.l_child.len() != k
                || nd.u_child.len() != k
                || nd.children.len() != k
            {
                return false;
            }
            if self.use_proof_bounds && (nd.l < -1.0 - EPS || nd.u > 1.0 + EPS || nd.l > nd.u + EPS)
            {
                return false;
            }
            for e in 0..k {
                if !nd.logits[e].is_finite()
                    || !nd.pi_prior[e].is_finite()
                    || !nd.q_sum[e].is_finite()
                    || !nd.l_child[e].is_finite()
                    || !nd.u_child[e].is_finite()
                {
                    return false;
                }
                if self.use_proof_bounds && nd.l_child[e] > nd.u_child[e] + EPS {
                    return false;
                }
                if let Some(c_idx) = nd.children[e] {
                    if nd.visits[e] == 0 {
                        return false;
                    }
                    if self.use_proof_bounds {
                        let child = &self.nodes[c_idx];
                        let exp_lo = (-child.u).clamp(-1.0, 1.0);
                        let exp_hi = (-child.l).clamp(-1.0, 1.0);
                        if (nd.l_child[e] - exp_lo).abs() > EPS
                            || (nd.u_child[e] - exp_hi).abs() > EPS
                        {
                            return false;
                        }
                    }
                }
            }
        }
        true
    }
}

fn collect_postorder_acyclic(nodes: &[GNode]) -> Option<Vec<usize>> {
    let n = nodes.len();
    if n == 0 {
        return None;
    }
    let mut color = vec![0u8; n];
    let mut post = Vec::with_capacity(n);
    let mut stack: Vec<(usize, bool)> = vec![(0, false)];
    while let Some((u, exit)) = stack.pop() {
        if exit {
            if color[u] == 1 {
                color[u] = 2;
                post.push(u);
            }
            continue;
        }
        match color[u] {
            0 => {
                color[u] = 1;
                stack.push((u, true));
                for &c_opt in &nodes[u].children {
                    if let Some(c) = c_opt {
                        if c == 0 || c >= n || color[c] == 1 {
                            return None;
                        }
                        if color[c] == 0 {
                            stack.push((c, false));
                        }
                    }
                }
            }
            1 => return None,
            _ => {}
        }
    }
    if post.len() != n {
        return None;
    }
    Some(post)
}

fn refresh_subtree_bounds_postorder(nodes: &mut [GNode], use_proof_bounds: bool) -> Option<()> {
    let post = collect_postorder_acyclic(nodes)?;
    if !use_proof_bounds {
        return Some(());
    }
    for &u in &post {
        if nodes[u].is_terminal || nodes[u].acts.is_empty() {
            continue;
        }
        for e in 0..nodes[u].children.len() {
            if let Some(c_idx) = nodes[u].children[e] {
                let lo_edge = (-nodes[c_idx].u).clamp(-1.0, 1.0);
                let hi_edge = (-nodes[c_idx].l).clamp(-1.0, 1.0);
                nodes[u].l_child[e] = nodes[u].l_child[e].max(lo_edge);
                nodes[u].u_child[e] = nodes[u].u_child[e].min(hi_edge);
            }
        }
        let best_l = nodes[u]
            .l_child
            .iter()
            .copied()
            .fold(f64::NEG_INFINITY, f64::max)
            .clamp(-1.0, 1.0);
        let best_u = nodes[u]
            .u_child
            .iter()
            .copied()
            .fold(f64::NEG_INFINITY, f64::max)
            .clamp(-1.0, 1.0);
        nodes[u].l = nodes[u].l.max(best_l);
        nodes[u].u = nodes[u].u.min(best_u);
    }
    Some(())
}

fn maybe_resolve_single_move_terminal_root(nodes: &mut Vec<GNode>, max_moves: u16, komi: f64) {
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
}

pub enum RootInit<'a> {
    Cold {
        state: GameState,
        logits: &'a [f32],
        v_raw: f32,
    },
    Warm(ExtractedSubtree),
}

#[derive(Clone)]
struct GumbelPending {
    tree_idx: usize,
    path: Vec<(usize, usize)>,
    state: GameState,
    acts: Vec<usize>,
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

pub fn admissible_gumbel_edges_from_bounds(
    l: f64,
    u: f64,
    l_child: &[f64],
    u_child: &[f64],
) -> Vec<bool> {
    let k_len = l_child.len();
    if k_len == 0 {
        return Vec::new();
    }
    if l >= u - BOUND_EPS {
        let mut adm: Vec<bool> = (0..k_len)
            .map(|k| l_child[k] >= u - BOUND_EPS)
            .collect();
        if !adm.iter().any(|&b| b) {
            let best_l = l_child
                .iter()
                .copied()
                .fold(f64::NEG_INFINITY, f64::max);
            for k in 0..k_len {
                adm[k] = l_child[k] >= best_l - BOUND_EPS;
            }
        }
        return adm;
    }
    let mut adm = vec![false; k_len];
    let mut any_not_lost = false;
    for k in 0..k_len {
        if u_child[k] >= l - BOUND_EPS {
            adm[k] = true;
            if u_child[k] > -1.0 + BOUND_EPS {
                any_not_lost = true;
            }
        }
    }
    if any_not_lost {
        for k in 0..k_len {
            if adm[k] && u_child[k] <= -1.0 + BOUND_EPS {
                adm[k] = false;
            }
        }
    }
    if !adm.iter().any(|&b| b) {
        let best_u = u_child
            .iter()
            .copied()
            .fold(f64::NEG_INFINITY, f64::max);
        for k in 0..k_len {
            adm[k] = u_child[k] >= best_u - BOUND_EPS;
        }
    }
    adm
}

fn admissible_gumbel_edges(node: &GNode) -> Vec<bool> {
    admissible_gumbel_edges_from_bounds(node.l, node.u, &node.l_child, &node.u_child)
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

fn select_non_root_edge_excluding(
    node: &GNode,
    node_idx: usize,
    c_visit: f64,
    c_scale: f64,
    use_proof_bounds: bool,
    queued_edges: Option<&[(usize, usize)]>,
) -> Option<usize> {
    let (_, pi_imp, _) = compute_v_mix_and_completed(node, c_visit, c_scale, use_proof_bounds);
    let sum_n: usize = node.visits.iter().sum();
    let denom = (1 + sum_n) as f64;
    let adm = if use_proof_bounds {
        Some(admissible_gumbel_edges(node))
    } else {
        None
    };

    let is_blocked = |k: usize| queued_edges.map_or(false, |blk| blk.contains(&(node_idx, k)));
    let mut best_k = None;
    let mut best_sc = f64::NEG_INFINITY;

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
        if best_k.is_none() || sc > best_sc {
            best_sc = sc;
            best_k = Some(k);
        }
    }
    if let Some(k) = best_k {
        return (!is_blocked(k)).then_some(k);
    }

    // Fallback: all admissible edges are already solved; pick highest-deficit admissible edge
    // unless it is currently blocked in this wave.
    let mut best_fb = None;
    let mut best_fb_sc = f64::NEG_INFINITY;
    for k in 0..node.acts.len() {
        let is_adm = adm.as_ref().map_or(true, |a| a[k]);
        if !is_adm {
            continue;
        }
        let sc = pi_imp[k] - (node.visits[k] as f64) / denom;
        if best_fb.is_none() || sc > best_fb_sc {
            best_fb_sc = sc;
            best_fb = Some(k);
        }
    }
    best_fb.filter(|&k| !is_blocked(k))
}

#[cfg(test)]
fn select_non_root_edge(
    node: &GNode,
    c_visit: f64,
    c_scale: f64,
    use_proof_bounds: bool,
) -> usize {
    select_non_root_edge_excluding(node, 0, c_visit, c_scale, use_proof_bounds, None).unwrap_or(0)
}

#[inline]
fn snapshot_vl_node(
    nodes: &[GNode],
    saved_q: &mut HashMap<usize, (usize, f64, Vec<f64>)>,
    idx: usize,
) {
    saved_q.entry(idx).or_insert_with(|| {
        (
            nodes[idx].node_n,
            nodes[idx].node_v_sum,
            nodes[idx].q_sum.clone(),
        )
    });
}

fn real_backup_path(
    tree: &mut GumbelTree,
    saved_q: &mut HashMap<usize, (usize, f64, Vec<f64>)>,
    path: &[(usize, usize)],
    leaf_val: f64,
) {
    backup_path(tree, path, leaf_val);
    if !saved_q.is_empty() {
        let mut val = -leaf_val;
        for &(node_idx, edge_idx) in path.iter().rev() {
            if let Some((orig_n, orig_v_sum, orig_q_sum)) = saved_q.get_mut(&node_idx) {
                orig_q_sum[edge_idx] += val;
                *orig_v_sum += val;
                *orig_n += 1;
            }
            val = -val;
        }
    }
}

fn maybe_smart_prune_final_phase(
    tree: &mut GumbelTree,
    budget_left: usize,
    max_moves: u16,
) -> bool {
    if tree.smart_pruning_factor < 1.0 {
        return false;
    }
    let root = &tree.nodes[0];
    if tree.smart_pruned
        || budget_left == 0
        || tree.phases_left > 1
        || tree.active_edges.len() != 2
        || !tree.gumbels.iter().all(|&g| g == 0.0)
        || (tree.use_proof_bounds && root.l >= root.u - BOUND_EPS)
    {
        return false;
    }
    let (e0, e1) = (tree.active_edges[0], tree.active_edges[1]);
    let dominates = |a: usize, b: usize| {
        tree.use_proof_bounds && root.l_child[a] >= root.u_child[b] - BOUND_EPS
    };
    let winner = if dominates(e0, e1) {
        e0
    } else if dominates(e1, e0) {
        e1
    } else {
        let n_min = (tree.phase_target / 2).max(32);
        if root.visits[e0] < n_min || root.visits[e1] < n_min {
            return false;
        }
        let eff_budget =
            if tree.is_warm_reused { budget_left.min(tree.phase_budget_left) } else { budget_left };
        if eff_budget == 0 {
            return false;
        }

        let remaining = |k: usize| tree.phase_target.saturating_sub(root.visits[k]).min(eff_budget);
        let end_n0 = root.visits[e0] + remaining(e0);
        let end_n1 = root.visits[e1] + remaining(e1);
        let max_n = root.visits.iter().copied().max().unwrap_or(0);
        let end_n =
            if tree.is_warm_reused { end_n0.min(end_n1) } else { max_n.max(end_n0.max(end_n1)) };
        let scale_now = (tree.c_visit + max_n as f64) * tree.c_scale;
        let scale_end = (tree.c_visit + end_n as f64) * tree.c_scale;
        let score = |k: usize, scale: f64, q: f64| root.logits[k] + scale * 0.5 * (q + 1.0);
        let q0 = completed_q_edge(root, e0, root.v_raw, tree.use_proof_bounds);
        let q1 = completed_q_edge(root, e1, root.v_raw, tree.use_proof_bounds);
        let (a, b) =
            if score(e0, scale_end, q0) >= score(e1, scale_end, q1) { (e0, e1) } else { (e1, e0) };
        if root.visits[a] < root.visits[b] {
            return false;
        }
        if tree.use_proof_bounds
            && (root.u_child[a] <= -1.0 + BOUND_EPS
                || root.l_child[b] >= root.u_child[b] - BOUND_EPS)
        {
            return false;
        }

        let shifted_q = |k: usize, bound_val: f64| {
            let n = root.visits[k] as f64;
            let eff = (remaining(k) as f64) / tree.smart_pruning_factor;
            ((root.q_sum[k] + eff * bound_val) / (n + eff))
                .clamp(root.l_child[k], root.u_child[k])
        };
        let low = shifted_q(a, root.l_child[a]);
        let high = shifted_q(b, root.u_child[b]);
        if ![scale_now, scale_end].iter().all(|&s| score(a, s, low) > score(b, s, high)) {
            return false;
        }
        if let GameState::Xiangqi(state) = &root.state {
            if state.step_clone(root.acts[a]).has_immediate_loss_reply(max_moves) {
                return false;
            }
        }
        a
    };
    tree.smart_pruned = true;
    tree.active_edges = vec![winner];
    tree.phase_budget_left = 0;
    true
}

fn backup_path(tree: &mut GumbelTree, path: &[(usize, usize)], leaf_val: f64) {
    if !tree.root_q2.is_empty() {
        tree.root_q2[path[0].1] += leaf_val * leaf_val;
    }
    // leaf_val is from leaf child's own turn-to-move perspective; immediate parent receives -leaf_val
    let mut val = -leaf_val;
    for &(node_idx, edge_idx) in path.iter().rev() {
        let nd = &mut tree.nodes[node_idx];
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

#[inline]
fn future_halving_reserve(m: usize) -> usize {
    let mut cur = m / 2;
    let mut res = 0usize;
    while cur > 1 {
        res += cur;
        cur /= 2;
    }
    res
}

fn waterfill_target_for_budget(visits: &[usize], active: &[usize], budget: usize) -> usize {
    let v_min = active.iter().map(|&k| visits[k]).min().unwrap_or(0);
    if active.is_empty() || budget == 0 {
        return v_min;
    }
    let mut sorted: Vec<usize> = active.iter().map(|&k| visits[k]).collect();
    sorted.sort_unstable();
    let m = sorted.len();
    let mut best_t = v_min;
    let mut used = 0usize;
    let mut i = 0usize;
    while i < m {
        let cur = sorted[i];
        while i < m && sorted[i] == cur {
            i += 1;
        }
        let count_at_or_below = i;
        if i == m {
            let extra = (budget - used) / m;
            best_t = cur + extra;
            break;
        }
        let nxt = sorted[i];
        let step_cost = (nxt - cur).saturating_mul(count_at_or_below);
        if used + step_cost <= budget {
            used += step_cost;
            best_t = nxt;
        } else {
            best_t = cur + (budget - used) / count_at_or_below;
            break;
        }
    }
    if best_t <= v_min {
        v_min + 1
    } else {
        best_t
    }
}

fn configure_warm_phase(tree: &mut GumbelTree, rem_budget: usize) {
    let m = tree.active_edges.len();
    if m == 0 || rem_budget == 0 {
        tree.phase_budget_left = 0;
        tree.phase_target = 0;
        return;
    }
    if m == 1 {
        let k = tree.active_edges[0];
        tree.phases_left = 1;
        tree.phase_budget_left = rem_budget;
        tree.phase_target = tree.nodes[0].visits[k] + rem_budget;
        return;
    }
    let p = tree.phases_left.max(1);
    let visits = &tree.nodes[0].visits;
    let v_min = tree.active_edges.iter().map(|&k| visits[k]).min().unwrap_or(0);
    let d = tree
        .active_edges
        .iter()
        .filter(|&&k| visits[k] == v_min)
        .count()
        .max(1);
    let reserve = if p > 1 { future_halving_reserve(m) } else { 0 };
    let max_spend = rem_budget.saturating_sub(reserve);
    let a_cap = max_spend
        .min((rem_budget / p).max(d))
        .max(1)
        .min(rem_budget);
    tree.phase_budget_left = a_cap;
    tree.phase_target = waterfill_target_for_budget(visits, &tree.active_edges, a_cap);
}

fn completed_q_edge(root: &GNode, k: usize, v_mix: f64, use_proof_bounds: bool) -> f64 {
    let nk = root.visits[k];
    if nk > 0 {
        let qv = root.q_sum[k] / (nk as f64);
        if use_proof_bounds {
            qv.clamp(root.l_child[k], root.u_child[k])
        } else {
            qv
        }
    } else if use_proof_bounds {
        v_mix.clamp(root.l_child[k], root.u_child[k])
    } else {
        v_mix
    }
}

fn most_visited_action(
    root: &GNode,
    admissible: Option<&[bool]>,
    score: impl Fn(usize) -> f64,
) -> usize {
    let k = (0..root.acts.len())
        .filter(|&k| admissible.is_none_or(|mask| mask[k]))
        .max_by(|&a, &b| {
            root.visits[a]
                .cmp(&root.visits[b])
                .then_with(|| score(a).total_cmp(&score(b)))
                .then_with(|| b.cmp(&a))
        })
        .expect("nonempty admissible root");
    root.acts[k]
}

fn score_edges_with_common_scale(
    root: &GNode,
    gumbels: &[f64],
    edges: &[usize],
    min_n: usize,
    c_visit: f64,
    c_scale: f64,
    use_proof_bounds: bool,
    v_mix: f64,
) -> Vec<(f64, usize)> {
    let scale = (c_visit + (min_n as f64)) * c_scale;
    let mut scored: Vec<(f64, usize)> = edges
        .iter()
        .map(|&k| {
            let qk = completed_q_edge(root, k, v_mix, use_proof_bounds);
            let sq = scale * (0.5 * (qk + 1.0));
            (gumbels[k] + root.logits[k] + sq, k)
        })
        .collect();
    scored.sort_by(|a, b| b.0.total_cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
    scored
}

fn init_warm_halving_schedule(tree: &mut GumbelTree) {
    let k_len = tree.nodes[0].acts.len();
    let rem_budget = tree.n_evals_per_root.saturating_sub(tree.used_evals());
    if rem_budget == 0
        || k_len <= 1
        || (tree.use_proof_bounds && tree.nodes[0].l >= tree.nodes[0].u - BOUND_EPS)
    {
        tree.active_edges.clear();
        tree.phase_target = 0;
        tree.phases_left = 0;
        tree.phase_budget_left = 0;
        return;
    }

    let pool: Vec<usize> = if tree.use_proof_bounds {
        let root = &tree.nodes[0];
        let adm = admissible_gumbel_edges(root);
        let mut p = Vec::new();
        for k in 0..k_len {
            if !adm[k] {
                tree.eliminated[k] = true;
            } else if root.l_child[k] < root.u_child[k] - BOUND_EPS {
                p.push(k);
            }
        }
        p
    } else {
        (0..k_len).collect()
    };

    if pool.is_empty() {
        tree.active_edges.clear();
        tree.phase_target = 0;
        tree.phases_left = 0;
        tree.phase_budget_left = 0;
        return;
    }
    if pool.len() == 1 {
        tree.active_edges = pool;
        configure_warm_phase(tree, rem_budget);
        return;
    }

    let cap_m = pool
        .len()
        .min(tree.max_considered)
        .min(((rem_budget + 1) / 2).max(2))
        .min(pool.len());
    let root = &tree.nodes[0];
    let mut ranked: Vec<(f64, usize)> = pool
        .into_iter()
        .map(|k| (tree.gumbels[k] + root.logits[k], k))
        .collect();
    if tree.reuse_budget_mode == ReuseBudgetMode::TotalVisits && rem_budget < 32 {
        ranked.sort_by(|a, b| {
            root.visits[b.1].cmp(&root.visits[a.1])
                .then_with(|| b.0.total_cmp(&a.0))
                .then_with(|| a.1.cmp(&b.1))
        });
    } else {
        ranked.sort_by(|a, b| b.0.total_cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
    }
    ranked.truncate(cap_m);
    tree.active_edges = ranked.into_iter().map(|(_, k)| k).collect();

    let mut p = 0usize;
    let mut mc = tree.active_edges.len();
    while mc > 1 {
        p += 1;
        if mc == 2 {
            break;
        }
        mc /= 2;
    }
    tree.phases_left = p.max(1);
    configure_warm_phase(tree, rem_budget);
}

fn init_halving_schedule(tree: &mut GumbelTree) {
    if tree.is_warm_reused {
        init_warm_halving_schedule(tree);
        return;
    }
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

impl GumbelTree {
    #[inline]
    fn used_evals(&self) -> usize {
        let new = if self.use_dag { self.nn_evals_used } else { self.sims_used };
        match self.reuse_budget_mode {
            ReuseBudgetMode::NewEvals => new,
            ReuseBudgetMode::TotalVisits => self.budget_credit + new,
        }
    }
}

fn prune_and_refill_warm_active(tree: &mut GumbelTree) {
    if !tree.use_proof_bounds || tree.active_edges.is_empty() {
        return;
    }
    let root = &tree.nodes[0];
    if root.acts.len() <= 1 || tree.phases_left == 0 || root.l >= root.u - BOUND_EPS {
        tree.active_edges.clear();
        tree.phase_budget_left = 0;
        return;
    }
    let orig_len = tree.active_edges.len();
    let adm = admissible_gumbel_edges(root);
    let mut kept = Vec::with_capacity(orig_len);
    for &k in &tree.active_edges {
        if !adm[k] {
            tree.eliminated[k] = true;
        } else if root.l_child[k] < root.u_child[k] - BOUND_EPS {
            kept.push(k);
        }
    }
    tree.active_edges = kept;

    if tree.active_edges.len() < orig_len {
        let mut in_active = vec![false; root.acts.len()];
        for &k in &tree.active_edges {
            in_active[k] = true;
        }
        let mut cands: Vec<(u8, f64, usize)> = (0..root.acts.len())
            .filter(|&k| {
                !in_active[k]
                    && !tree.eliminated[k]
                    && adm[k]
                    && root.l_child[k] < root.u_child[k] - BOUND_EPS
            })
            .map(|k| {
                let fresh = if root.visits[k] == 0 { 0u8 } else { 1u8 };
                (fresh, tree.gumbels[k] + root.logits[k], k)
            })
            .collect();
        cands.sort_by(|a, b| {
            a.0.cmp(&b.0)
                .then_with(|| b.1.total_cmp(&a.1))
                .then_with(|| a.2.cmp(&b.2))
        });
        let need = orig_len - tree.active_edges.len();
        for (_, _, k) in cands.into_iter().take(need) {
            tree.active_edges.push(k);
        }
        if tree.active_edges.is_empty() {
            tree.phase_budget_left = 0;
        } else if tree.phase_budget_left > 0 {
            tree.phase_target = waterfill_target_for_budget(
                &root.visits,
                &tree.active_edges,
                tree.phase_budget_left,
            );
        }
    }
}

fn settle_warm_phase_if_due(tree: &mut GumbelTree) {
    prune_and_refill_warm_active(tree);
    if tree.active_edges.is_empty() || tree.exhaustion_settled {
        return;
    }
    let root = &tree.nodes[0];
    let all_done = tree
        .active_edges
        .iter()
        .all(|&k| root.visits[k] >= tree.phase_target);
    let phase_done = all_done || tree.phase_budget_left == 0;
    if !phase_done {
        return;
    }

    if tree.active_edges.len() > 1 {
        let (v_mix, _, _) = compute_v_mix_and_completed(
            root,
            tree.c_visit,
            tree.c_scale,
            tree.use_proof_bounds,
        );
        let min_n = tree
            .active_edges
            .iter()
            .map(|&k| root.visits[k])
            .min()
            .unwrap_or(0);
        let scored = score_edges_with_common_scale(
            root,
            &tree.gumbels,
            &tree.active_edges,
            min_n,
            tree.c_visit,
            tree.c_scale,
            tree.use_proof_bounds,
            v_mix,
        );
        let keep = (scored.len() / 2).max(1);
        for &(_, k_drop) in &scored[keep..] {
            tree.eliminated[k_drop] = true;
        }
        tree.active_edges = scored.into_iter().take(keep).map(|(_, k)| k).collect();
    }

    let used = tree.used_evals();
    if used >= tree.n_evals_per_root || (tree.use_dag && tree.sims_used >= tree.n_evals_per_root * 3)
    {
        tree.phase_budget_left = 0;
        tree.exhaustion_settled = true;
        return;
    }
    if tree.phases_left > 1 {
        tree.phases_left -= 1;
    }
    configure_warm_phase(tree, tree.n_evals_per_root - used);
}

fn prune_and_refill_active(tree: &mut GumbelTree) {
    if !tree.use_proof_bounds {
        return;
    }
    let root = &tree.nodes[0];
    let used = tree.used_evals();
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
    if tree.is_warm_reused {
        settle_warm_phase_if_due(tree);
        return;
    }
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
    let used = tree.used_evals();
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
                let qk = completed_q_edge(root, k, root.v_raw, tree.use_proof_bounds);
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
        let n_acts = kind.n_actions();
        let root_inits: Vec<RootInit<'_>> = roots
            .into_iter()
            .enumerate()
            .map(|(i, st)| RootInit::Cold {
                state: st,
                logits: &logits_root[i * n_acts..(i + 1) * n_acts],
                v_raw: v_root[i],
            })
            .collect();
        Self::new_with_subtrees(
            kind,
            root_inits,
            max_moves,
            komi,
            n_evals_per_root,
            max_considered_actions,
            c_visit,
            c_scale,
            add_gumbel,
            use_proof_bounds,
            use_dag,
            seed,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn new_with_subtrees(
        kind: GameKind,
        root_inits: Vec<RootInit<'_>>,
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
        Self::new_with_subtrees_opts(
            kind,
            root_inits,
            max_moves,
            komi,
            n_evals_per_root,
            max_considered_actions,
            c_visit,
            c_scale,
            add_gumbel,
            use_proof_bounds,
            use_dag,
            seed,
            SearchOptions::default(),
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn new_with_subtrees_opts(
        kind: GameKind,
        root_inits: Vec<RootInit<'_>>,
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
        opts: SearchOptions,
    ) -> Self {
        let n_trees = root_inits.len();
        let n_acts = kind.n_actions();
        let mut trees = Vec::with_capacity(n_trees);
        let mut initial_evals = 0usize;
        let reuse_budget_mode = if use_dag {
            ReuseBudgetMode::NewEvals
        } else {
            opts.reuse_budget_mode
        };
        for (i, init) in root_inits.into_iter().enumerate() {
            let mut rng_state =
                seed ^ ((i as u64).wrapping_add(1).wrapping_mul(0x9e37_79b9_7f4a_7c15));
            match init {
                RootInit::Warm(mut sub) => {
                    assert_eq!(sub.kind, kind, "ExtractedSubtree game kind mismatch");
                    assert_eq!(
                        sub.max_moves, max_moves,
                        "ExtractedSubtree max_moves mismatch"
                    );
                    assert!(
                        sub.komi == komi,
                        "ExtractedSubtree komi mismatch"
                    );
                    assert_eq!(
                        sub.use_proof_bounds, use_proof_bounds,
                        "ExtractedSubtree use_proof_bounds mismatch"
                    );
                    assert_eq!(sub.use_dag, use_dag, "ExtractedSubtree use_dag mismatch");
                    assert!(
                        !sub.nodes.is_empty(),
                        "ExtractedSubtree must contain at least a root node"
                    );
                    let budget_credit = if reuse_budget_mode == ReuseBudgetMode::TotalVisits {
                        sub.nodes[0].node_n.min(n_evals_per_root)
                    } else {
                        0
                    };
                    maybe_resolve_single_move_terminal_root(&mut sub.nodes, max_moves, komi);
                    let n_a = sub.nodes[0].acts.len();
                    let gumbels: Vec<f64> = if add_gumbel {
                        (0..n_a).map(|_| sample_gumbel(&mut rng_state)).collect()
                    } else {
                        vec![0.0; n_a]
                    };
                    let mut tt: HashMap<u64, Vec<usize>> = HashMap::new();
                    if use_dag {
                        for (idx, nd) in sub.nodes.iter().enumerate() {
                            if !nd.is_terminal {
                                tt.entry(state_hash(&nd.state)).or_default().push(idx);
                            }
                        }
                    }
                    let mut tree = GumbelTree {
                        nodes: sub.nodes,
                        gumbels,
                        active_edges: Vec::new(),
                        phase_target: 0,
                        phases_left: 0,
                        sims_used: 0,
                        nn_evals_used: 0,
                        reuse_budget_mode,
                        budget_credit,
                        root_q2: Vec::new(),
                        max_considered: max_considered_actions.max(2),
                        c_visit,
                        c_scale,
                        n_evals_per_root,
                        use_proof_bounds,
                        use_dag,
                        tt,
                        dag_hits: 0,
                        is_warm_reused: true,
                        phase_budget_left: 0,
                        eliminated: vec![false; n_a],
                        exhaustion_settled: false,
                        max_leaves_per_wave: 0,
                        smart_pruning_factor: 0.0,
                        smart_pruned: false,
                    };
                    init_halving_schedule(&mut tree);
                    trees.push(tree);
                }
                RootInit::Cold {
                    state: st,
                    logits: l_slice,
                    v_raw,
                } => {
                    assert!(
                        l_slice.len() >= n_acts,
                        "cold root logits slice smaller than n_acts"
                    );
                    initial_evals += 1;
                    let acts = st.legal_actions(max_moves);
                    let logits: Vec<f64> = acts.iter().map(|&a| l_slice[a] as f64).collect();
                    let pi_prior = softmax_slice(&logits);
                    let n_a = acts.len();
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
                            (v_raw as f64).clamp(-1.0, 1.0)
                        } else {
                            v_raw as f64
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
                    maybe_resolve_single_move_terminal_root(&mut nodes, max_moves, komi);
                    let mut tt: HashMap<u64, Vec<usize>> = HashMap::new();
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
                        reuse_budget_mode,
                        budget_credit: 0,
                        root_q2: Vec::new(),
                        max_considered: max_considered_actions.max(2),
                        c_visit,
                        c_scale,
                        n_evals_per_root,
                        use_proof_bounds,
                        use_dag,
                        tt,
                        dag_hits: 0,
                        is_warm_reused: false,
                        phase_budget_left: 0,
                        eliminated: Vec::new(),
                        exhaustion_settled: false,
                        max_leaves_per_wave: 0,
                        smart_pruning_factor: 0.0,
                        smart_pruned: false,
                    };
                    init_halving_schedule(&mut tree);
                    trees.push(tree);
                }
            }
        }
        let mut forest = Self {
            kind,
            max_moves,
            komi,
            n_evals_per_root,
            trees,
            pending: Vec::new(),
            total_evals: initial_evals,
            wave_iters: 0,
            max_iters: n_evals_per_root * 6 + 16,
        };
        if opts.max_leaves_per_wave >= 1 || opts.smart_pruning_factor >= 1.0 {
            forest.set_ladder_fast_search(opts.max_leaves_per_wave, opts.smart_pruning_factor);
        }
        forest
    }

    pub fn set_ladder_fast_search(&mut self, max_leaves_per_wave: usize, smart_pruning_factor: f64) {
        for tree in &mut self.trees {
            tree.max_leaves_per_wave = max_leaves_per_wave;
            if smart_pruning_factor >= 1.0 {
                tree.smart_pruning_factor = smart_pruning_factor;
                if tree.root_q2.is_empty() {
                    // Previously untracked visits contribute at most one squared value each.
                    tree.root_q2 = tree.nodes[0].visits.iter().map(|&n| n as f64).collect();
                }
            } else {
                tree.smart_pruning_factor = 0.0;
                tree.root_q2.clear();
            }
        }
    }

    pub fn extract_subtree(
        &self,
        tree_idx: usize,
        action_path: &[usize],
        expected_state: Option<&GameState>,
    ) -> Option<ExtractedSubtree> {
        let tree = self.trees.get(tree_idx)?;
        if action_path.is_empty() || tree.nodes.is_empty() {
            return None;
        }
        if tree.use_dag && self.kind != GameKind::Othello8 {
            return None;
        }
        let mut cur = 0usize;
        for &act in action_path {
            let node = tree.nodes.get(cur)?;
            let edge_idx = node.acts.iter().position(|&a| a == act)?;
            cur = node.children.get(edge_idx).copied().flatten()?;
        }
        let target = tree.nodes.get(cur)?;
        if target.is_terminal || target.acts.is_empty() {
            return None;
        }
        if let Some(exp) = expected_state {
            if !target.state.states_exact_equiv(exp) {
                return None;
            }
        }
        let mut remap: Vec<Option<usize>> = vec![None; tree.nodes.len()];
        let mut order: Vec<usize> = Vec::new();
        remap[cur] = Some(0);
        order.push(cur);
        let mut q_idx = 0usize;
        while q_idx < order.len() {
            let old_idx = order[q_idx];
            q_idx += 1;
            for &c_opt in &tree.nodes[old_idx].children {
                if let Some(c_old) = c_opt {
                    if remap[c_old].is_none() {
                        let new_id = order.len();
                        remap[c_old] = Some(new_id);
                        order.push(c_old);
                    }
                }
            }
        }
        let mut new_nodes = Vec::with_capacity(order.len());
        for &old_idx in &order {
            let mut nd = tree.nodes[old_idx].clone();
            for c in &mut nd.children {
                *c = c.and_then(|old_c| remap[old_c]);
            }
            new_nodes.push(nd);
        }
        if let GameState::Go9(ref mut gs) = new_nodes[0].state {
            gs.consolidate_history_in_place();
        }
        refresh_subtree_bounds_postorder(&mut new_nodes, tree.use_proof_bounds)?;
        let sub = ExtractedSubtree {
            kind: self.kind,
            max_moves: self.max_moves,
            komi: self.komi,
            use_proof_bounds: tree.use_proof_bounds,
            use_dag: tree.use_dag,
            nodes: new_nodes,
        };
        debug_assert!(
            sub.validate_invariants(),
            "ExtractedSubtree invariant violation"
        );
        if !sub.validate_invariants() {
            return None;
        }
        Some(sub)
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
                    let used = tree.used_evals();
                    if tree.smart_pruned {
                        return (false, Vec::new());
                    }
                    if used >= tree.n_evals_per_root
                        || (tree.use_dag && tree.sims_used >= tree.n_evals_per_root * 3)
                    {
                        if tree.is_warm_reused {
                            settle_warm_phase_if_due(tree);
                        }
                        return (false, Vec::new());
                    }
                    if tree.use_proof_bounds
                        && tree.nodes[0].l >= tree.nodes[0].u - BOUND_EPS
                    {
                        tree.active_edges.clear();
                        tree.phase_budget_left = 0;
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
                    if maybe_smart_prune_final_phase(tree, budget_left, max_moves) {
                        return (false, Vec::new());
                    }
                    let multi_leaf = tree.max_leaves_per_wave >= 1;
                    let wave_cap = if multi_leaf {
                        tree.max_leaves_per_wave.min(budget_left)
                    } else {
                        usize::MAX
                    };
                    if multi_leaf && wave_cap == 0 {
                        return (false, Vec::new());
                    }
                    let max_passes = if multi_leaf {
                        wave_cap.saturating_mul(4).max(1)
                    } else {
                        1
                    };
                    let mut wave_dag_hits = 0usize;
                    let mut queued_edges: Vec<(usize, usize)> = Vec::new();
                    let mut vl_edges: Vec<(usize, usize)> = Vec::new();
                    let mut saved_q: HashMap<usize, (usize, f64, Vec<f64>)> = HashMap::new();
                    let mut per_root_queued = if multi_leaf {
                        vec![0usize; tree.nodes[0].acts.len()]
                    } else {
                        Vec::new()
                    };

                    let mut stalled = vec![false; per_root_queued.len()];
                    'wave: for _ in 0..max_passes {
                        let prev_picks = picks.len();
                        let prev_budget = budget_left;
                        for &root_edge in &active {
                            if budget_left == 0 {
                                break 'wave;
                            }
                            if multi_leaf && picks.len() >= wave_cap {
                                break 'wave;
                            }
                            if tree.is_warm_reused && tree.phase_budget_left == 0 {
                                break 'wave;
                            }
                            if tree.use_dag
                                && (tree.sims_used >= tree.n_evals_per_root * 3
                                    || wave_dag_hits >= tree.n_evals_per_root * 2)
                            {
                                break 'wave;
                            }
                            if multi_leaf && stalled[root_edge] {
                                continue;
                            }
                            if use_pb {
                                if tree.nodes[0].l >= tree.nodes[0].u - BOUND_EPS {
                                    picks.clear();
                                    tree.active_edges.clear();
                                    break 'wave;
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
                            if multi_leaf {
                                let real_root_v = tree.nodes[0].visits[root_edge]
                                    .saturating_sub(per_root_queued[root_edge]);
                                let root_cap = if tree.nodes[0].children[root_edge].is_none() {
                                    1
                                } else {
                                    (real_root_v / 2)
                                        .max(1)
                                        .min(wave_cap.div_ceil(active.len().max(1)))
                                };
                                if per_root_queued[root_edge] >= root_cap {
                                    continue;
                                }
                            }
                            let mut cur_node = 0usize;
                            let mut cur_edge = root_edge;
                            let mut path = Vec::new();
                            loop {
                                path.push((cur_node, cur_edge));
                                if let Some(child_idx) = tree.nodes[cur_node].children[cur_edge] {
                                    if path.iter().any(|&(pn, _)| pn == child_idx) {
                                        let v_est = node_real_backup_value(
                                            &tree.nodes,
                                            child_idx,
                                            &saved_q,
                                            use_pb,
                                        );
                                        let el = tree.nodes[child_idx].l;
                                        let eu = tree.nodes[child_idx].u;
                                        real_backup_path(tree, &mut saved_q, &path, v_est);
                                        if use_pb {
                                            backup_bounds_path(&mut tree.nodes, &path, el, eu);
                                        }
                                        tree.sims_used += 1;
                                        wave_dag_hits += 1;
                                        break;
                                    }
                                    if tree.nodes[child_idx].is_terminal
                                        || tree.nodes[child_idx].acts.is_empty()
                                        || (use_pb
                                            && tree.nodes[child_idx].l
                                                >= tree.nodes[child_idx].u - BOUND_EPS)
                                    {
                                        let tv = if use_pb
                                            && tree.nodes[child_idx].l
                                                >= tree.nodes[child_idx].u - BOUND_EPS
                                        {
                                            0.5 * (tree.nodes[child_idx].l
                                                + tree.nodes[child_idx].u)
                                        } else {
                                            tree.nodes[child_idx].v_raw
                                        };
                                        real_backup_path(tree, &mut saved_q, &path, tv);
                                        if use_pb {
                                            let cl = tree.nodes[child_idx].l;
                                            let cu = tree.nodes[child_idx].u;
                                            backup_bounds_path(&mut tree.nodes, &path, cl, cu);
                                        }
                                        tree.sims_used += 1;
                                        if !tree.use_dag {
                                            budget_left = budget_left.saturating_sub(1);
                                            if tree.is_warm_reused {
                                                tree.phase_budget_left =
                                                    tree.phase_budget_left.saturating_sub(1);
                                            }
                                        } else {
                                            wave_dag_hits += 1;
                                        }
                                        break;
                                    }
                                    let blk = if multi_leaf {
                                        Some(queued_edges.as_slice())
                                    } else {
                                        None
                                    };
                                    if let Some(next_edge) = select_non_root_edge_excluding(
                                        &tree.nodes[child_idx],
                                        child_idx,
                                        c_visit,
                                        c_scale,
                                        use_pb,
                                        blk,
                                    ) {
                                        cur_node = child_idx;
                                        cur_edge = next_edge;
                                    } else {
                                        if multi_leaf {
                                            stalled[root_edge] = true;
                                        }
                                        break;
                                    }
                                } else {
                                    let act = tree.nodes[cur_node].acts[cur_edge];
                                    let child_state = tree.nodes[cur_node].state.step_tree(act);
                                    if let Some(term) = child_state.terminal_value(max_moves, komi)
                                    {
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
                                        real_backup_path(tree, &mut saved_q, &path, tv);
                                        if use_pb {
                                            backup_bounds_path(&mut tree.nodes, &path, tv, tv);
                                        }
                                        tree.sims_used += 1;
                                        if !tree.use_dag {
                                            budget_left = budget_left.saturating_sub(1);
                                            if tree.is_warm_reused {
                                                tree.phase_budget_left =
                                                    tree.phase_budget_left.saturating_sub(1);
                                            }
                                        } else {
                                            wave_dag_hits += 1;
                                        }
                                    } else {
                                        let mut dag_existing = None;
                                        if tree.use_dag {
                                            let h = state_hash(&child_state);
                                            if let Some(bucket) = tree.tt.get(&h) {
                                                let child_acts =
                                                    child_state.legal_actions(max_moves);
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
                                            let v_est = node_real_backup_value(
                                                &tree.nodes,
                                                existing_idx,
                                                &saved_q,
                                                use_pb,
                                            );
                                            let el = tree.nodes[existing_idx].l;
                                            let eu = tree.nodes[existing_idx].u;
                                            real_backup_path(
                                                tree,
                                                &mut saved_q,
                                                &path,
                                                v_est,
                                            );
                                            if use_pb {
                                                backup_bounds_path(
                                                    &mut tree.nodes,
                                                    &path,
                                                    el,
                                                    eu,
                                                );
                                            }
                                            tree.sims_used += 1;
                                            tree.dag_hits += 1;
                                            wave_dag_hits += 1;
                                        } else {
                                            if multi_leaf {
                                                queued_edges.push((cur_node, cur_edge));
                                                per_root_queued[root_edge] += 1;
                                                for &(pn, pe) in &path {
                                                    snapshot_vl_node(
                                                        &tree.nodes,
                                                        &mut saved_q,
                                                        pn,
                                                    );
                                                    let nd = &mut tree.nodes[pn];
                                                    let base_q = if nd.visits[pe] > 0 {
                                                        nd.q_sum[pe] / (nd.visits[pe] as f64)
                                                    } else {
                                                        nd.node_v_sum / (nd.node_n.max(1) as f64)
                                                    };
                                                    let q_virt = (base_q - 0.05).clamp(-1.0, 1.0);
                                                    nd.visits[pe] += 1;
                                                    nd.q_sum[pe] += q_virt;
                                                    nd.node_n += 1;
                                                    nd.node_v_sum += q_virt;
                                                    vl_edges.push((pn, pe));
                                                }
                                            }
                                            picks.push(GumbelPending {
                                                tree_idx: t_idx,
                                                path,
                                                state: child_state,
                                                acts: Vec::new(),
                                            });
                                            budget_left = budget_left.saturating_sub(1);
                                            if tree.is_warm_reused {
                                                tree.phase_budget_left =
                                                    tree.phase_budget_left.saturating_sub(1);
                                            }
                                        }
                                    }
                                    break;
                                }
                            }
                            if use_pb && tree.nodes[0].l >= tree.nodes[0].u - BOUND_EPS {
                                picks.clear();
                                tree.active_edges.clear();
                                break 'wave;
                            }
                        }
                        if !multi_leaf
                            || (picks.len() == prev_picks && budget_left == prev_budget)
                            || picks.len() >= wave_cap
                            || budget_left == 0
                            || (tree.is_warm_reused && tree.phase_budget_left == 0)
                        {
                            break 'wave;
                        }
                    }

                    // Revert transient Virtual Loss before returning picks to GPU so zero distortion
                    // persists regardless of whether caller evaluates all picks or inspects the tree.
                    for (pn, pe) in vl_edges {
                        tree.nodes[pn].visits[pe] -= 1;
                        tree.nodes[pn].node_n -= 1;
                    }
                    for (pn, (_orig_n, orig_v_sum, orig_q_sum)) in saved_q {
                        tree.nodes[pn].node_v_sum = orig_v_sum;
                        tree.nodes[pn].q_sum = orig_q_sum;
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
                    .par_iter_mut()
                    .zip(toks.par_chunks_mut(n_cells))
                    .zip(msks.par_chunks_mut(n_acts))
                    .for_each(|((pick, t_dst), m_dst)| {
                        pick.state
                            .encode_tokens_and_legal_into(max_moves, t_dst, m_dst, &mut pick.acts);
                    });
                return Some(n);
            }
        }
        None
    }

    pub fn pending_len(&self) -> usize {
        self.pending.len()
    }

    fn apply_one_eval(tree: &mut GumbelTree, pick: GumbelPending, l_row: &[f32], v_in: f32) {
        tree.sims_used += 1;
        tree.nn_evals_used += 1;
        let (p_node, p_edge) = *pick.path.last().expect("non-empty Gumbel pending path");
        let acts = pick.acts;
        let logits: Vec<f64> = acts.iter().map(|&a| l_row[a] as f64).collect();
        let pi_prior = softmax_slice(&logits);
        let n_a = acts.len();
        let v_val = if tree.use_proof_bounds {
            (v_in as f64).clamp(-1.0, 1.0)
        } else {
            v_in as f64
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
                backup_path(tree, &pick.path, v_est);
                if tree.use_proof_bounds {
                    backup_bounds_path(&mut tree.nodes, &pick.path, el, eu);
                }
                tree.dag_hits += 1;
                return;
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
        tree.nodes.push(leaf_node);
        if let Some(wc) = win_child_opt {
            tree.nodes.push(wc);
        }
        if let Some(h) = c_hash {
            tree.tt.entry(h).or_default().push(c_idx);
        }
        tree.nodes[p_node].children[p_edge] = Some(c_idx);
        if win_proven {
            backup_path(tree, &pick.path, 1.0);
            backup_bounds_path(&mut tree.nodes, &pick.path, 1.0, 1.0);
        } else {
            backup_path(tree, &pick.path, v_val);
        }
    }

    pub fn apply_evals(&mut self, logits_flat: &[f32], v_arr: &[f32]) {
        let n_acts = self.kind.n_actions();
        self.total_evals += self.pending.len();

        let pending = std::mem::take(&mut self.pending);
        if pending.len() >= 16 && self.trees.len() >= 8 {
            let mut per_tree: Vec<Vec<(usize, GumbelPending)>> =
                (0..self.trees.len()).map(|_| Vec::new()).collect();
            for (row_idx, pick) in pending.into_iter().enumerate() {
                per_tree[pick.tree_idx].push((row_idx, pick));
            }
            self.trees
                .par_iter_mut()
                .zip(per_tree.into_par_iter())
                .for_each(|(tree, items)| {
                    for (row_idx, pick) in items {
                        let l_row = &logits_flat[row_idx * n_acts..(row_idx + 1) * n_acts];
                        Self::apply_one_eval(tree, pick, l_row, v_arr[row_idx]);
                    }
                });
        } else {
            for (row_idx, pick) in pending.into_iter().enumerate() {
                let t_idx = pick.tree_idx;
                let l_row = &logits_flat[row_idx * n_acts..(row_idx + 1) * n_acts];
                Self::apply_one_eval(&mut self.trees[t_idx], pick, l_row, v_arr[row_idx]);
            }
        }
    }

    pub fn finish(&self) -> (Vec<usize>, Vec<f64>, Vec<f64>, usize) {
        let (best, pis, v_mix, _, evals, _) = self.finish_targets(false);
        (best, pis, v_mix, evals)
    }

    pub fn tree_nn_evals_used(&self, tree_idx: usize) -> usize {
        self.trees.get(tree_idx).map_or(0, |t| t.nn_evals_used)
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

            if tree.is_warm_reused {
                if tree.use_proof_bounds && root.l >= root.u - BOUND_EPS {
                    let adm = admissible_gumbel_edges(root);
                    let mut best_k = 0usize;
                    let mut best_sc = f64::NEG_INFINITY;
                    for k in 0..root.acts.len() {
                        if adm[k] && root.logits[k] > best_sc {
                            best_sc = root.logits[k];
                            best_k = k;
                        }
                    }
                    best_actions.push(root.acts[best_k]);
                    continue;
                }
                let adm = if tree.use_proof_bounds {
                    Some(admissible_gumbel_edges(root))
                } else {
                    None
                };
                if tree.reuse_budget_mode == ReuseBudgetMode::TotalVisits
                    && tree.active_edges.is_empty()
                    && root.visits.iter().any(|&n| n > 0)
                {
                    best_actions.push(most_visited_action(root, adm.as_deref(), |k| {
                        tree.gumbels[k] + root.logits[k] + sigma_q[k]
                    }));
                    continue;
                }
                let mut in_cands = vec![false; root.acts.len()];
                let mut cands = Vec::new();
                for &k in &tree.active_edges {
                    if adm.as_ref().map_or(true, |a| a[k]) && !in_cands[k] {
                        in_cands[k] = true;
                        cands.push(k);
                    }
                }
                if let Some(ref adm_v) = adm {
                    for k in 0..root.acts.len() {
                        if adm_v[k]
                            && root.l_child[k] >= root.u_child[k] - BOUND_EPS
                            && !in_cands[k]
                        {
                            in_cands[k] = true;
                            cands.push(k);
                        }
                    }
                }
                if cands.is_empty() {
                    if let Some(ref adm_v) = adm {
                        for k in 0..root.acts.len() {
                            if adm_v[k] {
                                cands.push(k);
                            }
                        }
                    } else {
                        cands.extend(0..root.acts.len());
                    }
                }
                let active_min_n = tree
                    .active_edges
                    .iter()
                    .filter(|&&k| adm.as_ref().map_or(true, |a| a[k]))
                    .map(|&k| root.visits[k])
                    .min();
                let min_n = active_min_n
                    .unwrap_or_else(|| cands.iter().map(|&k| root.visits[k]).min().unwrap_or(0));
                let scored = score_edges_with_common_scale(
                    root,
                    &tree.gumbels,
                    &cands,
                    min_n,
                    tree.c_visit,
                    tree.c_scale,
                    tree.use_proof_bounds,
                    v_mix,
                );
                best_actions.push(root.acts[scored[0].1]);
            } else if tree.use_proof_bounds {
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

#[derive(Clone, Copy, Default, Debug, PartialEq, Eq)]
pub struct ReuseStats {
    pub hits: usize,
    pub misses: usize,
    pub saved_root_evals: usize,
    pub inherited_visits: usize,
    pub inherited_nodes: usize,
    pub actual_nn_evals: usize,
}

/// Stateful single-game Gumbel driver that carries search trees across plies when enabled.
pub struct StatefulGumbelSearcher {
    pub kind: GameKind,
    pub max_moves: u16,
    pub komi: f64,
    pub max_considered_actions: usize,
    pub c_visit: f64,
    pub c_scale: f64,
    pub use_proof_bounds: bool,
    pub use_dag: bool,
    max_leaves_per_wave: usize,
    smart_pruning_factor: f64,
    reuse_budget_mode: ReuseBudgetMode,
    last_forest: Option<RustGumbelForest>,
    pending_actions: Vec<usize>,
    stats: ReuseStats,
}

impl StatefulGumbelSearcher {
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        kind: GameKind,
        max_moves: u16,
        komi: f64,
        max_considered_actions: usize,
        c_visit: f64,
        c_scale: f64,
        use_proof_bounds: bool,
        use_dag: bool,
    ) -> Self {
        Self {
            kind,
            max_moves,
            komi,
            max_considered_actions,
            c_visit,
            c_scale,
            use_proof_bounds,
            use_dag,
            max_leaves_per_wave: 0,
            smart_pruning_factor: 0.0,
            reuse_budget_mode: ReuseBudgetMode::NewEvals,
            last_forest: None,
            pending_actions: Vec::new(),
            stats: ReuseStats::default(),
        }
    }

    pub fn set_ladder_fast_search(&mut self, max_leaves_per_wave: usize, smart_pruning_factor: f64) {
        self.max_leaves_per_wave = max_leaves_per_wave;
        self.smart_pruning_factor = smart_pruning_factor;
    }

    pub fn set_reuse_budget_mode(&mut self, mode: ReuseBudgetMode) {
        self.reuse_budget_mode = mode;
    }

    pub fn set_search_options(&mut self, opts: SearchOptions) {
        self.max_leaves_per_wave = opts.max_leaves_per_wave;
        self.smart_pruning_factor = opts.smart_pruning_factor;
        self.reuse_budget_mode = opts.reuse_budget_mode;
    }

    pub fn reset(&mut self) {
        self.last_forest = None;
        self.pending_actions.clear();
    }

    pub fn stats(&self) -> ReuseStats {
        self.stats
    }

    pub fn has_tree(&self) -> bool {
        self.last_forest.is_some()
    }

    pub fn search_turn<E>(
        &mut self,
        state: &GameState,
        actions_since_last: &[usize],
        budget_evals: usize,
        add_gumbel: bool,
        seed: u64,
        mut eval_batch: impl FnMut(usize, &[u8], &[u8]) -> Result<(Vec<f32>, Vec<f32>), E>,
    ) -> Result<(usize, bool), E> {
        if self.last_forest.is_some() {
            if actions_since_last.is_empty() {
                self.last_forest = None;
                self.pending_actions.clear();
            } else {
                self.pending_actions.extend_from_slice(actions_since_last);
            }
        } else {
            self.pending_actions.clear();
        }

        let acts = state.legal_actions(self.max_moves);
        if acts.len() == 1 {
            // Preserve `last_forest` and accumulated `pending_actions` across forced single-move
            // plies so the next decision turn can extract a deeper (e.g., 4-ply) subtree.
            return Ok((acts[0], false));
        }

        let full_path = std::mem::take(&mut self.pending_actions);
        let sub_opt = if !full_path.is_empty() {
            self.last_forest
                .as_ref()
                .and_then(|f| f.extract_subtree(0, &full_path, Some(state)))
        } else {
            None
        };

        if budget_evals <= 1 {
            self.last_forest = None;
            if let Some(sub) = sub_opt {
                self.stats.hits += 1;
                self.stats.saved_root_evals += 1;
                let visits = sub.root_visits_sum();
                self.stats.inherited_visits += visits;
                self.stats.inherited_nodes += sub.node_count();
                let action = if self.reuse_budget_mode == ReuseBudgetMode::TotalVisits
                    && !self.use_dag && visits > 0
                {
                    let root = &sub.nodes[0];
                    let (_, _, sigma_q) = compute_v_mix_and_completed(
                        root, self.c_visit, self.c_scale, sub.use_proof_bounds,
                    );
                    let adm = sub.use_proof_bounds.then(|| admissible_gumbel_edges(root));
                    most_visited_action(root, adm.as_deref(), |k| root.logits[k] + sigma_q[k])
                } else {
                    sub.best_admissible_logit_action()
                };
                return Ok((action, true));
            }
            self.stats.misses += 1;
            let n_cells = self.kind.n_cells();
            let n_acts = self.kind.n_actions();
            let mut toks = vec![0u8; n_cells];
            let mut msks = vec![0u8; n_acts];
            state.encode_tokens_into(&mut toks);
            state.legal_mask_into(self.max_moves, &mut msks);
            let (lp, _) = eval_batch(1, &toks, &msks)?;
            self.stats.actual_nn_evals += 1;
            let mut d_msks = msks;
            if self.use_proof_bounds {
                let mut filtered = vec![0u8; n_acts];
                state.admissible_fast_mask_into(self.max_moves, self.komi, &d_msks, &mut filtered);
                d_msks = filtered;
            }
            let mut best_a = acts[0];
            let mut best_lp = f32::NEG_INFINITY;
            let mut found = false;
            for &a in &acts {
                if d_msks[a] != 0 && (!found || lp[a] > best_lp) {
                    best_lp = lp[a];
                    best_a = a;
                    found = true;
                }
            }
            return Ok((best_a, false));
        }

        let (mut forest, hit) = if let Some(sub) = sub_opt {
            self.stats.hits += 1;
            self.stats.saved_root_evals += 1;
            self.stats.inherited_visits += sub.root_visits_sum();
            self.stats.inherited_nodes += sub.node_count();
            (
                RustGumbelForest::new_with_subtrees_opts(
                    self.kind,
                    vec![RootInit::Warm(sub)],
                    self.max_moves,
                    self.komi,
                    budget_evals,
                    self.max_considered_actions,
                    self.c_visit,
                    self.c_scale,
                    add_gumbel,
                    self.use_proof_bounds,
                    self.use_dag,
                    seed,
                    SearchOptions {
                        reuse_budget_mode: self.reuse_budget_mode,
                        max_leaves_per_wave: self.max_leaves_per_wave,
                        smart_pruning_factor: self.smart_pruning_factor,
                    },
                ),
                true,
            )
        } else {
            self.stats.misses += 1;
            let n_cells = self.kind.n_cells();
            let n_acts = self.kind.n_actions();
            let mut toks = vec![0u8; n_cells];
            let mut msks = vec![0u8; n_acts];
            state.encode_tokens_into(&mut toks);
            state.legal_mask_into(self.max_moves, &mut msks);
            let (lp, val) = eval_batch(1, &toks, &msks)?;
            self.stats.actual_nn_evals += 1;
            (
                RustGumbelForest::new_with_subtrees_opts(
                    self.kind,
                    vec![RootInit::Cold {
                        state: state.clone(),
                        logits: &lp,
                        v_raw: val[0],
                    }],
                    self.max_moves,
                    self.komi,
                    budget_evals,
                    self.max_considered_actions,
                    self.c_visit,
                    self.c_scale,
                    add_gumbel,
                    self.use_proof_bounds,
                    self.use_dag,
                    seed,
                    SearchOptions {
                        reuse_budget_mode: self.reuse_budget_mode,
                        max_leaves_per_wave: self.max_leaves_per_wave,
                        smart_pruning_factor: self.smart_pruning_factor,
                    },
                ),
                false,
            )
        };

        let (mut leaf_toks, mut leaf_msks) = (Vec::new(), Vec::new());
        while let Some(n) = forest.next_pending_into(&mut leaf_toks, &mut leaf_msks) {
            let (leaf_lp, leaf_val) = eval_batch(n, &leaf_toks, &leaf_msks)?;
            self.stats.actual_nn_evals += n;
            forest.apply_evals(&leaf_lp, &leaf_val);
        }
        let (actions, _, _, _) = forest.finish();
        self.last_forest = Some(forest);
        Ok((actions[0], hit))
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

    #[test]
    fn test_reuse_cold_parity_across_games_and_budgets() {
        let games = [
            (GameKind::Go9, 80u16, 7.0f64),
            (
                GameKind::Gomoku15,
                225u16,
                0.0f64,
            ),
            (GameKind::Othello8, 64u16, 0.0f64),
            (GameKind::Xiangqi, 400u16, 0.0f64),
        ];
        for &(kind, max_moves, komi) in &games {
            let st = GameState::initial(kind);
            let n_acts = kind.n_actions();
            let logits: Vec<f32> = (0..n_acts).map(|i| ((i * 7 % 19) as f32) * 0.05).collect();
            for &use_pb in &[false, true] {
                let use_dag = kind == GameKind::Othello8;
                let mut f_new = RustGumbelForest::new(
                    kind,
                    vec![st.clone()],
                    &logits,
                    &[0.125f32],
                    max_moves,
                    komi,
                    32,
                    16,
                    50.0,
                    1.0,
                    true,
                    use_pb,
                    use_dag,
                    42,
                );
                let mut f_sub = RustGumbelForest::new_with_subtrees(
                    kind,
                    vec![RootInit::Cold {
                        state: st.clone(),
                        logits: &logits,
                        v_raw: 0.125f32,
                    }],
                    max_moves,
                    komi,
                    32,
                    16,
                    50.0,
                    1.0,
                    true,
                    use_pb,
                    use_dag,
                    42,
                );
                loop {
                    let b1 = f_new.next_pending_batch();
                    let b2 = f_sub.next_pending_batch();
                    match (b1, b2) {
                        (Some((n1, _, _)), Some((n2, _, _))) => {
                            assert_eq!(n1, n2);
                            let ll = vec![0.0f32; n1 * n_acts];
                            let vv = vec![-0.05f32; n1];
                            f_new.apply_evals(&ll, &vv);
                            f_sub.apply_evals(&ll, &vv);
                        }
                        (None, None) => break,
                        _ => panic!("batch mismatch for {kind:?}"),
                    }
                }
                assert_eq!(f_new.finish(), f_sub.finish());
            }
        }
    }

    #[test]
    fn test_warm_total_visits_budget_and_exhausted_move() {
        let kind = GameKind::Gomoku15;
        let n_acts = kind.n_actions();
        let state = GameState::initial(kind);
        let mut logits = vec![0.0; n_acts];
        logits[0] = 4.0; // Unvisited proven draw.
        logits[20] = -2.0;
        let cold = RustGumbelForest::new(
            kind,
            vec![state],
            &logits,
            &[0.0],
            225,
            0.0,
            65,
            16,
            50.0,
            1.0,
            false,
            true,
            false,
            0,
        );
        let mut nodes = cold.trees.into_iter().next().unwrap().nodes;
        let root = &mut nodes[0];
        root.l_child[0] = 0.0;
        root.u_child[0] = 0.0;
        root.l = 0.0;
        root.visits[20] = 30;
        root.q_sum[20] = 27.0;
        root.visits[21] = 30;
        root.q_sum[21] = 6.0;
        root.visits[22] = 33; // Most visited overall, but proven lost.
        root.q_sum[22] = -33.0;
        root.u_child[22] = -1.0;
        root.node_v_sum = root.q_sum.iter().sum();
        root.node_n = 1 + root.visits.iter().sum::<usize>();
        let inherited = root.node_n;
        let best = root.acts[20];
        let sub = ExtractedSubtree {
            kind,
            max_moves: 225,
            komi: 0.0,
            use_proof_bounds: true,
            use_dag: false,
            nodes,
        };
        let build = |mode, budget| {
            RustGumbelForest::new_with_subtrees_opts(
                kind,
                vec![RootInit::Warm(sub.clone())],
                225,
                0.0,
                budget,
                16,
                50.0,
                1.0,
                false,
                true,
                false,
                0,
                SearchOptions { reuse_budget_mode: mode, ..SearchOptions::default() },
            )
        };
        for budget in [inherited - 1, inherited] {
            let mut f = build(ReuseBudgetMode::TotalVisits, budget);
            assert!(f.trees[0].active_edges.is_empty());
            assert!(f.next_pending_batch().is_none());
            assert_eq!(f.tree_nn_evals_used(0), 0);
            assert_eq!(f.trees[0].sims_used, 0);
            let (picked, pi, v, work, evals, _) = f.finish_with_stats();
            assert_eq!(picked, [best]);
            let root = &f.trees[0].nodes[0];
            assert_eq!(work[0], root_ews_log_work(root, 0, true, &pi, v[0]));
            assert_eq!(evals, 0);
        }
        for rem in [1, 2, 3, 4, 5, 31] {
            let mut f = build(ReuseBudgetMode::TotalVisits, inherited + rem);
            assert!(f.trees[0].active_edges.contains(&20));
            assert!(!f.trees[0].active_edges.contains(&22));
            while let Some((n, _, _)) = f.next_pending_batch() {
                f.apply_evals(&vec![0.0; n * n_acts], &vec![0.0; n]);
            }
            assert_eq!(f.trees[0].used_evals(), inherited + rem);
            assert_eq!(f.trees[0].sims_used, rem);
            assert_eq!(f.tree_nn_evals_used(0), rem);
            assert_eq!(f.total_evals, rem);
            assert_eq!(f.finish().0, [best]);
        }
        let mut fresh = build(ReuseBudgetMode::NewEvals, inherited);
        assert!(!fresh.trees[0].active_edges.contains(&20));
        while let Some((n, _, _)) = fresh.next_pending_batch() {
            fresh.apply_evals(&vec![0.0; n * n_acts], &vec![0.0; n]);
        }
        assert_eq!(fresh.tree_nn_evals_used(0), inherited);
        assert_eq!(fresh.trees[0].sims_used, inherited);
    }

    #[test]
    fn test_total_visits_dag_keeps_new_eval_budget() {
        let kind = GameKind::Othello8;
        let n_acts = kind.n_actions();
        let mut cold = RustGumbelForest::new(
            kind,
            vec![GameState::initial(kind)],
            &vec![0.0; n_acts],
            &[0.0],
            64,
            0.0,
            65,
            4,
            50.0,
            1.0,
            false,
            true,
            true,
            0,
        );
        while let Some((n, _, _)) = cold.next_pending_batch() {
            cold.apply_evals(&vec![0.0; n * n_acts], &vec![0.0; n]);
        }
        let sub = cold.extract_subtree(0, &cold.finish().0, None).unwrap();
        assert!(sub.root_visits_sum() >= 8);
        let run = |mode| {
            let mut f = RustGumbelForest::new_with_subtrees_opts(
                kind,
                vec![RootInit::Warm(sub.clone())],
                64,
                0.0,
                8,
                4,
                50.0,
                1.0,
                false,
                true,
                true,
                0,
                SearchOptions { reuse_budget_mode: mode, ..Default::default() },
            );
            while let Some((n, _, _)) = f.next_pending_batch() {
                f.apply_evals(&vec![0.0; n * n_acts], &vec![0.0; n]);
            }
            assert_eq!(f.tree_nn_evals_used(0), 8);
            f.finish_with_stats()
        };
        assert_eq!(run(ReuseBudgetMode::TotalVisits), run(ReuseBudgetMode::NewEvals));
    }

    #[test]
    fn test_stateful_one_eval_uses_inherited_visits_only_for_total_visits() {
        let kind = GameKind::Othello8;
        let state = GameState::initial(kind);
        let action = state.legal_actions(0)[0];
        let child = state.step_tree(action);
        let replies = child.legal_actions(0);
        for (mode, expected) in
            [(ReuseBudgetMode::NewEvals, replies[0]), (ReuseBudgetMode::TotalVisits, replies[2])]
        {
            for budget in [0, 1] {
                let mut f = RustGumbelForest::new(
                    kind,
                    vec![state.clone()],
                    &vec![0.0; kind.n_actions()],
                    &[0.0],
                    0,
                    0.0,
                    17,
                    4,
                    50.0,
                    1.0,
                    false,
                    false,
                    false,
                    0,
                );
                let (n, _, _) = f.next_pending_batch().unwrap();
                f.apply_evals(&vec![0.0; n * kind.n_actions()], &vec![0.0; n]);
                let child_idx = f.trees[0].nodes[0].children[0].unwrap();
                let r = &mut f.trees[0].nodes[child_idx];
                r.visits.copy_from_slice(&[0, 4, 4]);
                r.q_sum.copy_from_slice(&[0.0, -3.0, 3.0]);
                r.node_n = 9;
                let mut searcher =
                    StatefulGumbelSearcher::new(kind, 0, 0.0, 4, 50.0, 1.0, false, false);
                searcher.last_forest = Some(f);
                searcher.set_reuse_budget_mode(mode);
                let (picked, reused) = searcher
                    .search_turn::<()>(&child, &[action], budget, false, 0, |_, _, _| {
                        panic!("unexpected evaluation")
                    })
                    .unwrap();
                assert!(reused);
                assert_eq!(picked, expected);
                assert_eq!(searcher.stats().actual_nn_evals, 0);
            }
        }
    }

    #[test]
    fn test_reuse_init_ignores_sigma_and_blocks_single_visit_odds_blowup() {
        // Codex counterexample #1: N0 = (200, 1, 0, ...), Q = (0.0, 0.04, ...).
        // Under pure g + logit top-k selection, the 1-visit edge with lower prior logit
        // must not get sigma_init boosted ahead of higher-logit candidates.
        let st = GameState::initial(GameKind::Gomoku15);
        let acts = st.legal_actions(225);
        let k_len = acts.len();
        let mut logits = vec![0.0f64; k_len];
        logits[0] = 5.0; // old PV (N0=200)
        for k in 2..17 {
            logits[k] = 2.0; // 15 strong priors that must fill slots 1..16
        }
        logits[1] = 0.1; // weak prior with noisy N0=1, Q=0.04
        let mut visits = vec![0usize; k_len];
        let mut q_sum = vec![0.0f64; k_len];
        visits[0] = 200;
        visits[1] = 1;
        q_sum[1] = 0.04;
        let root = GNode {
            state: st,
            is_terminal: false,
            v_raw: 0.0,
            node_v_sum: 0.0,
            node_n: 202,
            l: -1.0,
            u: 1.0,
            acts,
            pi_prior: softmax_slice(&logits),
            logits,
            q_sum,
            visits,
            l_child: vec![-1.0; k_len],
            u_child: vec![1.0; k_len],
            children: vec![None; k_len],
        };
        let sub = ExtractedSubtree {
            kind: GameKind::Gomoku15,
            max_moves: 225,
            komi: 0.0,
            use_proof_bounds: true,
            use_dag: false,
            nodes: vec![root],
        };
        let forest = RustGumbelForest::new_with_subtrees(
            GameKind::Gomoku15,
            vec![RootInit::Warm(sub)],
            225,
            0.0,
            32,
            16,
            50.0,
            1.0,
            false, // deterministic gumbels=0
            true,
            false,
            0,
        );
        assert!(
            !forest.trees[0].active_edges.contains(&1),
            "edge 1 (N0=1, logit=0.1) leaked into Top-16: {:?}",
            forest.trees[0].active_edges
        );
    }

    #[test]
    fn test_reuse_refill_after_proof_prune_respects_reserve_and_halves() {
        // Codex counterexample #2: B=32, 16 active edges all start at N0=200.
        // After Round 1 bumps an edge to 201 and another edge gets proven lost so a 0-visit 17th
        // edge refills in, phase_budget_left must keep reserve intact so halving still runs!
        let st = GameState::initial(GameKind::Gomoku15);
        let acts = st.legal_actions(225);
        let k_len = acts.len();
        let mut logits = vec![0.0f64; k_len];
        for k in 0..16 {
            logits[k] = 3.0;
        }
        logits[16] = 2.0; // refill candidate with visits=0
        let mut visits = vec![0usize; k_len];
        let mut q_sum = vec![0.0f64; k_len];
        let children = vec![None; k_len];
        let mut nodes = Vec::new();
        // Build placeholder terminal-like non-terminal nodes? Simply keep edge 1 as empty child to be expanded,
        // or test directly through GumbelTree helpers where edge 1 gets proven lost mid-Round 1.
        for k in 0..16 {
            visits[k] = 200;
            q_sum[k] = 20.0;
        }
        let root = GNode {
            state: st,
            is_terminal: false,
            v_raw: 0.1,
            node_v_sum: 0.1,
            node_n: 1,
            l: -1.0,
            u: 1.0,
            acts,
            pi_prior: softmax_slice(&logits),
            logits,
            q_sum,
            visits,
            l_child: vec![-1.0; k_len],
            u_child: vec![1.0; k_len],
            children,
        };
        nodes.push(root);
        let mut tree = GumbelTree {
            nodes,
            gumbels: vec![0.0; k_len],
            active_edges: Vec::new(),
            phase_target: 0,
            phases_left: 0,
            sims_used: 0,
            nn_evals_used: 0,
            budget_credit: 0,
            reuse_budget_mode: ReuseBudgetMode::NewEvals,
            root_q2: Vec::new(),
            max_considered: 16,
            c_visit: 50.0,
            c_scale: 1.0,
            n_evals_per_root: 32,
            use_proof_bounds: true,
            use_dag: false,
            tt: HashMap::new(),
            dag_hits: 0,
            is_warm_reused: true,
            phase_budget_left: 0,
            eliminated: vec![false; k_len],
            exhaustion_settled: false,
            max_leaves_per_wave: 0,
            smart_pruning_factor: 0.0,
            smart_pruned: false,
        };
        init_halving_schedule(&mut tree);
        assert_eq!(tree.active_edges.len(), 16);
        assert_eq!(tree.phases_left, 4);
        assert_eq!(tree.phase_target, 201);
        assert_eq!(tree.phase_budget_left, 16);

        // Simulate 5 evals in Round 1 and edge 0 getting proven lost (-1.0).
        for k in 0..5 {
            tree.nodes[0].visits[k] += 1;
        }
        tree.nodes[0].l_child[0] = -1.0;
        tree.nodes[0].u_child[0] = -1.0;
        tree.sims_used += 5;
        tree.phase_budget_left -= 5; // 11 left

        settle_warm_phase_if_due(&mut tree);
        // Must have refilled edge 16 (visits=0) without restoring phase_budget_left > 11.
        assert!(tree.active_edges.contains(&16));
        assert_eq!(tree.phase_budget_left, 11);

        // Finish remaining 11 budget in Round 1 -> triggers halving 16 -> 8 and leaves 16 for Rounds 2..4.
        tree.sims_used += 11;
        tree.phase_budget_left = 0;
        settle_warm_phase_if_due(&mut tree);
        assert_eq!(tree.active_edges.len(), 8);
        assert_eq!(tree.phases_left, 3);
        assert!(tree.n_evals_per_root - tree.sims_used >= 16);
    }

    #[test]
    fn test_reuse_dark_horse_beats_high_visit_dead_horse_and_proven_draw_beats_loss() {
        // Part A: Dead horse N0=200 (bad Q=-0.6) vs dark horse N0=0 (good Q=+0.6) at M=65.
        let st = GameState::initial(GameKind::Gomoku15);
        let acts = st.legal_actions(225);
        let k_len = acts.len();
        let mut logits = vec![-2.0f64; k_len];
        for k in 0..16 {
            logits[k] = 0.0;
        }
        logits[0] = 0.5;
        logits[1] = 0.4;
        let mut visits = vec![0usize; k_len];
        let mut q_sum = vec![0.0f64; k_len];
        visits[0] = 200;
        q_sum[0] = -0.6 * 200.0;
        let root = GNode {
            state: st.clone(),
            is_terminal: false,
            v_raw: 0.0,
            node_v_sum: 0.0,
            node_n: 201,
            l: -1.0,
            u: 1.0,
            acts: acts.clone(),
            pi_prior: softmax_slice(&logits),
            logits: logits.clone(),
            q_sum: q_sum.clone(),
            visits: visits.clone(),
            l_child: vec![-1.0; k_len],
            u_child: vec![1.0; k_len],
            children: vec![None; k_len],
        };
        let sub = ExtractedSubtree {
            kind: GameKind::Gomoku15,
            max_moves: 225,
            komi: 0.0,
            use_proof_bounds: true,
            use_dag: false,
            nodes: vec![root],
        };
        let mut forest = RustGumbelForest::new_with_subtrees(
            GameKind::Gomoku15,
            vec![RootInit::Warm(sub)],
            225,
            0.0,
            65,
            16,
            50.0,
            1.0,
            false,
            true,
            false,
            0,
        );
        // Dark horse action acts[1] returns leaf value -0.6 (parent +0.6); others return +0.6 (parent -0.6).
        let dark_act = acts[1];
        while let Some((n, _, msks)) = forest.next_pending_batch() {
            let mut leaf_lp = vec![0.0f32; n * 225];
            let mut leaf_v = vec![0.6f32; n];
            for r in 0..n {
                if msks[r * 225 + dark_act] == 0 {
                    leaf_v[r] = -0.6;
                }
                for a in 0..225 {
                    if msks[r * 225 + a] == 0 {
                        leaf_lp[r * 225 + a] = -1e9;
                    }
                }
            }
            forest.apply_evals(&leaf_lp, &leaf_v);
        }
        let (best, _, _, _) = forest.finish();
        assert_eq!(best[0], dark_act);

        // Flip dark_act evaluation to bad (+0.6 for child = -0.6 for parent) -> must lose to acts[0].
        let sub_bad_dark = ExtractedSubtree {
            kind: GameKind::Gomoku15,
            max_moves: 225,
            komi: 0.0,
            use_proof_bounds: true,
            use_dag: false,
            nodes: vec![GNode {
                state: st.clone(),
                is_terminal: false,
                v_raw: 0.0,
                node_v_sum: 0.0,
                node_n: 1,
                l: -1.0,
                u: 1.0,
                acts: acts.clone(),
                logits: logits.clone(),
                pi_prior: softmax_slice(&logits),
                q_sum: q_sum.clone(),
                visits: visits.clone(),
                l_child: vec![-1.0; k_len],
                u_child: vec![1.0; k_len],
                children: vec![None; k_len],
            }],
        };
        let mut forest_bad = RustGumbelForest::new_with_subtrees(
            GameKind::Gomoku15,
            vec![RootInit::Warm(sub_bad_dark)],
            225,
            0.0,
            24,
            16,
            50.0,
            1.0,
            false,
            true,
            false,
            0,
        );
        while let Some((n, _, msks)) = forest_bad.next_pending_batch() {
            let mut leaf_lp = vec![0.0f32; n * 225];
            let mut leaf_v = vec![-0.6f32; n];
            for r in 0..n {
                if msks[r * 225 + dark_act] == 0 {
                    leaf_v[r] = 0.6;
                }
                for a in 0..225 {
                    if msks[r * 225 + a] == 0 {
                        leaf_lp[r * 225 + a] = -1e9;
                    }
                }
            }
            forest_bad.apply_evals(&leaf_lp, &leaf_v);
        }
        let (best_bad, _, _, _) = forest_bad.finish();
        assert_ne!(best_bad[0], dark_act);

        // Part B (Codex #5): Solved draw (l=u=0) alongside single unsolved bad move (Q=-0.5)
        let st2 = GameState::initial(GameKind::Gomoku15);
        let acts2 = st2.legal_actions(225);
        let k2 = acts2.len();
        let mut logits2 = vec![0.0f64; k2];
        logits2[0] = 1.0;
        logits2[1] = 1.0;
        let mut l_child2 = vec![-1.0f64; k2];
        let mut u_child2 = vec![1.0f64; k2];
        for k in 2..k2 {
            l_child2[k] = -1.0;
            u_child2[k] = -1.0;
        }
        // Edge 0 is proven draw [0, 0]; edge 1 is unsolved [-1, 1] with bad Q=-0.5.
        l_child2[0] = 0.0;
        u_child2[0] = 0.0;
        let mut visits2 = vec![0usize; k2];
        let mut q_sum2 = vec![0.0f64; k2];
        visits2[0] = 5;
        q_sum2[0] = 0.0;
        visits2[1] = 5;
        q_sum2[1] = -2.5;
        let root2 = GNode {
            state: st2,
            is_terminal: false,
            v_raw: -0.2,
            node_v_sum: -0.2,
            node_n: 11,
            l: 0.0,
            u: 1.0,
            acts: acts2.clone(),
            pi_prior: softmax_slice(&logits2),
            logits: logits2,
            q_sum: q_sum2,
            visits: visits2,
            l_child: l_child2,
            u_child: u_child2,
            children: vec![None; k2],
        };
        let sub2 = ExtractedSubtree {
            kind: GameKind::Gomoku15,
            max_moves: 225,
            komi: 0.0,
            use_proof_bounds: true,
            use_dag: false,
            nodes: vec![root2],
        };
        let mut forest2 = RustGumbelForest::new_with_subtrees(
            GameKind::Gomoku15,
            vec![RootInit::Warm(sub2)],
            225,
            0.0,
            16,
            16,
            50.0,
            1.0,
            false,
            true,
            false,
            0,
        );
        while let Some((n, toks, _)) = forest2.next_pending_batch() {
            let mut vals = vec![0.0f32; n];
            for r in 0..n {
                // In Gomoku15 tokens, 1 = current STM stones, 2 = opponent stones (0 = empty).
                // Total non-zero tokens equals ply count: odd ply = White leaf (root opp), even ply = Black leaf (root STM).
                let stones = toks[r * 225..(r + 1) * 225]
                    .iter()
                    .filter(|&&t| t != 0)
                    .count();
                vals[r] = if stones % 2 == 1 { 0.5 } else { -0.5 };
            }
            forest2.apply_evals(&vec![0.0f32; n * 225], &vals); // root always receives -0.5
        }
        let (best2, _, _, _) = forest2.finish();
        assert_eq!(best2[0], acts2[0], "proven draw edge must beat unsolved -0.5 move");
    }

    #[test]
    fn test_reuse_go9_dag_rejected_and_history_consolidated_and_xq_rep_safe() {
        // Part A: Go9 use_dag=true must refuse extract_subtree (Codex #4).
        let st_go = GameState::initial(GameKind::Go9);
        let go_acts = crate::go9::N_ACTIONS;
        let mut f_dag = RustGumbelForest::new(
            GameKind::Go9,
            vec![st_go.clone()],
            &vec![0.0f32; go_acts],
            &[0.0f32],
            80,
            7.0,
            16,
            16,
            50.0,
            1.0,
            false,
            true,
            true,
            1,
        );
        while let Some((n, _, _)) = f_dag.next_pending_batch() {
            f_dag.apply_evals(&vec![0.0f32; n * go_acts], &vec![0.0f32; n]);
        }
        let acts_root = f_dag.trees[0].nodes[0].acts[0];
        assert!(f_dag.extract_subtree(0, &[acts_root], None).is_none());

        // Part B: Go9 multi-step StatefulGumbelSearcher keeps exact history + superko parity.
        let mut searcher = StatefulGumbelSearcher::new(
            GameKind::Go9,
            80,
            7.0,
            16,
            50.0,
            1.0,
            true,
            false,
        );
        let mut cur_go = GameState::initial(GameKind::Go9);
        let mut eval_fn = |n: usize, _t: &[u8], _m: &[u8]| -> Result<(Vec<f32>, Vec<f32>), ()> {
            Ok((vec![0.0f32; n * go_acts], vec![0.0f32; n]))
        };
        let (a0, hit0) = searcher
            .search_turn(&cur_go, &[], 17, false, 1, &mut eval_fn)
            .unwrap();
        assert!(!hit0);
        cur_go.step_in_place(a0);
        // Pick an opponent reply that WAS expanded in the forest
        let opp_idx = searcher.last_forest.as_ref().unwrap().trees[0].nodes[0]
            .children
            .iter()
            .enumerate()
            .find_map(|(k, c)| {
                let first_c = (*c)?;
                let cn = &searcher.last_forest.as_ref().unwrap().trees[0].nodes[first_c];
                if searcher.last_forest.as_ref().unwrap().trees[0].nodes[0].acts[k] == a0 {
                    cn.children
                        .iter()
                        .enumerate()
                        .find_map(|(ok, oc)| oc.map(|_| cn.acts[ok]))
                } else {
                    None
                }
            })
            .expect("expanded 2-ply child");
        cur_go.step_in_place(opp_idx);
        let (_, hit1) = searcher
            .search_turn(&cur_go, &[a0, opp_idx], 17, false, 2, &mut eval_fn)
            .unwrap();
        assert!(hit1);
        assert_eq!(searcher.stats().saved_root_evals, 1);

        // Part C: Xiangqi states with identical board/key/ply/rule60/check10 but different horse shuffle
        // paths in `hist` must fail `states_exact_equiv`.
        let uci_to_act = |xs: &crate::xiangqi::XiangqiState, uci: &str| -> usize {
            xs.uci_to_action(uci).unwrap()
        };
        let apply_seq = |seq: &[&str]| -> crate::xiangqi::XiangqiState {
            let mut xs = crate::xiangqi::XiangqiState::initial();
            for &mv in seq {
                let a = uci_to_act(&xs, mv);
                xs.step_in_place(a);
            }
            xs
        };
        let xq_a = apply_seq(&["h0g2", "h9g7", "g2h0", "g7h9"]);
        let xq_b = apply_seq(&["b0c2", "b9c7", "c2b0", "c7b9"]);
        assert_eq!(xq_a.board, xq_b.board);
        assert_eq!(xq_a.key, xq_b.key);
        assert_eq!(xq_a.ply, xq_b.ply);
        assert_eq!(xq_a.rule60, xq_b.rule60);
        assert_eq!(xq_a.check10, xq_b.check10);
        assert!(
            !GameState::Xiangqi(Box::new(xq_a)).states_exact_equiv(&GameState::Xiangqi(Box::new(xq_b))),
            "different repetition hist must fail exact equiv"
        );
    }

    #[test]
    fn test_stateful_searcher_preserves_subtree_across_forced_single_move() {
        // Turn 0 (Red): King d0, Pawn a6 vs King e9, Rook c2 -> 3 legal moves (a6a7, a6b6, d0d1).
        // Red plays a6a7, Black plays c2c0+ (check!). Red now has ONLY 1 legal move (d0d1) because
        // d0->e0 would face Black King on e9. Then Black plays c0c5, giving Red >= 2 legal moves
        // at ply 4 where the 4-ply subtree [a6a7, c2c0, d0d1, c0c5] should be reused!
        let fen = "4k4/9/9/P8/9/9/9/2r6/9/3K5 w - - 0 1";
        let mut s = crate::xiangqi::XiangqiState::from_fen(fen).unwrap();
        let a_a6a7 = s.uci_to_action("a6a7").unwrap();
        let mut s1 = s.clone();
        s1.step_in_place(a_a6a7);
        let a_c2c0 = s1.uci_to_action("c2c0").unwrap();
        let mut s2 = s1.clone();
        s2.step_in_place(a_c2c0);
        assert_eq!(s2.legal_actions(0).len(), 1, "check must force d0d1");
        let a_d0d1 = s2.uci_to_action("d0d1").unwrap();
        let mut s3 = s2.clone();
        s3.step_in_place(a_d0d1);
        let a_c0c5 = s3.uci_to_action("c0c5").unwrap();

        let n_acts = GameKind::Xiangqi.n_actions();
        let mut eval_fn = |n: usize, _t: &[u8], _m: &[u8]| -> Result<(Vec<f32>, Vec<f32>), ()> {
            let mut lps = vec![-6.0f32; n * n_acts];
            for row in 0..n {
                for &pref in &[a_c2c0, a_d0d1, a_c0c5] {
                    lps[row * n_acts + pref] = 6.0;
                }
                lps[row * n_acts + a_a6a7] = 10.0;
            }
            Ok((lps, vec![0.0f32; n]))
        };

        let mut searcher = StatefulGumbelSearcher::new(
            GameKind::Xiangqi,
            0,
            0.0,
            16,
            50.0,
            1.0,
            true,
            false,
        );

        let (chosen0, hit0) = searcher
            .search_turn(
                &GameState::Xiangqi(Box::new(s.clone())),
                &[],
                32,
                false,
                0,
                &mut eval_fn,
            )
            .unwrap();
        assert_eq!(chosen0, a_a6a7);
        assert!(!hit0);
        assert!(searcher.has_tree());
        let evals_after_t0 = searcher.stats().actual_nn_evals;

        // Turn 2: forced evasion d0d1 (0 NN evals, preserves Turn 0 forest & accumulates path)
        s.step_in_place(a_a6a7);
        s.step_in_place(a_c2c0);
        let (chosen2, hit2) = searcher
            .search_turn(
                &GameState::Xiangqi(Box::new(s.clone())),
                &[a_a6a7, a_c2c0],
                32,
                false,
                0,
                &mut eval_fn,
            )
            .unwrap();
        assert_eq!(chosen2, a_d0d1);
        assert!(!hit2);
        assert_eq!(searcher.stats().actual_nn_evals, evals_after_t0);
        assert!(searcher.has_tree(), "forest must survive forced move");

        // Turn 4: after d0d1 + c0c5, extracts 4-ply subtree cleanly
        s.step_in_place(a_d0d1);
        s.step_in_place(a_c0c5);
        assert!(s.legal_actions(0).len() > 1);
        let (_chosen4, hit4) = searcher
            .search_turn(
                &GameState::Xiangqi(Box::new(s)),
                &[a_d0d1, a_c0c5],
                32,
                false,
                0,
                &mut eval_fn,
            )
            .unwrap();
        assert!(hit4, "must hit 4-ply subtree across forced single-move ply");
        assert_eq!(searcher.stats().saved_root_evals, 1);
    }

    #[test]
    fn test_codex_repro_othello_dag_bound_refresh_and_warm_single_move_terminal() {
        // Repro 1 (Codex P1 #1): Othello8 with use_dag=true where a child node is proven via another
        // transposition path before extracting along [20, 47]. Post-order refresh must tighten
        // parent edge [l_child, u_child] so warm budget=2 picks winning action 4, never losing 60.
        let st_dag = GameState::Othello8(crate::othello8::Othello8State {
            me: 0x8001_21b5_efca_3320,
            opp: 0x0efe_5e4a_1024_cccf,
        });
        let n_acts = GameKind::Othello8.n_actions();
        let lp_zero = vec![0.0f32; n_acts];
        let mut f_dag = RustGumbelForest::new(
            GameKind::Othello8,
            vec![st_dag.clone()],
            &lp_zero,
            &[0.0],
            64,
            0.0,
            256,
            16,
            50.0,
            1.0,
            false,
            true,
            true,
            0,
        );
        while let Some((n, _, _)) = f_dag.next_pending_batch() {
            f_dag.apply_evals(&vec![0.0f32; n * n_acts], &vec![0.0f32; n]);
        }
        let s_after = st_dag.step_tree(20).step_tree(47);
        if let Some(sub) = f_dag.extract_subtree(0, &[20, 47], Some(&s_after)) {
            assert!(sub.validate_invariants());
            let root = &sub.nodes[0];
            if let Some(e4) = root.acts.iter().position(|&a| a == 4) {
                if let Some(c4) = root.children[e4] {
                    assert!(
                        (root.l_child[e4] - (-sub.nodes[c4].u).clamp(-1.0, 1.0)).abs() <= 1e-6,
                        "parent edge 4 lower bound must reflect refreshed child upper bound"
                    );
                    assert!(
                        (root.u_child[e4] - (-sub.nodes[c4].l).clamp(-1.0, 1.0)).abs() <= 1e-6,
                        "parent edge 4 upper bound must reflect refreshed child lower bound"
                    );
                }
            }
            let mut f_warm = RustGumbelForest::new_with_subtrees(
                GameKind::Othello8,
                vec![RootInit::Warm(sub)],
                64,
                0.0,
                2,
                16,
                50.0,
                1.0,
                false,
                true,
                true,
                0,
            );
            while let Some((n, _, _)) = f_warm.next_pending_batch() {
                f_warm.apply_evals(&vec![0.0f32; n * n_acts], &vec![0.0f32; n]);
            }
            let (acts_w, _, v_w, _) = f_warm.finish();
            assert_ne!(acts_w[0], 60, "must never pick proven-losing action 60");
            assert_eq!(acts_w[0], 4, "must pick proven winning action 4");
            assert!(
                v_w[0] >= 0.0,
                "expected non-losing value after DAG bound refresh, got {}",
                v_w[0]
            );
        }

        // Repro 2 (Codex P2 #2): Warm single-legal-move root leading directly to terminal node
        // must perform single-move terminal lookahead identically to Cold.
        let w = (1u64 << 1) | (1u64 << 57) | (1u64 << 40);
        let st_t = GameState::Othello8(crate::othello8::Othello8State {
            me: !(w | 1 | (1u64 << 56)),
            opp: w,
        });
        let s_t = st_t.step_tree(0);
        let mut f_parent = RustGumbelForest::new(
            GameKind::Othello8,
            vec![st_t],
            &lp_zero,
            &[0.0],
            64,
            0.0,
            2,
            16,
            50.0,
            1.0,
            false,
            true,
            false,
            0,
        );
        while let Some((n, _, _)) = f_parent.next_pending_batch() {
            f_parent.apply_evals(&vec![0.0f32; n * n_acts], &vec![0.75f32; n]);
        }
        let sub_t = f_parent.extract_subtree(0, &[0], Some(&s_t)).unwrap();
        let mut warm_t = RustGumbelForest::new_with_subtrees(
            GameKind::Othello8,
            vec![RootInit::Warm(sub_t)],
            64,
            0.0,
            32,
            16,
            50.0,
            1.0,
            false,
            true,
            false,
            0,
        );
        let mut cold_t = RustGumbelForest::new(
            GameKind::Othello8,
            vec![s_t],
            &lp_zero,
            &[0.75],
            64,
            0.0,
            32,
            16,
            50.0,
            1.0,
            false,
            true,
            false,
            0,
        );
        assert!(warm_t.next_pending_batch().is_none() && cold_t.next_pending_batch().is_none());
        let (_, _, vw, _) = warm_t.finish();
        let (_, _, vc, _) = cold_t.finish();
        assert_eq!(vw, vec![-1.0]);
        assert_eq!(vw, vc);
    }

    #[test]
    fn test_validate_invariants_rejects_corrupted_bounds_and_cycles() {
        let st = GameState::initial(GameKind::Othello8);
        let n_acts = GameKind::Othello8.n_actions();
        let mut f = RustGumbelForest::new(
            GameKind::Othello8,
            vec![st],
            &vec![0.0f32; n_acts],
            &[0.0],
            64,
            0.0,
            16,
            16,
            50.0,
            1.0,
            false,
            true,
            false,
            0,
        );
        while let Some((n, _, _)) = f.next_pending_batch() {
            f.apply_evals(&vec![0.0f32; n * n_acts], &vec![0.0f32; n]);
        }
        let a0 = f.trees[0].nodes[0].acts[0];
        let base = f.extract_subtree(0, &[a0], None).unwrap();
        assert!(base.validate_invariants());

        let mut bad_bounds = base.clone();
        bad_bounds.nodes[0].l = 0.8;
        bad_bounds.nodes[0].u = -0.2;
        assert!(!bad_bounds.validate_invariants());

        let mut bad_cycle = base.clone();
        let e_with_child = bad_cycle.nodes[0]
            .children
            .iter()
            .position(|c| c.is_some())
            .unwrap();
        bad_cycle.nodes[0].children[e_with_child] = Some(0);
        assert!(!bad_cycle.validate_invariants());
    }

    #[test]
    fn test_stateful_searcher_all_four_games_fuzz_invariants() {
        let configs = [
            (GameKind::Othello8, 64u16, 0.0f64, true, false),
            (GameKind::Othello8, 64u16, 0.0f64, true, true),
            (GameKind::Go9, 80u16, 7.0f64, true, false),
            (GameKind::Gomoku15, 225u16, 0.0f64, true, false),
            (GameKind::Xiangqi, 120u16, 0.0f64, true, false),
            (GameKind::Othello8, 64u16, 0.0f64, false, false),
        ];
        let budgets = [1usize, 2, 9, 32, 65];
        for (cfg_idx, &(kind, max_moves, komi, use_pb, use_dag)) in configs.iter().enumerate() {
            let n_acts = kind.n_actions();
            let mut rng = 0x517c_c1b7_2722_0a95u64
                ^ (cfg_idx as u64 + 1).wrapping_mul(0x9e37_79b9_7f4a_7c15);
            for game_seed in 0..2u64 {
                let mut searcher = StatefulGumbelSearcher::new(
                    kind,
                    max_moves,
                    komi,
                    16,
                    50.0,
                    1.0,
                    use_pb,
                    use_dag,
                );
                let mut st = GameState::initial(kind);
                let mut pending_since_last: Vec<usize> = Vec::new();
                for ply in 0..30usize {
                    if st.terminal_value(max_moves, komi).is_some() {
                        break;
                    }
                    let legal = st.legal_actions(max_moves);
                    if legal.is_empty() {
                        break;
                    }
                    if ply % 2 == 0 {
                        let b = budgets[(cfg_idx + ply / 2 + game_seed as usize) % budgets.len()];
                        let add_gumbel = (ply / 2) % 2 == 1;
                        let before_evals = searcher.stats().actual_nn_evals;
                        let (act, _hit) = searcher
                            .search_turn(
                                &st,
                                &pending_since_last,
                                b,
                                add_gumbel,
                                game_seed * 100 + ply as u64,
                                |n, _, msks| {
                                    let mut lp = vec![-2.0f32; n * n_acts];
                                    let mut val = vec![0.0f32; n];
                                    for r in 0..n {
                                        let mut h = splitmix64(&mut rng);
                                        val[r] = (((h & 0xffff) as f32) / 32768.0) - 1.0;
                                        for a in 0..n_acts {
                                            if msks[r * n_acts + a] != 0 {
                                                h = h.wrapping_mul(6364136223846793005).wrapping_add(1);
                                                lp[r * n_acts + a] = ((h >> 48) as f32) / 65536.0;
                                            }
                                        }
                                    }
                                    Ok::<_, ()>((lp, val))
                                },
                            )
                            .unwrap();
                        let used = searcher.stats().actual_nn_evals - before_evals;
                        assert!(
                            used <= b,
                            "cfg={cfg_idx} ply={ply} spent {used} > budget {b}"
                        );
                        assert!(
                            legal.contains(&act),
                            "illegal move {act} returned on {kind:?}"
                        );
                        if let Some(ref f) = searcher.last_forest {
                            for &c_act in f.trees[0].nodes[0].acts.iter().take(3) {
                                let child_st = st.step_tree(c_act);
                                if let Some(sub) = f.extract_subtree(0, &[c_act], Some(&child_st)) {
                                    assert!(sub.validate_invariants());
                                }
                            }
                        }
                        st.step_in_place(act);
                        pending_since_last.clear();
                        pending_since_last.push(act);
                    } else {
                        // Mix expanded tree reply with occasional random unexpanded reply.
                        let pick = splitmix64(&mut rng) as usize;
                        let opp_act = if pick % 4 != 0 {
                            if let Some(ref f) = searcher.last_forest {
                                let root = &f.trees[0].nodes[0];
                                let prev_act = pending_since_last[0];
                                root.acts
                                    .iter()
                                    .position(|&a| a == prev_act)
                                    .and_then(|e| root.children[e])
                                    .and_then(|c_idx| {
                                        let cn = &f.trees[0].nodes[c_idx];
                                        cn.children
                                            .iter()
                                            .enumerate()
                                            .find_map(|(ok, oc)| oc.map(|_| cn.acts[ok]))
                                    })
                                    .unwrap_or(legal[pick % legal.len()])
                            } else {
                                legal[pick % legal.len()]
                            }
                        } else {
                            legal[pick % legal.len()]
                        };
                        st.step_in_place(opp_act);
                        pending_since_last.push(opp_act);
                    }
                }
            }
        }
    }

    #[test]
    fn test_multi_leaf_vl_wave_reverts_cleanly_and_batches() {
        let kind = GameKind::Xiangqi;
        let n_acts = kind.n_actions();
        let state = GameState::initial(kind);
        let mut root_logits = vec![-2.0; n_acts];
        for (i, &a) in state.legal_actions(0).iter().enumerate() {
            root_logits[a] = -(i as f32) * 0.05;
        }
        let mut forest = RustGumbelForest::new(
            kind,
            vec![state],
            &root_logits,
            &[0.1],
            0,
            0.0,
            1025,
            16,
            50.0,
            1.0,
            false,
            true,
            false,
            0,
        );
        forest.set_ladder_fast_search(64, 0.0);

        let snapshot = |node: &GNode| {
            (
                node.node_n,
                node.node_v_sum.to_bits(),
                node.visits.clone(),
                node.q_sum.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            )
        };
        let mut waves = Vec::new();
        let mut full_final_wave = false;
        let (mut toks, mut masks) = (Vec::new(), Vec::new());
        loop {
            let before: Vec<_> = forest.trees[0].nodes.iter().map(snapshot).collect();
            let Some(n) = forest.next_pending_into(&mut toks, &mut masks) else { break };
            let tree = &forest.trees[0];
            let root = &tree.nodes[0];
            let after: Vec<_> = tree.nodes.iter().map(snapshot).collect();
            assert_eq!(before, after, "virtual visits and values must revert bit-for-bit");
            let mut queued = vec![0; root.acts.len()];
            let mut leaves = std::collections::HashSet::new();
            for pick in &forest.pending {
                queued[pick.path[0].1] += 1;
                assert!(leaves.insert(*pick.path.last().unwrap()));
            }
            for &k in &tree.active_edges {
                let cap = if root.children[k].is_none() { 1 } else { (root.visits[k] / 2).max(1) };
                assert!(queued[k] <= cap.min(64usize.div_ceil(tree.active_edges.len())));
            }
            if tree.active_edges.len() == 2 && n == 64 {
                assert!(tree.active_edges.iter().all(|&k| queued[k] == 32));
                full_final_wave = true;
            }
            waves.push(n);
            let logits: Vec<_> = (0..n * n_acts).map(|i| -((i % n_acts) as f32) * 0.001).collect();
            forest.apply_evals(&logits, &vec![0.05; n]);
        }
        assert_eq!(&waves[..5], &[16, 16, 16, 16, 32]);
        assert!(full_final_wave, "{waves:?}");
        assert!(waves.len() <= 22, "{waves:?}");
        assert_eq!(forest.total_evals, 1025);
    }

    #[test]
    fn test_smart_pruning_retains_winner_cold_and_warm() {
        let state = GameState::initial(GameKind::Xiangqi);
        let n_acts = GameKind::Xiangqi.n_actions();
        let legal = state.legal_actions(0);

        let mut searcher = StatefulGumbelSearcher::new(
            GameKind::Xiangqi,
            0,
            0.0,
            16,
            50.0,
            1.0,
            false,
            false,
        );
        searcher.set_ladder_fast_search(16, 1.0);

        let mut cold_tok = vec![0u8; GameKind::Xiangqi.n_cells()];
        state.encode_tokens_into(&mut cold_tok);
        let mut child0_tok = vec![0u8; GameKind::Xiangqi.n_cells()];
        state.step_tree(legal[0]).encode_tokens_into(&mut child0_tok);

        let eval_fn = |n: usize, t: &[u8], m: &[u8]| -> Result<(Vec<f32>, Vec<f32>), ()> {
            let n_cells = GameKind::Xiangqi.n_cells();
            let mut lp = vec![-10.0f32; n * n_acts];
            let mut vals = vec![0.0f32; n];
            for b in 0..n {
                let row_tok = &t[b * n_cells..(b + 1) * n_cells];
                let is_root = row_tok == cold_tok.as_slice();
                if row_tok == child0_tok.as_slice() {
                    vals[b] = -0.95;
                }
                for a in 0..n_acts {
                    if m[b * n_acts + a] != 0 {
                        lp[b * n_acts + a] = if is_root && a == legal[0] {
                            12.0
                        } else if is_root && a == legal[1] {
                            1.0
                        } else {
                            -(a as f32) * 0.001
                        };
                    }
                }
            }
            Ok((lp, vals))
        };
        let (a0, _) = searcher.search_turn(&state, &[], 1025, false, 0, eval_fn).unwrap();
        let used_cold = searcher.stats().actual_nn_evals;
        assert_eq!(a0, legal[0]);
        assert!(used_cold < 1025, "smart pruning should save evals in cold turn, used {used_cold}");

        // Advance two plies to trigger warm reuse + smart pruning.
        let mut next = state.step_tree(a0);
        let opp = next.legal_actions(0)[0];
        next = next.step_tree(opp);
        let (a1, hit) = searcher
            .search_turn(&next, &[a0, opp], 1025, false, 0, eval_fn)
            .unwrap();
        assert!(hit);
        assert!(next.legal_actions(0).contains(&a1));

        // Multi-root sticky stop: tree 0 prunes early and stays stopped while tree 1 finishes.
        let root_probs = eval_fn(1, &cold_tok, &{
            let mut m = vec![0u8; n_acts];
            state.legal_mask_into(0, &mut m);
            m
        })
        .unwrap();
        let tied_state = state.step_tree(legal[2]);
        let mut tied_tok = vec![0u8; GameKind::Xiangqi.n_cells()];
        tied_state.encode_tokens_into(&mut tied_tok);
        let mut tied_mask = vec![0u8; n_acts];
        tied_state.legal_mask_into(0, &mut tied_mask);
        let tied_probs = eval_fn(1, &tied_tok, &tied_mask).unwrap();
        let mut forest = RustGumbelForest::new(
            GameKind::Xiangqi,
            vec![state.clone(), tied_state],
            &[root_probs.0, tied_probs.0].concat(),
            &[root_probs.1[0], tied_probs.1[0]],
            0,
            0.0,
            1025,
            16,
            50.0,
            1.0,
            false,
            false,
            false,
            0,
        );
        forest.set_ladder_fast_search(1, 1.0);
        let mut t_buf = Vec::new();
        let mut l_buf = Vec::new();
        while let Some(n) = forest.next_pending_into(&mut t_buf, &mut l_buf) {
            let (lp, vals) = eval_fn(n, &t_buf, &l_buf).unwrap();
            forest.apply_evals(&lp, &vals);
        }
        assert!(forest.tree_nn_evals_used(0) < 1025);
        assert_eq!(forest.tree_nn_evals_used(1), 1025);
    }

    #[test]
    fn test_proof_bounds_prune_clear_lead_with_real_backups() {
        let kind = GameKind::Xiangqi;
        let state = GameState::initial(kind);
        let n_acts = kind.n_actions();
        let best = state.legal_actions(0)[0];
        for factor in [0.0, 1.33] {
            let mut forest = RustGumbelForest::new_with_subtrees_opts(
                kind,
                vec![RootInit::Cold {
                    state: state.clone(),
                    logits: &vec![0.0; n_acts],
                    v_raw: 0.0,
                }],
                0,
                0.0,
                257,
                2,
                50.0,
                1.0,
                false,
                true,
                false,
                0,
                SearchOptions {
                    smart_pruning_factor: factor,
                    max_leaves_per_wave: 32,
                    ..Default::default()
                },
            );
            while let Some((n, _, _)) = forest.next_pending_batch() {
                let values: Vec<_> = forest
                    .pending
                    .iter()
                    .map(|p| {
                        let q = if p.path[0].1 == 0 { 0.5 } else { -0.5 };
                        if p.path.len() % 2 == 0 {
                            q
                        } else {
                            -q
                        }
                    })
                    .collect();
                forest.apply_evals(&vec![0.0; n * n_acts], &values);
            }
            let tree = &forest.trees[0];
            assert_eq!(forest.finish().0, [best]);
            assert_eq!(tree.smart_pruned, factor >= 1.0);
            if tree.smart_pruned {
                assert!(forest.total_evals < 257);
                for (k, &n) in tree.nodes[0].visits.iter().enumerate() {
                    assert_eq!(tree.root_q2[k], n as f64 * 0.25);
                }
            } else {
                assert_eq!(forest.total_evals, 257);
            }
        }
    }

    #[test]
    fn test_final_phase_proof_bounds_and_mate_guard() {
        let kind = GameKind::Xiangqi;
        let xs =
            crate::xiangqi::XiangqiState::from_fen("3k5/9/9/9/9/9/9/9/rR7/r3K4 w - - 0 1").unwrap();
        let legal = xs.legal_actions(0);
        let trap = legal.iter().position(|&a| a == xs.uci_to_action("b1b0").unwrap()).unwrap();
        let safe = legal.iter().position(|&a| a == xs.uci_to_action("e0e1").unwrap()).unwrap();
        let mut f = RustGumbelForest::new(
            kind,
            vec![GameState::Xiangqi(Box::new(xs))],
            &vec![0.0; kind.n_actions()],
            &[0.0],
            0,
            0.0,
            145,
            2,
            50.0,
            1.0,
            false,
            true,
            false,
            0,
        );
        f.set_ladder_fast_search(32, 1.33);
        let tree = &mut f.trees[0];
        tree.phases_left = 1;
        tree.phase_target = 64;
        tree.active_edges = vec![safe, trap];
        for k in [safe, trap] {
            tree.nodes[0].visits[k] = 32;
            tree.root_q2[k] = 8.0;
        }
        tree.nodes[0].q_sum[trap] = 28.0;
        tree.nodes[0].q_sum[safe] = -28.0;
        assert!(!maybe_smart_prune_final_phase(tree, 64, 0));
        assert_eq!(tree.active_edges, [safe, trap]);
        // Narrow leads at 32/64 visits never pass the worst-case minimax bound even with zero empirical variance.
        tree.nodes[0].q_sum[safe] = 1.0;
        tree.nodes[0].q_sum[trap] = -1.0;
        for k in [safe, trap] {
            tree.root_q2[k] = 1.0 / 32.0;
        }
        assert!(!maybe_smart_prune_final_phase(tree, 64, 0));
        // An insurmountable minimax lead (under remaining / smart_pruning_factor) prunes cleanly to `safe`.
        tree.nodes[0].q_sum[safe] = 28.0;
        tree.nodes[0].q_sum[trap] = -28.0;
        assert!(maybe_smart_prune_final_phase(tree, 64, 0));
        assert_eq!(f.finish().0, [legal[safe]]);

        let tree = &mut f.trees[0];
        tree.smart_pruned = false;
        tree.active_edges = vec![trap, safe];
        tree.nodes[0].visits.fill(0);
        tree.nodes[0].l_child[safe] = 0.0;
        tree.nodes[0].u_child[trap] = 0.0;
        tree.smart_pruning_factor = 0.0;
        assert!(!maybe_smart_prune_final_phase(tree, 64, 0));
        tree.smart_pruning_factor = 1.33;
        assert!(maybe_smart_prune_final_phase(tree, 64, 0));
        assert_eq!(tree.active_edges, [safe]);
    }

    #[test]
    fn test_non_root_collision_stalls_sharp_prior_instead_of_spraying() {
        let kind = GameKind::Xiangqi;
        let state = GameState::initial(kind);
        let node = GNode {
            state,
            is_terminal: false,
            v_raw: 0.0,
            node_v_sum: 0.0,
            node_n: 2,
            l: -1.0,
            u: 1.0,
            acts: vec![0, 1, 2],
            logits: vec![10.0, 0.0, -1.0],
            pi_prior: vec![0.9999, 0.00005, 0.00005],
            q_sum: vec![0.0, 0.0, 0.0],
            visits: vec![1, 0, 0],
            l_child: vec![-1.0; 3],
            u_child: vec![1.0; 3],
            children: vec![None; 3],
        };
        assert_eq!(
            select_non_root_edge_excluding(&node, 1, 50.0, 1.0, true, Some(&[(1, 0)])),
            None
        );
        assert_eq!(
            select_non_root_edge_excluding(&node, 1, 50.0, 1.0, true, None),
            Some(0)
        );
    }

    #[test]
    fn test_proof_bounds_never_smart_prunes_unproven_mate_trap() {
        let xs = crate::xiangqi::XiangqiState::from_fen("3k5/9/9/9/9/9/9/9/rR7/r3K4 w - - 0 1")
            .unwrap();
        let b1b0 = xs.uci_to_action("b1b0").unwrap();
        let e0e1 = xs.uci_to_action("e0e1").unwrap();
        let mut after_b1b0 = xs.clone();
        after_b1b0.step_in_place(b1b0);
        let a0b0 = after_b1b0.uci_to_action("a0b0").unwrap();
        let a1a9 = after_b1b0.uci_to_action("a1a9").unwrap();

        let state = GameState::Xiangqi(Box::new(xs));
        let n_acts = GameKind::Xiangqi.n_actions();
        let n_cells = GameKind::Xiangqi.n_cells();
        let mut root_pi = vec![-100.0f32; n_acts];
        root_pi[b1b0] = 0.0;
        root_pi[e0e1] = -0.01;

        for factor in [0.0, 1.0, 1.33] {
            let mut memo: HashMap<Vec<u8>, (Vec<f32>, f32)> = HashMap::new();
            let mut f = RustGumbelForest::new(
                GameKind::Xiangqi,
                vec![state.clone()],
                &root_pi,
                &[0.0],
                0,
                0.0,
                145,
                16,
                50.0,
                1.0,
                false,
                true,
                false,
                0,
            );
            // The network favors b1b0 and hides a0b0#. Keep searching until its loss is proven.
            f.set_ladder_fast_search(32, factor);
            while let Some((n, _, _)) = f.next_pending_batch() {
                let mut logits = vec![0.0f32; n * n_acts];
                let mut vals = vec![0.0f32; n];
                for (i, p) in f.pending.iter().enumerate() {
                    let is_b1b0 = f.trees[0].nodes[0].acts[p.path[0].1] == b1b0;
                    if is_b1b0 {
                        vals[i] = if p.path.len() % 2 == 0 { 0.8 } else { -0.8 };
                        if p.path.len() == 1 {
                            let row = &mut logits[i * n_acts..(i + 1) * n_acts];
                            row.fill(-100.0);
                            row[a1a9] = 0.0;
                            row[a0b0] = -4.9;
                        }
                    }
                    let mut tok = vec![0u8; n_cells];
                    p.state.encode_tokens_into(&mut tok);
                    let row = &mut logits[i * n_acts..(i + 1) * n_acts];
                    let (known, w) = memo.entry(tok).or_insert_with(|| (row.to_vec(), vals[i]));
                    row.copy_from_slice(known);
                    vals[i] = *w;
                }
                f.apply_evals(&logits, &vals);
            }
            let root = &f.trees[0].nodes[0];
            let bi = root.acts.iter().position(|&a| a == b1b0).unwrap();
            assert!(
                root.u_child[bi] < -0.999,
                "expected b1b0 proven lost for factor={factor}, got u={}",
                root.u_child[bi]
            );
            let (chosen, _, _, _) = f.finish();
            assert_eq!(chosen[0], e0e1, "factor={factor} should pick safe e0e1");
        }
    }

    #[test]
    fn test_dag_hit_ignores_queued_virtual_visits() {
        let mut nodes = vec![GNode {
            state: GameState::initial(GameKind::Othello8),
            is_terminal: false,
            v_raw: 0.25,
            node_v_sum: 0.25,
            node_n: 1,
            l: -1.0,
            u: 1.0,
            acts: vec![0, 1],
            logits: vec![0.0, 0.0],
            pi_prior: vec![0.5, 0.5],
            q_sum: vec![0.25, 0.0],
            visits: vec![1, 0],
            l_child: vec![-1.0, -1.0],
            u_child: vec![1.0, 1.0],
            children: vec![None, None],
        }];
        let mut saved_q: HashMap<usize, (usize, f64, Vec<f64>)> = HashMap::new();
        snapshot_vl_node(&nodes, &mut saved_q, 0);
        // Simulate a queued Virtual Visit on edge 0 with q_virt = -0.5.
        nodes[0].visits[0] += 1;
        nodes[0].q_sum[0] += -0.5;
        nodes[0].node_n += 1;
        nodes[0].node_v_sum += -0.5;
        let v_est = node_real_backup_value(&nodes, 0, &saved_q, false);
        assert!(
            (v_est - 0.25).abs() < 1e-12,
            "DAG/cycle value must ignore in-flight virtual visits, got {v_est}"
        );
    }

    #[test]
    fn test_ladder_fast_search_default_zero_bit_identical() {
        let state = GameState::initial(GameKind::Xiangqi);
        let n_acts = GameKind::Xiangqi.n_actions();
        let mut root_logits = vec![-5.0f32; n_acts];
        for (i, &a) in state.legal_actions(0).iter().enumerate() {
            root_logits[a] = -(i as f32) * 0.1;
        }
        let run = |set_default: bool| {
            let mut s = StatefulGumbelSearcher::new(
                GameKind::Xiangqi,
                0,
                0.0,
                16,
                50.0,
                1.0,
                true,
                false,
            );
            if set_default {
                s.set_ladder_fast_search(0, 0.0);
            }
            let mut seq = Vec::new();
            let (act, _) = s
                .search_turn(&state, &[], 65, true, 99, |n, _, m| {
                    seq.push(n);
                    let mut lp = vec![-4.0f32; n * n_acts];
                    for b in 0..n {
                        for a in 0..n_acts {
                            if m[b * n_acts + a] != 0 {
                                lp[b * n_acts + a] = -(a as f32) * 0.002;
                            }
                        }
                    }
                    Ok::<_, ()>((lp, vec![0.12f32; n]))
                })
                .unwrap();
            (act, seq, s.stats().actual_nn_evals)
        };
        assert_eq!(run(false), run(true));
    }

    #[test]
    fn test_max_leaves_per_wave_one_emits_single_leaf() {
        let state = GameState::initial(GameKind::Xiangqi);
        let n_acts = GameKind::Xiangqi.n_actions();
        let mut s = StatefulGumbelSearcher::new(
            GameKind::Xiangqi,
            0,
            0.0,
            16,
            50.0,
            1.0,
            true,
            false,
        );
        s.set_search_options(SearchOptions {
            reuse_budget_mode: ReuseBudgetMode::NewEvals,
            max_leaves_per_wave: 1,
            smart_pruning_factor: 0.0,
        });
        let mut wave_sizes = Vec::new();
        let _ = s
            .search_turn(&state, &[], 33, false, 1, |n, _, m| {
                wave_sizes.push(n);
                let mut lp = vec![-4.0f32; n * n_acts];
                for b in 0..n {
                    for a in 0..n_acts {
                        if m[b * n_acts + a] != 0 {
                            lp[b * n_acts + a] = -(a as f32) * 0.002;
                        }
                    }
                }
                Ok::<_, ()>((lp, vec![0.12f32; n]))
            })
            .unwrap();
        assert!(
            wave_sizes.iter().all(|&w| w == 1),
            "max_leaves_per_wave=1 must dispatch at most 1 leaf per wave, got {wave_sizes:?}"
        );
        assert_eq!(wave_sizes.len(), 33);
    }
}
