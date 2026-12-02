use rayon::prelude::*;

use crate::fe_search::{GameKind, GameState};

const BOUND_EPS: f64 = 1e-6;

#[derive(Clone)]
struct PBNode {
    state: GameState,
    is_terminal: bool,
    v_prior: f64,
    f: f64,
    l: f64,
    u: f64,
    sigma: f64,
    acts: Vec<usize>,
    q_init: Vec<f64>,
    q_backed: Vec<f64>,
    q_eff: Vec<f64>,
    #[cfg_attr(not(test), allow(dead_code))]
    pi_prior: Vec<f64>,
    log_pi_prior: Vec<f64>,
    sig_child: Vec<f64>,
    work_child: Vec<f64>,
    l_child: Vec<f64>,
    u_child: Vec<f64>,
    pi_exp: Vec<f64>,
    children: Vec<Option<usize>>,
    parent: Option<usize>,
    parent_idx: usize,
}

#[derive(Clone)]
struct PBPending {
    tree_idx: usize,
    parent_node: usize,
    edge_idx: usize,
    state: GameState,
}

fn update_pb_node(node: &mut PBNode, tau_exp: f64, beta_work: f64) {
    let k_len = node.acts.len();
    if k_len == 0 {
        return;
    }

    let mut best_l = f64::NEG_INFINITY;
    let mut best_u = f64::NEG_INFINITY;
    let mut best_q = f64::NEG_INFINITY;
    for k in 0..k_len {
        let lo = node.l_child[k];
        let hi = node.u_child[k];
        let qe = node.q_backed[k].clamp(lo, hi);
        node.q_eff[k] = qe;
        if lo > best_l {
            best_l = lo;
        }
        if hi > best_u {
            best_u = hi;
        }
        if qe > best_q {
            best_q = qe;
        }
    }
    node.l = best_l.clamp(-1.0, 1.0);
    node.u = best_u.clamp(-1.0, 1.0);
    // Hard minimax readout clamped to exact proven interval [L, U]
    node.f = best_q.clamp(node.l, node.u);

    if node.l >= node.u - BOUND_EPS {
        node.sigma = 0.0;
        node.pi_exp.resize(k_len, 0.0);
        for k in 0..k_len {
            node.pi_exp[k] = if node.l_child[k] >= node.u - BOUND_EPS { 1.0 } else { 0.0 };
        }
        let s: f64 = node.pi_exp.iter().sum();
        if s > 0.0 {
            for p in &mut node.pi_exp {
                *p /= s;
            }
        } else {
            node.pi_exp[0] = 1.0;
        }
        return;
    }

    let mut scores = Vec::with_capacity(k_len);
    let mut m_sc = f64::NEG_INFINITY;
    for k in 0..k_len {
        let proven_edge = node.l_child[k] >= node.u_child[k] - BOUND_EPS;
        let dominated = node.u_child[k] <= node.l + BOUND_EPS;
        if proven_edge || dominated {
            scores.push(-1e12);
            continue;
        }
        let sig = node.sig_child[k];
        let w_pen = 1.0 + beta_work * node.work_child[k].max(0.0);
        let q_opt = node.q_eff[k] + (sig * sig) / (2.0 * tau_exp * w_pen);
        if q_opt > m_sc {
            m_sc = q_opt;
        }
        scores.push(q_opt);
    }

    node.pi_exp.resize(k_len, 0.0);
    let mut w_sum = 0.0;
    for k in 0..k_len {
        if scores[k] < -1e9 {
            node.pi_exp[k] = 0.0;
        } else {
            let w = ((scores[k] - m_sc) / tau_exp).exp();
            node.pi_exp[k] = w;
            w_sum += w;
        }
    }
    if w_sum > 0.0 {
        let inv = 1.0 / w_sum;
        for p in &mut node.pi_exp {
            *p *= inv;
        }
    } else {
        let inv = 1.0 / (k_len as f64);
        node.pi_exp.fill(inv);
    }

    let mut var_sum = 0.0;
    for k in 0..k_len {
        let p = node.pi_exp[k];
        let s = node.sig_child[k];
        var_sum += p * p * s * s;
    }
    node.sigma = var_sum.sqrt();
}

fn backup_pb(nodes: &mut [PBNode], start_idx: Option<usize>, tau_exp: f64, beta_work: f64) {
    let mut cur = start_idx;
    while let Some(idx) = cur {
        update_pb_node(&mut nodes[idx], tau_exp, beta_work);
        let child_f = nodes[idx].f;
        let child_l = nodes[idx].l;
        let child_u = nodes[idx].u;
        let child_sig = nodes[idx].sigma;
        let p_opt = nodes[idx].parent;
        let p_edge = nodes[idx].parent_idx;
        if let Some(p_idx) = p_opt {
            nodes[p_idx].q_backed[p_edge] = -child_f;
            nodes[p_idx].l_child[p_edge] = -child_u;
            nodes[p_idx].u_child[p_edge] = -child_l;
            nodes[p_idx].sig_child[p_edge] = child_sig;
            if child_l >= child_u - BOUND_EPS {
                nodes[p_idx].work_child[p_edge] = 0.0;
            }
        }
        cur = p_opt;
    }
}

fn admissible_edges(nd: &PBNode) -> Vec<bool> {
    let k_len = nd.acts.len();
    let proven = nd.l >= nd.u - BOUND_EPS;
    let mut mask = vec![false; k_len];
    let mut any = false;
    for k in 0..k_len {
        let ok = if proven {
            nd.l_child[k] >= nd.l - BOUND_EPS
        } else {
            nd.u_child[k] >= nd.l - BOUND_EPS
        };
        mask[k] = ok;
        any |= ok;
    }
    if !any {
        mask.fill(true);
    }
    mask
}

fn collect_pb_frontiers(nodes: &[PBNode], beta_work: f64) -> Vec<(f64, usize, usize)> {
    let mut out = Vec::new();
    if nodes.is_empty() || nodes[0].is_terminal || nodes[0].l >= nodes[0].u - BOUND_EPS {
        return out;
    }
    let mut stack = vec![(0usize, 1.0f64)];
    while let Some((u_idx, sens)) = stack.pop() {
        if sens <= 1e-12 {
            continue;
        }
        let u = &nodes[u_idx];
        if u.is_terminal || u.l >= u.u - BOUND_EPS {
            continue;
        }
        for (edge_idx, child_opt) in u.children.iter().enumerate() {
            if u.u_child[edge_idx] <= u.l + BOUND_EPS || u.l_child[edge_idx] >= u.u_child[edge_idx] - BOUND_EPS {
                continue;
            }
            let p_edge = u.pi_exp[edge_idx];
            if p_edge <= 1e-12 {
                continue;
            }
            if let Some(child_idx) = child_opt {
                if !nodes[*child_idx].is_terminal && nodes[*child_idx].l < nodes[*child_idx].u - BOUND_EPS {
                    stack.push((*child_idx, sens * p_edge));
                }
            } else {
                let w_pen = 1.0 + beta_work * u.work_child[edge_idx].max(0.0);
                let lev = (sens * p_edge * u.sig_child[edge_idx]) / w_pen;
                out.push((lev, u_idx, edge_idx));
            }
        }
    }
    out
}

pub struct HarvestedNodes {
    pub tokens_u8: Vec<u8>,
    pub masks_u8: Vec<u8>,
    pub v_targets: Vec<f32>,
    pub pi_targets: Vec<f32>,
    pub surprises: Vec<f32>,
    pub work_targets: Vec<f32>,
    pub priorities: Vec<f32>,
    pub is_root: Vec<u8>,
}

pub struct RustPBForest {
    pub kind: GameKind,
    pub max_moves: u16,
    pub komi: f64,
    pub n_evals_per_root: usize,
    pub leaves_per_step: usize,
    pub tau_model: f64,
    pub tau_exp: f64,
    pub sigma_floor: f64,
    pub beta_work: f64,
    trees: Vec<Vec<PBNode>>,
    evals_per_tree: Vec<usize>,
    pending: Vec<PBPending>,
    pub total_evals: usize,
    wave_iters: usize,
    max_iters: usize,
}

impl RustPBForest {
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        kind: GameKind,
        roots: Vec<GameState>,
        q_root: &[f32],
        v_root: &[f32],
        sig_root: &[f32],
        work_root: &[f32],
        max_moves: u16,
        komi: f64,
        n_evals_per_root: usize,
        leaves_per_step: usize,
        tau_model: f64,
        tau_exp: f64,
        sigma_floor: f64,
        beta_work: f64,
    ) -> Self {
        let n_trees = roots.len();
        let n_acts = kind.n_actions();
        let mut trees = Vec::with_capacity(n_trees);
        for (i, st) in roots.into_iter().enumerate() {
            if let Some(tv) = st.terminal_value(max_moves, komi) {
                let tv_f = tv as f64;
                trees.push(vec![PBNode {
                    state: st,
                    is_terminal: true,
                    v_prior: tv_f,
                    f: tv_f,
                    l: tv_f,
                    u: tv_f,
                    sigma: 0.0,
                    acts: Vec::new(),
                    q_init: Vec::new(),
                    q_backed: Vec::new(),
                    q_eff: Vec::new(),
                    pi_prior: Vec::new(),
                    log_pi_prior: Vec::new(),
                    sig_child: Vec::new(),
                    work_child: Vec::new(),
                    l_child: Vec::new(),
                    u_child: Vec::new(),
                    pi_exp: Vec::new(),
                    children: Vec::new(),
                    parent: None,
                    parent_idx: 0,
                }]);
                continue;
            }
            let acts = st.legal_actions(max_moves);
            let q_slice = &q_root[i * n_acts..(i + 1) * n_acts];
            let sig = (sig_root[i] as f64).max(sigma_floor);
            let wrk = (work_root[i] as f64).max(0.0);
            let qp: Vec<f64> = acts.iter().map(|&a| q_slice[a] as f64).collect();
            let (pi_pr, log_pi_pr) = softmax_and_log_f64(&qp, tau_model);
            let n_a = acts.len();
            let mut node = PBNode {
                state: st,
                is_terminal: false,
                v_prior: v_root[i] as f64,
                f: v_root[i] as f64,
                l: -1.0,
                u: 1.0,
                sigma: sig,
                acts,
                q_init: qp.clone(),
                q_backed: qp.clone(),
                q_eff: qp,
                pi_prior: pi_pr,
                log_pi_prior: log_pi_pr,
                sig_child: vec![sig; n_a],
                work_child: vec![wrk; n_a],
                l_child: vec![-1.0; n_a],
                u_child: vec![1.0; n_a],
                pi_exp: Vec::new(),
                children: vec![None; n_a],
                parent: None,
                parent_idx: 0,
            };
            update_pb_node(&mut node, tau_exp, beta_work);
            trees.push(vec![node]);
        }
        Self {
            kind,
            max_moves,
            komi,
            n_evals_per_root,
            leaves_per_step,
            tau_model,
            tau_exp,
            sigma_floor,
            beta_work,
            trees,
            evals_per_tree: vec![1; n_trees],
            pending: Vec::new(),
            total_evals: n_trees,
            wave_iters: 0,
            max_iters: n_evals_per_root + 8,
        }
    }

    pub fn next_pending_batch(&mut self) -> Option<(usize, Vec<u8>, Vec<u8>)> {
        self.pending.clear();
        let max_moves = self.max_moves;
        let komi = self.komi;
        let n_evals_per_root = self.n_evals_per_root;
        let leaves_per_step = self.leaves_per_step;
        let tau_exp = self.tau_exp;
        let beta_work = self.beta_work;

        while self.wave_iters < self.max_iters {
            self.wave_iters += 1;
            let results: Vec<(bool, Vec<PBPending>)> = self
                .trees
                .par_iter_mut()
                .zip(self.evals_per_tree.par_iter())
                .enumerate()
                .map(|(t_idx, (nodes, &evals_used))| {
                    if evals_used >= n_evals_per_root || nodes[0].l >= nodes[0].u - BOUND_EPS {
                        return (false, Vec::new());
                    }
                    let mut frontiers = collect_pb_frontiers(nodes, beta_work);
                    if frontiers.is_empty() {
                        return (false, Vec::new());
                    }
                    frontiers.sort_by(|a, b| b.0.total_cmp(&a.0));
                    let mut picks = Vec::new();
                    let mut picked = 0usize;
                    for &(_, u_idx, edge_idx) in &frontiers {
                        if picked >= leaves_per_step || evals_used + picked >= n_evals_per_root {
                            break;
                        }
                        let act = nodes[u_idx].acts[edge_idx];
                        let child_state = nodes[u_idx].state.step_tree(act);
                        if let Some(term) = child_state.terminal_value(max_moves, komi) {
                            let tv = term as f64;
                            let child_idx = nodes.len();
                            nodes.push(PBNode {
                                state: child_state,
                                is_terminal: true,
                                v_prior: tv,
                                f: tv,
                                l: tv,
                                u: tv,
                                sigma: 0.0,
                                acts: Vec::new(),
                                q_init: Vec::new(),
                                q_backed: Vec::new(),
                                q_eff: Vec::new(),
                                pi_prior: Vec::new(),
                                log_pi_prior: Vec::new(),
                                sig_child: Vec::new(),
                                work_child: Vec::new(),
                                l_child: Vec::new(),
                                u_child: Vec::new(),
                                pi_exp: Vec::new(),
                                children: Vec::new(),
                                parent: Some(u_idx),
                                parent_idx: edge_idx,
                            });
                            nodes[u_idx].children[edge_idx] = Some(child_idx);
                            nodes[u_idx].q_backed[edge_idx] = -tv;
                            nodes[u_idx].l_child[edge_idx] = -tv;
                            nodes[u_idx].u_child[edge_idx] = -tv;
                            nodes[u_idx].sig_child[edge_idx] = 0.0;
                            nodes[u_idx].work_child[edge_idx] = 0.0;
                            backup_pb(nodes, Some(u_idx), tau_exp, beta_work);
                            if nodes[0].l >= nodes[0].u - BOUND_EPS {
                                picks.clear();
                                break;
                            }
                        } else {
                            picks.push(PBPending {
                                tree_idx: t_idx,
                                parent_node: u_idx,
                                edge_idx,
                                state: child_state,
                            });
                            picked += 1;
                        }
                    }
                    picks.retain(|pk| {
                        let pn = &nodes[pk.parent_node];
                        pn.l < pn.u - BOUND_EPS && pn.u_child[pk.edge_idx] > pn.l + BOUND_EPS
                    });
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
                let mut toks = vec![0u8; n * n_cells];
                let mut msks = vec![0u8; n * n_acts];
                self.pending
                    .par_iter()
                    .zip(toks.par_chunks_mut(n_cells))
                    .zip(msks.par_chunks_mut(n_acts))
                    .for_each(|((pick, t_dst), m_dst)| {
                        pick.state.encode_tokens_into(t_dst);
                        pick.state.legal_mask_into(max_moves, m_dst);
                    });
                return Some((n, toks, msks));
            }
        }
        None
    }

    pub fn apply_evals(&mut self, q_flat: &[f32], v_arr: &[f32], sig_arr: &[f32], work_arr: &[f32]) {
        let n_acts = self.kind.n_actions();
        let max_moves = self.max_moves;
        let tau_model = self.tau_model;
        let tau_exp = self.tau_exp;
        let sigma_floor = self.sigma_floor;
        let beta_work = self.beta_work;
        self.total_evals += self.pending.len();

        let pending = std::mem::take(&mut self.pending);
        for (row_idx, pick) in pending.into_iter().enumerate() {
            self.evals_per_tree[pick.tree_idx] += 1;
            let nodes = &mut self.trees[pick.tree_idx];
            let acts = pick.state.legal_actions(max_moves);
            let q_row = &q_flat[row_idx * n_acts..(row_idx + 1) * n_acts];
            let sig = (sig_arr[row_idx] as f64).max(sigma_floor);
            let wrk = (work_arr[row_idx] as f64).max(0.0);
            let qp: Vec<f64> = acts.iter().map(|&a| q_row[a] as f64).collect();
            let (pi_pr, log_pi_pr) = softmax_and_log_f64(&qp, tau_model);
            let n_a = acts.len();
            let child_idx = nodes.len();
            let mut leaf = PBNode {
                state: pick.state,
                is_terminal: false,
                v_prior: v_arr[row_idx] as f64,
                f: v_arr[row_idx] as f64,
                l: -1.0,
                u: 1.0,
                sigma: sig,
                acts,
                q_init: qp.clone(),
                q_backed: qp.clone(),
                q_eff: qp,
                pi_prior: pi_pr,
                log_pi_prior: log_pi_pr,
                sig_child: vec![sig; n_a],
                work_child: vec![wrk; n_a],
                l_child: vec![-1.0; n_a],
                u_child: vec![1.0; n_a],
                pi_exp: Vec::new(),
                children: vec![None; n_a],
                parent: Some(pick.parent_node),
                parent_idx: pick.edge_idx,
            };
            update_pb_node(&mut leaf, tau_exp, beta_work);
            nodes.push(leaf);
            nodes[pick.parent_node].children[pick.edge_idx] = Some(child_idx);
            nodes[pick.parent_node].work_child[pick.edge_idx] = wrk;
            backup_pb(nodes, Some(child_idx), tau_exp, beta_work);
        }
    }

    pub fn pending_len(&self) -> usize {
        self.pending.len()
    }

    pub fn harvest_training_targets(&self, tau_mmd: f64, mmd_alpha: f64, eta_mmd: f64) -> HarvestedNodes {
        let n_cells = self.kind.n_cells();
        let n_acts = self.kind.n_actions();
        let w_prior = 1.0 / (1.0 + eta_mmd * mmd_alpha);
        let max_moves = self.max_moves;

        let mut tokens_u8 = Vec::new();
        let mut masks_u8 = Vec::new();
        let mut v_targets = Vec::new();
        let mut pi_targets = Vec::new();
        let mut surprises = Vec::new();
        let mut work_targets = Vec::new();
        let mut priorities = Vec::new();
        let mut is_root = Vec::new();

        for nodes in &self.trees {
            let m = nodes.len();
            if m == 0 {
                continue;
            }
            let mut subtree = vec![1usize; m];
            for idx in (0..m).rev() {
                if let Some(p_idx) = nodes[idx].parent {
                    subtree[p_idx] += subtree[idx];
                }
            }
            for (idx, nd) in nodes.iter().enumerate() {
                if nd.is_terminal || nd.acts.is_empty() {
                    continue;
                }
                let has_expanded = nd.children.iter().any(|c| c.is_some());
                if idx > 0 && !has_expanded {
                    continue;
                }
                let t_off = tokens_u8.len();
                tokens_u8.resize(t_off + n_cells, 0);
                nd.state.encode_tokens_into(&mut tokens_u8[t_off..t_off + n_cells]);

                let m_off = masks_u8.len();
                masks_u8.resize(m_off + n_acts, 0);
                let _ = nd.state.legal_mask_into(max_moves, &mut masks_u8[m_off..m_off + n_acts]);

                let proven = nd.l >= nd.u - BOUND_EPS;
                v_targets.push(nd.f.clamp(-1.0, 1.0) as f32);
                surprises.push((nd.f - nd.v_prior).abs().clamp(0.0, 2.0) as f32);
                // Positive log(1+subtree) for proven nodes; negative for right-censored unproven nodes
                let wrk_mag = ((subtree[idx] as f64).ln_1p() as f32).clamp(0.0, 8.0);
                work_targets.push(if proven { wrk_mag } else { -wrk_mag });
                is_root.push(if idx == 0 { 1u8 } else { 0u8 });

                let mut max_flip = 0.0f64;
                for k in 0..nd.acts.len() {
                    if nd.children[k].is_some() {
                        let d = (nd.q_eff[k] - nd.q_init[k]).abs();
                        if d > max_flip {
                            max_flip = d;
                        }
                    }
                }
                priorities.push((1.0 + if proven { 2.0 } else { 0.0 } + 2.0 * max_flip.min(1.0)) as f32);

                // Admissible-masked closed-form MM-CES target policy (exact identity when eta_mmd == 0)
                let adm = admissible_edges(nd);
                let q_max = nd
                    .q_eff
                    .iter()
                    .enumerate()
                    .filter(|(k, _)| adm[*k])
                    .map(|(_, &q)| q)
                    .fold(f64::NEG_INFINITY, f64::max);
                let mut logits = Vec::with_capacity(nd.acts.len());
                let mut l_max = f64::NEG_INFINITY;
                for k in 0..nd.acts.len() {
                    if !adm[k] {
                        logits.push(-1e9);
                        continue;
                    }
                    let lg = w_prior * (nd.log_pi_prior[k] + eta_mmd * (nd.q_eff[k] - q_max) / tau_mmd);
                    if lg > l_max {
                        l_max = lg;
                    }
                    logits.push(lg);
                }
                let p_off = pi_targets.len();
                pi_targets.resize(p_off + n_acts, 0.0f32);
                let mut w_sum = 0.0f64;
                let mut ws = Vec::with_capacity(nd.acts.len());
                for lg in logits {
                    let w = if lg < -1e8 { 0.0 } else { (lg - l_max).exp() };
                    ws.push(w);
                    w_sum += w;
                }
                if w_sum > 0.0 {
                    for (&a, &w) in nd.acts.iter().zip(ws.iter()) {
                        pi_targets[p_off + a] = (w / w_sum) as f32;
                    }
                } else {
                    let n_adm = adm.iter().filter(|&&b| b).count().max(1);
                    let inv = 1.0f32 / (n_adm as f32);
                    for (k, &a) in nd.acts.iter().enumerate() {
                        if adm[k] {
                            pi_targets[p_off + a] = inv;
                        }
                    }
                }
            }
        }

        HarvestedNodes {
            tokens_u8,
            masks_u8,
            v_targets,
            pi_targets,
            surprises,
            work_targets,
            priorities,
            is_root,
        }
    }

    pub fn finish(&self, tau_out: f64) -> (Vec<usize>, Vec<f64>, Vec<f64>, Vec<u8>, usize) {
        let n_trees = self.trees.len();
        let n_acts = self.kind.n_actions();
        let mut best_actions = Vec::with_capacity(n_trees);
        let mut pis = vec![0.0f64; n_trees * n_acts];
        let mut fs = Vec::with_capacity(n_trees);
        let mut proven = Vec::with_capacity(n_trees);

        for (i, nodes) in self.trees.iter().enumerate() {
            let root = &nodes[0];
            fs.push(root.f);
            proven.push(if root.l >= root.u - BOUND_EPS { 1u8 } else { 0u8 });
            if root.acts.is_empty() {
                best_actions.push(0);
                continue;
            }
            let adm = admissible_edges(root);
            let mut best_k = 0usize;
            let mut best_pair = (f64::NEG_INFINITY, f64::NEG_INFINITY);
            for k in 0..root.acts.len() {
                if !adm[k] {
                    continue;
                }
                let pair = (root.q_eff[k], root.q_backed[k]);
                if pair.0 > best_pair.0 || (pair.0 == best_pair.0 && pair.1 > best_pair.1) {
                    best_pair = pair;
                    best_k = k;
                }
            }
            best_actions.push(root.acts[best_k]);

            let row = &mut pis[i * n_acts..(i + 1) * n_acts];
            let adm_vals: Vec<f64> = root
                .acts
                .iter()
                .enumerate()
                .filter(|(k, _)| adm[*k])
                .map(|(k, _)| root.q_eff[k])
                .collect();
            let adm_probs = softmax_f64(&adm_vals, tau_out);
            let mut j = 0usize;
            for (k, &a) in root.acts.iter().enumerate() {
                if adm[k] {
                    row[a] = adm_probs[j];
                    j += 1;
                }
            }
        }
        (best_actions, pis, fs, proven, self.total_evals)
    }
}

fn softmax_and_log_f64(vals: &[f64], tau: f64) -> (Vec<f64>, Vec<f64>) {
    if vals.is_empty() {
        return (Vec::new(), Vec::new());
    }
    let m = vals.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let inv_t = 1.0 / tau.max(1e-4);
    let scaled: Vec<f64> = vals.iter().map(|&v| (v - m) * inv_t).collect();
    let sum: f64 = scaled.iter().map(|&z| z.exp()).sum();
    let log_z = if sum > 0.0 { sum.ln() } else { 0.0 };
    let log_p: Vec<f64> = scaled.into_iter().map(|z| z - log_z).collect();
    let probs: Vec<f64> = log_p.iter().map(|&lp| lp.exp()).collect();
    (probs, log_p)
}

fn softmax_f64(vals: &[f64], tau: f64) -> Vec<f64> {
    softmax_and_log_f64(vals, tau).0
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::go9::Go9State;
    use crate::gomoku15::Gomoku15State;

    #[test]
    fn test_gomoku15_forced_win_proof_stops_early() {
        // Construct a Gomoku15 position where Black has 4-in-a-row at row 7 cols 5..8 -> playing (7,9)=114 or (7,4)=109 wins in 1 ply
        let mut s = Gomoku15State::initial();
        for k in 0..3 {
            s.step_in_place(7 * 15 + 5 + k);
            s.step_in_place(k);
        }
        s.step_in_place(7 * 15 + 8);
        s.step_in_place(3);

        // Give uniform 0 prior Q, except bias the winning action slightly via Q=0.1 or let frontier find it
        let mut q = vec![0.0f32; 225];
        q[7 * 15 + 9] = 0.2;
        let v = vec![0.0f32];
        let sig = vec![0.5f32];
        let wrk = vec![1.0f32];
        let mut forest = RustPBForest::new(
            GameKind::Gomoku15,
            vec![GameState::Gomoku15(s)],
            &q,
            &v,
            &sig,
            &wrk,
            225,
            7.0,
            16,
            4,
            0.05,
            0.25,
            0.03,
            0.25,
        );
        while let Some((n, _, _)) = forest.next_pending_batch() {
            let zq = vec![0.0f32; n * 225];
            let zv = vec![0.0f32; n];
            let zs = vec![0.2f32; n];
            let zw = vec![1.0f32; n];
            forest.apply_evals(&zq, &zv, &zs, &zw);
        }
        let (best, _, fs, proven, evals) = forest.finish(0.05);
        assert_eq!(proven[0], 1);
        assert!((fs[0] - 1.0).abs() < 1e-6);
        assert!(best[0] == 7 * 15 + 9 || best[0] == 7 * 15 + 4);
        assert!(evals <= 5); // Stopped early as soon as 1-ply proof closed [1.0, 1.0]!

        let hv = forest.harvest_training_targets(0.05, 0.1, 0.2);
        assert!(!hv.v_targets.is_empty());
        assert!((hv.v_targets[0] - 1.0).abs() < 1e-6);
        assert!(hv.work_targets[0] >= 0.0);
        assert!(hv.priorities[0] >= 3.0);
    }

    #[test]
    fn test_go9_pb_forest_terminal_proof() {
        // After 1 pass, passing again immediately yields terminal score -> proven [L=U]
        let mut g = Go9State::initial();
        g.step_in_place(0); // B plays A9 -> B has all 81 area (+74)
        g.step_in_place(81); // W passes once
        // Now it's B's turn; if B passes (81) -> game ends with W turn, B=+74 -> term for W is -1 => parent B gets +1!
        let mut q = vec![-0.1f32; 82];
        q[81] = 0.3;
        let mut forest = RustPBForest::new(
            GameKind::Go9,
            vec![GameState::Go9(g)],
            &q,
            &[0.0f32],
            &[0.4f32],
            &[1.0f32],
            300,
            7.0,
            16,
            2,
            0.05,
            0.25,
            0.03,
            0.25,
        );
        let nxt = forest.next_pending_batch();
        assert!(nxt.is_none()); // Proved in wave 1 via terminal pass with zero extra evals
        let (best, _, fs, proven, evals) = forest.finish(0.05);
        assert_eq!(proven[0], 1);
        assert_eq!(best[0], 81);
        assert!((fs[0] - 1.0).abs() < 1e-6);
        assert_eq!(evals, 1);
    }

    #[test]
    fn test_pb_harvest_preserves_refutation_max_flip() {
        // Root prior over-optimistically rates action 0 at +0.8, while after 1 ply opponent wins (-1.0)
        // or refutes sharply. Verify harvest_training_targets sees max_flip against original q_init!
        let g = Go9State::initial();
        let mut q = vec![-0.2f32; 82];
        q[0] = 0.85;
        let mut forest = RustPBForest::new(
            GameKind::Go9,
            vec![GameState::Go9(g)],
            &q,
            &[0.5f32],
            &[0.4f32],
            &[1.0f32],
            20,
            7.0,
            8,
            1,
            0.05,
            0.25,
            0.03,
            0.25,
        );
        while let Some((n, _, _)) = forest.next_pending_batch() {
            // Child predicts all actions around +0.9 for opponent -> -0.9 for root (a huge ~1.75 flip from +0.85)
            let zq = vec![0.9f32; n * 82];
            let zv = vec![0.9f32; n];
            let zs = vec![0.1f32; n];
            let zw = vec![1.0f32; n];
            forest.apply_evals(&zq, &zv, &zs, &zw);
            break;
        }
        let hv = forest.harvest_training_targets(0.10, 0.05, 0.25);
        assert!(!hv.priorities.is_empty());
        // priority = 1.0 + 0 (not proven) + 2.0 * min(1.0, max_flip), with max_flip ~ 1.75 -> >= 2.99
        assert!(hv.priorities[0] > 2.9, "expected high refutation priority, got {}", hv.priorities[0]);
    }

    #[test]
    fn test_codex_p0_proven_win_never_picks_or_distills_losing_move() {
        // Exact Codex P0-1 counterexample: moves [110, 0, 111, 1, 112, 2, 113, 3] leave Black 114 instant win,
        // while Black 5 lets White win on 4! Give losing move 5 higher prior Q=+2.0 than winning move 114 Q=+0.5!
        let mut s = Gomoku15State::initial();
        for &(b, w) in &[(110usize, 0usize), (111, 1), (112, 2), (113, 3)] {
            s.step_in_place(b);
            s.step_in_place(w);
        }
        let mut q = vec![-0.5f32; 225];
        q[5] = 2.0; // losing move has huge prior!
        q[114] = 0.5; // instant winning move
        q[109] = -0.4; // keep other 4-in-row low so frontier probes 5 vs 114 cleanly
        let mut forest = RustPBForest::new(
            GameKind::Gomoku15,
            vec![GameState::Gomoku15(s)],
            &q,
            &[0.0f32],
            &[0.5f32],
            &[1.0f32],
            225,
            7.0,
            16,
            4,
            0.05,
            0.25,
            0.03,
            0.25,
        );
        // Must prove on 114 without even evaluating non-terminal siblings if wave already closed [1,1],
        // and even if evaluated pessimistically on 5, admissible filter MUST pick 114!
        while let Some((n, _, _)) = forest.next_pending_batch() {
            let mut zq = vec![0.9f32; n * 225];
            zq[4] = 1.0;
            let zv = vec![0.9f32; n];
            let zs = vec![0.1f32; n];
            let zw = vec![1.0f32; n];
            forest.apply_evals(&zq, &zv, &zs, &zw);
        }
        let (best, pis, fs, proven, evals) = forest.finish(0.05);
        assert_eq!(proven[0], 1);
        assert!((fs[0] - 1.0).abs() < 1e-6);
        assert_eq!(best[0], 114);
        assert_eq!(evals, 1); // mid-wave proof short-circuit saved sibling NN eval!
        assert_eq!(pis[5], 0.0);
        assert!(pis[114] > 0.99);

        let hv = forest.harvest_training_targets(0.10, 0.05, 0.25);
        assert_eq!(hv.pi_targets[5], 0.0);
        assert!(hv.pi_targets[114] > 0.99);
    }

    #[test]
    fn test_codex_p1_mm_ces_zero_eta_is_identity() {
        let g = Go9State::initial();
        let mut q = vec![-0.1f32; 82];
        q[40] = 0.25;
        q[0] = -0.30;
        let tau_model = 0.20;
        let mut forest = RustPBForest::new(
            GameKind::Go9,
            vec![GameState::Go9(g)],
            &q,
            &[0.0f32],
            &[0.3f32],
            &[1.0f32],
            160,
            7.0,
            4,
            1,
            tau_model,
            0.25,
            0.03,
            0.25,
        );
        while let Some((n, _, _)) = forest.next_pending_batch() {
            let zq = vec![-0.8f32; n * 82];
            let zv = vec![-0.8f32; n];
            let zs = vec![0.1f32; n];
            let zw = vec![1.0f32; n];
            forest.apply_evals(&zq, &zv, &zs, &zw);
            break;
        }
        let hv = forest.harvest_training_targets(0.10, 0.05, 0.0);
        let max_d = (0..82)
            .map(|a| (hv.pi_targets[a] as f64 - forest.trees[0][0].pi_prior[a]).abs())
            .fold(0.0f64, f64::max);
        assert!(max_d < 1e-6, "eta_mmd=0 must preserve pi_prior, max_diff={max_d}");
        assert!(hv.work_targets[0] <= 0.0, "unproven node must yield non-positive censored work target");
    }

    #[test]
    fn test_pb_terminal_root_safe() {
        let mut s = Gomoku15State::initial();
        for k in 0..4 {
            s.step_in_place(k);
            s.step_in_place(15 + k);
        }
        s.step_in_place(4); // Black wins on row 0; White to move sees -1.0
        let mut forest = RustPBForest::new(
            GameKind::Gomoku15,
            vec![GameState::Gomoku15(s)],
            &vec![0.0f32; 225],
            &[0.0f32],
            &[0.3f32],
            &[1.0f32],
            225,
            7.0,
            8,
            2,
            0.05,
            0.25,
            0.03,
            0.25,
        );
        assert!(forest.next_pending_batch().is_none());
        let (_, _, fs, proven, evals) = forest.finish(0.05);
        assert_eq!(proven[0], 1);
        assert!((fs[0] - (-1.0)).abs() < 1e-6);
        assert_eq!(evals, 1);
    }
}
