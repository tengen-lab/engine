use rayon::prelude::*;

use crate::go9::{self, Go9State};
use crate::gomoku15::{self, Gomoku15State};
use crate::othello8::{self, Othello8State};
use crate::xiangqi::{self, XiangqiState};

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum GameKind {
    Go9,
    Gomoku15,
    Othello8,
    Xiangqi,
}

impl GameKind {
    pub fn from_name(name: &str) -> Result<Self, String> {
        match name {
            "go9" => Ok(GameKind::Go9),
            "gomoku15" | "gomoku15_multirule" => Ok(GameKind::Gomoku15),
            "othello8" => Ok(GameKind::Othello8),
            "xiangqi" => Ok(GameKind::Xiangqi),
            other => Err(format!("Unsupported Rust game: {other}")),
        }
    }

    pub fn n_cells(self) -> usize {
        match self {
            GameKind::Go9 => go9::N_CELLS,
            GameKind::Gomoku15 => gomoku15::N_CELLS,
            GameKind::Othello8 => othello8::N_CELLS,
            GameKind::Xiangqi => xiangqi::N_CELLS,
        }
    }

    pub fn n_actions(self) -> usize {
        match self {
            GameKind::Go9 => go9::N_ACTIONS,
            GameKind::Gomoku15 => gomoku15::N_ACTIONS,
            GameKind::Othello8 => othello8::N_ACTIONS,
            GameKind::Xiangqi => xiangqi::N_ACTIONS,
        }
    }
}

#[derive(Clone, Debug)]
pub enum GameState {
    Go9(Go9State),
    Gomoku15(Gomoku15State),
    Othello8(Othello8State),
    Xiangqi(Box<XiangqiState>),
}

impl GameState {
    pub fn initial(kind: GameKind) -> Self {
        Self::initial_with_rule(kind, 0)
    }

    pub fn initial_with_rule(kind: GameKind, default_rule: u8) -> Self {
        match kind {
            GameKind::Go9 => GameState::Go9(Go9State::initial()),
            GameKind::Gomoku15 => GameState::Gomoku15(Gomoku15State::initial_with_rule(default_rule)),
            GameKind::Othello8 => GameState::Othello8(Othello8State::initial()),
            GameKind::Xiangqi => GameState::Xiangqi(Box::new(XiangqiState::initial())),
        }
    }

    pub fn is_action_legal(&self, action: usize, max_moves: u16) -> bool {
        if self.terminal_value(max_moves, 0.0).is_some() {
            return false;
        }
        let n_acts = match self {
            GameState::Go9(_) => go9::N_ACTIONS,
            GameState::Gomoku15(_) => gomoku15::N_ACTIONS,
            GameState::Othello8(_) => othello8::N_ACTIONS,
            GameState::Xiangqi(_) => xiangqi::N_ACTIONS,
        };
        if action >= n_acts {
            return false;
        }
        let mut msk = vec![0u8; n_acts];
        let _ = self.legal_mask_into(max_moves, &mut msk);
        msk[action] != 0
    }

    pub fn reset_in_place(&mut self) {
        match self {
            GameState::Go9(s) => s.reset_in_place(),
            GameState::Gomoku15(s) => s.reset_in_place(),
            GameState::Othello8(s) => *s = Othello8State::initial(),
            GameState::Xiangqi(s) => **s = XiangqiState::initial(),
        }
    }

    pub fn step_in_place(&mut self, action: usize) {
        match self {
            GameState::Go9(s) => s.step_in_place(action),
            GameState::Gomoku15(s) => s.step_in_place(action),
            GameState::Othello8(s) => *s = s.step(action),
            GameState::Xiangqi(s) => s.step_in_place(action),
        }
    }

    pub fn step_tree(&self, action: usize) -> Self {
        match self {
            GameState::Go9(s) => GameState::Go9(s.step_tree(action)),
            GameState::Gomoku15(s) => GameState::Gomoku15(s.step_clone(action)),
            GameState::Othello8(s) => GameState::Othello8(s.step(action)),
            GameState::Xiangqi(s) => GameState::Xiangqi(Box::new(s.step_clone(action))),
        }
    }

    pub fn terminal_value(&self, max_moves: u16, komi: f64) -> Option<f32> {
        match self {
            GameState::Go9(s) => s.terminal_value(max_moves, komi),
            GameState::Gomoku15(s) => s.terminal_value(),
            GameState::Othello8(s) => s.terminal_value(),
            GameState::Xiangqi(s) => s.terminal_value(max_moves),
        }
    }

    pub fn legal_mask_into(&self, max_moves: u16, out_mask: &mut [u8]) -> usize {
        match self {
            GameState::Go9(s) => s.legal_mask_into(max_moves, out_mask),
            GameState::Gomoku15(s) => s.legal_mask_into(out_mask),
            GameState::Othello8(s) => s.legal_mask_into(out_mask),
            GameState::Xiangqi(s) => s.legal_mask_into(max_moves, out_mask),
        }
    }

    /// Universal 1-ply terminal-rule admissibility mask D(s) for M=1 fast moves and e1 evaluation.
    pub fn admissible_fast_mask_into(
        &self,
        max_moves: u16,
        komi: f64,
        legal_mask: &[u8],
        out_mask: &mut [u8],
    ) -> usize {
        match self {
            GameState::Xiangqi(s) => s.admissible_fast_mask_into(max_moves, legal_mask, out_mask),
            GameState::Gomoku15(s) => s.admissible_fast_mask_into(legal_mask, out_mask),
            GameState::Go9(_) | GameState::Othello8(_) => {
                debug_assert_eq!(legal_mask.len(), out_mask.len());
                let legal_cnt = legal_mask.iter().filter(|&&m| m != 0).count();
                if legal_cnt <= 1 {
                    out_mask.copy_from_slice(legal_mask);
                    return legal_cnt;
                }
                out_mask.fill(0);
                let mut wins = Vec::new();
                let mut safe = Vec::with_capacity(legal_cnt);
                for (a, &m) in legal_mask.iter().enumerate() {
                    if m == 0 {
                        continue;
                    }
                    match self.step_tree(a).terminal_value(max_moves, komi) {
                        Some(tv) if tv < -0.5 => wins.push(a),
                        Some(tv) if tv > 0.5 => {}
                        _ => safe.push(a),
                    }
                }
                if !wins.is_empty() {
                    for &a in &wins {
                        out_mask[a] = 1;
                    }
                    wins.len()
                } else if !safe.is_empty() {
                    for &a in &safe {
                        out_mask[a] = 1;
                    }
                    safe.len()
                } else {
                    out_mask.copy_from_slice(legal_mask);
                    legal_cnt
                }
            }
        }
    }

    pub fn legal_actions(&self, max_moves: u16) -> Vec<usize> {
        let n_acts = match self {
            GameState::Go9(_) => go9::N_ACTIONS,
            GameState::Gomoku15(_) => gomoku15::N_ACTIONS,
            GameState::Othello8(_) => othello8::N_ACTIONS,
            GameState::Xiangqi(_) => xiangqi::N_ACTIONS,
        };
        let mut msk = vec![0u8; n_acts];
        let _ = self.legal_mask_into(max_moves, &mut msk);
        let mut acts = Vec::with_capacity(n_acts);
        for (i, &v) in msk.iter().enumerate() {
            if v != 0 {
                acts.push(i);
            }
        }
        acts
    }

    pub fn encode_tokens_into(&self, out: &mut [u8]) {
        match self {
            GameState::Go9(s) => s.encode_tokens_into(out),
            GameState::Gomoku15(s) => s.encode_tokens_into(out),
            GameState::Othello8(s) => s.encode_tokens_into(out),
            GameState::Xiangqi(s) => s.encode_tokens_into(out),
        }
    }

    pub fn encode_tokens_and_legal_into(
        &self,
        max_moves: u16,
        out_tokens: &mut [u8],
        out_mask: &mut [u8],
        out_acts: &mut Vec<usize>,
    ) {
        match self {
            GameState::Xiangqi(s) => {
                s.encode_and_legal_into(max_moves, out_tokens, out_mask, out_acts);
            }
            _ => {
                self.encode_tokens_into(out_tokens);
                let _ = self.legal_mask_into(max_moves, out_mask);
                out_acts.clear();
                for (i, &v) in out_mask.iter().enumerate() {
                    if v != 0 {
                        out_acts.push(i);
                    }
                }
            }
        }
    }

    pub fn encode_terminal_field_pair(&self, out_even: &mut [u8], out_odd: &mut [u8]) {
        match self {
            GameState::Go9(s) => s.encode_terminal_field_pair(out_even, out_odd),
            GameState::Gomoku15(s) => s.encode_terminal_field_pair(out_even, out_odd),
            GameState::Othello8(s) => s.encode_terminal_field_pair(out_even, out_odd),
            GameState::Xiangqi(s) => s.encode_terminal_field_pair(out_even, out_odd),
        }
    }

    pub fn states_exact_equiv(&self, other: &Self) -> bool {
        match (self, other) {
            (GameState::Go9(a), GameState::Go9(b)) => a.exact_equiv(b),
            (GameState::Gomoku15(a), GameState::Gomoku15(b)) => {
                a.rule == b.rule
                    && a.to_move == b.to_move
                    && a.ply == b.ply
                    && a.winner_curr == b.winner_curr
                    && a.stones == b.stones
            }
            (GameState::Othello8(a), GameState::Othello8(b)) => a.me == b.me && a.opp == b.opp,
            (GameState::Xiangqi(a), GameState::Xiangqi(b)) => a.to_bytes() == b.to_bytes(),
            _ => false,
        }
    }
}

#[derive(Clone)]
struct FENode {
    state: GameState,
    is_terminal: bool,
    f: f64,
    sigma: f64,
    acts: Vec<usize>,
    q_children: Vec<f64>,
    sigma_children: Vec<f64>,
    pi_exp: Vec<f64>,
    children: Vec<Option<usize>>,
    parent: Option<usize>,
    parent_idx: usize,
}

#[derive(Clone)]
struct PendingPick {
    tree_idx: usize,
    parent_node: usize,
    edge_idx: usize,
    state: GameState,
}

fn update_fe_node(node: &mut FENode, tau: f64, tau_exp: f64) {
    let qc = &node.q_children;
    let sc = &node.sigma_children;
    if qc.is_empty() {
        return;
    }
    let m = qc.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let sum_exp: f64 = qc.iter().map(|&q| ((q - m) / tau).exp()).sum();
    node.f = m + tau * sum_exp.ln();

    let mut q_opt = Vec::with_capacity(qc.len());
    let mut m_opt = f64::NEG_INFINITY;
    for (&q, &s) in qc.iter().zip(sc.iter()) {
        let qo = q + (s * s) / (2.0 * tau_exp);
        if qo > m_opt {
            m_opt = qo;
        }
        q_opt.push(qo);
    }
    let mut w_sum = 0.0;
    node.pi_exp.resize(qc.len(), 0.0);
    for (k, &qo) in q_opt.iter().enumerate() {
        let w = ((qo - m_opt) / tau_exp).exp();
        node.pi_exp[k] = w;
        w_sum += w;
    }
    let inv_w = if w_sum > 0.0 { 1.0 / w_sum } else { 1.0 };
    let mut var_sum = 0.0;
    for (k, &s) in sc.iter().enumerate() {
        node.pi_exp[k] *= inv_w;
        let p = node.pi_exp[k];
        var_sum += p * p * s * s;
    }
    node.sigma = var_sum.sqrt();
}

fn backup_fe(nodes: &mut [FENode], start_idx: Option<usize>, tau: f64, tau_exp: f64) {
    let mut cur = start_idx;
    while let Some(idx) = cur {
        update_fe_node(&mut nodes[idx], tau, tau_exp);
        let child_f = nodes[idx].f;
        let child_sig = nodes[idx].sigma;
        let p_opt = nodes[idx].parent;
        let p_edge = nodes[idx].parent_idx;
        if let Some(p_idx) = p_opt {
            nodes[p_idx].q_children[p_edge] = -child_f;
            nodes[p_idx].sigma_children[p_edge] = child_sig;
        }
        cur = p_opt;
    }
}

fn collect_frontiers(nodes: &[FENode]) -> Vec<(f64, usize, usize)> {
    let mut out = Vec::new();
    if nodes.is_empty() || nodes[0].is_terminal {
        return out;
    }
    let mut stack = vec![(0usize, 1.0f64)];
    while let Some((u_idx, sens)) = stack.pop() {
        if sens <= 1e-12 {
            continue;
        }
        let u = &nodes[u_idx];
        for (edge_idx, child_opt) in u.children.iter().enumerate() {
            let p_edge = u.pi_exp[edge_idx];
            if let Some(child_idx) = child_opt {
                if !nodes[*child_idx].is_terminal {
                    stack.push((*child_idx, sens * p_edge));
                }
            } else {
                let lev = sens * p_edge * u.sigma_children[edge_idx];
                out.push((lev, u_idx, edge_idx));
            }
        }
    }
    out
}

pub struct RustFEForest {
    pub kind: GameKind,
    pub max_moves: u16,
    pub komi: f64,
    pub n_evals_per_root: usize,
    pub leaves_per_step: usize,
    pub tau: f64,
    pub tau_exp: f64,
    pub sigma_floor: f64,
    trees: Vec<Vec<FENode>>,
    evals_per_tree: Vec<usize>,
    pending: Vec<PendingPick>,
    pub total_evals: usize,
    wave_iters: usize,
    max_iters: usize,
}

impl RustFEForest {
    pub fn new(
        kind: GameKind,
        roots: Vec<GameState>,
        q_root: &[f32],
        sig_root: &[f32],
        max_moves: u16,
        komi: f64,
        n_evals_per_root: usize,
        leaves_per_step: usize,
        tau: f64,
        tau_exp: f64,
        sigma_floor: f64,
    ) -> Self {
        let n_trees = roots.len();
        let n_acts = kind.n_actions();
        let mut trees = Vec::with_capacity(n_trees);
        for (i, st) in roots.into_iter().enumerate() {
            if let Some(tv_f32) = st.terminal_value(max_moves, komi) {
                let node = FENode {
                    state: st,
                    is_terminal: true,
                    f: tv_f32 as f64,
                    sigma: 0.0,
                    acts: Vec::new(),
                    q_children: Vec::new(),
                    sigma_children: Vec::new(),
                    pi_exp: Vec::new(),
                    children: Vec::new(),
                    parent: None,
                    parent_idx: 0,
                };
                trees.push(vec![node]);
            } else {
                let acts = st.legal_actions(max_moves);
                if acts.len() == 1 {
                    let child_st = st.step_tree(acts[0]);
                    if let Some(term) = child_st.terminal_value(max_moves, komi) {
                        let parent_v = -(term as f64);
                        let mut root_node = FENode {
                            state: st,
                            is_terminal: false,
                            f: parent_v,
                            sigma: 0.0,
                            acts: acts.clone(),
                            q_children: vec![parent_v],
                            sigma_children: vec![0.0],
                            pi_exp: Vec::new(),
                            children: vec![Some(1)],
                            parent: None,
                            parent_idx: 0,
                        };
                        update_fe_node(&mut root_node, tau, tau_exp);
                        let child_node = FENode {
                            state: child_st,
                            is_terminal: true,
                            f: term as f64,
                            sigma: 0.0,
                            acts: Vec::new(),
                            q_children: Vec::new(),
                            sigma_children: Vec::new(),
                            pi_exp: Vec::new(),
                            children: Vec::new(),
                            parent: Some(0),
                            parent_idx: 0,
                        };
                        trees.push(vec![root_node, child_node]);
                        continue;
                    }
                }
                let q_slice = &q_root[i * n_acts..(i + 1) * n_acts];
                let sig = (sig_root[i] as f64).max(sigma_floor);
                let qc: Vec<f64> = acts.iter().map(|&a| q_slice[a] as f64).collect();
                let sc = vec![sig; acts.len()];
                let mut node = FENode {
                    state: st,
                    is_terminal: false,
                    f: 0.0,
                    sigma: sig,
                    acts: acts.clone(),
                    q_children: qc,
                    sigma_children: sc,
                    pi_exp: Vec::new(),
                    children: vec![None; acts.len()],
                    parent: None,
                    parent_idx: 0,
                };
                update_fe_node(&mut node, tau, tau_exp);
                trees.push(vec![node]);
            }
        }
        Self {
            kind,
            max_moves,
            komi,
            n_evals_per_root,
            leaves_per_step,
            tau,
            tau_exp,
            sigma_floor,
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
        let tau = self.tau;
        let tau_exp = self.tau_exp;

        while self.wave_iters < self.max_iters {
            self.wave_iters += 1;
            let results: Vec<(bool, Vec<PendingPick>)> = self
                .trees
                .par_iter_mut()
                .zip(self.evals_per_tree.par_iter())
                .enumerate()
                .map(|(t_idx, (nodes, &evals_used))| {
                    if evals_used >= n_evals_per_root {
                        return (false, Vec::new());
                    }
                    let mut frontiers = collect_frontiers(nodes);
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
                            let child_idx = nodes.len();
                            nodes.push(FENode {
                                state: child_state,
                                is_terminal: true,
                                f: term as f64,
                                sigma: 0.0,
                                acts: Vec::new(),
                                q_children: Vec::new(),
                                sigma_children: Vec::new(),
                                pi_exp: Vec::new(),
                                children: Vec::new(),
                                parent: Some(u_idx),
                                parent_idx: edge_idx,
                            });
                            nodes[u_idx].children[edge_idx] = Some(child_idx);
                            nodes[u_idx].q_children[edge_idx] = -(term as f64);
                            nodes[u_idx].sigma_children[edge_idx] = 0.0;
                            backup_fe(nodes, Some(u_idx), tau, tau_exp);
                        } else {
                            picks.push(PendingPick {
                                tree_idx: t_idx,
                                parent_node: u_idx,
                                edge_idx,
                                state: child_state,
                            });
                            picked += 1;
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

    pub fn pending_len(&self) -> usize {
        self.pending.len()
    }

    pub fn apply_evals(&mut self, q_flat: &[f32], sig_arr: &[f32]) {
        let n_acts = self.kind.n_actions();
        let max_moves = self.max_moves;
        let tau = self.tau;
        let tau_exp = self.tau_exp;
        let sigma_floor = self.sigma_floor;
        self.total_evals += self.pending.len();

        let pending = std::mem::take(&mut self.pending);
        for (row_idx, pick) in pending.into_iter().enumerate() {
            self.evals_per_tree[pick.tree_idx] += 1;
            let nodes = &mut self.trees[pick.tree_idx];
            let acts = pick.state.legal_actions(max_moves);
            let q_row = &q_flat[row_idx * n_acts..(row_idx + 1) * n_acts];
            let sig = (sig_arr[row_idx] as f64).max(sigma_floor);
            let qc: Vec<f64> = acts.iter().map(|&a| q_row[a] as f64).collect();
            let sc = vec![sig; acts.len()];
            let child_idx = nodes.len();
            let mut leaf = FENode {
                state: pick.state,
                is_terminal: false,
                f: 0.0,
                sigma: sig,
                acts: acts.clone(),
                q_children: qc,
                sigma_children: sc,
                pi_exp: Vec::new(),
                children: vec![None; acts.len()],
                parent: Some(pick.parent_node),
                parent_idx: pick.edge_idx,
            };
            update_fe_node(&mut leaf, tau, tau_exp);
            nodes.push(leaf);
            nodes[pick.parent_node].children[pick.edge_idx] = Some(child_idx);
            backup_fe(nodes, Some(child_idx), tau, tau_exp);
        }
    }

    pub fn finish(&self) -> (Vec<f64>, Vec<f64>, usize) {
        let n_trees = self.trees.len();
        let n_acts = self.kind.n_actions();
        let mut pis = vec![0.0f64; n_trees * n_acts];
        let mut fs = Vec::with_capacity(n_trees);
        for (i, nodes) in self.trees.iter().enumerate() {
            let root = &nodes[0];
            fs.push(root.f);
            let qc = &root.q_children;
            if qc.is_empty() {
                continue;
            }
            let m = qc.iter().copied().fold(f64::NEG_INFINITY, f64::max);
            let mut w_sum = 0.0;
            let mut ws = Vec::with_capacity(qc.len());
            for &q in qc {
                let w = ((q - m) / self.tau).exp();
                ws.push(w);
                w_sum += w;
            }
            let row = &mut pis[i * n_acts..(i + 1) * n_acts];
            for (&a, &w) in root.acts.iter().zip(ws.iter()) {
                row[a] = w / w_sum;
            }
        }
        (pis, fs, self.total_evals)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::gomoku15::{Gomoku15State, PLAYER_BLACK, RULE_FREESTYLE};

    #[test]
    fn test_fe_single_legal_terminal_lookahead() {
        let mut raw = Gomoku15State::initial_with_rule(RULE_FREESTYLE).to_bytes();
        raw[5] = PLAYER_BLACK;
        raw[7] = 224;
        let mut black_bb = [0u64; 4];
        let mut white_bb = [0u64; 4];
        for sq in 1..225usize {
            let col = 1 + (((sq / 15) + (sq % 15) / 2) % 2) as u8;
            if col == PLAYER_BLACK {
                black_bb[sq >> 6] |= 1u64 << (sq & 63);
            } else {
                white_bb[sq >> 6] |= 1u64 << (sq & 63);
            }
        }
        for i in 0..4 {
            raw[8 + i * 8..16 + i * 8].copy_from_slice(&black_bb[i].to_le_bytes());
            raw[40 + i * 8..48 + i * 8].copy_from_slice(&white_bb[i].to_le_bytes());
        }
        let dec = Gomoku15State::from_bytes(&raw).unwrap();
        assert_eq!(dec.legal_actions(), vec![0]);
        let q_root = vec![0.75f32; 225];
        let sig_root = vec![0.25f32];
        let mut forest = RustFEForest::new(
            GameKind::Gomoku15,
            vec![GameState::Gomoku15(dec)],
            &q_root,
            &sig_root,
            0,
            0.0,
            1,
            1,
            0.1,
            0.1,
            1e-4,
        );
        assert!(forest.next_pending_batch().is_none());
        let (pis, fs, evals) = forest.finish();
        assert_eq!(evals, 1);
        assert!((fs[0] - 0.0).abs() < 1e-9, "expected exact 0.0 draw value, got {}", fs[0]);
        assert!((pis[0] - 1.0).abs() < 1e-9);
    }

    #[test]
    fn admissible_fast_mask_go9_and_othello8() {
        // Go9 max_moves=1 on empty board: Black playing any board cell gets 81 - 7.5 > 0 (win),
        // while PASS yields 0 - 7.5 < 0 (loss) -> D is the 81 board cells only.
        let go_init = GameState::initial(GameKind::Go9);
        let mut legal = vec![0u8; go9::N_ACTIONS];
        let mut adm = vec![0u8; go9::N_ACTIONS];
        assert_eq!(go_init.legal_mask_into(1, &mut legal), 82);
        let n_adm = go_init.admissible_fast_mask_into(1, 7.5, &legal, &mut adm);
        assert_eq!(n_adm, 81);
        assert_eq!(adm[go9::PASS_ACTION], 0);

        // Go9 after Black plays PASS on empty board: White's 2nd PASS immediately wins by komi 7.5.
        let mut go_pass = GameState::initial(GameKind::Go9);
        go_pass.step_in_place(go9::PASS_ACTION);
        assert_eq!(go_pass.legal_mask_into(162, &mut legal), 82);
        let n_adm_w = go_pass.admissible_fast_mask_into(162, 7.5, &legal, &mut adm);
        assert_eq!(n_adm_w, 1);
        assert_eq!(adm[go9::PASS_ACTION], 1);

        // Go9 after [0, 80, 1, PASS]: Black's 2nd PASS loses by komi 7.5 -> PASS excluded.
        let mut go_loss_pass = GameState::initial(GameKind::Go9);
        for a in [0, 80, 1, go9::PASS_ACTION] {
            go_loss_pass.step_in_place(a);
        }
        let n_leg_lp = go_loss_pass.legal_mask_into(162, &mut legal);
        let n_adm_lp = go_loss_pass.admissible_fast_mask_into(162, 7.5, &legal, &mut adm);
        assert_eq!(n_adm_lp, n_leg_lp - 1);
        assert_eq!(adm[go9::PASS_ACTION], 0);

        // Othello8: initial position has no 1-ply terminal moves -> D == A.
        let oth = GameState::initial(GameKind::Othello8);
        let mut o_leg = vec![0u8; othello8::N_ACTIONS];
        let mut o_adm = vec![0u8; othello8::N_ACTIONS];
        let n_o = oth.legal_mask_into(0, &mut o_leg);
        assert_eq!(oth.admissible_fast_mask_into(0, 0.0, &o_leg, &mut o_adm), n_o);
        assert_eq!(o_adm, o_leg);
    }
}
