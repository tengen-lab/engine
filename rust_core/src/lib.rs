mod xiangqi_verify;
pub use tengen_games::{
    fe_search, go9, gomoku15, gomoku_opening, gumbel_search, othello8, pb_search, xiangqi,
};

use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::PyBytes;
use rayon::prelude::*;

use tengen_games::fe_search::{GameKind, GameState, RustFEForest};
use tengen_games::go9::Go9State;
use tengen_games::gomoku15::Gomoku15State;
use tengen_games::gumbel_search::RustGumbelForest;
use tengen_games::othello8::Othello8State;
use tengen_games::pb_search::RustPBForest;
use tengen_games::xiangqi::XiangqiState;

struct EnvSlot {
    state: GameState,
    tokens: Vec<u8>,
    masks: Vec<u8>,
    actions: Vec<i64>,
}

type CompletedTrajTuple = (
    Py<PyBytes>,
    Py<PyBytes>,
    Vec<i64>,
    f32,
    Py<PyBytes>,
    Py<PyBytes>,
);

fn bytes_to_f32_vec(data: &[u8]) -> PyResult<Vec<f32>> {
    if data.len() % 4 != 0 {
        return Err(PyValueError::new_err("float32 buffer length must be multiple of 4"));
    }
    Ok(data
        .chunks_exact(4)
        .map(|c| f32::from_ne_bytes([c[0], c[1], c[2], c[3]]))
        .collect())
}

#[pyclass]
pub struct BatchedEnv {
    kind: GameKind,
    n_slots: usize,
    max_moves: u16,
    komi: f64,
    slots: Vec<EnvSlot>,
    step_toks: Vec<u8>,
    step_msks: Vec<u8>,
}

#[pymethods]
impl BatchedEnv {
    #[new]
    #[pyo3(signature = (game_name, n_slots, max_moves=160, komi=7.0, default_rule=0))]
    fn new(
        game_name: &str,
        n_slots: usize,
        max_moves: u16,
        komi: f64,
        default_rule: u8,
    ) -> PyResult<Self> {
        let kind = GameKind::from_name(game_name).map_err(PyValueError::new_err)?;
        if kind == GameKind::Gomoku15 && default_rule > crate::gomoku15::RULE_RENJU {
            return Err(PyValueError::new_err(format!("Unsupported default_rule {default_rule}")));
        }
        let n_cells = kind.n_cells();
        let n_acts = kind.n_actions();
        let slots = (0..n_slots)
            .map(|_| EnvSlot {
                state: GameState::initial_with_rule(kind, default_rule),
                tokens: Vec::with_capacity(max_moves as usize * n_cells),
                masks: Vec::with_capacity(max_moves as usize * n_acts),
                actions: Vec::with_capacity(max_moves as usize),
            })
            .collect();
        Ok(Self {
            kind,
            n_slots,
            max_moves,
            komi,
            slots,
            step_toks: vec![0u8; n_slots * n_cells],
            step_msks: vec![0u8; n_slots * n_acts],
        })
    }

    fn encode_batch<'py>(
        &mut self,
        py: Python<'py>,
        active_n: usize,
    ) -> (Bound<'py, PyBytes>, Bound<'py, PyBytes>) {
        let n = active_n.min(self.n_slots);
        let n_cells = self.kind.n_cells();
        let n_acts = self.kind.n_actions();
        let max_moves = self.max_moves;
        let slots = &self.slots[..n];
        let step_toks = &mut self.step_toks[..n * n_cells];
        let step_msks = &mut self.step_msks[..n * n_acts];

        py.allow_threads(|| {
            slots
                .par_iter()
                .zip(step_toks.par_chunks_mut(n_cells))
                .zip(step_msks.par_chunks_mut(n_acts))
                .for_each(|((sl, t_dst), m_dst)| {
                    sl.state.encode_tokens_into(t_dst);
                    sl.state.legal_mask_into(max_moves, m_dst);
                });
        });

        (PyBytes::new(py, step_toks), PyBytes::new(py, step_msks))
    }

    fn step_batch<'py>(
        &mut self,
        py: Python<'py>,
        actions: Vec<usize>,
    ) -> PyResult<Vec<CompletedTrajTuple>> {
        let n = actions.len();
        if n > self.n_slots {
            return Err(PyValueError::new_err("actions length exceeds n_slots"));
        }
        let n_cells = self.kind.n_cells();
        let n_acts = self.kind.n_actions();
        let max_moves = self.max_moves;
        let komi = self.komi;
        for (i, &act) in actions.iter().enumerate() {
            if !self.slots[i].state.is_action_legal(act, max_moves) {
                return Err(PyValueError::new_err(format!(
                    "Illegal action {act} for slot {i}"
                )));
            }
        }
        let step_toks = &self.step_toks[..n * n_cells];
        let step_msks = &self.step_msks[..n * n_acts];
        let slots = &mut self.slots[..n];

        let raw_completed: Vec<(Vec<u8>, Vec<u8>, Vec<i64>, f32, Vec<u8>, Vec<u8>)> =
            py.allow_threads(|| {
                slots
                    .par_iter_mut()
                    .enumerate()
                    .filter_map(|(i, sl)| {
                        let act = actions[i];
                        sl.tokens
                            .extend_from_slice(&step_toks[i * n_cells..(i + 1) * n_cells]);
                        sl.masks
                            .extend_from_slice(&step_msks[i * n_acts..(i + 1) * n_acts]);
                        sl.actions.push(act as i64);
                        sl.state.step_in_place(act);
                        if let Some(term) = sl.state.terminal_value(max_moves, komi) {
                            let mut term_even = vec![0u8; n_cells];
                            let mut term_odd = vec![0u8; n_cells];
                            sl.state
                                .encode_terminal_field_pair(&mut term_even, &mut term_odd);
                            let out_tok = std::mem::replace(
                                &mut sl.tokens,
                                Vec::with_capacity(max_moves as usize * n_cells),
                            );
                            let out_msk = std::mem::replace(
                                &mut sl.masks,
                                Vec::with_capacity(max_moves as usize * n_acts),
                            );
                            let out_act = std::mem::replace(
                                &mut sl.actions,
                                Vec::with_capacity(max_moves as usize),
                            );
                            sl.state.reset_in_place();
                            Some((out_tok, out_msk, out_act, term, term_even, term_odd))
                        } else {
                            None
                        }
                    })
                    .collect()
            });

        let mut out = Vec::with_capacity(raw_completed.len());
        for (toks, msks, acts, term, t_even, t_odd) in raw_completed {
            out.push((
                PyBytes::new(py, &toks).unbind(),
                PyBytes::new(py, &msks).unbind(),
                acts,
                term,
                PyBytes::new(py, &t_even).unbind(),
                PyBytes::new(py, &t_odd).unbind(),
            ));
        }
        Ok(out)
    }
}

fn parse_forest_roots(
    kind: GameKind,
    go9_roots: Vec<(u128, u128, bool, u8, u16, Vec<(u128, u128)>)>,
    gomoku15_boards: Vec<Vec<u8>>,
    othello8_pairs: Vec<(u64, u64)>,
    xiangqi_states: Option<Vec<Vec<u8>>>,
) -> PyResult<Vec<GameState>> {
    match kind {
        GameKind::Go9 => Ok(go9_roots
            .into_iter()
            .map(|(me, opp, is_b, passes, ply, hist)| {
                GameState::Go9(Go9State::from_parts(me, opp, is_b, passes, ply, hist))
            })
            .collect()),
        GameKind::Gomoku15 => gomoku15_boards
            .into_iter()
            .map(|b| {
                if b.len() == 72 && &b[0..4] == b"GM15" {
                    Gomoku15State::from_bytes(&b)
                        .map(GameState::Gomoku15)
                        .map_err(PyValueError::new_err)
                } else if b.len() == gomoku15::N_CELLS && b.iter().all(|&v| v <= 2) {
                    Ok(GameState::Gomoku15(Gomoku15State::from_canonical(&b)))
                } else {
                    Err(PyValueError::new_err(format!(
                        "Invalid Gomoku15 root buffer (len={})",
                        b.len()
                    )))
                }
            })
            .collect(),
        GameKind::Othello8 => Ok(othello8_pairs
            .into_iter()
            .map(|(me, opp)| GameState::Othello8(Othello8State { me, opp }))
            .collect()),
        GameKind::Xiangqi => xiangqi_states
            .unwrap_or_default()
            .into_iter()
            .map(|b| {
                XiangqiState::from_bytes(&b)
                    .map(|s| GameState::Xiangqi(Box::new(s)))
                    .map_err(PyValueError::new_err)
            })
            .collect(),
    }
}

#[pyclass]
pub struct FESearchForest {
    inner: RustFEForest,
}

#[pymethods]
impl FESearchForest {
    #[new]
    #[pyo3(signature = (
        game_name,
        go9_roots,
        gomoku15_boards,
        othello8_pairs,
        q_root_f32,
        sig_root_f32,
        max_moves=160,
        komi=7.0,
        n_evals_per_root=16,
        leaves_per_step=4,
        tau=0.05,
        tau_exp=0.25,
        sigma_floor=0.03,
        xiangqi_states=None
    ))]
    #[allow(clippy::too_many_arguments)]
    fn new(
        game_name: &str,
        go9_roots: Vec<(u128, u128, bool, u8, u16, Vec<(u128, u128)>)>,
        gomoku15_boards: Vec<Vec<u8>>,
        othello8_pairs: Vec<(u64, u64)>,
        q_root_f32: &[u8],
        sig_root_f32: &[u8],
        max_moves: u16,
        komi: f64,
        n_evals_per_root: usize,
        leaves_per_step: usize,
        tau: f64,
        tau_exp: f64,
        sigma_floor: f64,
        xiangqi_states: Option<Vec<Vec<u8>>>,
    ) -> PyResult<Self> {
        let kind = GameKind::from_name(game_name).map_err(PyValueError::new_err)?;
        let roots = parse_forest_roots(kind, go9_roots, gomoku15_boards, othello8_pairs, xiangqi_states)?;
        let q_f32 = bytes_to_f32_vec(q_root_f32)?;
        let sig_f32 = bytes_to_f32_vec(sig_root_f32)?;
        if q_f32.len() != roots.len() * kind.n_actions() || sig_f32.len() != roots.len() {
            return Err(PyValueError::new_err("Mismatched q_root / sig_root buffer size"));
        }
        Ok(Self {
            inner: RustFEForest::new(
                kind,
                roots,
                &q_f32,
                &sig_f32,
                max_moves,
                komi,
                n_evals_per_root,
                leaves_per_step,
                tau,
                tau_exp,
                sigma_floor,
            ),
        })
    }

    fn next_pending_batch<'py>(
        &mut self,
        py: Python<'py>,
    ) -> Option<(usize, Bound<'py, PyBytes>, Bound<'py, PyBytes>)> {
        let res = py.allow_threads(|| self.inner.next_pending_batch());
        res.map(|(n, toks, msks)| (n, PyBytes::new(py, &toks), PyBytes::new(py, &msks)))
    }

    fn apply_evals(&mut self, py: Python<'_>, q_f32: &[u8], sig_f32: &[u8]) -> PyResult<()> {
        let q_sl = bytes_to_f32_vec(q_f32)?;
        let sig_sl = bytes_to_f32_vec(sig_f32)?;
        let exp = self.inner.pending_len();
        let n_acts = self.inner.kind.n_actions();
        if q_sl.len() != exp * n_acts || sig_sl.len() != exp {
            return Err(PyValueError::new_err("Mismatched FESearchForest apply_evals buffer size"));
        }
        if !q_sl.iter().all(|v| v.is_finite()) || !sig_sl.iter().all(|v| v.is_finite()) {
            return Err(PyValueError::new_err("Non-finite values in FESearchForest apply_evals"));
        }
        py.allow_threads(|| self.inner.apply_evals(&q_sl, &sig_sl));
        Ok(())
    }

    fn finish<'py>(&self, py: Python<'py>) -> (Bound<'py, PyBytes>, Vec<f64>, usize) {
        let (pis, fs, evals) = self.inner.finish();
        let pi_bytes = unsafe {
            std::slice::from_raw_parts(pis.as_ptr() as *const u8, pis.len() * std::mem::size_of::<f64>())
        };
        (PyBytes::new(py, pi_bytes), fs, evals)
    }
}

#[pyclass]
pub struct PBSearchForest {
    inner: RustPBForest,
}

#[pymethods]
impl PBSearchForest {
    #[new]
    #[pyo3(signature = (
        game_name,
        go9_roots,
        gomoku15_boards,
        othello8_pairs,
        q_root_f32,
        v_root_f32,
        sig_root_f32,
        work_root_f32,
        max_moves=160,
        komi=7.0,
        n_evals_per_root=16,
        leaves_per_step=4,
        tau_model=0.05,
        tau_exp=0.25,
        sigma_floor=0.03,
        beta_work=0.25,
        xiangqi_states=None
    ))]
    #[allow(clippy::too_many_arguments)]
    fn new(
        game_name: &str,
        go9_roots: Vec<(u128, u128, bool, u8, u16, Vec<(u128, u128)>)>,
        gomoku15_boards: Vec<Vec<u8>>,
        othello8_pairs: Vec<(u64, u64)>,
        q_root_f32: &[u8],
        v_root_f32: &[u8],
        sig_root_f32: &[u8],
        work_root_f32: &[u8],
        max_moves: u16,
        komi: f64,
        n_evals_per_root: usize,
        leaves_per_step: usize,
        tau_model: f64,
        tau_exp: f64,
        sigma_floor: f64,
        beta_work: f64,
        xiangqi_states: Option<Vec<Vec<u8>>>,
    ) -> PyResult<Self> {
        let kind = GameKind::from_name(game_name).map_err(PyValueError::new_err)?;
        let roots = parse_forest_roots(kind, go9_roots, gomoku15_boards, othello8_pairs, xiangqi_states)?;
        let q_f32 = bytes_to_f32_vec(q_root_f32)?;
        let v_f32 = bytes_to_f32_vec(v_root_f32)?;
        let sig_f32 = bytes_to_f32_vec(sig_root_f32)?;
        let work_f32 = bytes_to_f32_vec(work_root_f32)?;
        let n_trees = roots.len();
        if q_f32.len() != n_trees * kind.n_actions()
            || v_f32.len() != n_trees
            || sig_f32.len() != n_trees
            || work_f32.len() != n_trees
        {
            return Err(PyValueError::new_err("Mismatched PBSearchForest root buffer sizes"));
        }
        Ok(Self {
            inner: RustPBForest::new(
                kind,
                roots,
                &q_f32,
                &v_f32,
                &sig_f32,
                &work_f32,
                max_moves,
                komi,
                n_evals_per_root,
                leaves_per_step,
                tau_model,
                tau_exp,
                sigma_floor,
                beta_work,
            ),
        })
    }

    fn next_pending_batch<'py>(
        &mut self,
        py: Python<'py>,
    ) -> Option<(usize, Bound<'py, PyBytes>, Bound<'py, PyBytes>)> {
        let res = py.allow_threads(|| self.inner.next_pending_batch());
        res.map(|(n, toks, msks)| (n, PyBytes::new(py, &toks), PyBytes::new(py, &msks)))
    }

    fn apply_evals(
        &mut self,
        py: Python<'_>,
        q_f32: &[u8],
        v_f32: &[u8],
        sig_f32: &[u8],
        work_f32: &[u8],
    ) -> PyResult<()> {
        let q_sl = bytes_to_f32_vec(q_f32)?;
        let v_sl = bytes_to_f32_vec(v_f32)?;
        let sig_sl = bytes_to_f32_vec(sig_f32)?;
        let w_sl = bytes_to_f32_vec(work_f32)?;
        let exp = self.inner.pending_len();
        let n_acts = self.inner.kind.n_actions();
        if q_sl.len() != exp * n_acts || v_sl.len() != exp || sig_sl.len() != exp || w_sl.len() != exp {
            return Err(PyValueError::new_err("Mismatched PBSearchForest apply_evals buffer size"));
        }
        if !q_sl.iter().all(|v| v.is_finite())
            || !v_sl.iter().all(|v| v.is_finite())
            || !sig_sl.iter().all(|v| v.is_finite())
            || !w_sl.iter().all(|v| v.is_finite())
        {
            return Err(PyValueError::new_err("Non-finite values in PBSearchForest apply_evals"));
        }
        py.allow_threads(|| self.inner.apply_evals(&q_sl, &v_sl, &sig_sl, &w_sl));
        Ok(())
    }

    #[pyo3(signature = (tau_mmd=0.10, mmd_alpha=0.05, eta_mmd=0.25))]
    fn harvest_training_targets<'py>(
        &self,
        py: Python<'py>,
        tau_mmd: f64,
        mmd_alpha: f64,
        eta_mmd: f64,
    ) -> (
        usize,
        Bound<'py, PyBytes>,
        Bound<'py, PyBytes>,
        Bound<'py, PyBytes>,
        Bound<'py, PyBytes>,
        Bound<'py, PyBytes>,
        Bound<'py, PyBytes>,
        Bound<'py, PyBytes>,
        Bound<'py, PyBytes>,
    ) {
        let hv = py.allow_threads(|| self.inner.harvest_training_targets(tau_mmd, mmd_alpha, eta_mmd));
        let k = hv.v_targets.len();
        let f32_bytes = |v: &[f32]| unsafe {
            std::slice::from_raw_parts(v.as_ptr() as *const u8, v.len() * std::mem::size_of::<f32>())
        };
        (
            k,
            PyBytes::new(py, &hv.tokens_u8),
            PyBytes::new(py, &hv.masks_u8),
            PyBytes::new(py, f32_bytes(&hv.v_targets)),
            PyBytes::new(py, f32_bytes(&hv.pi_targets)),
            PyBytes::new(py, f32_bytes(&hv.surprises)),
            PyBytes::new(py, f32_bytes(&hv.work_targets)),
            PyBytes::new(py, f32_bytes(&hv.priorities)),
            PyBytes::new(py, &hv.is_root),
        )
    }

    #[pyo3(signature = (tau_out=0.05))]
    fn finish<'py>(
        &self,
        py: Python<'py>,
        tau_out: f64,
    ) -> (Vec<usize>, Bound<'py, PyBytes>, Vec<f64>, Vec<u8>, usize) {
        let (best_acts, pis, fs, proven, evals) = self.inner.finish(tau_out);
        let pi_bytes = unsafe {
            std::slice::from_raw_parts(pis.as_ptr() as *const u8, pis.len() * std::mem::size_of::<f64>())
        };
        (best_acts, PyBytes::new(py, pi_bytes), fs, proven, evals)
    }
}

/// Parity helper: inspect a Go9 state tuple `(legal_acts, toks_u8, field_toks_u8, term_or_none, tt_score)`.
#[pyfunction]
#[pyo3(signature = (me, opp, is_black, consec_passes, ply, history, max_moves=300, komi=7.0))]
#[allow(clippy::too_many_arguments)]
fn inspect_go9_state<'py>(
    py: Python<'py>,
    me: u128,
    opp: u128,
    is_black: bool,
    consec_passes: u8,
    ply: u16,
    history: Vec<(u128, u128)>,
    max_moves: u16,
    komi: f64,
) -> (Vec<usize>, Bound<'py, PyBytes>, Bound<'py, PyBytes>, Option<f32>, f64) {
    let s = Go9State::from_parts(me, opp, is_black, consec_passes, ply, history);
    let acts = s.legal_actions(max_moves);
    let mut tok = [0u8; go9::N_CELLS];
    let mut fld_e = [0u8; go9::N_CELLS];
    let mut fld_o = [0u8; go9::N_CELLS];
    s.encode_tokens_into(&mut tok);
    s.encode_terminal_field_pair(&mut fld_e, &mut fld_o);
    let term = s.terminal_value(max_moves, komi);
    let sc = s.tromp_taylor_score(komi);
    (acts, PyBytes::new(py, &tok), PyBytes::new(py, &fld_e), term, sc)
}

#[pyfunction]
fn inspect_gomoku15_board<'py>(
    py: Python<'py>,
    canonical_board: Vec<u8>,
) -> (Vec<usize>, Bound<'py, PyBytes>, Option<f32>) {
    let s = Gomoku15State::from_canonical(&canonical_board);
    let mut msk = [0u8; gomoku15::N_ACTIONS];
    let _ = s.legal_mask_into(&mut msk);
    let acts: Vec<usize> = msk
        .iter()
        .enumerate()
        .filter_map(|(i, &v)| if v != 0 { Some(i) } else { None })
        .collect();
    let mut tok = [0u8; gomoku15::N_CELLS];
    s.encode_tokens_into(&mut tok);
    (acts, PyBytes::new(py, &tok), s.terminal_value())
}

#[pyfunction]
fn inspect_othello8_state<'py>(
    py: Python<'py>,
    me: u64,
    opp: u64,
) -> (Vec<usize>, Bound<'py, PyBytes>, Option<f32>) {
    let s = Othello8State { me, opp };
    let mut msk = [0u8; othello8::N_ACTIONS];
    let _ = s.legal_mask_into(&mut msk);
    let acts: Vec<usize> = msk
        .iter()
        .enumerate()
        .filter_map(|(i, &v)| if v != 0 { Some(i) } else { None })
        .collect();
    let mut tok = [0u8; othello8::N_CELLS];
    s.encode_tokens_into(&mut tok);
    (acts, PyBytes::new(py, &tok), s.terminal_value())
}

#[pyclass]
pub struct GumbelSearchForest {
    inner: RustGumbelForest,
}

#[pymethods]
impl GumbelSearchForest {
    #[new]
    #[pyo3(signature = (
        game_name,
        go9_roots,
        gomoku15_boards,
        othello8_pairs,
        logits_root_f32,
        v_root_f32,
        max_moves=160,
        komi=7.0,
        n_evals_per_root=16,
        max_considered_actions=16,
        c_visit=50.0,
        c_scale=1.0,
        add_gumbel=true,
        use_proof_bounds=false,
        seed=17,
        use_dag=false,
        xiangqi_states=None
    ))]
    #[allow(clippy::too_many_arguments)]
    fn new(
        game_name: &str,
        go9_roots: Vec<(u128, u128, bool, u8, u16, Vec<(u128, u128)>)>,
        gomoku15_boards: Vec<Vec<u8>>,
        othello8_pairs: Vec<(u64, u64)>,
        logits_root_f32: &[u8],
        v_root_f32: &[u8],
        max_moves: u16,
        komi: f64,
        n_evals_per_root: usize,
        max_considered_actions: usize,
        c_visit: f64,
        c_scale: f64,
        add_gumbel: bool,
        use_proof_bounds: bool,
        seed: u64,
        use_dag: bool,
        xiangqi_states: Option<Vec<Vec<u8>>>,
    ) -> PyResult<Self> {
        let kind = GameKind::from_name(game_name).map_err(PyValueError::new_err)?;
        let roots = parse_forest_roots(kind, go9_roots, gomoku15_boards, othello8_pairs, xiangqi_states)?;
        let l_f32 = bytes_to_f32_vec(logits_root_f32)?;
        let v_f32 = bytes_to_f32_vec(v_root_f32)?;
        let n_trees = roots.len();
        if l_f32.len() != n_trees * kind.n_actions() || v_f32.len() != n_trees {
            return Err(PyValueError::new_err("Mismatched GumbelSearchForest root buffer sizes"));
        }
        Ok(Self {
            inner: RustGumbelForest::new(
                kind,
                roots,
                &l_f32,
                &v_f32,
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
            ),
        })
    }

    fn next_pending_batch<'py>(
        &mut self,
        py: Python<'py>,
    ) -> Option<(usize, Bound<'py, PyBytes>, Bound<'py, PyBytes>)> {
        let res = py.allow_threads(|| self.inner.next_pending_batch());
        res.map(|(n, toks, msks)| (n, PyBytes::new(py, &toks), PyBytes::new(py, &msks)))
    }

    fn apply_evals(
        &mut self,
        py: Python<'_>,
        logits_f32: &[u8],
        v_f32: &[u8],
    ) -> PyResult<()> {
        let l_sl = bytes_to_f32_vec(logits_f32)?;
        let v_sl = bytes_to_f32_vec(v_f32)?;
        let exp = self.inner.pending_len();
        let n_acts = self.inner.kind.n_actions();
        if l_sl.len() != exp * n_acts || v_sl.len() != exp {
            return Err(PyValueError::new_err("Mismatched GumbelSearchForest apply_evals buffer size"));
        }
        if !l_sl.iter().all(|v| v.is_finite()) || !v_sl.iter().all(|v| v.is_finite()) {
            return Err(PyValueError::new_err("Non-finite values in GumbelSearchForest apply_evals"));
        }
        py.allow_threads(|| self.inner.apply_evals(&l_sl, &v_sl));
        Ok(())
    }

    fn finish<'py>(&self, py: Python<'py>) -> (Vec<usize>, Bound<'py, PyBytes>, Vec<f64>, usize) {
        let (best_acts, pis, v_mix, evals) = self.inner.finish();
        let pi_bytes = unsafe {
            std::slice::from_raw_parts(pis.as_ptr() as *const u8, pis.len() * std::mem::size_of::<f64>())
        };
        (best_acts, PyBytes::new(py, pi_bytes), v_mix, evals)
    }

    fn finish_with_stats<'py>(
        &self,
        py: Python<'py>,
    ) -> (
        Vec<usize>,
        Bound<'py, PyBytes>,
        Bound<'py, PyBytes>,
        Bound<'py, PyBytes>,
        usize,
        usize,
    ) {
        let (best_acts, pis, v_mix, log_works, evals, dag_hits) = self.inner.finish_with_stats();
        let pis_f32: Vec<f32> = pis.into_iter().map(|x| x as f32).collect();
        let vmix_f32: Vec<f32> = v_mix.into_iter().map(|x| x as f32).collect();
        let lw_f32: Vec<f32> = log_works.into_iter().map(|x| x as f32).collect();
        let pi_b = unsafe {
            std::slice::from_raw_parts(pis_f32.as_ptr() as *const u8, pis_f32.len() * std::mem::size_of::<f32>())
        };
        let vm_b = unsafe {
            std::slice::from_raw_parts(vmix_f32.as_ptr() as *const u8, vmix_f32.len() * std::mem::size_of::<f32>())
        };
        let lw_b = unsafe {
            std::slice::from_raw_parts(lw_f32.as_ptr() as *const u8, lw_f32.len() * std::mem::size_of::<f32>())
        };
        (
            best_acts,
            PyBytes::new(py, pi_b),
            PyBytes::new(py, vm_b),
            PyBytes::new(py, lw_b),
            evals,
            dag_hits,
        )
    }

    fn tree_edges(&self) -> Vec<(Vec<(usize, usize, usize, usize)>, Vec<f32>)> {
        self.inner.tree_edges()
    }

    #[pyo3(signature = (min_visits=1, seed=17, scale_mode="root"))]
    fn extract_intra_tree_samples<'py>(
        &self,
        py: Python<'py>,
        min_visits: usize,
        seed: u64,
        scale_mode: &str,
    ) -> PyResult<(
        Bound<'py, PyBytes>,
        Bound<'py, PyBytes>,
        Bound<'py, PyBytes>,
        Bound<'py, PyBytes>,
        Vec<u32>,
        Vec<u32>,
        Vec<usize>,
    )> {
        let (toks, msks, pis_f32, w_f32, visits, eligible, selected) = self
            .inner
            .extract_intra_tree_samples(min_visits, seed, scale_mode)
            .map_err(pyo3::exceptions::PyValueError::new_err)?;
        let pi_b = if pis_f32.is_empty() {
            &[][..]
        } else {
            unsafe {
                std::slice::from_raw_parts(
                    pis_f32.as_ptr() as *const u8,
                    pis_f32.len() * std::mem::size_of::<f32>(),
                )
            }
        };
        let w_b = if w_f32.is_empty() {
            &[][..]
        } else {
            unsafe {
                std::slice::from_raw_parts(
                    w_f32.as_ptr() as *const u8,
                    w_f32.len() * std::mem::size_of::<f32>(),
                )
            }
        };
        Ok((
            PyBytes::new(py, &toks),
            PyBytes::new(py, &msks),
            PyBytes::new(py, pi_b),
            PyBytes::new(py, w_b),
            visits,
            eligible,
            selected,
        ))
    }

    #[pyo3(signature = (min_visits=1, scale_mode="root"))]
    fn extract_all_intra_tree_nodes<'py>(
        &self,
        py: Python<'py>,
        min_visits: usize,
        scale_mode: &str,
    ) -> PyResult<(
        Vec<usize>,
        Bound<'py, PyBytes>,
        Bound<'py, PyBytes>,
        Bound<'py, PyBytes>,
        Bound<'py, PyBytes>,
    )> {
        let (tree_indices, toks, msks, pis_f32, w_f32) = self
            .inner
            .extract_all_intra_tree_nodes(min_visits, scale_mode)
            .map_err(pyo3::exceptions::PyValueError::new_err)?;
        let pi_b = if pis_f32.is_empty() {
            &[][..]
        } else {
            unsafe {
                std::slice::from_raw_parts(
                    pis_f32.as_ptr() as *const u8,
                    pis_f32.len() * std::mem::size_of::<f32>(),
                )
            }
        };
        let w_b = if w_f32.is_empty() {
            &[][..]
        } else {
            unsafe {
                std::slice::from_raw_parts(
                    w_f32.as_ptr() as *const u8,
                    w_f32.len() * std::mem::size_of::<f32>(),
                )
            }
        };
        Ok((
            tree_indices,
            PyBytes::new(py, &toks),
            PyBytes::new(py, &msks),
            PyBytes::new(py, pi_b),
            PyBytes::new(py, w_b),
        ))
    }
}

#[pyfunction]
fn xiangqi_move_table() -> (Vec<u16>, Vec<u16>) {
    let mt = crate::xiangqi::get_move_table();
    (mt.src.clone(), mt.dst.clone())
}

#[pyfunction]
fn xiangqi_initial_state<'py>(py: Python<'py>) -> Bound<'py, PyBytes> {
    let s = XiangqiState::initial();
    PyBytes::new(py, &s.to_bytes())
}

#[pyfunction]
fn xiangqi_from_fen<'py>(py: Python<'py>, fen: &str) -> PyResult<Bound<'py, PyBytes>> {
    let s = XiangqiState::from_fen(fen).map_err(PyValueError::new_err)?;
    Ok(PyBytes::new(py, &s.to_bytes()))
}

#[pyfunction]
#[pyo3(signature = (state, max_moves=400))]
fn xiangqi_legal_actions(state: &[u8], max_moves: u16) -> PyResult<Vec<usize>> {
    let s = XiangqiState::from_bytes(state).map_err(PyValueError::new_err)?;
    Ok(s.legal_actions(max_moves))
}

#[pyfunction]
fn xiangqi_step<'py>(py: Python<'py>, state: &[u8], action: usize) -> PyResult<Bound<'py, PyBytes>> {
    let mut s = XiangqiState::from_bytes(state).map_err(PyValueError::new_err)?;
    if !s.is_legal_action(action) {
        return Err(PyValueError::new_err(format!("Illegal Xiangqi action {action}")));
    }
    s.step_in_place(action);
    Ok(PyBytes::new(py, &s.to_bytes()))
}

#[pyfunction]
#[pyo3(signature = (state, max_moves=400))]
fn xiangqi_terminal_value(state: &[u8], max_moves: u16) -> PyResult<Option<f32>> {
    let s = XiangqiState::from_bytes(state).map_err(PyValueError::new_err)?;
    Ok(s.terminal_value(max_moves))
}

#[pyfunction]
fn xiangqi_encode_tokens<'py>(py: Python<'py>, state: &[u8]) -> PyResult<Bound<'py, PyBytes>> {
    let s = XiangqiState::from_bytes(state).map_err(PyValueError::new_err)?;
    let mut tok = [0u8; crate::xiangqi::N_CELLS];
    s.encode_tokens_into(&mut tok);
    Ok(PyBytes::new(py, &tok))
}

#[pyfunction]
fn xiangqi_terminal_field_pair<'py>(
    py: Python<'py>,
    state: &[u8],
) -> PyResult<(Bound<'py, PyBytes>, Bound<'py, PyBytes>)> {
    let s = XiangqiState::from_bytes(state).map_err(PyValueError::new_err)?;
    let mut ev = [0u8; crate::xiangqi::N_CELLS];
    let mut od = [0u8; crate::xiangqi::N_CELLS];
    s.encode_terminal_field_pair(&mut ev, &mut od);
    Ok((PyBytes::new(py, &ev), PyBytes::new(py, &od)))
}

#[pyfunction]
fn xiangqi_perft(state: &[u8], depth: u8) -> PyResult<u64> {
    let s = XiangqiState::from_bytes(state).map_err(PyValueError::new_err)?;
    Ok(s.perft(depth))
}

#[pyfunction]
fn xiangqi_uci_to_action(state: &[u8], uci: &str) -> PyResult<usize> {
    let s = XiangqiState::from_bytes(state).map_err(PyValueError::new_err)?;
    s.uci_to_action(uci).map_err(PyValueError::new_err)
}

#[pyfunction]
fn xiangqi_action_to_uci(state: &[u8], action: usize) -> PyResult<String> {
    let s = XiangqiState::from_bytes(state).map_err(PyValueError::new_err)?;
    s.action_to_uci(action).map_err(PyValueError::new_err)
}

#[pyfunction]
fn xiangqi_state_info(state: &[u8]) -> PyResult<(u8, u16, u16, u16, u16, bool)> {
    let s = XiangqiState::from_bytes(state).map_err(PyValueError::new_err)?;
    Ok((s.stm, s.rule60, s.check10[0], s.check10[1], s.ply, s.in_check))
}

#[pyfunction]
fn xiangqi_admissible_fast_masks<'py>(
    py: Python<'py>,
    states: Vec<Bound<'py, PyBytes>>,
    legal_masks: &[u8],
    max_moves: u16,
) -> PyResult<Bound<'py, PyBytes>> {
    let state_slices: Vec<&[u8]> = states.iter().map(|b| b.as_bytes()).collect();
    let n = state_slices.len();
    let n_acts = crate::xiangqi::N_ACTIONS;
    if legal_masks.len() != n * n_acts {
        return Err(PyValueError::new_err(format!(
            "legal_masks length {} != {} * {}",
            legal_masks.len(),
            n,
            n_acts
        )));
    }
    let mut out = vec![0u8; n * n_acts];
    py.allow_threads(|| {
        state_slices
            .par_iter()
            .zip(legal_masks.par_chunks_exact(n_acts))
            .zip(out.par_chunks_exact_mut(n_acts))
            .try_for_each(|((&raw, leg), dst)| -> Result<(), String> {
                let st = XiangqiState::from_bytes(raw)?;
                st.admissible_fast_mask_into(max_moves, leg, dst);
                Ok(())
            })
    })
    .map_err(PyValueError::new_err)?;
    Ok(PyBytes::new(py, &out))
}

#[pyfunction]
fn gomoku15_admissible_fast_masks<'py>(
    py: Python<'py>,
    states: Vec<Bound<'py, PyBytes>>,
    legal_masks: &[u8],
) -> PyResult<Bound<'py, PyBytes>> {
    let state_slices: Vec<&[u8]> = states.iter().map(|b| b.as_bytes()).collect();
    let n = state_slices.len();
    let n_acts = crate::gomoku15::N_ACTIONS;
    if legal_masks.len() != n * n_acts {
        return Err(PyValueError::new_err(format!(
            "legal_masks length {} != {} * {}",
            legal_masks.len(),
            n,
            n_acts
        )));
    }
    let mut out = vec![0u8; n * n_acts];
    py.allow_threads(|| {
        state_slices
            .par_iter()
            .zip(legal_masks.par_chunks_exact(n_acts))
            .zip(out.par_chunks_exact_mut(n_acts))
            .try_for_each(|((&raw, leg), dst)| -> Result<(), String> {
                let st = Gomoku15State::from_bytes(raw)?;
                st.admissible_fast_mask_into(leg, dst);
                Ok(())
            })
    })
    .map_err(PyValueError::new_err)?;
    Ok(PyBytes::new(py, &out))
}


#[pyfunction]
#[pyo3(signature = (rule=0))]
fn gomoku15_initial_state<'py>(py: Python<'py>, rule: u8) -> PyResult<Bound<'py, PyBytes>> {
    if rule > crate::gomoku15::RULE_RENJU {
        return Err(PyValueError::new_err(format!("Unsupported gomoku15 rule {rule}")));
    }
    let s = Gomoku15State::initial_with_rule(rule);
    Ok(PyBytes::new(py, &s.to_bytes()))
}

#[pyfunction]
#[pyo3(signature = (rule, moves))]
fn gomoku15_from_moves<'py>(
    py: Python<'py>,
    rule: u8,
    moves: Vec<usize>,
) -> PyResult<Bound<'py, PyBytes>> {
    if rule > crate::gomoku15::RULE_RENJU {
        return Err(PyValueError::new_err(format!("Unsupported gomoku15 rule {rule}")));
    }
    let s = Gomoku15State::from_moves(rule, &moves).map_err(PyValueError::new_err)?;
    Ok(PyBytes::new(py, &s.to_bytes()))
}

#[pyfunction]
fn gomoku15_legal_actions(state: &[u8]) -> PyResult<Vec<usize>> {
    let s = Gomoku15State::from_bytes(state).map_err(PyValueError::new_err)?;
    Ok(s.legal_actions())
}

#[pyfunction]
fn gomoku15_forbidden_mask<'py>(py: Python<'py>, state: &[u8]) -> PyResult<Bound<'py, PyBytes>> {
    let s = Gomoku15State::from_bytes(state).map_err(PyValueError::new_err)?;
    Ok(PyBytes::new(py, &s.forbidden_mask()))
}

#[pyfunction]
fn gomoku15_step<'py>(py: Python<'py>, state: &[u8], action: usize) -> PyResult<Bound<'py, PyBytes>> {
    let mut s = Gomoku15State::from_bytes(state).map_err(PyValueError::new_err)?;
    if s.winner_curr.is_some() {
        return Err(PyValueError::new_err("Cannot step terminated Gomoku15 state"));
    }
    if action >= crate::gomoku15::N_CELLS || s.stones[action] != crate::gomoku15::PLAYER_NONE {
        return Err(PyValueError::new_err(format!("Illegal gomoku15 move {action}")));
    }
    s.step_in_place(action);
    Ok(PyBytes::new(py, &s.to_bytes()))
}

#[pyfunction]
fn gomoku15_terminal_value(state: &[u8]) -> PyResult<Option<f32>> {
    let s = Gomoku15State::from_bytes(state).map_err(PyValueError::new_err)?;
    Ok(s.terminal_value())
}

#[pyfunction]
fn gomoku15_encode_tokens<'py>(py: Python<'py>, state: &[u8]) -> PyResult<Bound<'py, PyBytes>> {
    let s = Gomoku15State::from_bytes(state).map_err(PyValueError::new_err)?;
    let mut tok = [0u8; crate::gomoku15::N_CELLS];
    s.encode_tokens_into(&mut tok);
    Ok(PyBytes::new(py, &tok))
}

#[pyfunction]
fn gomoku15_encode_and_mask_batch<'py>(
    py: Python<'py>,
    states: Vec<Bound<'py, PyBytes>>,
) -> PyResult<(Bound<'py, PyBytes>, Bound<'py, PyBytes>)> {
    let state_slices: Vec<&[u8]> = states.iter().map(|b| b.as_bytes()).collect();
    let n = state_slices.len();
    let n_cells = crate::gomoku15::N_CELLS;
    let n_acts = crate::gomoku15::N_ACTIONS;
    let mut toks = vec![0u8; n * n_cells];
    let mut msks = vec![0u8; n * n_acts];
    py.allow_threads(|| {
        state_slices
            .par_iter()
            .zip(toks.par_chunks_mut(n_cells))
            .zip(msks.par_chunks_mut(n_acts))
            .try_for_each(|((&raw, t_dst), m_dst)| -> Result<(), String> {
                let st = Gomoku15State::from_bytes(raw)?;
                st.encode_tokens_into(t_dst);
                st.legal_mask_into(m_dst);
                Ok(())
            })
    })
    .map_err(PyValueError::new_err)?;
    Ok((PyBytes::new(py, &toks), PyBytes::new(py, &msks)))
}

#[pyfunction]
fn gomoku15_terminal_field_pair<'py>(
    py: Python<'py>,
    state: &[u8],
) -> PyResult<(Bound<'py, PyBytes>, Bound<'py, PyBytes>)> {
    let s = Gomoku15State::from_bytes(state).map_err(PyValueError::new_err)?;
    let mut ev = [0u8; crate::gomoku15::N_CELLS];
    let mut od = [0u8; crate::gomoku15::N_CELLS];
    s.encode_terminal_field_pair(&mut ev, &mut od);
    Ok((PyBytes::new(py, &ev), PyBytes::new(py, &od)))
}

#[pyfunction]
fn gomoku15_state_info(state: &[u8]) -> PyResult<(u8, u8, u16, u8, Option<f32>)> {
    let s = Gomoku15State::from_bytes(state).map_err(PyValueError::new_err)?;
    Ok((s.rule, s.to_move, s.ply, s.rule_mode(), s.winner_curr))
}

#[pyfunction]
fn gomoku15_immediate_win(state: &[u8]) -> PyResult<Option<usize>> {
    let s = Gomoku15State::from_bytes(state).map_err(PyValueError::new_err)?;
    Ok(s.immediate_winning_action())
}

#[pyfunction]
fn gomoku15_filter_symmetry_moves(state: &[u8], candidates: Vec<usize>) -> PyResult<Vec<usize>> {
    let s = Gomoku15State::from_bytes(state).map_err(PyValueError::new_err)?;
    Ok(s.filter_symmetry_moves(&candidates))
}

#[pyfunction]
fn gomoku15_rif_openings() -> Vec<[usize; 3]> {
    crate::gomoku_opening::canonical_rif_26_openings()
}

#[pyfunction]
#[pyo3(signature = (state, op_rule, dedup_sym=true))]
fn gomoku15_legal_opening_candidates(
    state: &[u8],
    op_rule: u8,
    dedup_sym: bool,
) -> PyResult<Vec<usize>> {
    let s = Gomoku15State::from_bytes(state).map_err(PyValueError::new_err)?;
    Ok(crate::gomoku_opening::legal_opening_candidates(&s, op_rule, dedup_sym))
}

#[pyfunction]
#[pyo3(signature = (rule=0, n_games=200, seed=17))]
fn gomoku15_bench_random_playouts(rule: u8, n_games: usize, seed: u64) -> (usize, usize) {
    Gomoku15State::bench_random_playouts(rule, n_games, seed)
}

#[pymodule]
fn pgrm_core(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<BatchedEnv>()?;
    m.add_class::<FESearchForest>()?;
    m.add_class::<PBSearchForest>()?;
    m.add_class::<GumbelSearchForest>()?;
    m.add_function(wrap_pyfunction!(inspect_go9_state, m)?)?;
    m.add_function(wrap_pyfunction!(inspect_gomoku15_board, m)?)?;
    m.add_function(wrap_pyfunction!(inspect_othello8_state, m)?)?;
    m.add_function(wrap_pyfunction!(xiangqi_move_table, m)?)?;
    m.add_function(wrap_pyfunction!(xiangqi_initial_state, m)?)?;
    m.add_function(wrap_pyfunction!(xiangqi_from_fen, m)?)?;
    m.add_function(wrap_pyfunction!(xiangqi_verify::xiangqi_verify_trees, m)?)?;
    m.add_function(wrap_pyfunction!(xiangqi_verify::xiangqi_verify_trees_fast, m)?)?;
    m.add_function(wrap_pyfunction!(xiangqi_verify::xiangqi_replay_game, m)?)?;
    m.add_function(wrap_pyfunction!(xiangqi_verify::xiangqi_replay_games_batch, m)?)?;
    m.add_function(wrap_pyfunction!(xiangqi_verify::xiangqi_encode_and_mask_batch, m)?)?;
    m.add_function(wrap_pyfunction!(xiangqi_legal_actions, m)?)?;
    m.add_function(wrap_pyfunction!(xiangqi_step, m)?)?;
    m.add_function(wrap_pyfunction!(xiangqi_terminal_value, m)?)?;
    m.add_function(wrap_pyfunction!(xiangqi_encode_tokens, m)?)?;
    m.add_function(wrap_pyfunction!(xiangqi_terminal_field_pair, m)?)?;
    m.add_function(wrap_pyfunction!(xiangqi_perft, m)?)?;
    m.add_function(wrap_pyfunction!(xiangqi_uci_to_action, m)?)?;
    m.add_function(wrap_pyfunction!(xiangqi_action_to_uci, m)?)?;
    m.add_function(wrap_pyfunction!(xiangqi_state_info, m)?)?;
    m.add_function(wrap_pyfunction!(xiangqi_admissible_fast_masks, m)?)?;
    m.add_function(wrap_pyfunction!(gomoku15_admissible_fast_masks, m)?)?;
    m.add_function(wrap_pyfunction!(gomoku15_initial_state, m)?)?;
    m.add_function(wrap_pyfunction!(gomoku15_from_moves, m)?)?;
    m.add_function(wrap_pyfunction!(gomoku15_legal_actions, m)?)?;
    m.add_function(wrap_pyfunction!(gomoku15_forbidden_mask, m)?)?;
    m.add_function(wrap_pyfunction!(gomoku15_step, m)?)?;
    m.add_function(wrap_pyfunction!(gomoku15_terminal_value, m)?)?;
    m.add_function(wrap_pyfunction!(gomoku15_encode_tokens, m)?)?;
    m.add_function(wrap_pyfunction!(gomoku15_encode_and_mask_batch, m)?)?;
    m.add_function(wrap_pyfunction!(gomoku15_terminal_field_pair, m)?)?;
    m.add_function(wrap_pyfunction!(gomoku15_state_info, m)?)?;
    m.add_function(wrap_pyfunction!(gomoku15_immediate_win, m)?)?;
    m.add_function(wrap_pyfunction!(gomoku15_filter_symmetry_moves, m)?)?;
    m.add_function(wrap_pyfunction!(gomoku15_rif_openings, m)?)?;
    m.add_function(wrap_pyfunction!(gomoku15_legal_opening_candidates, m)?)?;
    m.add_function(wrap_pyfunction!(gomoku15_bench_random_playouts, m)?)?;
    Ok(())
}
