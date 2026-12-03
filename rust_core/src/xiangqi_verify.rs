use crate::xiangqi::XiangqiState;
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use rayon::prelude::*;

type Edge = (usize, usize, usize, usize);
type Witness = (Vec<f64>, f64, Vec<f32>, Vec<f64>, f64);
type Input = (Vec<u8>, Vec<Edge>, usize, usize, Option<Witness>);

#[pyclass(get_all)]
pub struct RootProof {
    acts: Vec<usize>,
    visits: Vec<usize>,
    lower: Vec<f32>,
    upper: Vec<f32>,
    forced: bool,
    nn_evals: usize,
    eligible: Vec<(usize, usize)>,
    intra_state: Vec<u8>,
    targets: Option<(f64, Vec<f64>, f64)>,
}

struct Node {
    state: XiangqiState,
    terminal: Option<f32>,
    acts: Vec<usize>,
    children: Vec<(usize, usize, usize)>,
    incoming: usize,
}

impl Node {
    fn new(state: XiangqiState, max_moves: u16, incoming: usize) -> Self {
        let terminal = state.terminal_value(max_moves);
        let acts = if terminal.is_none() {
            state.legal_actions(max_moves)
        } else {
            Vec::new()
        };
        Self {
            state,
            terminal,
            acts,
            children: Vec::new(),
            incoming,
        }
    }
}

fn replay(
    (state, mut edges, budget, inode, witness): Input,
    max_moves: u16,
    proof: bool,
    cap: usize,
    min_visits: usize,
    c_visit: f64,
    c_scale: f64,
) -> Result<RootProof, String> {
    if edges.len() > 2 * budget {
        return Err("search exceeds expansion budget".into());
    }
    let root = Node::new(XiangqiState::from_bytes(&state)?, max_moves, 0);
    if root.terminal.is_some() {
        return Err("terminal tree root".into());
    }
    let mut nodes = vec![root];
    let root_actions: Vec<_> = edges
        .iter()
        .filter(|e| e.0 == 0 && e.3 > 0)
        .map(|e| e.1)
        .collect();
    edges.sort_unstable_by_key(|e| e.2);
    for (p, act, c, n) in edges {
        if c != nodes.len() || p >= c || n == 0 || n > budget {
            return Err("invalid tree parent, visits or node ID".into());
        }
        let parent = &mut nodes[p];
        let k = parent
            .acts
            .iter()
            .position(|&a| a == act)
            .ok_or("illegal tree edge")?;
        if parent.children.iter().any(|&(prev, _, _)| prev == k) {
            return Err("duplicate tree edge".into());
        }
        parent.children.push((k, c, n));
        let child = parent.state.step_clone(act);
        nodes.push(Node::new(child, max_moves, n));
    }
    let root = &nodes[0];
    let nn_evals = nodes.iter().filter(|nd| nd.terminal.is_none()).count();
    let root_n: usize = root.children.iter().map(|e| e.2).sum();
    if nn_evals > budget || root_n > budget.saturating_sub(1).max(1) {
        return Err("root visits exceed budget".into());
    }
    if !proof && root.children.len() > cap.max(2) {
        return Err("too many searched root actions".into());
    }
    if root.acts.len() > 1 && budget > 1 && root_n == 0 {
        return Err("no expansion for a multi-action search".into());
    }
    let mut result = RootProof {
        acts: root.acts.clone(),
        visits: vec![0; root.acts.len()],
        lower: vec![-1.; root.acts.len()],
        upper: vec![1.; root.acts.len()],
        nn_evals,
        forced: false,
        eligible: Vec::new(),
        intra_state: Vec::new(),
        targets: None,
    };
    let mut bounds = vec![(-1.0_f32, 1.0_f32); nodes.len()];
    for (j, nd) in nodes.iter().enumerate().rev() {
        if let Some(t) = nd.terminal {
            bounds[j] = (t, t);
            continue;
        }
        let mut lo = -1.0_f32;
        let mut hi = if nd.children.len() < nd.acts.len() {
            1.0_f32
        } else {
            -1.0_f32
        };
        let mut sum = 0;
        for &(k, c, n) in &nd.children {
            let forced = j == 0 && nd.acts.len() == 1 && nodes[c].terminal.is_some();
            let (l, u) = if proof || forced {
                (-bounds[c].1, -bounds[c].0)
            } else {
                (-1., 1.)
            };
            sum += n;
            lo = lo.max(l);
            hi = hi.max(u);
            if j == 0 {
                result.visits[k] = n;
                result.lower[k] = l;
                result.upper[k] = u;
                result.forced |= forced;
            }
        }
        bounds[j] = (lo, hi);
        if j > 0 {
            if nd.incoming < 1 + sum || (nd.incoming != 1 + sum && !(proof && lo == hi)) {
                return Err("tree visits do not conserve".into());
            }
            if sum >= min_visits {
                result.eligible.push((j, sum));
            }
            if j == inode {
                result.intra_state = nd.state.to_bytes();
            }
        }
    }
    if let Some((lp, raw, q, pi, vm)) = witness {
        let size = root.acts.len();
        if lp.len() != size || pi.len() != size || q.len() != root_actions.len() {
            return Err("incorrect root witness size".into());
        }
        let mut sums = vec![0.; size];
        for (act, v) in root_actions.into_iter().zip(q) {
            let k = root
                .acts
                .iter()
                .position(|&a| a == act)
                .ok_or("illegal root action")?;
            if !(result.lower[k]..=result.upper[k]).contains(&v) {
                return Err("root Q outside proof bounds".into());
            }
            sums[k] = v as f64 * result.visits[k] as f64;
        }
        let val = if result.forced {
            bounds[0].0 as f64
        } else {
            raw
        };
        let witness = tengen_games::gumbel_search::RootWitness {
            state: tengen_games::fe_search::GameState::Xiangqi(Box::new(root.state.clone())),
            acts: root.acts.clone(),
            visits: result.visits.clone(),
            lower: result.lower.iter().map(|&v| v as f64).collect(),
            upper: result.upper.iter().map(|&v| v as f64).collect(),
            q_sum: sums,
            logits: lp,
            raw: val,
        };
        result.targets = Some(witness.targets(c_visit, c_scale, proof, result.nn_evals, &pi, vm));
    }
    Ok(result)
}

#[pyfunction]
pub fn xiangqi_verify_trees(
    py: Python<'_>,
    inputs: Vec<Input>,
    max_moves: u16,
    proof: bool,
    cap: usize,
    min_visits: usize,
    c_visit: f64,
    c_scale: f64,
) -> PyResult<Vec<RootProof>> {
    py.allow_threads(|| {
        inputs
            .into_par_iter()
            .map(|tree| replay(tree, max_moves, proof, cap, min_visits, c_visit, c_scale))
            .collect::<Result<Vec<_>, _>>()
    })
    .map_err(PyValueError::new_err)
}

#[pyfunction]
pub fn xiangqi_replay_game<'py>(
    py: Python<'py>,
    moves: Vec<usize>,
    max_moves: u16,
) -> PyResult<Vec<Bound<'py, pyo3::types::PyBytes>>> {
    let states = py
        .allow_threads(|| {
            let mut state = XiangqiState::initial();
            let mut history = Vec::with_capacity(moves.len() + 1);
            for (ply, action) in moves.into_iter().enumerate() {
                if state.terminal_value(max_moves).is_some() || !state.is_legal_action(action) {
                    return Err(format!("illegal move {action} at ply {ply}"));
                }
                history.push(state.to_bytes());
                state.step_in_place(action);
            }
            history.push(state.to_bytes());
            Ok(history)
        })
        .map_err(PyValueError::new_err)?;
    Ok(states
        .iter()
        .map(|s| pyo3::types::PyBytes::new(py, s))
        .collect())
}
