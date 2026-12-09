use crate::xiangqi::{XiangqiState, N_ACTIONS, N_CELLS};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::PyBytes;
use rayon::prelude::*;

type Edge = (usize, usize, usize, usize);
type Witness = (Vec<f64>, f64, Vec<f32>, Vec<f64>, f64);
type Input = (Vec<u8>, Vec<Edge>, usize, usize, Option<Witness>);
type FastVerifyTuple<'py> = (
    Bound<'py, PyBytes>,
    Bound<'py, PyBytes>,
    Bound<'py, PyBytes>,
    Bound<'py, PyBytes>,
    Bound<'py, PyBytes>,
    Bound<'py, PyBytes>,
    Bound<'py, PyBytes>,
);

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

fn parse_u32_le(bytes: &[u8], off: usize) -> Result<u32, String> {
    let slice = bytes
        .get(off..off + 4)
        .ok_or_else(|| "truncated u32 buffer".to_string())?;
    Ok(u32::from_le_bytes([slice[0], slice[1], slice[2], slice[3]]))
}

fn parse_u16_le(bytes: &[u8], off: usize) -> Result<u16, String> {
    let slice = bytes
        .get(off..off + 2)
        .ok_or_else(|| "truncated u16 buffer".to_string())?;
    Ok(u16::from_le_bytes([slice[0], slice[1]]))
}

fn parse_u64_le(bytes: &[u8], off: usize) -> Result<u64, String> {
    let slice = bytes
        .get(off..off + 8)
        .ok_or_else(|| "truncated u64 buffer".to_string())?;
    Ok(u64::from_le_bytes([
        slice[0], slice[1], slice[2], slice[3], slice[4], slice[5], slice[6], slice[7],
    ]))
}

fn parse_f32_le(bytes: &[u8], off: usize) -> Result<f32, String> {
    let slice = bytes
        .get(off..off + 4)
        .ok_or_else(|| "truncated f32 buffer".to_string())?;
    Ok(f32::from_le_bytes([slice[0], slice[1], slice[2], slice[3]]))
}

fn parse_f64_le(bytes: &[u8], off: usize) -> Result<f64, String> {
    let slice = bytes
        .get(off..off + 8)
        .ok_or_else(|| "truncated f64 buffer".to_string())?;
    Ok(f64::from_le_bytes([
        slice[0], slice[1], slice[2], slice[3], slice[4], slice[5], slice[6], slice[7],
    ]))
}

fn check_policy_slice(values: &[f64], expected_len: usize) -> Result<(), String> {
    if values.len() != expected_len {
        return Err("policy has incorrect legal support or mass".into());
    }
    let mut sum = 0.0f64;
    for &v in values {
        if !(0.0..=1.0).contains(&v) {
            return Err("policy has incorrect legal support or mass".into());
        }
        sum += v;
    }
    if !((sum - 1.0).abs() <= 2.0 * (f32::EPSILON as f64)) {
        return Err("policy has incorrect legal support or mass".into());
    }
    Ok(())
}

struct FastTreeOut {
    nn_evals: u32,
    max_visits: u32,
    flags: u32,
    val_diff: f64,
    pi_diff: f64,
    log_pi_diff: f64,
    work: f64,
    kl: f64,
    root_acts_u16: Vec<u8>,
    intra_acts_u16: Vec<u8>,
    intra_tokens: Option<[u8; N_CELLS]>,
}

#[allow(clippy::too_many_arguments)]
fn replay_fast_one(
    idx: usize,
    state: &[u8],
    meta_u64: &[u8],
    meta_f64: &[u8],
    edges_bytes: &[u8],
    lp_bytes: &[u8],
    q_bytes: &[u8],
    pi_bytes: &[u8],
    intra_pi_bytes: &[u8],
    max_moves: u16,
    proof: bool,
    cap: usize,
    min_visits: usize,
    intra_policy_enabled: bool,
    c_visit: f64,
    c_scale: f64,
    collect_outputs: bool,
) -> Result<FastTreeOut, String> {
    // meta_u64 row: 14 * u64 = 112 bytes:
    // [edge_off, edge_len, budget, inode, has_witness, lp_off, lp_len, q_off, q_len, pi_off, pi_len, act, ipi_off, ipi_len]
    let m_off = idx
        .checked_mul(112)
        .ok_or_else(|| "tree metadata overflow".to_string())?;
    let edge_off = parse_u64_le(meta_u64, m_off)? as usize;
    let edge_len = parse_u64_le(meta_u64, m_off + 8)? as usize;
    let budget = parse_u64_le(meta_u64, m_off + 16)? as usize;
    let inode = parse_u64_le(meta_u64, m_off + 24)? as usize;
    let has_witness = parse_u64_le(meta_u64, m_off + 32)? != 0;
    let lp_off = parse_u64_le(meta_u64, m_off + 40)? as usize;
    let lp_len = parse_u64_le(meta_u64, m_off + 48)? as usize;
    let q_off = parse_u64_le(meta_u64, m_off + 56)? as usize;
    let q_len = parse_u64_le(meta_u64, m_off + 64)? as usize;
    let pi_off = parse_u64_le(meta_u64, m_off + 72)? as usize;
    let pi_len = parse_u64_le(meta_u64, m_off + 80)? as usize;
    let act = parse_u64_le(meta_u64, m_off + 88)? as usize;
    let ipi_off = parse_u64_le(meta_u64, m_off + 96)? as usize;
    let ipi_len = parse_u64_le(meta_u64, m_off + 104)? as usize;

    if edge_len > 2 * budget {
        return Err("search exceeds expansion budget".into());
    }
    let e_byte_start = edge_off
        .checked_mul(14)
        .ok_or_else(|| "edge offset overflow".to_string())?;
    let e_byte_end = e_byte_start
        .checked_add(
            edge_len
                .checked_mul(14)
                .ok_or_else(|| "edge length overflow".to_string())?,
        )
        .ok_or_else(|| "edge slice overflow".to_string())?;
    if e_byte_end > edges_bytes.len() {
        return Err("edge slice out of bounds".into());
    }
    let mut edges = Vec::with_capacity(edge_len);
    let mut root_actions = Vec::new();
    for k in 0..edge_len {
        let base = e_byte_start + k * 14;
        let parent = parse_u32_le(edges_bytes, base)? as usize;
        let action = parse_u16_le(edges_bytes, base + 4)? as usize;
        let child = parse_u32_le(edges_bytes, base + 6)? as usize;
        let visits = parse_u32_le(edges_bytes, base + 10)? as usize;
        if parent == 0 && visits > 0 {
            root_actions.push(action);
        }
        edges.push((parent, action, child, visits));
    }

    let root = Node::new(XiangqiState::from_bytes(state)?, max_moves, 0);
    if root.terminal.is_some() {
        return Err("terminal tree root".into());
    }
    let mut nodes = Vec::with_capacity(edge_len + 1);
    nodes.push(root);
    edges.sort_unstable_by_key(|e| e.2);
    for (p, edge_act, c, n) in edges {
        if c != nodes.len() || p >= c || n == 0 || n > budget {
            return Err("invalid tree parent, visits or node ID".into());
        }
        let parent = &mut nodes[p];
        let k = parent
            .acts
            .binary_search(&edge_act)
            .map_err(|_| "illegal tree edge".to_string())?;
        if parent.children.iter().any(|&(prev, _, _)| prev == k) {
            return Err("duplicate tree edge".into());
        }
        parent.children.push((k, c, n));
        let child = parent.state.step_clone(edge_act);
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

    let size = root.acts.len();
    let mut visits = vec![0usize; size];
    let mut lower = vec![-1.0_f32; size];
    let mut upper = vec![1.0_f32; size];
    let mut forced = false;
    let mut eligible = Vec::new();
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
        let mut sum = 0usize;
        for &(k, c, n) in &nd.children {
            let step_forced = j == 0 && nd.acts.len() == 1 && nodes[c].terminal.is_some();
            let (l, u) = if proof || step_forced {
                (-bounds[c].1, -bounds[c].0)
            } else {
                (-1.0, 1.0)
            };
            sum += n;
            lo = lo.max(l);
            hi = hi.max(u);
            if j == 0 {
                visits[k] = n;
                lower[k] = l;
                upper[k] = u;
                forced |= step_forced;
            }
        }
        bounds[j] = (lo, hi);
        if j > 0 {
            if nd.incoming < 1 + sum || (nd.incoming != 1 + sum && !(proof && lo == hi)) {
                return Err("tree visits do not conserve".into());
            }
            if sum >= min_visits {
                eligible.push((j, sum));
            }
        }
    }

    let q_start = q_off
        .checked_mul(4)
        .ok_or_else(|| "q offset overflow".to_string())?;
    let q_end = q_start
        .checked_add(
            q_len
                .checked_mul(4)
                .ok_or_else(|| "q length overflow".to_string())?,
        )
        .ok_or_else(|| "q slice overflow".to_string())?;
    if q_end > q_bytes.len() {
        return Err("q slice out of bounds".into());
    }
    if q_len != root_actions.len() {
        return Err("incorrect root witness size".into());
    }
    let mut sums = if has_witness {
        vec![0.0_f64; size]
    } else {
        Vec::new()
    };
    for (qk, &ra) in root_actions.iter().enumerate() {
        let qv = parse_f32_le(q_bytes, q_start + qk * 4)?;
        let k = root
            .acts
            .binary_search(&ra)
            .map_err(|_| "illegal root action".to_string())?;
        if !(lower[k]..=upper[k]).contains(&qv) {
            return Err("root Q outside proof bounds".into());
        }
        if has_witness {
            sums[k] = (qv as f64) * (visits[k] as f64);
        }
    }

    if !has_witness {
        let act_k = root
            .acts
            .binary_search(&act)
            .map_err(|_| "illegal move".to_string())?;
        if proof {
            let lower_f64: Vec<f64> = lower.iter().map(|&v| v as f64).collect();
            let upper_f64: Vec<f64> = upper.iter().map(|&v| v as f64).collect();
            let adm = tengen_games::gumbel_search::admissible_gumbel_edges_from_bounds(
                bounds[0].0 as f64,
                bounds[0].1 as f64,
                &lower_f64,
                &upper_f64,
            );
            if !adm[act_k] {
                return Err("played a disproven move".into());
            }
        }
        return Ok(FastTreeOut {
            nn_evals: nn_evals as u32,
            max_visits: 0,
            flags: 0,
            val_diff: 0.0,
            pi_diff: 0.0,
            log_pi_diff: 0.0,
            work: 0.0,
            kl: 0.0,
            root_acts_u16: Vec::new(),
            intra_acts_u16: Vec::new(),
            intra_tokens: None,
        });
    }

    let s_off = idx
        .checked_mul(24)
        .ok_or_else(|| "scalar metadata overflow".to_string())?;
    let raw = parse_f64_le(meta_f64, s_off)?;
    let vm = parse_f64_le(meta_f64, s_off + 8)?;
    let weight = parse_f64_le(meta_f64, s_off + 16)? as f32;

    let lp_start = lp_off
        .checked_mul(8)
        .ok_or_else(|| "lp offset overflow".to_string())?;
    let lp_end = lp_start
        .checked_add(
            lp_len
                .checked_mul(8)
                .ok_or_else(|| "lp length overflow".to_string())?,
        )
        .ok_or_else(|| "lp slice overflow".to_string())?;
    if lp_end > lp_bytes.len() {
        return Err("lp slice out of bounds".into());
    }
    if lp_len != size {
        return Err("incorrect root witness size".into());
    }
    let mut lp = Vec::with_capacity(lp_len);
    for k in 0..lp_len {
        lp.push(parse_f64_le(lp_bytes, lp_start + k * 8)?);
    }

    let pi_start = pi_off
        .checked_mul(8)
        .ok_or_else(|| "pi offset overflow".to_string())?;
    let pi_end = pi_start
        .checked_add(
            pi_len
                .checked_mul(8)
                .ok_or_else(|| "pi length overflow".to_string())?,
        )
        .ok_or_else(|| "pi slice overflow".to_string())?;
    if pi_end > pi_bytes.len() {
        return Err("pi slice out of bounds".into());
    }
    let mut pi = Vec::with_capacity(pi_len);
    for k in 0..pi_len {
        pi.push(parse_f64_le(pi_bytes, pi_start + k * 8)?);
    }
    check_policy_slice(&pi, size)?;

    let act_k = root
        .acts
        .binary_search(&act)
        .map_err(|_| "illegal move".to_string())?;
    let max_visits = visits.iter().copied().max().unwrap_or(0);

    let val = if forced { bounds[0].0 as f64 } else { raw };
    let witness = tengen_games::gumbel_search::RootWitness {
        state: tengen_games::fe_search::GameState::Xiangqi(Box::new(root.state.clone())),
        acts: root.acts.clone(),
        visits: visits.clone(),
        lower: lower.iter().map(|&v| v as f64).collect(),
        upper: upper.iter().map(|&v| v as f64).collect(),
        q_sum: sums,
        logits: lp.clone(),
        raw: val,
    };
    let (predicted_value, predicted_pi, work, adm) =
        witness.targets_and_admissible(c_visit, c_scale, proof, nn_evals, &pi, vm);

    if proof {
        if !adm[act_k] {
            return Err("played a disproven move".into());
        }
    } else if !visits.is_empty() && visits[act_k] != max_visits {
        return Err("played move contradicts visits".into());
    }

    let has_elig = !eligible.is_empty();
    if (inode != 0) != (intra_policy_enabled && has_elig) {
        return Err("intra sample missing or unexpected".into());
    }
    let mut intra_acts_u16 = Vec::new();
    let mut intra_tokens = None;
    if inode != 0 {
        if !eligible.iter().any(|&(j, _)| j == inode) {
            return Err("intra sample outside eligible tree".into());
        }
        let elig_sum: usize = eligible.iter().map(|&(_, s)| s).sum();
        let root_visits_sum: usize = visits.iter().sum();
        if root_visits_sum == 0 {
            return Err("intra weight differs from visits".into());
        }
        let expected_w = ((elig_sum as f64) / (root_visits_sum as f64)) as f32;
        if weight != expected_w {
            return Err("intra weight differs from visits".into());
        }

        let ipi_start = ipi_off
            .checked_mul(8)
            .ok_or_else(|| "intra_pi offset overflow".to_string())?;
        let ipi_end = ipi_start
            .checked_add(
                ipi_len
                    .checked_mul(8)
                    .ok_or_else(|| "intra_pi length overflow".to_string())?,
            )
            .ok_or_else(|| "intra_pi slice overflow".to_string())?;
        if ipi_end > intra_pi_bytes.len() {
            return Err("intra_pi slice out of bounds".into());
        }
        let in_node = &nodes[inode];
        if ipi_len != in_node.acts.len() {
            return Err("policy has incorrect legal support or mass".into());
        }
        let mut ipi_sum = 0.0f64;
        for k in 0..ipi_len {
            let v = parse_f64_le(intra_pi_bytes, ipi_start + k * 8)?;
            if !(0.0..=1.0).contains(&v) {
                return Err("policy has incorrect legal support or mass".into());
            }
            ipi_sum += v;
        }
        if !((ipi_sum - 1.0).abs() <= 2.0 * (f32::EPSILON as f64)) {
            return Err("policy has incorrect legal support or mass".into());
        }

        if collect_outputs {
            intra_acts_u16.reserve(in_node.acts.len() * 2);
            for &a in &in_node.acts {
                intra_acts_u16.extend_from_slice(&(a as u16).to_le_bytes());
            }
            let mut tok = [0u8; N_CELLS];
            in_node.state.encode_tokens_into(&mut tok);
            intra_tokens = Some(tok);
        }
    }

    if proof {
        for (k, &is_adm) in adm.iter().enumerate() {
            if !is_adm && pi[k] != 0.0 {
                return Err("nonzero policy on a disproven move".into());
            }
        }
    }

    let solved = proof && bounds[0].0 == bounds[0].1;
    let val_diff = (vm - predicted_value).abs();
    let mut pi_diff = 0.0f64;
    let tiny = f32::MIN_POSITIVE as f64;
    let mut has_vis = false;
    let mut log_pi_diff = 0.0f64;
    for (&p, &pred) in pi.iter().zip(&predicted_pi) {
        let d = (p - pred).abs();
        if d.is_nan() || d > pi_diff {
            pi_diff = d;
        }
        if p >= tiny && pred >= tiny {
            has_vis = true;
            let ld = (p.ln() - pred.ln()).abs();
            if ld.is_nan() || ld > log_pi_diff {
                log_pi_diff = ld;
            }
        }
    }

    let mut kl = 0.0f64;
    let mut root_acts_u16 = Vec::new();
    if collect_outputs {
        let mut kl_sum = 0.0f64;
        for (&p, &l) in pi.iter().zip(&lp) {
            if p > 1e-8 {
                kl_sum += p * (p.ln() - l);
            }
        }
        kl = kl_sum.clamp(0.0, 5.0);
        root_acts_u16.reserve(size * 2);
        for &a in &root.acts {
            root_acts_u16.extend_from_slice(&(a as u16).to_le_bytes());
        }
    }

    let flags = (u32::from(solved)) | (u32::from(has_vis) << 1);
    Ok(FastTreeOut {
        nn_evals: nn_evals as u32,
        max_visits: max_visits as u32,
        flags,
        val_diff,
        pi_diff,
        log_pi_diff,
        work,
        kl,
        root_acts_u16,
        intra_acts_u16,
        intra_tokens,
    })
}

#[allow(clippy::too_many_arguments)]
#[pyfunction]
pub fn xiangqi_verify_trees_fast<'py>(
    py: Python<'py>,
    states: Vec<Bound<'py, PyBytes>>,
    meta_u64: Bound<'py, PyBytes>,
    meta_f64: Bound<'py, PyBytes>,
    edges_bytes: Bound<'py, PyBytes>,
    lp_bytes: Bound<'py, PyBytes>,
    q_bytes: Bound<'py, PyBytes>,
    pi_bytes: Bound<'py, PyBytes>,
    intra_pi_bytes: Bound<'py, PyBytes>,
    max_moves: u16,
    proof: bool,
    cap: usize,
    min_visits: usize,
    intra_policy_enabled: bool,
    c_visit: f64,
    c_scale: f64,
    collect_outputs: bool,
) -> PyResult<FastVerifyTuple<'py>> {
    let state_slices: Vec<&[u8]> = states.iter().map(|b| b.as_bytes()).collect();
    let meta_u64_b = meta_u64.as_bytes();
    let meta_f64_b = meta_f64.as_bytes();
    let edges_b = edges_bytes.as_bytes();
    let lp_b = lp_bytes.as_bytes();
    let q_b = q_bytes.as_bytes();
    let pi_b = pi_bytes.as_bytes();
    let ipi_b = intra_pi_bytes.as_bytes();
    let n = state_slices.len();
    if meta_u64_b.len() != n.saturating_mul(112) || meta_f64_b.len() != n.saturating_mul(24) {
        return Err(PyValueError::new_err(
            "xiangqi_verify_trees_fast metadata length mismatch",
        ));
    }

    let (sum_u32, sum_f64, r_offs, r_acts, i_offs, i_acts, i_toks) = py
        .allow_threads(|| -> Result<_, String> {
            let outs = state_slices
                .into_par_iter()
                .enumerate()
                .map(|(idx, st)| {
                    replay_fast_one(
                        idx,
                        st,
                        meta_u64_b,
                        meta_f64_b,
                        edges_b,
                        lp_b,
                        q_b,
                        pi_b,
                        ipi_b,
                        max_moves,
                        proof,
                        cap,
                        min_visits,
                        intra_policy_enabled,
                        c_visit,
                        c_scale,
                        collect_outputs,
                    )
                })
                .collect::<Result<Vec<_>, _>>()?;

            let mut sum_u32 = Vec::with_capacity(n * 12);
            let mut sum_f64 = Vec::with_capacity(n * 40);
            let mut r_offs = Vec::with_capacity((n + 1) * 4);
            let mut i_offs = Vec::with_capacity((n + 1) * 4);
            let total_r_bytes: usize = outs.iter().map(|o| o.root_acts_u16.len()).sum();
            let total_i_bytes: usize = outs.iter().map(|o| o.intra_acts_u16.len()).sum();
            let total_itok_rows: usize = outs.iter().filter(|o| o.intra_tokens.is_some()).count();
            let mut r_acts = Vec::with_capacity(total_r_bytes);
            let mut i_acts = Vec::with_capacity(total_i_bytes);
            let mut i_toks = Vec::with_capacity(total_itok_rows * N_CELLS);

            let mut r_cur = 0u32;
            let mut i_cur = 0u32;
            r_offs.extend_from_slice(&0u32.to_le_bytes());
            i_offs.extend_from_slice(&0u32.to_le_bytes());
            for o in outs {
                sum_u32.extend_from_slice(&o.nn_evals.to_le_bytes());
                sum_u32.extend_from_slice(&o.max_visits.to_le_bytes());
                sum_u32.extend_from_slice(&o.flags.to_le_bytes());
                sum_f64.extend_from_slice(&o.val_diff.to_le_bytes());
                sum_f64.extend_from_slice(&o.pi_diff.to_le_bytes());
                sum_f64.extend_from_slice(&o.log_pi_diff.to_le_bytes());
                sum_f64.extend_from_slice(&o.work.to_le_bytes());
                sum_f64.extend_from_slice(&o.kl.to_le_bytes());

                r_cur += (o.root_acts_u16.len() / 2) as u32;
                r_offs.extend_from_slice(&r_cur.to_le_bytes());
                if !o.root_acts_u16.is_empty() {
                    r_acts.extend_from_slice(&o.root_acts_u16);
                }

                i_cur += (o.intra_acts_u16.len() / 2) as u32;
                i_offs.extend_from_slice(&i_cur.to_le_bytes());
                if !o.intra_acts_u16.is_empty() {
                    i_acts.extend_from_slice(&o.intra_acts_u16);
                }
                if let Some(tok) = o.intra_tokens {
                    i_toks.extend_from_slice(&tok);
                }
            }
            Ok((sum_u32, sum_f64, r_offs, r_acts, i_offs, i_acts, i_toks))
        })
        .map_err(PyValueError::new_err)?;

    Ok((
        PyBytes::new(py, &sum_u32),
        PyBytes::new(py, &sum_f64),
        PyBytes::new(py, &r_offs),
        PyBytes::new(py, &r_acts),
        PyBytes::new(py, &i_offs),
        PyBytes::new(py, &i_acts),
        PyBytes::new(py, &i_toks),
    ))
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
) -> PyResult<Vec<Bound<'py, PyBytes>>> {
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
    Ok(states.iter().map(|s| PyBytes::new(py, s)).collect())
}

#[pyfunction]
pub fn xiangqi_replay_games_batch<'py>(
    py: Python<'py>,
    moves_u16_le: &[u8],
    starts: Vec<usize>,
    lengths: Vec<usize>,
    max_moves: u16,
) -> PyResult<Vec<PyObject>> {
    if moves_u16_le.len() % 2 != 0 {
        return Err(PyValueError::new_err(
            "moves_u16_le byte length must be even",
        ));
    }
    if starts.len() != lengths.len() {
        return Err(PyValueError::new_err("starts/lengths length mismatch"));
    }
    let total_moves = moves_u16_le.len() / 2;
    let mut specs = Vec::with_capacity(lengths.len());
    let mut acc = 0usize;
    for (&st_ply, &len) in starts.iter().zip(&lengths) {
        if st_ply > len {
            return Err(PyValueError::new_err("start ply exceeds game length"));
        }
        specs.push((acc, st_ply, len));
        acc = acc
            .checked_add(len)
            .ok_or_else(|| PyValueError::new_err("game move offset overflow"))?;
    }
    if acc > total_moves {
        return Err(PyValueError::new_err("truncated moves_u16_le buffer"));
    }
    let raw_results: Vec<Result<(Vec<Vec<u8>>, Option<f32>), String>> = py.allow_threads(|| {
        specs
            .into_par_iter()
            .map(|(move_off, start_ply, len)| {
                let mut state = XiangqiState::initial();
                let mut history = Vec::with_capacity(len.saturating_sub(start_ply) + 1);
                for ply in 0..len {
                    let b_off = (move_off + ply) * 2;
                    let action =
                        u16::from_le_bytes([moves_u16_le[b_off], moves_u16_le[b_off + 1]]) as usize;
                    if state.terminal_value(max_moves).is_some() || !state.is_legal_action(action) {
                        return Err(format!("illegal move {action} at ply {ply}"));
                    }
                    if ply >= start_ply {
                        history.push(state.to_bytes());
                    }
                    state.step_in_place(action);
                }
                let term = state.terminal_value(max_moves);
                history.push(state.to_bytes());
                Ok((history, term))
            })
            .collect()
    });
    let mut out = Vec::with_capacity(raw_results.len());
    for item in raw_results {
        match item {
            Ok((states, term)) => {
                let py_states: Vec<Bound<'py, PyBytes>> =
                    states.iter().map(|s| PyBytes::new(py, s)).collect();
                out.push((py_states, term).into_pyobject(py)?.into_any().unbind());
            }
            Err(msg) => {
                out.push(msg.into_pyobject(py)?.into_any().unbind());
            }
        }
    }
    Ok(out)
}

#[pyfunction]
pub fn xiangqi_encode_and_mask_batch<'py>(
    py: Python<'py>,
    states: Vec<Bound<'py, PyBytes>>,
    max_moves: u16,
) -> PyResult<(Bound<'py, PyBytes>, Bound<'py, PyBytes>)> {
    let state_slices: Vec<&[u8]> = states.iter().map(|b| b.as_bytes()).collect();
    let n = state_slices.len();
    let mut toks = vec![0u8; n * N_CELLS];
    let mut msks = vec![0u8; n * N_ACTIONS];
    py.allow_threads(|| {
        state_slices
            .par_iter()
            .zip(toks.par_chunks_mut(N_CELLS))
            .zip(msks.par_chunks_mut(N_ACTIONS))
            .try_for_each(|((&raw, t_dst), m_dst)| -> Result<(), String> {
                let st = XiangqiState::from_bytes(raw)?;
                st.encode_tokens_into(t_dst);
                st.legal_mask_into(max_moves, m_dst);
                Ok(())
            })
    })
    .map_err(PyValueError::new_err)?;
    Ok((PyBytes::new(py, &toks), PyBytes::new(py, &msks)))
}
