"""Batched Free-Energy Sensitivity Search (zero PUCT / FPU / virtual loss)
and batched AlphaZero PUCT baseline for matched-compute comparisons.
"""
from __future__ import annotations

from dataclasses import dataclass, field
import math
import numpy as np
import torch

from minimax_flow.games import Game


@dataclass
class _FENode:
    state: tuple[int, int]
    is_terminal: bool
    F: float
    sigma: float
    acts: tuple[int, ...] = ()
    q_children: np.ndarray | None = None
    sigma_children: np.ndarray | None = None
    pi_exp: np.ndarray | None = None
    children: list[_FENode | None] = field(default_factory=list)
    parent: _FENode | None = None
    parent_idx: int = -1


def _update_fe_node(node: _FENode, tau: float, tau_exp: float) -> None:
    qc = node.q_children
    sc = node.sigma_children
    assert qc is not None and sc is not None
    m = float(np.max(qc))
    node.F = m + tau * float(np.log(np.sum(np.exp((qc - m) / tau))))
    q_opt = qc + (sc * sc) / (2.0 * tau_exp)
    m_opt = float(np.max(q_opt))
    w = np.exp((q_opt - m_opt) / tau_exp)
    pi_exp = w / np.sum(w)
    node.pi_exp = pi_exp
    node.sigma = float(np.sqrt(np.sum((pi_exp * pi_exp) * (sc * sc))))


def _backup_fe(node: _FENode | None, tau: float, tau_exp: float) -> None:
    while node is not None:
        _update_fe_node(node, tau, tau_exp)
        p = node.parent
        if p is not None:
            p.q_children[node.parent_idx] = -node.F
            p.sigma_children[node.parent_idx] = node.sigma
        node = p


def _collect_frontiers(root: _FENode) -> list[tuple[float, _FENode, int]]:
    out: list[tuple[float, _FENode, int]] = []
    if root.is_terminal:
        return out
    stack: list[tuple[_FENode, float]] = [(root, 1.0)]
    while stack:
        u, sens = stack.pop()
        if sens <= 1e-12 or u.pi_exp is None or u.sigma_children is None:
            continue
        for idx, child in enumerate(u.children):
            p_edge = float(u.pi_exp[idx])
            if child is None:
                lev = sens * p_edge * float(u.sigma_children[idx])
                out.append((lev, u, idx))
            elif not child.is_terminal:
                stack.append((child, sens * p_edge))
    return out


def _harvest_edges(root: _FENode) -> list[tuple[tuple[int, int], int, tuple[int, int], float | None]]:
    """Harvest pure rule transitions (state, action, next_state, terminal_val_or_None) from tree."""
    edges: list[tuple[tuple[int, int], int, tuple[int, int], float | None]] = []
    if root.is_terminal:
        return edges
    stack = [root]
    while stack:
        u = stack.pop()
        for idx, child in enumerate(u.children):
            if child is not None:
                edges.append((u.state, u.acts[idx], child.state, child.F if child.is_terminal else None))
                if not child.is_terminal:
                    stack.append(child)
    return edges


@torch.no_grad()
def free_energy_search_batch(
    game: Game,
    roots: list[tuple[int, int]],
    model: torch.nn.Module,
    device: torch.device,
    *,
    n_evals_per_root: int = 32,
    leaves_per_step: int = 4,
    tau: float = 0.05,
    tau_exp: float = 0.25,
    sigma_floor: float = 0.03,
) -> tuple[list[np.ndarray], list[float], list[tuple[tuple[int, int], int, tuple[int, int], float | None]], int]:
    """Run batched Free-Energy Gradient-Sensitivity Search on a list of non-terminal roots.

    Returns (root_pis_full_actions, root_Fs, all_harvested_edges, total_nn_evals).
    """
    was_training = model.training
    model.eval()
    try:
        n_trees = len(roots)
        toks = torch.from_numpy(np.stack([game.encode_tokens(s) for s in roots], axis=0)).to(device)
        msks = torch.from_numpy(np.stack([game.legal_mask(s) for s in roots], axis=0)).to(device)
        out = model(toks, msks, tau=tau)
        q_np = out["Q"].cpu().numpy()
        sig_np = np.maximum(out["sigma"].cpu().numpy(), sigma_floor)

        tree_roots: list[_FENode] = []
        evals_per_tree = [1] * n_trees
        total_evals = n_trees

        for i, s in enumerate(roots):
            acts = game.legal_actions(s)
            qc = q_np[i, list(acts)].astype(np.float64)
            sc = np.full(len(acts), float(sig_np[i]), dtype=np.float64)
            node = _FENode(
                state=s, is_terminal=False, F=0.0, sigma=float(sig_np[i]),
                acts=acts, q_children=qc, sigma_children=sc, children=[None] * len(acts),
            )
            _update_fe_node(node, tau, tau_exp)
            tree_roots.append(node)

        max_iters = n_evals_per_root + 8
        for _ in range(max_iters):
            pending: list[tuple[int, _FENode, int, tuple[int, int]]] = []
            any_work = False
            for t_idx, root_node in enumerate(tree_roots):
                rem = n_evals_per_root - evals_per_tree[t_idx]
                if rem <= 0:
                    continue
                frontiers = _collect_frontiers(root_node)
                if not frontiers:
                    continue
                any_work = True
                frontiers.sort(key=lambda item: item[0], reverse=True)
                picked = 0
                for _, u, edge_idx in frontiers:
                    if picked >= leaves_per_step or evals_per_tree[t_idx] + picked >= n_evals_per_root:
                        break
                    child_state = game.step(u.state, u.acts[edge_idx])
                    term = game.terminal_value(child_state)
                    if term is not None:
                        leaf = _FENode(
                            state=child_state, is_terminal=True, F=float(term), sigma=0.0,
                            parent=u, parent_idx=edge_idx,
                        )
                        u.children[edge_idx] = leaf
                        u.q_children[edge_idx] = -float(term)
                        u.sigma_children[edge_idx] = 0.0
                        _backup_fe(u, tau, tau_exp)
                    else:
                        pending.append((t_idx, u, edge_idx, child_state))
                        picked += 1

            if not any_work:
                break
            if not pending:
                # Only terminal leaves were expanded this round; loop again in case more frontiers exist
                continue

            p_states = [item[3] for item in pending]
            p_toks = torch.from_numpy(np.stack([game.encode_tokens(s) for s in p_states], axis=0)).to(device)
            p_msks = torch.from_numpy(np.stack([game.legal_mask(s) for s in p_states], axis=0)).to(device)
            p_out = model(p_toks, p_msks, tau=tau)
            p_q = p_out["Q"].cpu().numpy()
            p_sig = np.maximum(p_out["sigma"].cpu().numpy(), sigma_floor)

            total_evals += len(pending)
            for row_idx, (t_idx, u, edge_idx, child_state) in enumerate(pending):
                evals_per_tree[t_idx] += 1
                acts = game.legal_actions(child_state)
                qc = p_q[row_idx, list(acts)].astype(np.float64)
                sc = np.full(len(acts), float(p_sig[row_idx]), dtype=np.float64)
                leaf = _FENode(
                    state=child_state, is_terminal=False, F=0.0, sigma=float(p_sig[row_idx]),
                    acts=acts, q_children=qc, sigma_children=sc, children=[None] * len(acts),
                    parent=u, parent_idx=edge_idx,
                )
                u.children[edge_idx] = leaf
                _backup_fe(leaf, tau, tau_exp)

        root_pis: list[np.ndarray] = []
        root_fs: list[float] = []
        all_edges: list[tuple[tuple[int, int], int, tuple[int, int], float | None]] = []
        for root_node in tree_roots:
            pi_full = np.zeros(game.n_actions, dtype=np.float64)
            qc = root_node.q_children
            m = float(np.max(qc))
            w = np.exp((qc - m) / tau)
            probs = w / np.sum(w)
            for a, p in zip(root_node.acts, probs):
                pi_full[a] = float(p)
            root_pis.append(pi_full)
            root_fs.append(root_node.F)
            all_edges.extend(_harvest_edges(root_node))
        return root_pis, root_fs, all_edges, total_evals
    finally:
        model.train(was_training)


# ---------------------------------------------------------------------------
# Fair AlphaZero PUCT baseline (batched with virtual loss)
# ---------------------------------------------------------------------------

@dataclass
class _AZNode:
    state: tuple[int, int]
    is_terminal: bool = False
    terminal_val: float = 0.0
    acts: tuple[int, ...] = ()
    P: np.ndarray | None = None
    N: np.ndarray | None = None
    W: np.ndarray | None = None
    children: list[_AZNode | None] = field(default_factory=list)


def _az_backup(path: list[tuple[_AZNode, int]], leaf_val: float, undo_vl: float = 0.0) -> None:
    """Backup leaf_val (in leaf's player-to-move perspective) up to root."""
    val = -leaf_val
    for node, idx in reversed(path):
        node.W[idx] += val + undo_vl
        if undo_vl == 0.0:
            node.N[idx] += 1.0
        val = -val


@torch.no_grad()
def az_search_batch(
    game: Game,
    roots: list[tuple[int, int]],
    model: torch.nn.Module,
    device: torch.device,
    *,
    n_evals_per_root: int = 32,
    leaves_per_step: int = 4,
    c_puct: float = 1.5,
    dirichlet_alpha: float | None = 0.3,
    dirichlet_eps: float = 0.25,
    add_noise: bool = True,
    rng: np.random.Generator | None = None,
    tau_model: float = 0.05,
) -> tuple[list[np.ndarray], int]:
    """Run batched PUCT MCTS with virtual loss across a list of non-terminal roots."""
    was_training = model.training
    model.eval()
    rng = rng or np.random.default_rng(0)
    try:
        n_trees = len(roots)
        toks = torch.from_numpy(np.stack([game.encode_tokens(s) for s in roots], axis=0)).to(device)
        msks = torch.from_numpy(np.stack([game.legal_mask(s) for s in roots], axis=0)).to(device)
        out = model(toks, msks, tau=tau_model)
        pi_np = out["pi"].cpu().numpy()

        tree_roots: list[_AZNode] = []
        evals_per_tree = [1] * n_trees
        total_evals = n_trees

        for i, s in enumerate(roots):
            acts = game.legal_actions(s)
            priors = pi_np[i, list(acts)].astype(np.float64)
            priors = priors / max(1e-12, float(np.sum(priors)))
            if add_noise and len(acts) > 1:
                alpha = min(1.0, 10.0 / len(acts)) if dirichlet_alpha is None else dirichlet_alpha
                noise = rng.dirichlet(np.full(len(acts), alpha))
                priors = (1.0 - dirichlet_eps) * priors + dirichlet_eps * noise
            tree_roots.append(_AZNode(
                state=s, acts=acts, P=priors,
                N=np.zeros(len(acts), dtype=np.float64),
                W=np.zeros(len(acts), dtype=np.float64),
                children=[None] * len(acts),
            ))

        max_iters = n_evals_per_root + 8
        for _ in range(max_iters):
            pending: list[tuple[int, list[tuple[_AZNode, int]], tuple[int, int]]] = []
            # Track paths with virtual loss applied inside this batch so we can undo cleanly
            vl_paths: list[list[tuple[_AZNode, int]]] = []
            any_active = False

            for t_idx, root_node in enumerate(tree_roots):
                if evals_per_tree[t_idx] >= n_evals_per_root:
                    continue
                any_active = True
                seen_leaves: set[tuple[int, int]] = set()
                attempts = 0
                while attempts < leaves_per_step and evals_per_tree[t_idx] + len(
                    [p for p in pending if p[0] == t_idx]
                ) < n_evals_per_root:
                    attempts += 1
                    cur = root_node
                    path: list[tuple[_AZNode, int]] = []
                    while not cur.is_terminal:
                        n_tot = float(np.sum(cur.N))
                        sqrt_n = math.sqrt(max(1.0, n_tot))
                        q_vals = np.divide(cur.W, cur.N, out=np.zeros_like(cur.W), where=cur.N > 0)
                        scores = q_vals + c_puct * cur.P * sqrt_n / (1.0 + cur.N)
                        idx = int(np.argmax(scores))
                        path.append((cur, idx))
                        child = cur.children[idx]
                        if child is None:
                            break
                        cur = child

                    if cur.is_terminal:
                        _az_backup(path, cur.terminal_val, undo_vl=0.0)
                        continue

                    parent_node, edge_idx = path[-1]
                    leaf_key = (id(parent_node), edge_idx)
                    if leaf_key in seen_leaves:
                        # Collision on an already pending leaf in this batch: skip extra virtual loss
                        break
                    child_state = game.step(parent_node.state, parent_node.acts[edge_idx])
                    term = game.terminal_value(child_state)
                    if term is not None:
                        t_node = _AZNode(state=child_state, is_terminal=True, terminal_val=float(term))
                        parent_node.children[edge_idx] = t_node
                        _az_backup(path, float(term), undo_vl=0.0)
                    else:
                        seen_leaves.add(leaf_key)
                        # Apply virtual loss along path
                        for pn, pidx in path:
                            pn.N[pidx] += 1.0
                            pn.W[pidx] -= 1.0
                        vl_paths.append(path)
                        pending.append((t_idx, path, child_state))

            if not any_active:
                break
            if not pending:
                # Only terminal backups occurred; advance only if budget remains and non-terminal paths exist
                # Guard against saturated endgame trees where all paths end at terminal nodes:
                if all(sum(n.N) > n_evals_per_root * 2 for n in tree_roots):
                    break
                continue

            p_states = [item[2] for item in pending]
            p_toks = torch.from_numpy(np.stack([game.encode_tokens(s) for s in p_states], axis=0)).to(device)
            p_msks = torch.from_numpy(np.stack([game.legal_mask(s) for s in p_states], axis=0)).to(device)
            p_out = model(p_toks, p_msks, tau=tau_model)
            p_v = p_out["v"].cpu().numpy()
            p_pi = p_out["pi"].cpu().numpy()

            total_evals += len(pending)
            for row_idx, (t_idx, path, child_state) in enumerate(pending):
                evals_per_tree[t_idx] += 1
                parent_node, edge_idx = path[-1]
                acts = game.legal_actions(child_state)
                priors = p_pi[row_idx, list(acts)].astype(np.float64)
                priors = priors / max(1e-12, float(np.sum(priors)))
                parent_node.children[edge_idx] = _AZNode(
                    state=child_state, acts=acts, P=priors,
                    N=np.zeros(len(acts), dtype=np.float64),
                    W=np.zeros(len(acts), dtype=np.float64),
                    children=[None] * len(acts),
                )
                # Undo virtual loss (+1.0 to W, N already incremented by 1) and add true backup
                val = -float(p_v[row_idx])
                for pn, pidx in reversed(path):
                    pn.W[pidx] += 1.0 + val
                    val = -val

        pis: list[np.ndarray] = []
        for root_node in tree_roots:
            pi_full = np.zeros(game.n_actions, dtype=np.float64)
            tot = float(np.sum(root_node.N))
            if tot > 0:
                probs = root_node.N / tot
            else:
                probs = root_node.P
            for a, p in zip(root_node.acts, probs):
                pi_full[a] = float(p)
            pis.append(pi_full)
        return pis, total_evals
    finally:
        model.train(was_training)
