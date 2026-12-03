"""Exact pure-Python mirror of rust_core `RustGumbelForest` for arbitrary small games."""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any

import numpy as np
import torch

from minimax_flow.games import Game
from minimax_flow.device_check import observe

_BOUND_EPS = 1e-6
_MASK64 = (1 << 64) - 1


def _splitmix64(x: int) -> tuple[int, int]:
    x = (int(x) + 0x9E3779B97F4A7C15) & _MASK64
    z = x
    z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & _MASK64
    z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & _MASK64
    z = (z ^ (z >> 31)) & _MASK64
    return x, z


def _sample_gumbel(rng_state: int) -> tuple[int, float]:
    rng_state, r = _splitmix64(rng_state)
    u = (float(r >> 11) + 0.5) / float(1 << 53)
    return rng_state, -math.log(-math.log(u))


def _softmax_list(logits: list[float]) -> list[float]:
    if not logits:
        return []
    m = max(logits)
    exps = [math.exp(x - m) for x in logits]
    s = sum(exps)
    inv = 1.0 / s if s > 0.0 else 1.0
    return [w * inv for w in exps]


def _state_hash_py(game: Game, st: Any) -> int:
    # Exact canonical transposition key supporting any hashable game state tuple
    return hash(st)


@dataclass
class _GNode:
    state: Any
    is_terminal: bool
    v_raw: float
    node_v_sum: float
    node_n: int
    l: float
    u: float
    acts: list[int]
    logits: list[float]
    pi_prior: list[float]
    q_sum: list[float]
    visits: list[int]
    l_child: list[float]
    u_child: list[float]
    children: list[int | None]


@dataclass
class _GumbelTree:
    nodes: list[_GNode]
    gumbels: list[float]
    active_edges: list[int]
    phase_target: int
    phases_left: int
    sims_used: int
    nn_evals_used: int
    max_considered: int
    c_visit: float
    c_scale: float
    n_evals_per_root: int
    use_proof_bounds: bool
    use_dag: bool
    tt: dict[int, list[int]]
    dag_hits: int


@dataclass
class _GumbelPending:
    tree_idx: int
    path: list[tuple[int, int]]
    state: Any


def _admissible_gumbel_edges(node: _GNode) -> list[bool]:
    k_len = len(node.acts)
    if k_len == 0:
        return []
    if node.l >= node.u - _BOUND_EPS:
        adm = [node.l_child[k] >= node.u - _BOUND_EPS for k in range(k_len)]
        if not any(adm):
            best_l = max(node.l_child)
            adm = [node.l_child[k] >= best_l - _BOUND_EPS for k in range(k_len)]
        return adm
    adm = [node.u_child[k] >= node.l - _BOUND_EPS for k in range(k_len)]
    any_not_lost = any(adm[k] and node.u_child[k] > -1.0 + _BOUND_EPS for k in range(k_len))
    if any_not_lost:
        for k in range(k_len):
            if adm[k] and node.u_child[k] <= -1.0 + _BOUND_EPS:
                adm[k] = False
    if not any(adm):
        best_u = max(node.u_child)
        adm = [node.u_child[k] >= best_u - _BOUND_EPS for k in range(k_len)]
    return adm


def _compute_v_mix_and_completed(
    node: _GNode, c_visit: float, c_scale: float, use_proof_bounds: bool
) -> tuple[float, list[float], list[float]]:
    k_len = len(node.acts)
    if k_len == 0:
        v_out = max(node.l, min(node.u, node.v_raw)) if use_proof_bounds else node.v_raw
        return v_out, [], []

    if use_proof_bounds and node.l >= node.u - _BOUND_EPS:
        adm = _admissible_gumbel_edges(node)
        imp_logits = [node.logits[k] if adm[k] else -1e9 for k in range(k_len)]
        pi_imp = _softmax_list(imp_logits)
        pi_imp = [pi_imp[k] if adm[k] else 0.0 for k in range(k_len)]
        p_sum = sum(pi_imp)
        if p_sum > 0.0:
            pi_imp = [p / p_sum if adm[k] else 0.0 for k, p in enumerate(pi_imp)]
        else:
            n_adm = max(1, sum(1 for b in adm if b))
            inv = 1.0 / float(n_adm)
            pi_imp = [inv if adm[k] else 0.0 for k in range(k_len)]
        return node.l, pi_imp, [0.0] * k_len

    sum_n = sum(node.visits)
    max_n = max(node.visits) if node.visits else 0
    sum_pi_q = 0.0
    sum_pi_visited = 0.0
    for k in range(k_len):
        nk = node.visits[k]
        if nk > 0:
            qk = node.q_sum[k] / float(nk)
            if use_proof_bounds:
                qk = max(node.l_child[k], min(node.u_child[k], qk))
            sum_pi_q += node.pi_prior[k] * qk
            sum_pi_visited += node.pi_prior[k]

    if sum_n > 0 and sum_pi_visited > 1e-12:
        v_visited = sum_pi_q / sum_pi_visited
        v_mix = (node.v_raw + float(sum_n) * v_visited) / float(1 + sum_n)
    else:
        v_mix = node.v_raw
    if use_proof_bounds:
        v_mix = max(node.l, min(node.u, v_mix))

    adm = _admissible_gumbel_edges(node) if use_proof_bounds else None
    scale = (c_visit + float(max_n)) * c_scale
    sigma_q: list[float] = []
    imp_logits: list[float] = []
    for k in range(k_len):
        nk = node.visits[k]
        if nk > 0:
            qv = node.q_sum[k] / float(nk)
            qk = max(node.l_child[k], min(node.u_child[k], qv)) if use_proof_bounds else qv
        elif use_proof_bounds:
            qk = max(node.l_child[k], min(node.u_child[k], v_mix))
        else:
            qk = v_mix
        sq = scale * (0.5 * (qk + 1.0))
        sigma_q.append(sq)
        ok = True if adm is None else adm[k]
        imp_logits.append(node.logits[k] + sq if ok else -1e9)

    pi_imp = _softmax_list(imp_logits)
    if adm is not None:
        pi_imp = [pi_imp[k] if adm[k] else 0.0 for k in range(k_len)]
        s = sum(pi_imp)
        if s > 0.0:
            pi_imp = [p / s if adm[k] else 0.0 for k, p in enumerate(pi_imp)]
        else:
            n_adm = max(1, sum(1 for b in adm if b))
            inv = 1.0 / float(n_adm)
            pi_imp = [inv if adm[k] else 0.0 for k in range(k_len)]
    return v_mix, pi_imp, sigma_q


def _select_non_root_edge(node: _GNode, c_visit: float, c_scale: float, use_proof_bounds: bool) -> int:
    _, pi_imp, _ = _compute_v_mix_and_completed(node, c_visit, c_scale, use_proof_bounds)
    denom = float(1 + sum(node.visits))
    adm = _admissible_gumbel_edges(node) if use_proof_bounds else None
    best_k = 0
    best_sc = -math.inf
    found_unsolved = False
    for k in range(len(node.acts)):
        if adm is not None and not adm[k]:
            continue
        solved = use_proof_bounds and node.l_child[k] >= node.u_child[k] - _BOUND_EPS
        if solved:
            continue
        sc = pi_imp[k] - float(node.visits[k]) / denom
        if not found_unsolved or sc > best_sc:
            best_sc = sc
            best_k = k
            found_unsolved = True
    if found_unsolved:
        return best_k
    for k in range(len(node.acts)):
        if adm is not None and not adm[k]:
            continue
        sc = pi_imp[k] - float(node.visits[k]) / denom
        if sc > best_sc:
            best_sc = sc
            best_k = k
    return best_k


def _backup_path(nodes: list[_GNode], path: list[tuple[int, int]], leaf_val: float) -> None:
    val = -leaf_val
    for node_idx, edge_idx in reversed(path):
        nd = nodes[node_idx]
        nd.q_sum[edge_idx] += val
        nd.visits[edge_idx] += 1
        nd.node_v_sum += val
        nd.node_n += 1
        val = -val


def _backup_bounds_path(nodes: list[_GNode], path: list[tuple[int, int]], child_l: float, child_u: float) -> None:
    lo_edge = max(-1.0, min(1.0, -child_u))
    hi_edge = max(-1.0, min(1.0, -child_l))
    for node_idx, edge_idx in reversed(path):
        nd = nodes[node_idx]
        if lo_edge > nd.l_child[edge_idx]:
            nd.l_child[edge_idx] = lo_edge
        if hi_edge < nd.u_child[edge_idx]:
            nd.u_child[edge_idx] = hi_edge
        best_l = max(-1.0, min(1.0, max(nd.l_child)))
        best_u = max(-1.0, min(1.0, max(nd.u_child)))
        if best_l > nd.l:
            nd.l = best_l
        if best_u < nd.u:
            nd.u = best_u
        lo_edge = max(-1.0, min(1.0, -nd.u))
        hi_edge = max(-1.0, min(1.0, -nd.l))


def _init_halving_schedule(tree: _GumbelTree) -> None:
    root = tree.nodes[0]
    k_len = len(root.acts)
    sim_budget = max(0, tree.n_evals_per_root - 1)
    if sim_budget == 0 or k_len <= 1:
        tree.active_edges.clear()
        tree.phase_target = 0
        tree.phases_left = 0
        return
    cap_m = min(k_len, tree.max_considered, max(2, (sim_budget + 1) // 2))
    ranked = sorted(((tree.gumbels[k] + root.logits[k], k) for k in range(k_len)), key=lambda t: t[0], reverse=True)
    tree.active_edges = [k for _, k in ranked[:cap_m]]
    p = 0
    m = len(tree.active_edges)
    while m > 1:
        p += 1
        m = (m + 1) // 2
    tree.phases_left = max(1, p)
    tree.phase_target = max(1, sim_budget // (tree.phases_left * len(tree.active_edges)))


def _prune_and_refill_active(tree: _GumbelTree) -> None:
    if not tree.use_proof_bounds:
        return
    root = tree.nodes[0]
    used = tree.nn_evals_used if tree.use_dag else tree.sims_used
    if len(root.acts) <= 1 or tree.phases_left == 0 or root.l >= root.u - _BOUND_EPS or used >= tree.n_evals_per_root:
        tree.active_edges.clear()
        return
    orig_len = len(tree.active_edges)
    if orig_len == 0:
        return
    adm = _admissible_gumbel_edges(root)
    tree.active_edges = [k for k in tree.active_edges if adm[k] and root.l_child[k] < root.u_child[k] - _BOUND_EPS]
    if len(tree.active_edges) < orig_len:
        in_active = set(tree.active_edges)
        cands = []
        for k in range(len(root.acts)):
            if k not in in_active and adm[k] and root.l_child[k] < root.u_child[k] - _BOUND_EPS:
                fresh = 0 if root.visits[k] == 0 else 1
                cands.append((fresh, -(tree.gumbels[k] + root.logits[k]), k))
        cands.sort(key=lambda t: (t[0], t[1]))
        need = orig_len - len(tree.active_edges)
        for _, _, k in cands[:need]:
            tree.active_edges.append(k)
        if tree.active_edges:
            min_v = min(root.visits[k] for k in tree.active_edges)
            tree.phase_target = max(tree.phase_target, min_v + 1)


def _advance_phase_if_needed(tree: _GumbelTree) -> None:
    _prune_and_refill_active(tree)
    if not tree.active_edges:
        return
    root = tree.nodes[0]
    if not all(root.visits[k] >= tree.phase_target for k in tree.active_edges):
        return
    used = tree.nn_evals_used if tree.use_dag else tree.sims_used
    if used >= tree.n_evals_per_root or (tree.use_dag and tree.sims_used >= tree.n_evals_per_root * 3):
        return
    rem_budget = tree.n_evals_per_root - used
    if len(tree.active_edges) > 1:
        max_n = max(root.visits) if root.visits else 0
        scale = (tree.c_visit + float(max_n)) * tree.c_scale
        scored = []
        for k in tree.active_edges:
            nk = root.visits[k]
            if nk > 0:
                qv = root.q_sum[k] / float(nk)
                qk = max(root.l_child[k], min(root.u_child[k], qv)) if tree.use_proof_bounds else qv
            elif tree.use_proof_bounds:
                qk = max(root.l_child[k], min(root.u_child[k], root.v_raw))
            else:
                qk = root.v_raw
            sq = scale * (0.5 * (qk + 1.0))
            scored.append((tree.gumbels[k] + root.logits[k] + sq, k))
        scored.sort(key=lambda t: t[0], reverse=True)
        keep = max(1, len(scored) // 2)
        tree.active_edges = [k for _, k in scored[:keep]]
    if tree.phases_left > 1:
        tree.phases_left -= 1
    m_act = max(1, len(tree.active_edges))
    min_v = min(root.visits[k] for k in tree.active_edges)
    add_per = max(1, rem_budget // (max(1, tree.phases_left) * m_act))
    tree.phase_target = min_v + add_per


def _compute_root_ews_log_work(tree: _GumbelTree, pi_imp: list[float], v_mix: float) -> float:
    root = tree.nodes[0]
    if not root.acts or (tree.use_proof_bounds and root.l >= root.u - _BOUND_EPS):
        return max(0.0, min(8.0, math.log1p(float(tree.nn_evals_used))))
    gap = max(0.0, min(1.0, 0.5 * (root.u - root.l)))
    h = 0.0
    v_disp = 0.0
    for k, p in enumerate(pi_imp):
        if p > 1e-12:
            h -= p * math.log(p)
        nk = root.visits[k]
        if nk > 0:
            qv = root.q_sum[k] / float(nk)
            qk = max(root.l_child[k], min(root.u_child[k], qv)) if tree.use_proof_bounds else qv
        elif tree.use_proof_bounds:
            qk = max(root.l_child[k], min(root.u_child[k], v_mix))
        else:
            qk = v_mix
        v_disp += p * (qk - v_mix) * (qk - v_mix)
    eff_b = math.exp(h)
    w = float(tree.nn_evals_used) * gap + eff_b * (0.5 + 2.0 * math.sqrt(max(0.0, v_disp))) * gap
    return max(0.0, min(8.0, math.log1p(w)))


class PythonGumbelForest:
    """Pure-Python exact equivalent of Rust `RustGumbelForest` for arbitrary `Game` rules."""

    def __init__(
        self,
        game: Game,
        roots: list[Any],
        logits_root: np.ndarray,
        v_root: np.ndarray,
        *,
        n_evals_per_root: int,
        max_considered_actions: int,
        c_visit: float,
        c_scale: float,
        add_gumbel: bool,
        use_proof_bounds: bool,
        use_dag: bool,
        seed: int,
    ) -> None:
        self.game = game
        self.n_evals_per_root = int(n_evals_per_root)
        self.trees: list[_GumbelTree] = []
        self.pending: list[_GumbelPending] = []
        self.total_evals = len(roots)
        self.wave_iters = 0
        self.max_iters = int(n_evals_per_root) * 6 + 16
        seed_u64 = int(seed) & _MASK64

        for i, st in enumerate(roots):
            acts = [int(a) for a in game.legal_actions(st)]
            l_slice = logits_root[i]
            logits = [float(l_slice[a]) for a in acts]
            pi_prior = _softmax_list(logits)
            n_a = len(acts)
            rng_state = seed_u64 ^ (((i + 1) * 0x9E3779B97F4A7C15) & _MASK64)
            if add_gumbel:
                gumbels = []
                for _ in range(n_a):
                    rng_state, gval = _sample_gumbel(rng_state)
                    gumbels.append(gval)
            else:
                gumbels = [0.0] * n_a
            vr_raw = float(v_root[i])
            vr = max(-1.0, min(1.0, vr_raw)) if use_proof_bounds else vr_raw
            root = _GNode(
                state=st,
                is_terminal=False,
                v_raw=vr,
                node_v_sum=vr,
                node_n=1,
                l=vr if n_a == 0 else -1.0,
                u=vr if n_a == 0 else 1.0,
                acts=acts,
                logits=logits,
                pi_prior=pi_prior,
                q_sum=[0.0] * n_a,
                visits=[0] * n_a,
                l_child=[-1.0] * n_a,
                u_child=[1.0] * n_a,
                children=[None] * n_a,
            )
            tt = {_state_hash_py(game, st): [0]} if use_dag else {}
            tree = _GumbelTree(
                nodes=[root],
                gumbels=gumbels,
                active_edges=[],
                phase_target=0,
                phases_left=0,
                sims_used=1,
                nn_evals_used=1,
                max_considered=max(2, int(max_considered_actions)),
                c_visit=float(c_visit),
                c_scale=float(c_scale),
                n_evals_per_root=int(n_evals_per_root),
                use_proof_bounds=bool(use_proof_bounds),
                use_dag=bool(use_dag),
                tt=tt,
                dag_hits=0,
            )
            _init_halving_schedule(tree)
            self.trees.append(tree)

    def next_pending_batch(self) -> tuple[np.ndarray, np.ndarray] | None:
        self.pending.clear()
        game = self.game
        while self.wave_iters < self.max_iters:
            self.wave_iters += 1
            any_work = False
            for t_idx, tree in enumerate(self.trees):
                used = tree.nn_evals_used if tree.use_dag else tree.sims_used
                if used >= tree.n_evals_per_root or (tree.use_dag and tree.sims_used >= tree.n_evals_per_root * 3):
                    continue
                if tree.use_proof_bounds and tree.nodes[0].l >= tree.nodes[0].u - _BOUND_EPS:
                    tree.active_edges.clear()
                    continue
                _advance_phase_if_needed(tree)
                if not tree.active_edges:
                    continue
                any_work = True
                use_pb = tree.use_proof_bounds
                target = tree.phase_target
                c_visit = tree.c_visit
                c_scale = tree.c_scale
                active = list(tree.active_edges)
                picks: list[_GumbelPending] = []
                budget_left = tree.n_evals_per_root - used
                wave_dag_hits = 0

                for root_edge in active:
                    if budget_left == 0:
                        break
                    if tree.use_dag and (
                        tree.sims_used >= tree.n_evals_per_root * 3
                        or wave_dag_hits >= tree.n_evals_per_root * 2
                    ):
                        break
                    if use_pb:
                        if tree.nodes[0].l >= tree.nodes[0].u - _BOUND_EPS:
                            picks.clear()
                            tree.active_edges.clear()
                            break
                        adm_root = _admissible_gumbel_edges(tree.nodes[0])
                        if (
                            not adm_root[root_edge]
                            or tree.nodes[0].l_child[root_edge] >= tree.nodes[0].u_child[root_edge] - _BOUND_EPS
                        ):
                            continue
                    if tree.nodes[0].visits[root_edge] >= target:
                        continue

                    cur_node = 0
                    cur_edge = root_edge
                    path: list[tuple[int, int]] = []
                    while True:
                        path.append((cur_node, cur_edge))
                        child_idx = tree.nodes[cur_node].children[cur_edge]
                        if child_idx is not None:
                            if any(pn == child_idx for pn, _ in path):
                                existing = tree.nodes[child_idx]
                                v_est = existing.node_v_sum / float(max(1, existing.node_n))
                                _backup_path(tree.nodes, path, v_est)
                                if use_pb:
                                    _backup_bounds_path(tree.nodes, path, existing.l, existing.u)
                                tree.sims_used += 1
                                wave_dag_hits += 1
                                break
                            ch = tree.nodes[child_idx]
                            if ch.is_terminal or not ch.acts:
                                _backup_path(tree.nodes, path, ch.v_raw)
                                if use_pb:
                                    _backup_bounds_path(tree.nodes, path, ch.l, ch.u)
                                tree.sims_used += 1
                                if not tree.use_dag:
                                    budget_left = max(0, budget_left - 1)
                                else:
                                    wave_dag_hits += 1
                                break
                            cur_node = child_idx
                            cur_edge = _select_non_root_edge(ch, c_visit, c_scale, use_pb)
                        else:
                            act = tree.nodes[cur_node].acts[cur_edge]
                            child_state = game.step(tree.nodes[cur_node].state, act)
                            term = game.terminal_value(child_state)
                            if term is not None:
                                tv = float(term)
                                c_idx = len(tree.nodes)
                                tree.nodes.append(
                                    _GNode(
                                        state=child_state,
                                        is_terminal=True,
                                        v_raw=tv,
                                        node_v_sum=tv,
                                        node_n=1,
                                        l=tv,
                                        u=tv,
                                        acts=[],
                                        logits=[],
                                        pi_prior=[],
                                        q_sum=[],
                                        visits=[],
                                        l_child=[],
                                        u_child=[],
                                        children=[],
                                    )
                                )
                                tree.nodes[cur_node].children[cur_edge] = c_idx
                                _backup_path(tree.nodes, path, tv)
                                if use_pb:
                                    _backup_bounds_path(tree.nodes, path, tv, tv)
                                tree.sims_used += 1
                                if not tree.use_dag:
                                    budget_left = max(0, budget_left - 1)
                                else:
                                    wave_dag_hits += 1
                            else:
                                dag_existing = None
                                if tree.use_dag:
                                    h = _state_hash_py(game, child_state)
                                    for cand_idx in tree.tt.get(h, ()):
                                        if any(pn == cand_idx for pn, _ in path):
                                            continue
                                        cand = tree.nodes[cand_idx]
                                        if cand.state == child_state:
                                            dag_existing = cand_idx
                                            break
                                if dag_existing is not None:
                                    tree.nodes[cur_node].children[cur_edge] = dag_existing
                                    existing = tree.nodes[dag_existing]
                                    v_est = existing.node_v_sum / float(max(1, existing.node_n))
                                    _backup_path(tree.nodes, path, v_est)
                                    if use_pb:
                                        _backup_bounds_path(tree.nodes, path, existing.l, existing.u)
                                    tree.sims_used += 1
                                    tree.dag_hits += 1
                                    wave_dag_hits += 1
                                else:
                                    picks.append(_GumbelPending(tree_idx=t_idx, path=path, state=child_state))
                                    budget_left = max(0, budget_left - 1)
                            break

                    if use_pb and tree.nodes[0].l >= tree.nodes[0].u - _BOUND_EPS:
                        picks.clear()
                        tree.active_edges.clear()
                        break
                self.pending.extend(picks)

            if not any_work:
                return None
            if self.pending:
                toks = np.stack([game.encode_tokens(p.state) for p in self.pending], axis=0).astype(np.int64, copy=False)
                msks = np.stack([game.legal_mask(p.state) for p in self.pending], axis=0).astype(bool, copy=False)
                return toks, msks
        return None

    def apply_evals(self, logits_flat: np.ndarray, v_arr: np.ndarray) -> None:
        game = self.game
        self.total_evals += len(self.pending)
        pending = self.pending
        self.pending = []
        for row_idx, pick in enumerate(pending):
            tree = self.trees[pick.tree_idx]
            tree.sims_used += 1
            tree.nn_evals_used += 1
            p_node, p_edge = pick.path[-1]
            acts = [int(a) for a in game.legal_actions(pick.state)]
            l_row = logits_flat[row_idx]
            logits = [float(l_row[a]) for a in acts]
            pi_prior = _softmax_list(logits)
            n_a = len(acts)
            v_raw = float(v_arr[row_idx])
            v_val = max(-1.0, min(1.0, v_raw)) if tree.use_proof_bounds else v_raw
            c_hash = _state_hash_py(game, pick.state) if tree.use_dag else None
            if c_hash is not None:
                existing_hit = None
                for cand_idx in tree.tt.get(c_hash, ()):
                    if any(pn == cand_idx for pn, _ in pick.path):
                        continue
                    if tree.nodes[cand_idx].state == pick.state:
                        existing_hit = cand_idx
                        break
                if existing_hit is not None:
                    tree.nodes[p_node].children[p_edge] = existing_hit
                    existing = tree.nodes[existing_hit]
                    existing.node_v_sum += v_val
                    existing.node_n += 1
                    v_est = existing.node_v_sum / float(max(1, existing.node_n))
                    _backup_path(tree.nodes, pick.path, v_est)
                    if tree.use_proof_bounds:
                        _backup_bounds_path(tree.nodes, pick.path, existing.l, existing.u)
                    tree.dag_hits += 1
                    continue
            c_idx = len(tree.nodes)
            tree.nodes.append(
                _GNode(
                    state=pick.state,
                    is_terminal=False,
                    v_raw=v_val,
                    node_v_sum=v_val,
                    node_n=1,
                    l=v_val if n_a == 0 else -1.0,
                    u=v_val if n_a == 0 else 1.0,
                    acts=acts,
                    logits=logits,
                    pi_prior=pi_prior,
                    q_sum=[0.0] * n_a,
                    visits=[0] * n_a,
                    l_child=[-1.0] * n_a,
                    u_child=[1.0] * n_a,
                    children=[None] * n_a,
                )
            )
            if c_hash is not None:
                tree.tt.setdefault(c_hash, []).append(c_idx)
            tree.nodes[p_node].children[p_edge] = c_idx
            _backup_path(tree.nodes, pick.path, v_val)

    def finish_with_stats(self) -> tuple[list[int], np.ndarray, list[float], list[float], int, int]:
        n_trees = len(self.trees)
        n_acts = int(self.game.n_actions)
        best_actions: list[int] = []
        pis = np.zeros((n_trees, n_acts), dtype=np.float64)
        v_mixes: list[float] = []
        log_works: list[float] = []
        total_dag_hits = 0

        for i, tree in enumerate(self.trees):
            total_dag_hits += tree.dag_hits
            root = tree.nodes[0]
            if not root.acts:
                best_actions.append(0)
                vr = max(root.l, min(root.u, root.v_raw)) if tree.use_proof_bounds else root.v_raw
                v_mixes.append(vr)
                log_works.append(_compute_root_ews_log_work(tree, [], vr))
                continue
            v_mix, pi_imp, sigma_q = _compute_v_mix_and_completed(
                root, tree.c_visit, tree.c_scale, tree.use_proof_bounds
            )
            v_mixes.append(v_mix)
            log_works.append(_compute_root_ews_log_work(tree, pi_imp, v_mix))
            for a, p in zip(root.acts, pi_imp):
                pis[i, a] = p

            if tree.use_proof_bounds:
                adm = _admissible_gumbel_edges(root)
                if root.l >= root.u - _BOUND_EPS:
                    best_k = max((k for k in range(len(root.acts)) if adm[k]), key=lambda k: root.logits[k])
                    best_actions.append(root.acts[best_k])
                    continue
                search_set = (
                    tree.active_edges
                    if (tree.active_edges and tree.n_evals_per_root > 1)
                    else list(range(len(root.acts)))
                )
                adm_in_set = [k for k in search_set if adm[k]]
                cand_set = adm_in_set if adm_in_set else [k for k in range(len(root.acts)) if adm[k]]
                best_k = max(cand_set, key=lambda k: (root.visits[k], tree.gumbels[k] + root.logits[k] + sigma_q[k]))
                best_actions.append(root.acts[best_k])
            else:
                search_set = (
                    tree.active_edges
                    if (tree.active_edges and tree.n_evals_per_root > 1)
                    else list(range(len(root.acts)))
                )
                best_k = max(search_set, key=lambda k: (root.visits[k], tree.gumbels[k] + root.logits[k] + sigma_q[k]))
                best_actions.append(root.acts[best_k])

        return best_actions, pis, v_mixes, log_works, int(self.total_evals), int(total_dag_hits)

    def extract_intra_tree_samples(
        self, min_visits: int, seed: int, scale_mode: str
    ) -> dict[str, np.ndarray]:
        if scale_mode not in ("root", "prop"):
            raise ValueError(f"Unsupported scale_mode: {scale_mode!r}; expected 'root' or 'prop'")
        use_prop = scale_mode == "prop"
        n_trees = len(self.trees)
        n_cells = int(self.game.n_cells)
        n_acts = int(self.game.n_actions)
        min_v = max(1, int(min_visits))

        tokens = np.zeros((n_trees, n_cells), dtype=np.uint8)
        masks = np.zeros((n_trees, n_acts), dtype=bool)
        pis = np.zeros((n_trees, n_acts), dtype=np.float32)
        weights = np.zeros((n_trees,), dtype=np.float32)
        visits = np.zeros((n_trees,), dtype=np.int32)
        eligible = np.zeros((n_trees,), dtype=np.int32)
        selected = np.zeros(n_trees, dtype=np.int32)
        rng = (int(seed) & _MASK64) ^ 0x9E3779B97F4A7C15
        inv_2_53 = 1.0 / float(1 << 53)

        for t_idx, tree in enumerate(self.trees):
            n_root = sum(tree.nodes[0].visits)
            if n_root == 0:
                continue
            elig: list[tuple[int, int]] = []
            s_sum = 0
            for j in range(1, len(tree.nodes)):
                node = tree.nodes[j]
                if node.is_terminal or not node.acts:
                    continue
                nj = sum(node.visits)
                if nj >= min_v:
                    elig.append((j, nj))
                    s_sum += nj
            if not elig or s_sum == 0:
                continue
            eligible[t_idx] = len(elig)
            rng, rnd = _splitmix64(rng)
            u = float(rnd >> 11) * inv_2_53
            target = u * float(s_sum)
            acc = 0.0
            chosen = elig[-1]
            for j, nj in elig:
                acc += float(nj)
                if acc > target:
                    chosen = (j, nj)
                    break
            j_star, nj_star = chosen
            selected[t_idx] = j_star
            node = tree.nodes[j_star]
            c_visit_eff = tree.c_visit * (float(nj_star) / float(n_root)) if use_prop else tree.c_visit
            _, pi_imp, _ = _compute_v_mix_and_completed(
                node, c_visit_eff, tree.c_scale, tree.use_proof_bounds
            )
            tokens[t_idx] = self.game.encode_tokens(node.state).astype(np.uint8)
            masks[t_idx] = self.game.legal_mask(node.state).astype(bool)
            for a, p in zip(node.acts, pi_imp):
                pis[t_idx, a] = float(p)
            weights[t_idx] = float(s_sum) / float(n_root)
            visits[t_idx] = int(nj_star)

        return {
            "tokens": tokens,
            "masks": masks,
            "pis": pis,
            "weights": weights,
            "visits": visits,
            "eligible": eligible, "node": selected,
        }


@torch.no_grad()
def python_gumbel_search_batch(
    game: Game,
    roots: list,
    model,
    device: torch.device,
    *,
    forward_fn,
    n_evals_per_root: int = 16,
    max_considered_actions: int = 16,
    tau_model: float = 1.0,
    c_visit: float = 50.0,
    c_scale: float = 1.0,
    add_gumbel: bool = True,
    use_proof_bounds: bool = False,
    use_dag: bool = False,
    return_stats: bool = False,
    seed: int = 17,
    amp_dtype: torch.dtype | None = None,
    out_kl_surprise: list[float] | None = None,
    out_intra: dict | None = None,
    intra_min_visits: int = 1,
    intra_scale_mode: str = "root",
    intra_seed: int | None = None,
    out_trees: list | None = None,
    out_stats: dict | None = None,
    out_draw_probs: list[float] | None = None,
    precomputed_root_out: dict[str, torch.Tensor] | None = None,
):
    if not roots:
        return ([], [], [], [], [], 0, 0) if return_stats else ([], [], [], 0)
    was_training = model.training
    model.eval()
    try:
        n_trees = len(roots)
        root_n_iters = getattr(model, "adaptive_loop_root_iters", None)
        leaf_n_iters = getattr(model, "adaptive_loop_leaf_iters", None)
        if precomputed_root_out is not None:
            out = precomputed_root_out
        else:
            tok_t = torch.from_numpy(np.stack([game.encode_tokens(s) for s in roots], axis=0)).to(device)
            msk_t = torch.from_numpy(np.stack([game.legal_mask(s) for s in roots], axis=0)).to(device)
            out = forward_fn(model, tok_t, msk_t, tau=tau_model, amp_dtype=amp_dtype, n_iters=root_n_iters)
        observe(game, roots, out, tau_model, amp_dtype)
        root_nn_rows = int(n_trees)
        leaf_nn_rows = 0
        nn_rows = int(n_trees)
        prior_log_pi_np = out["log_pi"].float().cpu().numpy()
        v_root_np = out["v"].float().cpu().numpy()
        if out_draw_probs is not None:
            if "v_logits" in out and int(out["v_logits"].shape[-1]) >= 2:
                out_draw_probs.extend(torch.softmax(out["v_logits"].float(), dim=-1)[:, 1].cpu().tolist())
            else:
                out_draw_probs.extend([0.0] * n_trees)

        forest = PythonGumbelForest(
            game,
            roots,
            prior_log_pi_np,
            v_root_np,
            n_evals_per_root=n_evals_per_root,
            max_considered_actions=max_considered_actions,
            c_visit=c_visit,
            c_scale=c_scale,
            add_gumbel=add_gumbel,
            use_proof_bounds=use_proof_bounds,
            use_dag=use_dag,
            seed=seed,
        )

        while True:
            nxt = forest.next_pending_batch()
            if nxt is None:
                break
            p_tok_np, p_msk_np = nxt
            leaf_nn_rows += int(p_tok_np.shape[0])
            nn_rows += int(p_tok_np.shape[0])
            p_tok = torch.from_numpy(p_tok_np).to(device)
            p_msk = torch.from_numpy(p_msk_np).to(device)
            p_out = forward_fn(model, p_tok, p_msk, tau=tau_model, amp_dtype=amp_dtype, n_iters=leaf_n_iters)
            forest.apply_evals(p_out["log_pi"].float().cpu().numpy(), p_out["v"].float().cpu().numpy())

        def _record_kl(pi_mat: np.ndarray) -> None:
            if out_kl_surprise is None:
                return
            p = np.clip(pi_mat, 0.0, 1.0)
            pos = p > 1e-8
            safe_p = np.where(pos, p, 1.0)
            safe_lp = np.where(np.isfinite(prior_log_pi_np), prior_log_pi_np, -30.0)
            kl = np.sum(np.where(pos, p * (np.log(safe_p) - safe_lp), 0.0), axis=-1)
            kl = np.clip(np.where(np.isfinite(kl), kl, 0.0), 0.0, 5.0)
            out_kl_surprise.extend(float(x) for x in kl)

        if out_trees is not None:
            for tree in forest.trees:
                edges = [(p, node.acts[k], c, node.visits[k]) for p, node in enumerate(tree.nodes)
                         for k, c in enumerate(node.children) if c is not None]
                root = tree.nodes[0]
                root_q = []
                for k, n in enumerate(root.visits):
                    if n:
                        q = root.q_sum[k] / n
                        root_q.append(max(root.l_child[k], min(root.u_child[k], q)) if use_proof_bounds else q)
                out_trees.append((edges, root_q))
        best_acts, pi_arr, v_mix, log_works, total_evals, dag_hits = forest.finish_with_stats()
        if out_stats is not None:
            out_stats["nn_rows"] = int(out_stats.get("nn_rows", 0)) + int(nn_rows)
            out_stats["root_nn_rows"] = int(out_stats.get("root_nn_rows", 0)) + int(root_nn_rows)
            out_stats["leaf_nn_rows"] = int(out_stats.get("leaf_nn_rows", 0)) + int(leaf_nn_rows)
            out_stats["total_evals"] = int(out_stats.get("total_evals", 0)) + int(total_evals)

        if return_stats:
            if out_intra is not None:
                intra_res = forest.extract_intra_tree_samples(
                    min_visits=max(1, int(intra_min_visits)),
                    seed=int(intra_seed) if intra_seed is not None else (int(seed) ^ 0x9E3779B9),
                    scale_mode=str(intra_scale_mode),
                )
                out_intra.update(intra_res)
            _record_kl(pi_arr)
            v_raw = [float(x) for x in v_root_np.tolist()]
            return best_acts, [pi_arr[i] for i in range(n_trees)], v_mix, v_raw, log_works, total_evals, dag_hits

        _record_kl(pi_arr)
        return best_acts, [pi_arr[i] for i in range(n_trees)], v_mix, total_evals
    finally:
        model.train(was_training)
