"""PGRM Layer 3: Proof-Graph Transformer for learned tree expansion and tree-attention backup."""
from __future__ import annotations

from dataclasses import dataclass, field
import math
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from minimax_flow.conservation import Trajectory
from minimax_flow.games import Game


def compute_tree_relations(parents: list[int], depths: list[int]) -> torch.Tensor:
    """Compute (m, m) discrete tree relation bucket IDs in 0..13 (7 structural x 2 turn parity)."""
    m = len(parents)
    ancestors: list[set[int]] = []
    for i in range(m):
        anc: set[int] = set()
        p = parents[i]
        while p >= 0:
            anc.add(p)
            p = parents[p]
        ancestors.append(anc)

    mat = [[0] * m for _ in range(m)]
    for i in range(m):
        di = depths[i]
        pi = parents[i]
        for j in range(m):
            if i == j:
                base = 0
            elif parents[j] == i:
                base = 1
            elif pi == j:
                base = 2
            elif i in ancestors[j]:
                base = 3
            elif j in ancestors[i]:
                base = 4
            elif pi >= 0 and pi == parents[j]:
                base = 5
            else:
                base = 6
            parity_off = 7 if ((di % 2) != (depths[j] % 2)) else 0
            mat[i][j] = base + parity_off
    return torch.tensor(mat, dtype=torch.long)


class TreeRelAttention(nn.Module):
    def __init__(self, d_model: int, n_heads: int, num_relations: int = 14) -> None:
        super().__init__()
        assert d_model % n_heads == 0
        self.d_model = d_model
        self.n_heads = n_heads
        self.d_head = d_model // n_heads
        self.qkv = nn.Linear(d_model, 3 * d_model)
        self.proj = nn.Linear(d_model, d_model)
        self.rel_bias = nn.Embedding(num_relations, n_heads)
        nn.init.zeros_(self.rel_bias.weight)

    def forward(self, x: torch.Tensor, rel_idx: torch.Tensor) -> torch.Tensor:
        # x: (M, D), rel_idx: (M, M)
        m = x.shape[0]
        qkv = self.qkv(x).view(m, 3, self.n_heads, self.d_head)
        q, k, v = qkv.unbind(dim=1)
        q = q.transpose(0, 1)  # (H, M, D_h)
        k = k.transpose(0, 1)
        v = v.transpose(0, 1)
        bias = self.rel_bias(rel_idx).permute(2, 0, 1)  # (H, M, M)
        logits = (q @ k.transpose(-2, -1)) / math.sqrt(self.d_head) + bias
        attn = F.softmax(logits, dim=-1)
        out = (attn @ v).transpose(0, 1).contiguous().view(m, self.d_model)
        return self.proj(out)


class TreeTransformerBlock(nn.Module):
    def __init__(self, d_model: int, n_heads: int, num_relations: int = 14, ffn_mult: int = 2) -> None:
        super().__init__()
        self.norm1 = nn.LayerNorm(d_model)
        self.attn = TreeRelAttention(d_model, n_heads, num_relations)
        self.norm2 = nn.LayerNorm(d_model)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, d_model * ffn_mult),
            nn.GELU(),
            nn.Linear(d_model * ffn_mult, d_model),
        )

    def forward(self, x: torch.Tensor, rel_idx: torch.Tensor) -> torch.Tensor:
        x = x + self.attn(self.norm1(x), rel_idx)
        x = x + self.ffn(self.norm2(x))
        return x


@dataclass
class ProofNode:
    state: tuple[int, int]
    parent: int
    parent_action: int
    root_branch_idx: int
    depth: int
    is_terminal: bool
    term_val: float
    h_cls: torch.Tensor | None
    v_prior: float
    legal_acts: tuple[int, ...]
    u_prior_acts: np.ndarray
    pi_prior_acts: np.ndarray
    children: dict[int, int] = field(default_factory=dict)


@dataclass
class ProofGraph:
    nodes: list[ProofNode]
    root_u0_full: torch.Tensor
    root_legal_mask: torch.Tensor
    evals_used: int


class ProofGraphNet(nn.Module):
    """Tree-attention proof-graph operator sitting above a frozen or trained BoardTransformer."""

    def __init__(self, d_model: int = 64, n_heads: int = 4, tree_layers: int = 2) -> None:
        super().__init__()
        self.d_model = d_model
        self.n_heads = n_heads
        self.tree_layers = tree_layers

        self.term_embed = nn.Sequential(
            nn.Linear(2, d_model),
            nn.GELU(),
            nn.Linear(d_model, d_model),
        )
        self.meta_proj = nn.Linear(4, d_model)
        nn.init.zeros_(self.meta_proj.bias)

        self.tree_blocks = nn.ModuleList(
            [TreeTransformerBlock(d_model, n_heads, 14) for _ in range(tree_layers)]
        )
        self.tree_norm = nn.LayerNorm(d_model)

        self.expand_head = nn.Sequential(
            nn.Linear(2 * d_model + 6, d_model),
            nn.GELU(),
            nn.Linear(d_model, 1),
        )
        self.pool_score = nn.Linear(d_model, 1)
        self.delta_v_head = nn.Sequential(
            nn.Linear(d_model, d_model),
            nn.GELU(),
            nn.Linear(d_model, 1),
        )
        self.delta_u_head = nn.Sequential(
            nn.Linear(2 * d_model + 5, d_model),
            nn.GELU(),
            nn.Linear(d_model, 1),
        )
        # Strict zero-init on delta readout heads so M=1 / initial tree readout equals base net
        nn.init.zeros_(self.delta_v_head[2].weight)
        nn.init.zeros_(self.delta_v_head[2].bias)
        nn.init.zeros_(self.delta_u_head[2].weight)
        nn.init.zeros_(self.delta_u_head[2].bias)

    def encode_nodes(self, nodes: list[ProofNode], device: torch.device) -> torch.Tensor:
        parents = [n.parent for n in nodes]
        depths = [n.depth for n in nodes]
        rel_idx = compute_tree_relations(parents, depths).to(device)

        term_inputs = []
        term_positions = []
        base_vecs: list[torch.Tensor | None] = [None] * len(nodes)
        meta_rows = []
        for idx, n in enumerate(nodes):
            parity_sign = 1.0 if (n.depth % 2 == 0) else -1.0
            val_scalar = n.term_val if n.is_terminal else n.v_prior
            meta_rows.append([parity_sign, 1.0 if n.is_terminal else 0.0, val_scalar, min(n.depth, 32) / 8.0])
            if n.is_terminal:
                term_positions.append(idx)
                term_inputs.append([n.term_val, parity_sign])
            else:
                assert n.h_cls is not None
                base_vecs[idx] = n.h_cls.to(device)

        if term_positions:
            t_in = torch.tensor(term_inputs, dtype=torch.float32, device=device)
            t_emb = self.term_embed(t_in)
            for row_k, pos in enumerate(term_positions):
                base_vecs[pos] = t_emb[row_k]

        x = torch.stack([v for v in base_vecs if v is not None], dim=0)
        meta_t = torch.tensor(meta_rows, dtype=torch.float32, device=device)
        x = x + self.meta_proj(meta_t)
        for blk in self.tree_blocks:
            x = blk(x, rel_idx)
        return self.tree_norm(x)

    def score_frontier(
        self,
        c_nodes: torch.Tensor,
        nodes: list[ProofNode],
        candidates: list[tuple[int, int, int]],
    ) -> torch.Tensor:
        # candidates: list of (node_idx, action_id, act_local_idx)
        device = c_nodes.device
        c_root = c_nodes[0]
        p_vecs = []
        r_vecs = []
        feats = []
        for node_idx, act, k_idx in candidates:
            nd = nodes[node_idx]
            u_arr = nd.u_prior_acts
            a_rel = max(-5.0, min(0.0, float(u_arr[k_idx] - np.max(u_arr))))
            pi_k = float(nd.pi_prior_acts[k_idx])
            parity_sign = 1.0 if (nd.depth % 2 == 0) else -1.0
            p_vecs.append(c_nodes[node_idx])
            r_vecs.append(c_root)
            feats.append([
                a_rel,
                pi_k,
                parity_sign,
                min(nd.depth, 32) / 8.0,
                1.0 if node_idx == 0 else 0.0,
                math.log1p(len(nd.children)) / 4.0,
            ])
        p_t = torch.stack(p_vecs, dim=0)
        r_t = torch.stack(r_vecs, dim=0)
        f_t = torch.tensor(feats, dtype=torch.float32, device=device)
        return self.expand_head(torch.cat([p_t, r_t, f_t], dim=-1)).squeeze(-1)

    def readout_root(
        self,
        graph: ProofGraph,
        c_nodes: torch.Tensor,
        *,
        tau: float = 0.05,
    ) -> dict[str, torch.Tensor]:
        device = c_nodes.device
        root = graph.nodes[0]
        u_full = graph.root_u0_full.to(device).clone()
        root_mask = graph.root_legal_mask.to(device)
        v = torch.tensor(root.v_prior, dtype=torch.float32, device=device)

        if len(graph.nodes) > 1:
            c_root = c_nodes[0]
            v = v + self.delta_v_head(c_root).squeeze(-1)

            n_branches = len(root.legal_acts)
            by_branch: list[list[int]] = [[] for _ in range(n_branches)]
            for idx in range(1, len(graph.nodes)):
                b_idx = graph.nodes[idx].root_branch_idx
                if 0 <= b_idx < n_branches:
                    by_branch[b_idx].append(idx)

            u_max = float(np.max(root.u_prior_acts))
            denom = math.log1p(max(1, len(graph.nodes)))
            pooled_list = []
            feats_list = []
            for k, act in enumerate(root.legal_acts):
                sub = by_branch[k]
                a_prior_k = max(-5.0, min(0.0, float(root.u_prior_acts[k] - u_max)))
                if sub:
                    sub_c = c_nodes[sub]
                    w = torch.softmax(self.pool_score(sub_c).squeeze(-1), dim=0)
                    pooled = (w.unsqueeze(-1) * sub_c).sum(dim=0)
                    dc = graph.nodes[root.children[act]]
                    dc_term = 1.0 if dc.is_terminal else 0.0
                    dc_val = -dc.term_val if dc.is_terminal else -dc.v_prior
                    feats_list.append([1.0, math.log1p(len(sub)) / denom, dc_term, dc_val, a_prior_k])
                else:
                    pooled = torch.zeros_like(c_root)
                    feats_list.append([0.0, 0.0, 0.0, 0.0, a_prior_k])
                pooled_list.append(pooled)

            du_in = torch.cat([
                c_root.unsqueeze(0).expand(n_branches, -1),
                torch.stack(pooled_list, dim=0),
                torch.tensor(feats_list, dtype=torch.float32, device=device),
            ], dim=-1)
            du = self.delta_u_head(du_in).squeeze(-1)
            act_t = torch.tensor(list(root.legal_acts), dtype=torch.long, device=device)
            u_full[act_t] = u_full[act_t] + du

        u_masked = u_full.masked_fill(~root_mask, -1e9)
        lse = tau * torch.logsumexp(u_masked / tau, dim=-1)
        A = (u_masked - lse).masked_fill(~root_mask, -1e9)
        Q = (v + A).masked_fill(~root_mask, -1e9)
        log_pi = (A / tau).masked_fill(~root_mask, -1e9)
        pi = torch.softmax(u_masked / tau, dim=-1)
        return {"v": v, "A": A, "Q": Q, "log_pi": log_pi, "pi": pi, "u": u_masked}


def collect_frontier_candidates(
    nodes: list[ProofNode],
    *,
    max_branch_frontier: int = 6,
) -> list[tuple[int, int, int]]:
    """Collect up to `max_branch_frontier` highest-prior unexpanded legal actions per internal node."""
    cands: list[tuple[int, int, int]] = []
    for node_idx, nd in enumerate(nodes):
        if nd.is_terminal:
            continue
        unexp = [k for k, a in enumerate(nd.legal_acts) if a not in nd.children]
        if not unexp:
            continue
        if len(unexp) > max_branch_frontier:
            unexp.sort(key=lambda k: float(nd.u_prior_acts[k]), reverse=True)
            unexp = unexp[:max_branch_frontier]
        for k in unexp:
            cands.append((node_idx, int(nd.legal_acts[k]), k))
    return cands


def exact_graph_backup(
    nodes: list[ProofNode],
    *,
    tau: float = 0.05,
) -> tuple[float, dict[int, float], dict[int, float]]:
    """Bottom-up soft-minimax backup over current expanded nodes.

    Returns (root_backed_v, root_action_backed_q, expanded_node_impact_score).
    """
    m = len(nodes)
    backed_v = [0.0] * m
    root_q: dict[int, float] = {}
    impacts: dict[int, float] = {}

    for idx in range(m - 1, -1, -1):
        nd = nodes[idx]
        if nd.is_terminal:
            backed_v[idx] = float(nd.term_val)
            continue
        u_arr = nd.u_prior_acts
        lse_u = float(np.max(u_arr) + tau * np.log(np.sum(np.exp((u_arr - np.max(u_arr)) / tau))))
        qs = np.empty(len(nd.legal_acts), dtype=np.float64)
        for k, act in enumerate(nd.legal_acts):
            prior_q = float(nd.v_prior + (u_arr[k] - lse_u))
            c_idx = nd.children.get(act)
            if c_idx is not None:
                backed_q = -backed_v[c_idx]
                qs[k] = backed_q
                impacts[c_idx] = abs(backed_q - prior_q) + (0.25 if nodes[c_idx].is_terminal else 0.0)
            else:
                qs[k] = prior_q
        m_q = float(np.max(qs))
        backed_v[idx] = m_q + tau * float(np.log(np.sum(np.exp((qs - m_q) / tau))))
        if idx == 0:
            for k, act in enumerate(nd.legal_acts):
                root_q[int(act)] = float(qs[k])

    return float(backed_v[0]), root_q, impacts


def _make_nonterm_node(
    game: Game,
    state: tuple[int, int],
    *,
    parent: int,
    parent_action: int,
    root_branch_idx: int,
    depth: int,
    h_cls: torch.Tensor,
    v_prior: float,
    u_vec: np.ndarray,
    pi_vec: np.ndarray,
) -> ProofNode:
    acts = game.legal_actions(state)
    return ProofNode(
        state=state,
        parent=parent,
        parent_action=parent_action,
        root_branch_idx=root_branch_idx,
        depth=depth,
        is_terminal=False,
        term_val=0.0,
        h_cls=h_cls,
        v_prior=float(v_prior),
        legal_acts=acts,
        u_prior_acts=u_vec[list(acts)].astype(np.float32),
        pi_prior_acts=pi_vec[list(acts)].astype(np.float32),
    )


def _make_term_node(
    state: tuple[int, int],
    term_val: float,
    *,
    parent: int,
    parent_action: int,
    root_branch_idx: int,
    depth: int,
) -> ProofNode:
    return ProofNode(
        state=state,
        parent=parent,
        parent_action=parent_action,
        root_branch_idx=root_branch_idx,
        depth=depth,
        is_terminal=True,
        term_val=float(term_val),
        h_cls=None,
        v_prior=float(term_val),
        legal_acts=(),
        u_prior_acts=np.empty(0, dtype=np.float32),
        pi_prior_acts=np.empty(0, dtype=np.float32),
    )


@torch.no_grad()
def grow_proof_graph(
    game: Game,
    base_model: torch.nn.Module,
    pg_net: ProofGraphNet,
    root_state: tuple[int, int],
    device: torch.device,
    *,
    budget_evals: int = 16,
    tau: float = 0.05,
    expand_temp: float = 0.0,
    max_branch_frontier: int = 6,
    rng: np.random.Generator | None = None,
) -> tuple[ProofGraph, dict[str, torch.Tensor], int]:
    """Grow a ProofGraph from `root_state` using at most `budget_evals` base-model forward passes."""
    if budget_evals < 1:
        raise ValueError("budget_evals must be >= 1")
    was_base = base_model.training
    was_pg = pg_net.training
    base_model.eval()
    pg_net.eval()
    try:
        tok = torch.from_numpy(game.encode_tokens(root_state)).unsqueeze(0).to(device)
        msk = torch.from_numpy(game.legal_mask(root_state)).unsqueeze(0).to(device)
        out0 = base_model(tok, msk, tau=tau)
        used = 1
        root = _make_nonterm_node(
            game, root_state, parent=-1, parent_action=-1, root_branch_idx=-1, depth=0,
            h_cls=out0["h_cls"][0].detach(), v_prior=float(out0["v"][0].item()),
            u_vec=out0["u"][0].cpu().numpy(), pi_vec=out0["pi"][0].cpu().numpy(),
        )
        nodes: list[ProofNode] = [root]
        root_u0_full = out0["u"][0].detach()
        root_mask = msk[0].detach()

        max_loops = max(budget_evals * 2, len(root.legal_acts) + 4)
        for _ in range(max_loops):
            if used >= budget_evals:
                break
            cands = collect_frontier_candidates(nodes, max_branch_frontier=max_branch_frontier)
            if not cands:
                break
            c_nodes = pg_net.encode_nodes(nodes, device)
            scores = pg_net.score_frontier(c_nodes, nodes, cands)
            if expand_temp > 1e-4 and rng is not None and len(cands) > 1:
                probs = torch.softmax(scores / expand_temp, dim=0).cpu().numpy()
                pick_idx = int(rng.choice(len(cands), p=probs))
            else:
                pick_idx = int(torch.argmax(scores).item())

            p_idx, act, _ = cands[pick_idx]
            p_node = nodes[p_idx]
            nxt = game.step(p_node.state, act)
            branch_idx = p_node.legal_acts.index(act) if p_idx == 0 else p_node.root_branch_idx
            new_idx = len(nodes)
            p_node.children[act] = new_idx

            term = game.terminal_value(nxt)
            if term is not None:
                nodes.append(_make_term_node(
                    nxt, float(term), parent=p_idx, parent_action=act,
                    root_branch_idx=branch_idx, depth=p_node.depth + 1,
                ))
            else:
                n_tok = torch.from_numpy(game.encode_tokens(nxt)).unsqueeze(0).to(device)
                n_msk = torch.from_numpy(game.legal_mask(nxt)).unsqueeze(0).to(device)
                n_out = base_model(n_tok, n_msk, tau=tau)
                used += 1
                nodes.append(_make_nonterm_node(
                    game, nxt, parent=p_idx, parent_action=act,
                    root_branch_idx=branch_idx, depth=p_node.depth + 1,
                    h_cls=n_out["h_cls"][0].detach(), v_prior=float(n_out["v"][0].item()),
                    u_vec=n_out["u"][0].cpu().numpy(), pi_vec=n_out["pi"][0].cpu().numpy(),
                ))

        assert used <= budget_evals
        graph = ProofGraph(nodes=nodes, root_u0_full=root_u0_full, root_legal_mask=root_mask, evals_used=used)
        c_final = pg_net.encode_nodes(nodes, device)
        readout = pg_net.readout_root(graph, c_final, tau=tau)
        return graph, readout, used
    finally:
        base_model.train(was_base)
        pg_net.train(was_pg)


class ProofGraphAgent:
    """Drop-in arena agent evaluating moves with `ProofGraphNet` up to `budget_evals` (M=1,8,16)."""

    def __init__(
        self,
        game: Game,
        base_model: torch.nn.Module,
        pg_net: ProofGraphNet,
        device: torch.device,
        *,
        budget_evals: int = 16,
        tau: float = 0.025,
        use_exact_backup: bool = False,
    ) -> None:
        self.game = game
        self.base_model = base_model
        self.pg_net = pg_net
        self.device = device
        self.budget_evals = budget_evals
        self.tau = tau
        self.use_exact_backup = use_exact_backup
        self._cache: dict[tuple[int, int], int] = {}

    @torch.no_grad()
    def select_action(self, state: tuple[int, int]) -> int:
        cached = self._cache.get(state)
        if cached is not None:
            return cached
        acts = self.game.legal_actions(state)
        if len(acts) == 1:
            act = int(acts[0])
            self._cache[state] = act
            return act
        graph, readout, _ = grow_proof_graph(
            self.game, self.base_model, self.pg_net, state, self.device,
            budget_evals=self.budget_evals, tau=self.tau, expand_temp=0.0,
        )
        if self.use_exact_backup:
            _, root_q, _ = exact_graph_backup(graph.nodes, tau=self.tau)
            act = max(acts, key=lambda a: root_q[int(a)])
        else:
            act = int(readout["Q"].argmax().item())
        self._cache[state] = int(act)
        return int(act)


def _sample_trajectory_roots(
    game: Game,
    trajectories: list[Trajectory],
    adv_win_trajectories: list[Trajectory],
    batch_size: int,
    rng: np.random.Generator,
) -> list[tuple[tuple[int, int], int, float, set[tuple[tuple[int, int], int]]]]:
    """Reconstruct root states (s_t, action_taken, parity_z_t, suffix_refutation_edges)."""
    out = []
    for _ in range(batch_size):
        use_adv = bool(adv_win_trajectories) and (rng.random() < 0.5)
        pool = adv_win_trajectories if use_adv else trajectories
        tr = pool[int(rng.integers(0, len(pool)))]
        length = len(tr.actions)
        if use_adv and length >= 3:
            # Prefer midgame/critical turning points on adversarial wins
            t = int(rng.integers(0, max(1, length - 1)))
        else:
            t = int(rng.integers(0, length))

        s = game.initial_state()
        states_path = [s]
        for k in range(length):
            s = game.step(s, int(tr.actions[k]))
            states_path.append(s)

        rem = length - t
        z_t = float(tr.terminal_val) if (rem % 2 == 0) else -float(tr.terminal_val)
        suffix_edges = {(states_path[k], int(tr.actions[k])) for k in range(t, length)}
        out.append((states_path[t], int(tr.actions[t]), z_t, suffix_edges))
    return out


def _copy_nodes_shallow(nodes: list[ProofNode]) -> list[ProofNode]:
    return [
        ProofNode(
            state=n.state,
            parent=n.parent,
            parent_action=n.parent_action,
            root_branch_idx=n.root_branch_idx,
            depth=n.depth,
            is_terminal=n.is_terminal,
            term_val=n.term_val,
            h_cls=n.h_cls,
            v_prior=n.v_prior,
            legal_acts=n.legal_acts,
            u_prior_acts=n.u_prior_acts,
            pi_prior_acts=n.pi_prior_acts,
            children=dict(n.children),
        )
        for n in nodes
    ]


def train_proof_graph(
    game: Game,
    base_model: torch.nn.Module,
    pg_net: ProofGraphNet,
    trajectories: list[Trajectory],
    adv_win_trajectories: list[Trajectory],
    device: torch.device,
    *,
    steps: int = 600,
    batch_graphs: int = 16,
    max_budget: int = 16,
    lr: float = 1.5e-3,
    tau: float = 0.05,
    seed: int = 17,
) -> dict[str, float]:
    """Train ProofGraphNet above a frozen base_model using batched rollout growth & self-supervised hindsight."""
    if not trajectories:
        raise ValueError("trajectories must be non-empty")

    was_base = base_model.training
    base_model.eval()
    base_req_grad = [p.requires_grad for p in base_model.parameters()]
    for p in base_model.parameters():
        p.requires_grad_(False)

    rng = np.random.default_rng(seed)
    opt = torch.optim.AdamW(pg_net.parameters(), lr=lr, weight_decay=1e-4)
    budget_choices = sorted({4, min(8, max_budget), max_budget})

    last_loss = 0.0
    last_expand = 0.0
    try:
        for step_i in range(steps):
            m_budget = int(budget_choices[int(rng.integers(0, len(budget_choices)))])
            samples = _sample_trajectory_roots(game, trajectories, adv_win_trajectories, batch_graphs, rng)
            root_states = [s[0] for s in samples]

            # 1. Batched root forward pass on base_model
            with torch.no_grad():
                pg_net.eval()
                r_tok = torch.from_numpy(np.stack([game.encode_tokens(st) for st in root_states], axis=0)).to(device)
                r_msk = torch.from_numpy(np.stack([game.legal_mask(st) for st in root_states], axis=0)).to(device)
                r_out = base_model(r_tok, r_msk, tau=tau)
                r_u_np = r_out["u"].cpu().numpy()
                r_pi_np = r_out["pi"].cpu().numpy()
                r_v_np = r_out["v"].cpu().numpy()
                r_h = r_out["h_cls"].detach()

                graphs: list[ProofGraph] = []
                snap_steps = [int(rng.integers(0, max(1, m_budget - 1))) for _ in range(batch_graphs)]
                snapshots: list[tuple[list[ProofNode], list[tuple[int, int, int]]] | None] = [None] * batch_graphs

                for b in range(batch_graphs):
                    nd0 = _make_nonterm_node(
                        game, root_states[b], parent=-1, parent_action=-1, root_branch_idx=-1, depth=0,
                        h_cls=r_h[b], v_prior=float(r_v_np[b]), u_vec=r_u_np[b], pi_vec=r_pi_np[b],
                    )
                    graphs.append(ProofGraph(
                        nodes=[nd0], root_u0_full=r_out["u"][b].detach(), root_legal_mask=r_msk[b].detach(), evals_used=1,
                    ))

                # 2. Lockstep batched growth across all graphs in batch
                for wave in range(max(1, m_budget * 2)):
                    active_cands: list[tuple[int, int, int, int]] = []  # (b, p_idx, act, new_idx)
                    pending_eval: list[tuple[int, int, tuple[int, int]]] = []  # (b, node_idx, state)
                    any_under = False
                    for b in range(batch_graphs):
                        g = graphs[b]
                        if g.evals_used >= m_budget:
                            continue
                        cands = collect_frontier_candidates(g.nodes, max_branch_frontier=6)
                        if not cands:
                            continue
                        any_under = True
                        if snapshots[b] is None and wave == snap_steps[b]:
                            snapshots[b] = (_copy_nodes_shallow(g.nodes), list(cands))
                        c_nodes = pg_net.encode_nodes(g.nodes, device)
                        sc = pg_net.score_frontier(c_nodes, g.nodes, cands)
                        if len(cands) > 1:
                            probs = torch.softmax(sc / 0.35, dim=0).cpu().numpy()
                            pick_idx = int(rng.choice(len(cands), p=probs))
                        else:
                            pick_idx = 0
                        p_idx, act, _ = cands[pick_idx]
                        p_node = g.nodes[p_idx]
                        nxt = game.step(p_node.state, act)
                        br_idx = p_node.legal_acts.index(act) if p_idx == 0 else p_node.root_branch_idx
                        new_idx = len(g.nodes)
                        p_node.children[act] = new_idx
                        term = game.terminal_value(nxt)
                        if term is not None:
                            g.nodes.append(_make_term_node(
                                nxt, float(term), parent=p_idx, parent_action=act,
                                root_branch_idx=br_idx, depth=p_node.depth + 1,
                            ))
                        else:
                            # Placeholder non-term node filled once batched forward completes
                            g.nodes.append(ProofNode(
                                state=nxt, parent=p_idx, parent_action=act, root_branch_idx=br_idx,
                                depth=p_node.depth + 1, is_terminal=False, term_val=0.0,
                                h_cls=None, v_prior=0.0, legal_acts=game.legal_actions(nxt),
                                u_prior_acts=np.empty(0), pi_prior_acts=np.empty(0),
                            ))
                            g.evals_used += 1
                            pending_eval.append((b, new_idx, nxt))

                    if pending_eval:
                        p_states = [item[2] for item in pending_eval]
                        p_tok = torch.from_numpy(np.stack([game.encode_tokens(st) for st in p_states], axis=0)).to(device)
                        p_msk = torch.from_numpy(np.stack([game.legal_mask(st) for st in p_states], axis=0)).to(device)
                        p_out = base_model(p_tok, p_msk, tau=tau)
                        p_u = p_out["u"].cpu().numpy()
                        p_pi = p_out["pi"].cpu().numpy()
                        p_v = p_out["v"].cpu().numpy()
                        p_h = p_out["h_cls"].detach()
                        for row_k, (b, node_idx, _) in enumerate(pending_eval):
                            nd = graphs[b].nodes[node_idx]
                            acts = nd.legal_acts
                            nd.h_cls = p_h[row_k]
                            nd.v_prior = float(p_v[row_k])
                            nd.u_prior_acts = p_u[row_k, list(acts)].astype(np.float32)
                            nd.pi_prior_acts = p_pi[row_k, list(acts)].astype(np.float32)

                    if not any_under:
                        break

            # 3. Gradient step on ProofGraphNet
            pg_net.train()
            opt.zero_grad(set_to_none=True)
            v_losses = []
            q_losses = []
            pi_losses = []
            exp_losses = []

            for b in range(batch_graphs):
                g = graphs[b]
                if len(g.nodes) <= 1:
                    continue
                _, a_traj, z_root, suffix_edges = samples[b]
                v_tree, q_tree_dict, impacts = exact_graph_backup(g.nodes, tau=tau)

                c_nodes = pg_net.encode_nodes(g.nodes, device)
                ro = pg_net.readout_root(g, c_nodes, tau=tau)

                v_tgt = torch.tensor(0.75 * v_tree + 0.25 * z_root, dtype=torch.float32, device=device)
                v_losses.append(F.huber_loss(ro["v"], v_tgt, delta=0.5))

                root_acts = g.nodes[0].legal_acts
                act_t = torch.tensor(list(root_acts), dtype=torch.long, device=device)
                q_pred = ro["Q"][act_t]
                q_tgts = []
                for act in root_acts:
                    qt = q_tree_dict[int(act)]
                    if int(act) == a_traj:
                        qt = 0.65 * qt + 0.35 * z_root
                    q_tgts.append(qt)
                q_tgt_t = torch.tensor(q_tgts, dtype=torch.float32, device=device)
                q_losses.append(F.huber_loss(q_pred, q_tgt_t, delta=0.5))

                pi_tgt = torch.softmax(q_tgt_t / max(tau, 0.05), dim=0)
                pi_losses.append(-(pi_tgt * ro["log_pi"][act_t]).sum())

                # Hindsight expansion target on intermediate snapshot (train only on genuine surprises/refutations)
                snap = snapshots[b]
                if snap is not None and len(snap[1]) > 1:
                    snap_nodes, snap_cands = snap
                    raw_imp = []
                    obs_vals = []
                    for n_idx, act, _ in snap_cands:
                        par_nd = g.nodes[n_idx]
                        c_idx = par_nd.children.get(act)
                        sc = impacts.get(c_idx, 0.0) if c_idx is not None else 0.0
                        if (par_nd.state, int(act)) in suffix_edges:
                            sc += 0.5
                        if c_idx is not None or (par_nd.state, int(act)) in suffix_edges:
                            obs_vals.append(sc)
                        raw_imp.append(sc if (c_idx is not None or (par_nd.state, int(act)) in suffix_edges) else None)
                    if obs_vals and max(obs_vals) >= 0.15:
                        baseline_imp = float(np.mean(obs_vals))
                        filled_imp = [baseline_imp if v is None else v for v in raw_imp]
                        c_snap = pg_net.encode_nodes(snap_nodes, device)
                        f_logits = pg_net.score_frontier(c_snap, snap_nodes, snap_cands)
                        imp_t = torch.tensor(filled_imp, dtype=torch.float32, device=device)
                        p_snap = torch.softmax(imp_t / 0.25, dim=0)
                        exp_losses.append(-(p_snap * F.log_softmax(f_logits, dim=0)).sum())

            if not q_losses:
                continue
            loss_v = torch.stack(v_losses).mean()
            loss_q = torch.stack(q_losses).mean()
            loss_pi = torch.stack(pi_losses).mean()
            loss_exp = torch.stack(exp_losses).mean() if exp_losses else torch.zeros((), device=device)
            total = loss_q + 0.5 * loss_v + 0.5 * loss_pi + 0.5 * loss_exp
            total.backward()
            torch.nn.utils.clip_grad_norm_(pg_net.parameters(), 1.0)
            opt.step()

            last_loss = float(total.item())
            last_expand = float(loss_exp.item()) if exp_losses else last_expand
            if (step_i + 1) % 200 == 0 or step_i == steps - 1:
                print(f"    [pg_train] step={step_i+1}/{steps} loss={last_loss:.4f} exp_loss={last_expand:.4f}", flush=True)
    finally:
        pg_net.eval()
        for p, rg in zip(base_model.parameters(), base_req_grad):
            p.requires_grad_(rg)
        base_model.train(was_base)

    return {"final_loss": last_loss, "final_expand_loss": last_expand}
