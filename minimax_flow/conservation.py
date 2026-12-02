"""Alternating regret conservation loss (SubTB-lambda) and tree-edge conservation loss."""
from __future__ import annotations

from dataclasses import dataclass
import numpy as np
import torch
import torch.nn.functional as F

from minimax_flow.games import Game


@dataclass
class Trajectory:
    tokens: np.ndarray        # (L, n_cells) int64
    legal_masks: np.ndarray   # (L, n_actions) bool
    actions: np.ndarray       # (L,) int64
    terminal_val: float       # scalar exact rule outcome from final state's turn-to-move
    terminal_tokens_even: np.ndarray | None = None
    terminal_tokens_odd: np.ndarray | None = None
    phi_parity: int | None = None
    phi_outcome: float | None = None


def subtrajectory_conservation_loss(
    v_seq: torch.Tensor,
    a_seq: torch.Tensor,
    terminal_val: float,
    *,
    lam: float = 0.85,
    huber_delta: float = 0.5,
    terminal_boost: float = 1.0,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute exact weighted alternating-regret conservation loss across all O(L^2) sub-trajectories.

    S_k = (-1)^k * V(s_k) - sum_{t=0}^{k-1} (-1)^t * A(s_t, a_t)
    Then |S_i - S_j| == |E(i, j)| for all 0 <= i < j <= L.
    Returns (scalar loss, per-step terminal residual magnitudes of shape (L,)).
    """
    length = v_seq.shape[0]
    device = v_seq.device
    v_term = torch.tensor([terminal_val], dtype=v_seq.dtype, device=device)
    v_full = torch.cat([v_seq, v_term], dim=0)  # (L + 1,)

    signs = torch.where(
        (torch.arange(length + 1, device=device) % 2) == 0,
        torch.ones(length + 1, dtype=v_seq.dtype, device=device),
        -torch.ones(length + 1, dtype=v_seq.dtype, device=device),
    )
    signed_a = signs[:length] * a_seq
    cum_a = torch.cat([torch.zeros(1, dtype=v_seq.dtype, device=device), torch.cumsum(signed_a, dim=0)], dim=0)
    potential = signs * v_full - cum_a  # (L + 1,)

    # Pairwise residuals E[i, j] for i < j
    diff = potential.unsqueeze(1) - potential.unsqueeze(0)  # (L + 1, L + 1)
    idx = torch.arange(length + 1, device=device)
    dist = idx.unsqueeze(0) - idx.unsqueeze(1)  # j - i
    upper = dist > 0

    weights = torch.zeros_like(diff)
    if lam == 1.0:
        weights[upper] = 1.0
    else:
        weights[upper] = lam ** (dist[upper].to(diff.dtype) - 1.0)
    if terminal_boost > 0.0:
        weights[:length, length] = weights[:length, length] + terminal_boost
    weights = weights / weights.sum().clamp(min=1e-12)

    huber = F.huber_loss(diff, torch.zeros_like(diff), reduction="none", delta=huber_delta)
    loss = (weights * huber).sum()
    term_err = diff[:length, length].abs().detach()
    return loss, term_err


def _pack_trajectory_batch(
    trajectories: list[Trajectory],
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, list[int], torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    lengths = [len(t.actions) for t in trajectories]
    tokens = torch.from_numpy(np.concatenate([t.tokens for t in trajectories], axis=0)).to(device)
    masks = torch.from_numpy(np.concatenate([t.legal_masks for t in trajectories], axis=0)).to(device)
    actions = torch.from_numpy(np.concatenate([t.actions for t in trajectories], axis=0)).to(device)
    b_idx_np = np.concatenate([np.full(l, b, dtype=np.int64) for b, l in enumerate(lengths)])
    t_idx_np = np.concatenate([np.arange(l, dtype=np.int64) for l in lengths])
    b_idx = torch.from_numpy(b_idx_np).to(device)
    t_idx = torch.from_numpy(t_idx_np).to(device)
    len_t = torch.tensor(lengths, dtype=torch.long, device=device)
    term_t = torch.tensor([t.terminal_val for t in trajectories], dtype=torch.float32, device=device)
    return tokens, masks, actions, lengths, b_idx, t_idx, len_t, term_t


def batch_subtrajectory_loss(
    model: torch.nn.Module,
    trajectories: list[Trajectory],
    tau: float,
    device: torch.device,
    *,
    lam: float = 0.85,
    huber_delta: float = 0.5,
    terminal_boost: float = 1.0,
    sigma_weight: float = 0.2,
    sigma_mode: str = "terminal",
) -> dict[str, torch.Tensor]:
    """Concatenate variable-length trajectories into one single batched GPU forward pass
    and compute vectorized padded sub-trajectory conservation losses (zero per-trajectory loops).
    """
    if not trajectories:
        zero = torch.zeros((), device=device)
        return {"loss": zero, "cons_loss": zero, "sigma_loss": zero, "mean_err": zero}

    bsz = len(trajectories)
    tokens, masks, actions, lengths, b_idx, t_idx, len_t, term_t = _pack_trajectory_batch(trajectories, device)
    l_max = max(lengths)

    out = model(tokens, masks, tau=tau)
    v_all = out["v"]
    a_all = out["A"].gather(1, actions.unsqueeze(1)).squeeze(1)
    sigma_all = out["sigma"]
    term_t = term_t.to(dtype=v_all.dtype)

    v_pad = torch.zeros((bsz, l_max + 1), dtype=v_all.dtype, device=device)
    a_pad = torch.zeros((bsz, l_max), dtype=a_all.dtype, device=device)
    v_pad[b_idx, t_idx] = v_all
    v_pad[torch.arange(bsz, device=device), len_t] = term_t
    a_pad[b_idx, t_idx] = a_all

    k = torch.arange(l_max + 1, device=device)
    signs = torch.where((k % 2) == 0, torch.ones_like(k, dtype=v_all.dtype), -torch.ones_like(k, dtype=v_all.dtype))
    signed_a = signs[:l_max].unsqueeze(0) * a_pad
    cum_a = torch.cat([torch.zeros((bsz, 1), dtype=a_all.dtype, device=device), torch.cumsum(signed_a, dim=1)], dim=1)
    potential = signs.unsqueeze(0) * v_pad - cum_a  # (B, L_max + 1)

    diff = potential.unsqueeze(2) - potential.unsqueeze(1)  # (B, L_max + 1, L_max + 1)
    i_idx = k.view(1, l_max + 1, 1)
    j_idx = k.view(1, 1, l_max + 1)
    len_col = len_t.view(bsz, 1, 1)
    dist = j_idx - i_idx
    upper = (dist > 0) & (j_idx <= len_col)

    if lam == 1.0:
        base_w = torch.ones_like(dist, dtype=diff.dtype)
    else:
        base_w = lam ** (dist.clamp(min=1).to(diff.dtype) - 1.0)
    raw_w = torch.where(upper, base_w.expand_as(diff), torch.zeros_like(diff))
    if terminal_boost > 0.0:
        is_term_col = (i_idx < len_col) & (j_idx == len_col)
        raw_w = raw_w + is_term_col.to(diff.dtype) * terminal_boost
    weights = raw_w / raw_w.sum(dim=(1, 2), keepdim=True).clamp(min=1e-12)

    huber = F.huber_loss(diff, torch.zeros_like(diff), reduction="none", delta=huber_delta)
    cons_loss = (weights * huber).sum(dim=(1, 2)).mean()

    if sigma_mode == "local1":
        # Depth-invariant local 1-step defect |S_t - S_{t+1}| == |Q_theta(s_t, a_t) + V(s_{t+1})|
        all_err = (potential[b_idx, t_idx] - potential[b_idx, t_idx + 1]).abs().detach()
    elif sigma_mode == "terminal":
        pot_term = potential[torch.arange(bsz, device=device), len_t]
        all_err = (potential[b_idx, t_idx] - pot_term[b_idx]).abs().detach()
    else:
        raise ValueError(f"Unknown sigma_mode: {sigma_mode!r}")
    sigma_loss = F.smooth_l1_loss(sigma_all, all_err.clamp(max=2.0), reduction="mean", beta=0.1)
    total = cons_loss + sigma_weight * sigma_loss
    return {
        "loss": total,
        "cons_loss": cons_loss.detach(),
        "sigma_loss": sigma_loss.detach(),
        "mean_err": all_err.mean(),
    }


def edge_conservation_loss(
    game: Game,
    model: torch.nn.Module,
    edges: list[tuple[tuple[int, int], int, tuple[int, int], float | None]],
    tau: float,
    device: torch.device,
    *,
    huber_delta: float = 0.5,
    sigma_weight: float = 0.2,
) -> dict[str, torch.Tensor]:
    """Train on harvested pure transition edges (state, action, next_state, terminal_val_or_None).

    Evaluates live Q_theta(s, a) and live V_theta(s') in one batched forward pass (zero stale targets!),
    locking terminal s' directly to exact rule outcome: residual = Q_theta(s, a) + V(s').
    """
    if not edges:
        zero = torch.zeros((), device=device)
        return {"loss": zero, "edge_loss": zero, "sigma_loss": zero}

    bsz = len(edges)
    states = [e[0] for e in edges]
    actions = torch.tensor([e[1] for e in edges], dtype=torch.long, device=device)

    non_term_indices: list[int] = []
    non_term_next_states: list[tuple[int, int]] = []
    term_indices: list[int] = []
    term_vals: list[float] = []
    for idx, (_, _, nxt_s, term_v) in enumerate(edges):
        if term_v is None:
            non_term_indices.append(idx)
            non_term_next_states.append(nxt_s)
        else:
            term_indices.append(idx)
            term_vals.append(float(term_v))

    all_states = states + non_term_next_states
    tokens = torch.from_numpy(np.stack([game.encode_tokens(s) for s in all_states], axis=0)).to(device)
    masks = torch.from_numpy(np.stack([game.legal_mask(s) for s in all_states], axis=0)).to(device)

    out = model(tokens, masks, tau=tau)
    q_taken = out["Q"][:bsz].gather(1, actions.unsqueeze(1)).squeeze(1)

    v_next = torch.empty(bsz, dtype=q_taken.dtype, device=device)
    if non_term_indices:
        nt_idx = torch.tensor(non_term_indices, dtype=torch.long, device=device)
        v_next[nt_idx] = out["v"][bsz:]
    if term_indices:
        t_idx = torch.tensor(term_indices, dtype=torch.long, device=device)
        v_next[t_idx] = torch.tensor(term_vals, dtype=q_taken.dtype, device=device)

    residual = q_taken + v_next
    edge_loss = F.huber_loss(residual, torch.zeros_like(residual), reduction="mean", delta=huber_delta)

    err_det = residual.abs().detach()
    sigma = out["sigma"][:bsz]
    sigma_loss = F.smooth_l1_loss(sigma, err_det.clamp(max=2.0), reduction="mean", beta=0.1)
    return {
        "loss": edge_loss + sigma_weight * sigma_loss,
        "edge_loss": edge_loss.detach(),
        "sigma_loss": sigma_loss.detach(),
    }


def batch_td1_loss(
    model: torch.nn.Module,
    target_model: torch.nn.Module,
    trajectories: list[Trajectory],
    tau: float,
    device: torch.device,
    *,
    huber_delta: float = 0.5,
    field_weight: float = 0.0,
    shuffle_field: bool = False,
) -> dict[str, torch.Tensor]:
    """1-step semi-gradient soft-minimax TD(0) with Polyak target network, plus optional
    game-agnostic canonical terminal-state field auxiliary supervision (PGRM Layer 1).
    """
    if not trajectories:
        zero = torch.zeros((), device=device)
        return {"loss": zero, "td_loss": zero, "field_loss": zero}

    bsz = len(trajectories)
    tokens, masks, actions, lengths, b_idx, t_idx, len_t, term_t = _pack_trajectory_batch(trajectories, device)
    l_max = max(lengths)

    out = model(tokens, masks, tau=tau)
    q_taken = out["Q"].gather(1, actions.unsqueeze(1)).squeeze(1)

    with torch.no_grad():
        t_out = target_model(tokens, masks, tau=tau)
        v_pad = torch.zeros((bsz, l_max + 1), dtype=q_taken.dtype, device=device)
        v_pad[b_idx, t_idx] = t_out["v"]
        v_pad[torch.arange(bsz, device=device), len_t] = term_t.to(dtype=q_taken.dtype)
        target_q = -v_pad[b_idx, t_idx + 1]

    td_loss = F.huber_loss(q_taken, target_q, reduction="mean", delta=huber_delta)
    if field_weight > 0.0:
        targets_list = []
        for tr, length in zip(trajectories, lengths):
            assert tr.terminal_tokens_even is not None and tr.terminal_tokens_odd is not None
            rem_parity = (length - np.arange(length, dtype=np.int64)) % 2
            even_t = np.broadcast_to(tr.terminal_tokens_even, (length, tr.tokens.shape[1]))
            odd_t = np.broadcast_to(tr.terminal_tokens_odd, (length, tr.tokens.shape[1]))
            targets_list.append(np.where(rem_parity[:, None] == 0, even_t, odd_t))
        field_targets = torch.from_numpy(np.concatenate(targets_list, axis=0)).to(device=device, dtype=torch.long)
        if shuffle_field and field_targets.shape[0] > 1:
            perm = torch.randperm(field_targets.shape[0], device=device)
            field_targets = field_targets[perm]
        field_loss = F.cross_entropy(out["field_logits"].reshape(-1, 3), field_targets.reshape(-1))
        loss = td_loss + field_weight * field_loss
    else:
        field_loss = torch.zeros((), device=device)
        loss = td_loss
    return {"loss": loss, "td_loss": td_loss.detach(), "field_loss": field_loss.detach()}


class TransitionReplayBuffer:
    """Fixed-capacity cross-game IID 1-step transition replay buffer for constant-VRAM TD(0) + L1 field."""

    def __init__(self, maxlen: int, n_cells: int, n_actions: int) -> None:
        self.maxlen = int(maxlen)
        self.tokens = np.empty((maxlen, n_cells), dtype=np.uint8)
        self.masks = np.empty((maxlen, n_actions), dtype=bool)
        self.actions = np.empty((maxlen,), dtype=np.int64)
        self.next_tokens = np.empty((maxlen, n_cells), dtype=np.uint8)
        self.next_masks = np.empty((maxlen, n_actions), dtype=bool)
        self.is_terminal = np.empty((maxlen,), dtype=bool)
        self.term_val = np.empty((maxlen,), dtype=np.float32)
        self.field_tgt = np.empty((maxlen, n_cells), dtype=np.uint8)
        self.size = 0
        self.cursor = 0

    def add_trajectory(self, tr: Trajectory) -> None:
        length = len(tr.actions)
        if length <= 0:
            return
        toks = tr.tokens.astype(np.uint8, copy=False)
        msks = tr.legal_masks.astype(bool, copy=False)
        acts = tr.actions.astype(np.int64, copy=False)

        nxt_toks = np.empty_like(toks)
        nxt_msks = np.empty_like(msks)
        if length > 1:
            nxt_toks[:-1] = toks[1:]
            nxt_msks[:-1] = msks[1:]
        nxt_toks[-1] = 0
        nxt_msks[-1] = False

        is_term = np.zeros(length, dtype=bool)
        is_term[-1] = True
        t_val = np.zeros(length, dtype=np.float32)
        t_val[-1] = float(tr.terminal_val)

        if tr.terminal_tokens_even is not None and tr.terminal_tokens_odd is not None:
            rem_parity = (length - np.arange(length, dtype=np.int64)) % 2
            even_t = np.broadcast_to(tr.terminal_tokens_even.astype(np.uint8, copy=False), toks.shape)
            odd_t = np.broadcast_to(tr.terminal_tokens_odd.astype(np.uint8, copy=False), toks.shape)
            f_tgt = np.where(rem_parity[:, None] == 0, even_t, odd_t)
        else:
            f_tgt = np.zeros_like(toks)

        if length >= self.maxlen:
            sl = slice(length - self.maxlen, length)
            self.tokens[:] = toks[sl]
            self.masks[:] = msks[sl]
            self.actions[:] = acts[sl]
            self.next_tokens[:] = nxt_toks[sl]
            self.next_masks[:] = nxt_msks[sl]
            self.is_terminal[:] = is_term[sl]
            self.term_val[:] = t_val[sl]
            self.field_tgt[:] = f_tgt[sl]
            self.size = self.maxlen
            self.cursor = 0
            return

        first = min(length, self.maxlen - self.cursor)
        e1 = self.cursor + first
        self.tokens[self.cursor:e1] = toks[:first]
        self.masks[self.cursor:e1] = msks[:first]
        self.actions[self.cursor:e1] = acts[:first]
        self.next_tokens[self.cursor:e1] = nxt_toks[:first]
        self.next_masks[self.cursor:e1] = nxt_msks[:first]
        self.is_terminal[self.cursor:e1] = is_term[:first]
        self.term_val[self.cursor:e1] = t_val[:first]
        self.field_tgt[self.cursor:e1] = f_tgt[:first]

        rem = length - first
        if rem > 0:
            self.tokens[:rem] = toks[first:]
            self.masks[:rem] = msks[first:]
            self.actions[:rem] = acts[first:]
            self.next_tokens[:rem] = nxt_toks[first:]
            self.next_masks[:rem] = nxt_msks[first:]
            self.is_terminal[:rem] = is_term[first:]
            self.term_val[:rem] = t_val[first:]
            self.field_tgt[:rem] = f_tgt[first:]
        self.cursor = (self.cursor + length) % self.maxlen
        self.size = min(self.maxlen, self.size + length)

    def sample(self, batch_size: int, rng: np.random.Generator, d4=None) -> dict[str, np.ndarray]:
        n = min(batch_size, self.size)
        idxs = rng.integers(0, self.size, size=n, dtype=np.int64)
        tok = self.tokens[idxs].astype(np.int64)
        msk = self.masks[idxs]
        act = self.actions[idxs]
        ntok = self.next_tokens[idxs].astype(np.int64)
        nmsk = self.next_masks[idxs]
        fld = self.field_tgt[idxs].astype(np.int64)
        if d4 is not None:
            tr = d4.transform_batch(
                rng,
                tokens=tok, masks=msk, actions=act,
                next_tokens=ntok, next_masks=nmsk, field=fld,
            )
            tok = tr["tokens"]
            msk = tr["masks"]
            act = tr["actions"]
            ntok = tr["next_tokens"]
            nmsk = tr["next_masks"]
            fld = tr["field"]
        return {
            "tokens": tok,
            "masks": msk,
            "actions": act,
            "next_tokens": ntok,
            "next_masks": nmsk,
            "is_terminal": self.is_terminal[idxs],
            "term_val": self.term_val[idxs],
            "field_tgt": fld,
        }


def batch_iid_td1_loss(
    model: torch.nn.Module,
    target_model: torch.nn.Module,
    batch: dict[str, np.ndarray],
    tau: float,
    device: torch.device,
    *,
    huber_delta: float = 0.5,
    field_weight: float = 0.05,
    q_key: str = "Q",
) -> dict[str, torch.Tensor]:
    """Cross-game IID 1-step soft/hard minimax TD(0) + L1 terminal field loss (constant batch size & VRAM)."""
    tok = torch.from_numpy(batch["tokens"]).to(device)
    msk = torch.from_numpy(batch["masks"]).to(device)
    act = torch.from_numpy(batch["actions"]).to(device)
    ntok = torch.from_numpy(batch["next_tokens"]).to(device)
    nmsk = torch.from_numpy(batch["next_masks"]).to(device)
    is_term = torch.from_numpy(batch["is_terminal"]).to(device)
    term_v = torch.from_numpy(batch["term_val"]).to(device)
    fld = torch.from_numpy(batch["field_tgt"]).to(device)

    out = model(tok, msk, tau=tau)
    q_taken = out[q_key].gather(1, act.unsqueeze(1)).squeeze(1)

    target_fwd_rows = 0
    with torch.no_grad():
        target_v = term_v.to(dtype=q_taken.dtype).clone()
        non_term = ~is_term
        target_fwd_rows = int(non_term.sum().item())
        if target_fwd_rows > 0:
            t_out = target_model(ntok[non_term], nmsk[non_term], tau=tau)
            target_v[non_term] = t_out["v"].to(dtype=q_taken.dtype)
        target_q = -target_v

    td_loss = F.huber_loss(q_taken, target_q, reduction="mean", delta=huber_delta)
    if field_weight > 0.0:
        field_loss = F.cross_entropy(out["field_logits"].reshape(-1, 3), fld.reshape(-1))
        loss = td_loss + field_weight * field_loss
    else:
        field_loss = torch.zeros((), device=device)
        loss = td_loss
    return {
        "loss": loss,
        "td_loss": td_loss.detach(),
        "field_loss": field_loss.detach(),
        "target_fwd_rows": target_fwd_rows,
    }


def batch_exploiter_td_loss(
    phi_model: torch.nn.Module,
    phi_target: torch.nn.Module,
    trajectories: list[Trajectory],
    tau: float,
    device: torch.device,
    *,
    huber_delta: float = 0.5,
    field_weight: float = 0.05,
) -> dict[str, torch.Tensor]:
    """2-ply single-agent MDP best-response TD(0) loss for the online neural exploiter phi."""
    phi_trajs = [t for t in trajectories if t.phi_parity is not None]
    if not phi_trajs:
        zero = torch.zeros((), device=device)
        return {"loss": zero, "td_loss": zero, "field_loss": zero}

    bsz = len(phi_trajs)
    tokens, masks, actions, lengths, b_idx, t_idx, len_t, term_t = _pack_trajectory_batch(phi_trajs, device)
    l_max = max(lengths)

    phi_par_t = torch.tensor([int(t.phi_parity) for t in phi_trajs], dtype=torch.long, device=device)
    is_phi = (t_idx % 2) == phi_par_t[b_idx]
    if not bool(is_phi.any().item()):
        zero = torch.zeros((), device=device)
        return {"loss": zero, "td_loss": zero, "field_loss": zero}

    out = phi_model(tokens, masks, tau=tau)
    q_taken = out["Q"].gather(1, actions.unsqueeze(1)).squeeze(1)

    with torch.no_grad():
        t_out = phi_target(tokens, masks, tau=tau)
        v_pad = torch.zeros((bsz, l_max), dtype=q_taken.dtype, device=device)
        v_pad[b_idx, t_idx] = t_out["v"]
        b_phi = b_idx[is_phi]
        t_phi = t_idx[is_phi]
        l_phi = len_t[b_phi]
        z_phi = term_t[b_phi].to(dtype=q_taken.dtype)
        next2_idx = (t_phi + 2).clamp(max=max(0, l_max - 1))
        target_q = torch.where(
            (t_phi + 1) == l_phi,
            -z_phi,
            torch.where(
                (t_phi + 2) == l_phi,
                z_phi,
                v_pad[b_phi, next2_idx],
            ),
        )

    td_loss = F.huber_loss(q_taken[is_phi], target_q, reduction="mean", delta=huber_delta)
    if field_weight > 0.0:
        targets_list = []
        for tr, length in zip(phi_trajs, lengths):
            assert tr.terminal_tokens_even is not None and tr.terminal_tokens_odd is not None
            rem_parity = (length - np.arange(length, dtype=np.int64)) % 2
            even_t = np.broadcast_to(tr.terminal_tokens_even, (length, tr.tokens.shape[1]))
            odd_t = np.broadcast_to(tr.terminal_tokens_odd, (length, tr.tokens.shape[1]))
            targets_list.append(np.where(rem_parity[:, None] == 0, even_t, odd_t))
        field_targets = torch.from_numpy(np.concatenate(targets_list, axis=0)).to(device=device, dtype=torch.long)
        field_loss = F.cross_entropy(out["field_logits"][is_phi].reshape(-1, 3), field_targets[is_phi].reshape(-1))
        loss = td_loss + field_weight * field_loss
    else:
        field_loss = torch.zeros((), device=device)
        loss = td_loss
    return {"loss": loss, "td_loss": td_loss.detach(), "field_loss": field_loss.detach()}


class TransitionReplayBuffer:
    """Fixed-capacity cross-game IID 1-step transition replay buffer for constant-VRAM TD(0) + L1 field."""

    def __init__(self, maxlen: int, n_cells: int, n_actions: int) -> None:
        self.maxlen = int(maxlen)
        self.tokens = np.empty((maxlen, n_cells), dtype=np.uint8)
        self.masks = np.empty((maxlen, n_actions), dtype=bool)
        self.actions = np.empty((maxlen,), dtype=np.int64)
        self.next_tokens = np.empty((maxlen, n_cells), dtype=np.uint8)
        self.next_masks = np.empty((maxlen, n_actions), dtype=bool)
        self.is_terminal = np.empty((maxlen,), dtype=bool)
        self.term_val = np.empty((maxlen,), dtype=np.float32)
        self.field_tgt = np.empty((maxlen, n_cells), dtype=np.uint8)
        self.size = 0
        self.cursor = 0

    def add_trajectory(self, tr: Trajectory) -> None:
        length = len(tr.actions)
        if length <= 0:
            return
        toks = tr.tokens.astype(np.uint8, copy=False)
        msks = tr.legal_masks.astype(bool, copy=False)
        acts = tr.actions.astype(np.int64, copy=False)

        nxt_toks = np.empty_like(toks)
        nxt_msks = np.empty_like(msks)
        if length > 1:
            nxt_toks[:-1] = toks[1:]
            nxt_msks[:-1] = msks[1:]
        nxt_toks[-1] = 0
        nxt_msks[-1] = False

        is_term = np.zeros(length, dtype=bool)
        is_term[-1] = True
        t_val = np.zeros(length, dtype=np.float32)
        t_val[-1] = float(tr.terminal_val)

        if tr.terminal_tokens_even is not None and tr.terminal_tokens_odd is not None:
            rem_parity = (length - np.arange(length, dtype=np.int64)) % 2
            even_t = np.broadcast_to(tr.terminal_tokens_even.astype(np.uint8, copy=False), toks.shape)
            odd_t = np.broadcast_to(tr.terminal_tokens_odd.astype(np.uint8, copy=False), toks.shape)
            f_tgt = np.where(rem_parity[:, None] == 0, even_t, odd_t)
        else:
            f_tgt = np.zeros_like(toks)

        if length >= self.maxlen:
            sl = slice(length - self.maxlen, length)
            self.tokens[:] = toks[sl]
            self.masks[:] = msks[sl]
            self.actions[:] = acts[sl]
            self.next_tokens[:] = nxt_toks[sl]
            self.next_masks[:] = nxt_msks[sl]
            self.is_terminal[:] = is_term[sl]
            self.term_val[:] = t_val[sl]
            self.field_tgt[:] = f_tgt[sl]
            self.size = self.maxlen
            self.cursor = 0
            return

        first = min(length, self.maxlen - self.cursor)
        e1 = self.cursor + first
        self.tokens[self.cursor:e1] = toks[:first]
        self.masks[self.cursor:e1] = msks[:first]
        self.actions[self.cursor:e1] = acts[:first]
        self.next_tokens[self.cursor:e1] = nxt_toks[:first]
        self.next_masks[self.cursor:e1] = nxt_msks[:first]
        self.is_terminal[self.cursor:e1] = is_term[:first]
        self.term_val[self.cursor:e1] = t_val[:first]
        self.field_tgt[self.cursor:e1] = f_tgt[:first]

        rem = length - first
        if rem > 0:
            self.tokens[:rem] = toks[first:]
            self.masks[:rem] = msks[first:]
            self.actions[:rem] = acts[first:]
            self.next_tokens[:rem] = nxt_toks[first:]
            self.next_masks[:rem] = nxt_msks[first:]
            self.is_terminal[:rem] = is_term[first:]
            self.term_val[:rem] = t_val[first:]
            self.field_tgt[:rem] = f_tgt[first:]
        self.cursor = (self.cursor + length) % self.maxlen
        self.size = min(self.maxlen, self.size + length)

    def sample(self, batch_size: int, rng: np.random.Generator, d4=None) -> dict[str, np.ndarray]:
        n = min(batch_size, self.size)
        idxs = rng.integers(0, self.size, size=n, dtype=np.int64)
        tok = self.tokens[idxs].astype(np.int64)
        msk = self.masks[idxs]
        act = self.actions[idxs]
        ntok = self.next_tokens[idxs].astype(np.int64)
        nmsk = self.next_masks[idxs]
        fld = self.field_tgt[idxs].astype(np.int64)
        if d4 is not None:
            tr = d4.transform_batch(
                rng,
                tokens=tok, masks=msk, actions=act,
                next_tokens=ntok, next_masks=nmsk, field=fld,
            )
            tok = tr["tokens"]
            msk = tr["masks"]
            act = tr["actions"]
            ntok = tr["next_tokens"]
            nmsk = tr["next_masks"]
            fld = tr["field"]
        return {
            "tokens": tok,
            "masks": msk,
            "actions": act,
            "next_tokens": ntok,
            "next_masks": nmsk,
            "is_terminal": self.is_terminal[idxs],
            "term_val": self.term_val[idxs],
            "field_tgt": fld,
        }


def batch_iid_td1_loss(
    model: torch.nn.Module,
    target_model: torch.nn.Module,
    batch: dict[str, np.ndarray],
    tau: float,
    device: torch.device,
    *,
    huber_delta: float = 0.5,
    field_weight: float = 0.05,
    q_key: str = "Q",
) -> dict[str, torch.Tensor]:
    """Cross-game IID 1-step soft/hard minimax TD(0) + L1 terminal field loss (constant batch size & VRAM)."""
    tok = torch.from_numpy(batch["tokens"]).to(device)
    msk = torch.from_numpy(batch["masks"]).to(device)
    act = torch.from_numpy(batch["actions"]).to(device)
    ntok = torch.from_numpy(batch["next_tokens"]).to(device)
    nmsk = torch.from_numpy(batch["next_masks"]).to(device)
    is_term = torch.from_numpy(batch["is_terminal"]).to(device)
    term_v = torch.from_numpy(batch["term_val"]).to(device)
    fld = torch.from_numpy(batch["field_tgt"]).to(device)

    out = model(tok, msk, tau=tau)
    q_taken = out[q_key].gather(1, act.unsqueeze(1)).squeeze(1)

    target_fwd_rows = 0
    with torch.no_grad():
        target_v = term_v.to(dtype=q_taken.dtype).clone()
        non_term = ~is_term
        target_fwd_rows = int(non_term.sum().item())
        if target_fwd_rows > 0:
            t_out = target_model(ntok[non_term], nmsk[non_term], tau=tau)
            target_v[non_term] = t_out["v"].to(dtype=q_taken.dtype)
        target_q = -target_v

    td_loss = F.huber_loss(q_taken, target_q, reduction="mean", delta=huber_delta)
    if field_weight > 0.0:
        field_loss = F.cross_entropy(out["field_logits"].reshape(-1, 3), fld.reshape(-1))
        loss = td_loss + field_weight * field_loss
    else:
        field_loss = torch.zeros((), device=device)
        loss = td_loss
    return {
        "loss": loss,
        "td_loss": td_loss.detach(),
        "field_loss": field_loss.detach(),
        "target_fwd_rows": target_fwd_rows,
    }
