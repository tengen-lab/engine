"""Zero-overhead bridge to compiled Rust `pgrm_core` (Bitboards + Rayon FESearchForest)."""
from __future__ import annotations

import numpy as np
import torch

from minimax_flow.conservation import Trajectory
from minimax_flow.games import Game

try:
    import pgrm_core  # type: ignore

    HAS_RUST = True
except ImportError:
    pgrm_core = None
    HAS_RUST = False

RUST_GAMES = {"go9", "gomoku15", "gomoku15_multirule", "othello8", "xiangqi"}


def can_use_rust(game: Game) -> bool:
    return HAS_RUST and (game.name in RUST_GAMES)


class RustBatchedEnv:
    """Thin wrapper owning a persistent `pgrm_core.BatchedEnv` across training rounds."""

    def __init__(self, game: Game, n_slots: int = 64) -> None:
        if not can_use_rust(game):
            raise RuntimeError(f"Rust backend unavailable for game {game.name!r}")
        self.game = game
        self.n_slots = int(n_slots)
        self.max_moves = int(getattr(game, "max_moves", game.n_cells))
        self.komi = float(getattr(game, "komi", 7.0))
        self.default_rule = int(getattr(game, "default_rule", 0))
        self._env = pgrm_core.BatchedEnv(game.name, self.n_slots, self.max_moves, self.komi, self.default_rule)


@torch.no_grad()
def play_nosearch_games_rust(
    game: Game,
    model: torch.nn.Module,
    device: torch.device,
    *,
    eval_budget: int,
    tau_play: float,
    env_handle: RustBatchedEnv | None = None,
    n_parallel: int = 64,
) -> tuple[list[Trajectory], int]:
    """Generate complete trajectories via Rust parallel bitboard envs + GPU batched sampling."""
    handle = env_handle if env_handle is not None else RustBatchedEnv(game, n_parallel)
    was_training = model.training
    model.eval()
    try:
        completed: list[Trajectory] = []
        n_cells = game.n_cells
        n_acts = game.n_actions
        slots_max = handle.n_slots
        evals = 0

        while evals < eval_budget:
            batch_n = min(slots_max, eval_budget - evals)
            tok_bytes, msk_bytes = handle._env.encode_batch(batch_n)
            tok_np = np.frombuffer(tok_bytes, dtype=np.uint8).reshape(batch_n, n_cells).astype(np.int64)
            msk_np = np.frombuffer(msk_bytes, dtype=np.uint8).reshape(batch_n, n_acts).astype(bool)

            tok_t = torch.from_numpy(tok_np).to(device, non_blocking=True)
            msk_t = torch.from_numpy(msk_np).to(device, non_blocking=True)
            out = model(tok_t, msk_t, tau=tau_play)
            probs = out["pi"].float().masked_fill(~msk_t, 0.0)
            row_sum = probs.sum(dim=-1, keepdim=True)
            bad = row_sum <= 0.0
            if bool(bad.any().item()):
                fallback = msk_t.float() / msk_t.float().sum(dim=-1, keepdim=True).clamp(min=1.0)
                probs = torch.where(bad, fallback, probs)
            actions = torch.multinomial(probs, 1).squeeze(1).cpu().tolist()
            evals += batch_n

            done_items = handle._env.step_batch([int(a) for a in actions])
            for t_b, m_b, acts_list, term_v, even_b, odd_b in done_items:
                l_len = len(acts_list)
                tok_traj = np.frombuffer(t_b, dtype=np.uint8).reshape(l_len, n_cells).astype(np.int64).copy()
                msk_traj = np.frombuffer(m_b, dtype=np.uint8).reshape(l_len, n_acts).astype(bool).copy()
                t_even = np.frombuffer(even_b, dtype=np.uint8).astype(np.int64).copy()
                t_odd = np.frombuffer(odd_b, dtype=np.uint8).astype(np.int64).copy()
                completed.append(Trajectory(
                    tokens=tok_traj,
                    legal_masks=msk_traj,
                    actions=np.array(acts_list, dtype=np.int64),
                    terminal_val=float(term_v),
                    terminal_tokens_even=t_even,
                    terminal_tokens_odd=t_odd,
                ))
        return completed, evals
    finally:
        model.train(was_training)


def _serialize_forest_roots(game: Game, roots: list):
    go9_roots = []
    g15_boards = []
    o8_pairs = []
    xq_roots = None
    if game.name == "go9":
        for st in roots:
            me, opp, is_b, passes, ply, hist = st
            pairs = []
            mask81 = (1 << 81) - 1
            for k in hist:
                pairs.append((k >> 81, k & mask81))
            go9_roots.append((me, opp, bool(is_b), int(passes), int(ply), pairs))
    elif game.name == "gomoku15":
        for st in roots:
            tok = game.encode_tokens(st)
            g15_boards.append(tok.astype(np.uint8).tolist())
    elif game.name == "gomoku15_multirule":
        for st in roots:
            g15_boards.append(list(bytes(st)))
    elif game.name == "othello8":
        for me, opp in roots:
            o8_pairs.append((int(me), int(opp)))
    elif game.name == "xiangqi":
        xq_roots = [bytes(st) for st in roots]
    else:
        raise ValueError(f"Unsupported game for Rust search: {game.name!r}")
    return go9_roots, g15_boards, o8_pairs, xq_roots


def _serialize_roots(game: Game, roots: list):
    go9_roots, g15_boards, o8_pairs, _ = _serialize_forest_roots(game, roots)
    return go9_roots, g15_boards, o8_pairs


@torch.no_grad()
def rust_free_energy_search_batch(
    game: Game,
    roots: list,
    model: torch.nn.Module,
    device: torch.device,
    *,
    n_evals_per_root: int = 16,
    leaves_per_step: int = 4,
    tau: float = 0.05,
    tau_exp: float = 0.25,
    sigma_floor: float = 0.03,
) -> tuple[list[np.ndarray], list[float], list, int]:
    """Run batched Free-Energy Sensitivity Search with parallel Rust tree management."""
    if not can_use_rust(game):
        from minimax_flow.search import free_energy_search_batch

        return free_energy_search_batch(
            game, roots, model, device,
            n_evals_per_root=n_evals_per_root, leaves_per_step=leaves_per_step,
            tau=tau, tau_exp=tau_exp, sigma_floor=sigma_floor,
        )

    was_training = model.training
    model.eval()
    try:
        n_trees = len(roots)
        n_cells = game.n_cells
        n_acts = game.n_actions
        max_moves = int(getattr(game, "max_moves", n_cells))
        komi = float(getattr(game, "komi", 7.0))

        toks = torch.from_numpy(np.stack([game.encode_tokens(s) for s in roots], axis=0)).to(device)
        msks = torch.from_numpy(np.stack([game.legal_mask(s) for s in roots], axis=0)).to(device)
        out = model(toks, msks, tau=tau)
        q_bytes = np.ascontiguousarray(out["Q"].float().cpu().numpy(), dtype=np.float32).tobytes()
        sig_bytes = np.ascontiguousarray(out["sigma"].float().cpu().numpy(), dtype=np.float32).tobytes()

        go9_roots, g15_boards, o8_pairs, xq_roots = _serialize_forest_roots(game, roots)
        forest = pgrm_core.FESearchForest(
            game.name, go9_roots, g15_boards, o8_pairs,
            q_bytes, sig_bytes,
            max_moves=max_moves, komi=komi,
            n_evals_per_root=n_evals_per_root, leaves_per_step=leaves_per_step,
            tau=tau, tau_exp=tau_exp, sigma_floor=sigma_floor,
            xiangqi_states=xq_roots,
        )

        while True:
            nxt = forest.next_pending_batch()
            if nxt is None:
                break
            n_p, p_tok_b, p_msk_b = nxt
            p_tok = np.frombuffer(p_tok_b, dtype=np.uint8).reshape(n_p, n_cells).astype(np.int64)
            p_msk = np.frombuffer(p_msk_b, dtype=np.uint8).reshape(n_p, n_acts).astype(bool)
            p_out = model(torch.from_numpy(p_tok).to(device), torch.from_numpy(p_msk).to(device), tau=tau)
            pq_b = np.ascontiguousarray(p_out["Q"].float().cpu().numpy(), dtype=np.float32).tobytes()
            ps_b = np.ascontiguousarray(p_out["sigma"].float().cpu().numpy(), dtype=np.float32).tobytes()
            forest.apply_evals(pq_b, ps_b)

        pi_bytes, root_fs, total_evals = forest.finish()
        pi_arr = np.frombuffer(pi_bytes, dtype=np.float64).reshape(n_trees, n_acts).copy()
        return [pi_arr[i] for i in range(n_trees)], list(root_fs), [], int(total_evals)
    finally:
        model.train(was_training)
