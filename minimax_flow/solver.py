"""Exact minimax solver, soft-minimax oracle (for unit tests), and zero-lookup neural evaluator."""
from __future__ import annotations

from dataclasses import dataclass
import math
import numpy as np
import torch

from minimax_flow.games import Game


def solve_exact(game: Game) -> dict[tuple[int, int], int]:
    """Memoized Negamax over all reachable canonical states. Returns +1 / 0 / -1 per state."""
    memo: dict[tuple[int, int], int] = {}

    def dfs_full(state: tuple[int, int]) -> int:
        v = memo.get(state)
        if v is not None:
            return v
        term = game.terminal_value(state)
        if term is not None:
            iv = int(round(term))
            memo[state] = iv
            return iv
        best = -2
        for act in game.legal_actions(state):
            val = -dfs_full(game.step(state, act))
            if val > best:
                best = val
        memo[state] = best
        return best

    dfs_full(game.initial_state())
    return memo


def solve_soft_minimax(game: Game, tau: float) -> tuple[dict[tuple[int, int], float], dict[tuple[int, int], dict[int, float]]]:
    """Exact soft-minimax V*(s) and A*(s,a) for small games (used in conservation unit tests)."""
    v_memo: dict[tuple[int, int], float] = {}
    a_memo: dict[tuple[int, int], dict[int, float]] = {}

    def dfs(state: tuple[int, int]) -> float:
        v = v_memo.get(state)
        if v is not None:
            return v
        term = game.terminal_value(state)
        if term is not None:
            v_memo[state] = float(term)
            return float(term)
        acts = game.legal_actions(state)
        qs = [-dfs(game.step(state, a)) for a in acts]
        m = max(qs)
        lse = m + tau * math.log(sum(math.exp((q - m) / tau) for q in qs))
        v_memo[state] = lse
        a_memo[state] = {a: q - lse for a, q in zip(acts, qs)}
        return lse

    dfs(game.initial_state())
    return v_memo, a_memo


@dataclass
class EvalSet:
    states: list[tuple[int, int]]
    tokens: torch.Tensor        # (M, n_cells)
    legal_masks: torch.Tensor   # (M, n_actions)
    truth_v: np.ndarray         # (M,)
    child_truth_qs: list[dict[int, int]]


def build_eval_set(game: Game, truth: dict[tuple[int, int], int], *, max_states: int = 2048, seed: int = 2026) -> EvalSet:
    """Build a fixed stratified sample of non-terminal reachable states."""
    non_term = [s for s in truth if game.terminal_value(s) is None]
    if len(non_term) > max_states:
        rng = np.random.default_rng(seed)
        # Stratify by piece count (proxy for ply) so opening, midgame, endgame are all covered
        by_depth: dict[int, list[tuple[int, int]]] = {}
        for s in non_term:
            d = s[0].bit_count() + s[1].bit_count()
            by_depth.setdefault(d, []).append(s)
        chosen: list[tuple[int, int]] = []
        depths = sorted(by_depth)
        remaining = max_states
        for idx, d in enumerate(depths):
            pool = by_depth[d]
            k = min(len(pool), max(1, round(remaining * len(pool) / sum(len(by_depth[x]) for x in depths[idx:]))))
            if k >= len(pool):
                chosen.extend(pool)
            else:
                pick = rng.choice(len(pool), size=k, replace=False)
                chosen.extend(pool[int(i)] for i in pick)
            remaining = max_states - len(chosen)
            if remaining <= 0:
                break
        states = chosen[:max_states]
    else:
        states = non_term

    tokens_np = np.stack([game.encode_tokens(s) for s in states], axis=0)
    masks_np = np.stack([game.legal_mask(s) for s in states], axis=0)
    truth_v = np.array([truth[s] for s in states], dtype=np.float32)
    child_qs = [{a: -truth[game.step(s, a)] for a in game.legal_actions(s)} for s in states]
    return EvalSet(
        states=states,
        tokens=torch.from_numpy(tokens_np),
        legal_masks=torch.from_numpy(masks_np),
        truth_v=truth_v,
        child_truth_qs=child_qs,
    )


@torch.no_grad()
def _batch_greedy_moves(game: Game, model: torch.nn.Module, states: list[tuple[int, int]],
                        device: torch.device, tau: float, n_iters: int | None) -> list[int]:
    tokens = torch.from_numpy(np.stack([game.encode_tokens(s) for s in states], axis=0)).to(device)
    masks = torch.from_numpy(np.stack([game.legal_mask(s) for s in states], axis=0)).to(device)
    out = model(tokens, masks, tau=tau, n_iters=n_iters)
    # Q = V + A has the exact same argmax over legal actions as u_masked
    acts = out["Q"].argmax(dim=-1).cpu().tolist()
    return acts


@torch.no_grad()
def exact_exploitability(game: Game, model: torch.nn.Module, truth: dict[tuple[int, int], int],
                         device: torch.device, *, tau: float = 0.05, n_iters: int | None = None) -> float:
    """Exact exploitability of the pure neural-network greedy policy (zero search, zero lookup)."""
    was_training = model.training
    model.eval()
    try:
        net_action_cache: dict[tuple[int, int], int] = {}

        def prefetch_net(state: tuple[int, int]) -> int:
            act = net_action_cache.get(state)
            if act is not None:
                return act
            # Batch-expand a single state together with its greedy trajectory lookahead?
            # Simple cached 1-state forward if unseen (fast on GPU/CPU for single-branch net turns)
            tok = torch.from_numpy(game.encode_tokens(state)).unsqueeze(0).to(device)
            msk = torch.from_numpy(game.legal_mask(state)).unsqueeze(0).to(device)
            out = model(tok, msk, tau=tau, n_iters=n_iters)
            act = int(out["Q"].argmax(dim=-1).item())
            net_action_cache[state] = act
            return act

        # Best-response value from `state` when `net_to_move` indicates whether current player is the net
        memo_br: dict[tuple[tuple[int, int], bool], int] = {}

        def net_value(state: tuple[int, int], net_to_move: bool) -> int:
            key = (state, net_to_move)
            cached = memo_br.get(key)
            if cached is not None:
                return cached
            term = game.terminal_value(state)
            if term is not None:
                iv = int(round(term))
                val = iv if net_to_move else -iv
                memo_br[key] = val
                return val
            if net_to_move:
                act = prefetch_net(state)
                val = net_value(game.step(state, act), False)
                memo_br[key] = val
                return val
            # Opponent's turn: minimize net's return. Sort moves by lowest next truth first for rapid -1 pruning!
            acts = list(game.legal_actions(state))
            acts.sort(key=lambda a: truth[game.step(state, a)])
            worst = 2
            for act in acts:
                val = net_value(game.step(state, act), True)
                if val < worst:
                    worst = val
                    if worst == -1:
                        break
            memo_br[key] = worst
            return worst

        init = game.initial_state()
        v_p1 = net_value(init, True)   # net plays first
        v_p2 = net_value(init, False)  # net plays second
        # Exploitability = regret vs exact minimax equilibrium.
        # Under exact minimax, p1 gets truth[init] and p2 gets -truth[init], so sum is 0.
        # Thus -(v_p1 + v_p2) / 2.0 == ((truth[init] - v_p1) + (-truth[init] - v_p2)) / 2.0 >= 0.
        return -(v_p1 + v_p2) / 2.0
    finally:
        model.train(was_training)


@torch.no_grad()
def evaluate_policy(game: Game, model: torch.nn.Module, truth: dict[tuple[int, int], int],
                    eval_set: EvalSet, device: torch.device, *, tau: float = 0.05,
                    n_iters: int | None = None, batch_size: int = 512,
                    compute_exploitability: bool = True) -> dict[str, float]:
    """Evaluate pure neural network on stratified non-terminal states (zero search, zero lookup)."""
    was_training = model.training
    model.eval()
    try:
        vs = []
        chosen_acts = []
        n = len(eval_set.states)
        for i in range(0, n, batch_size):
            tok = eval_set.tokens[i:i + batch_size].to(device)
            msk = eval_set.legal_masks[i:i + batch_size].to(device)
            out = model(tok, msk, tau=tau, n_iters=n_iters)
            vs.append(out["v"].cpu().numpy())
            chosen_acts.extend(out["Q"].argmax(dim=-1).cpu().tolist())
        v_pred = np.concatenate(vs, axis=0)
        truth_v = eval_set.truth_v
        pred_cls = np.where(v_pred > 0.33, 1.0, np.where(v_pred < -0.33, -1.0, 0.0))
        val_class_err = float(np.mean(pred_cls != truth_v))
        val_mae = float(np.mean(np.abs(v_pred - truth_v)))

        regrets = []
        opt_hits = 0
        for idx, act in enumerate(chosen_acts):
            cqs = eval_set.child_truth_qs[idx]
            best_q = int(truth_v[idx])
            got_q = cqs[act]
            regrets.append(best_q - got_q)
            if got_q == best_q:
                opt_hits += 1

        metrics = {
            "val_class_err": val_class_err,
            "val_mae": val_mae,
            "move_regret": float(np.mean(regrets)),
            "opt_move_acc": float(opt_hits / max(1, len(chosen_acts))),
        }
        if compute_exploitability:
            metrics["exploitability"] = float(
                exact_exploitability(game, model, truth, device, tau=tau, n_iters=n_iters)
            )
        return metrics
    finally:
        model.train(was_training)


def eval_reference_baselines(eval_set: EvalSet) -> dict[str, float]:
    """Compute trivial majority/constant-0 and uniform-random-move reference metrics on an EvalSet."""
    vals = eval_set.truth_v
    p_win = float(np.mean(vals > 0))
    p_draw = float(np.mean(vals == 0))
    p_loss = float(np.mean(vals < 0))
    regrets = []
    accs = []
    for best_v, qmap in zip(vals, eval_set.child_truth_qs):
        best_q = int(best_v)
        qs = list(qmap.values())
        regrets.append(best_q - float(np.mean(qs)))
        accs.append(float(np.mean([1.0 if q == best_q else 0.0 for q in qs])))
    return {
        "maj_val_class_err": float(1.0 - max(p_win, p_draw, p_loss)),
        "const0_val_class_err": float(np.mean(vals != 0)),
        "rand_move_regret": float(np.mean(regrets)),
        "rand_opt_move_acc": float(np.mean(accs)),
    }


@torch.no_grad()
def evaluate_search_policy(
    game: Game,
    model: torch.nn.Module,
    eval_set: EvalSet,
    device: torch.device,
    *,
    mode: str,
    n_evals_per_root: int = 16,
    n_states: int = 256,
    tau: float = 0.05,
) -> dict[str, float]:
    """Evaluate a shallow search policy (mode='az' or 'fe') across evenly strided depths."""
    from minimax_flow.search import az_search_batch, free_energy_search_batch

    was_training = model.training
    model.eval()
    try:
        m = min(n_states, len(eval_set.states))
        if m == 0:
            return {"search_move_regret": 0.0, "search_opt_move_acc": 1.0}
        idxs = np.linspace(0, len(eval_set.states) - 1, num=m, dtype=int).tolist()
        chosen_acts: list[int] = []
        for i in range(0, len(idxs), 64):
            batch_idxs = idxs[i:min(len(idxs), i + 64)]
            roots = [eval_set.states[j] for j in batch_idxs]
            if mode == "az":
                pis, _ = az_search_batch(
                    game, roots, model, device,
                    n_evals_per_root=n_evals_per_root,
                    leaves_per_step=1,
                    add_noise=False,
                    tau_model=1.0,
                )
            elif mode == "fe":
                pis, _, _, _ = free_energy_search_batch(
                    game, roots, model, device,
                    n_evals_per_root=n_evals_per_root,
                    leaves_per_step=4,
                    tau=tau,
                )
            else:
                raise ValueError(f"Unknown search eval mode: {mode!r}")
            for pi in pis:
                chosen_acts.append(int(np.argmax(pi)))

        regrets = []
        opt_hits = 0
        for idx, act in zip(idxs, chosen_acts):
            best_q = int(eval_set.truth_v[idx])
            got_q = eval_set.child_truth_qs[idx][act]
            regrets.append(best_q - got_q)
            if got_q == best_q:
                opt_hits += 1
        return {
            "search_move_regret": float(np.mean(regrets)),
            "search_opt_move_acc": float(opt_hits / max(1, len(chosen_acts))),
        }
    finally:
        model.train(was_training)
