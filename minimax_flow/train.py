"""Matched-compute training harness for Arms 0 (AlphaZero), 1 (Pure Conservation),
2 (Full Minimax-Flow), and 3 (Fixed vs Weight-Tied Equilibrium Transformer).
"""
from __future__ import annotations

from collections import deque
import copy
from dataclasses import dataclass
from time import perf_counter
import numpy as np
import torch
import torch.nn.functional as F

from minimax_flow.arena import PolicyAgent, generate_diverse_openings, play_paired_match
from minimax_flow.conservation import (
    Trajectory,
    batch_exploiter_td_loss,
    batch_subtrajectory_loss,
    batch_td1_loss,
    edge_conservation_loss,
)
from minimax_flow.games import Game
from minimax_flow.model import BoardTransformer
from minimax_flow.rust_bridge import RustBatchedEnv, can_use_rust, play_nosearch_games_rust
from minimax_flow.search import az_search_batch, free_energy_search_batch
from minimax_flow.solver import EvalSet, evaluate_policy


@dataclass
class ArmConfig:
    arm: str                    # "az" | "az_fixed" | "naive_td" | "pgrm_l1" | "pgrm_l2" | "shuffled_field" | "mf_nosearch" | "mf_full" | "mf_pair"
    weight_tied: bool = False
    d_model: int = 64
    n_heads: int = 4
    depth: int = 4
    grad_steps: int = 2
    lr: float = 1.5e-3
    weight_decay: float = 1e-4
    n_evals_per_move: int = 16
    leaves_per_step: int = 4
    tau_start: float = 0.15
    tau_end: float = 0.025
    tau_play_start: float = 0.50
    tau_play_end: float = 0.15
    tau_fork: float = 0.5
    lam: float = 0.85
    huber_delta: float = 0.5
    sigma_mode: str = "terminal"
    field_weight: float = 0.0
    dirichlet_alpha: float | None = 0.3
    adv_eval_frac: float = 0.20
    phi_steps_ratio: float = 0.50
    phi_reset_rounds: int = 12
    phi_min_grace_rounds: int = 6
    tau_theta_adv: float = 0.05
    td_batch_trajs: int = 64
    search_n_parallel: int = 16


def _anneal_exp(start: float, end: float, frac: float) -> float:
    frac = min(1.0, max(0.0, frac))
    return start * ((end / start) ** frac)


def _sample_action(probs: np.ndarray, temp: float, rng: np.random.Generator) -> int:
    legal = np.flatnonzero(probs > 0)
    if len(legal) == 0:
        raise ValueError("no positive legal action probabilities")
    if len(legal) == 1 or temp <= 1e-4:
        return int(legal[np.argmax(probs[legal])])
    p = np.power(probs[legal], 1.0 / temp)
    p = p / np.sum(p)
    return int(rng.choice(legal, p=p))


def _new_nosearch_slots(game: Game, n_parallel: int) -> list[dict]:
    return [
        {"states": [game.initial_state()], "tokens": [], "masks": [], "actions": []}
        for _ in range(n_parallel)
    ]


def _new_search_slots(game: Game, n_parallel: int) -> list[dict]:
    return [
        {"state": game.initial_state(), "tokens": [], "masks": [], "actions": [], "pis": []}
        for _ in range(n_parallel)
    ]


def _new_paired_slots(game: Game, n_parallel: int) -> list[dict]:
    return [
        {
            "mode": "main",
            "state": game.initial_state(),
            "states": [],
            "tokens": [],
            "masks": [],
            "actions": [],
            "sigmas": [],
            "u_vecs": [],
            "pending_main": None,
        }
        for _ in range(n_parallel)
    ]


def _new_adv_slots(game: Game, n_parallel: int) -> list[dict]:
    return [
        {
            "state": game.initial_state(),
            "ply": 0,
            "phi_parity": i % 2,
            "greedy_theta": ((i // 2) % 2) == 0,
            "tokens": [],
            "masks": [],
            "actions": [],
        }
        for i in range(n_parallel)
    ]


@torch.no_grad()
def _play_adversarial_games(
    game: Game,
    theta_model: torch.nn.Module,
    phi_model: torch.nn.Module,
    device: torch.device,
    *,
    eval_budget: int,
    tau_theta: float,
    tau_phi: float,
    rng: np.random.Generator,
    active: list[dict] | None = None,
    n_parallel: int = 64,
) -> tuple[list[Trajectory], int, dict[str, float]]:
    """Play live games between main player theta and exploiter phi, counting ALL evals of BOTH models."""
    if eval_budget <= 0:
        return [], 0, {"phi_wins": 0, "draws": 0, "phi_losses": 0, "phi_games": 0, "phi_score": 0.5}

    was_theta = theta_model.training
    was_phi = phi_model.training
    theta_model.eval()
    phi_model.eval()
    try:
        completed: list[Trajectory] = []
        if active is None:
            active = _new_adv_slots(game, n_parallel)
        evals = 0
        phi_wins = 0
        draws = 0
        phi_losses = 0

        while evals < eval_budget:
            rem = eval_budget - evals
            batch_slots = active[:min(len(active), rem)]
            cur_states = [sl["state"] for sl in batch_slots]
            tok_by_slot = [game.encode_tokens(s) for s in cur_states]
            msk_by_slot = [game.legal_mask(s) for s in cur_states]
            acts_by_slot = [game.legal_actions(s) for s in cur_states]

            theta_idxs = [j for j, sl in enumerate(batch_slots) if (sl["ply"] % 2) != sl["phi_parity"]]
            phi_idxs = [j for j, sl in enumerate(batch_slots) if (sl["ply"] % 2) == sl["phi_parity"]]
            chosen_act = [0] * len(batch_slots)

            if theta_idxs:
                t_tok = np.stack([tok_by_slot[j] for j in theta_idxs], axis=0)
                t_msk = np.stack([msk_by_slot[j] for j in theta_idxs], axis=0)
                out_t = theta_model(torch.from_numpy(t_tok).to(device), torch.from_numpy(t_msk).to(device), tau=tau_theta)
                q_t = out_t["Q"].cpu().numpy()
                pi_t = out_t["pi"].cpu().numpy()
                evals += len(theta_idxs)
                for row_k, j in enumerate(theta_idxs):
                    acts = acts_by_slot[j]
                    if batch_slots[j]["greedy_theta"] or len(acts) == 1:
                        chosen_act[j] = int(q_t[row_k].argmax())
                    else:
                        p = pi_t[row_k, list(acts)]
                        p = p / max(1e-12, float(np.sum(p)))
                        chosen_act[j] = int(rng.choice(acts, p=p))

            if phi_idxs:
                p_tok = np.stack([tok_by_slot[j] for j in phi_idxs], axis=0)
                p_msk = np.stack([msk_by_slot[j] for j in phi_idxs], axis=0)
                out_p = phi_model(torch.from_numpy(p_tok).to(device), torch.from_numpy(p_msk).to(device), tau=tau_phi)
                pi_p = out_p["pi"].cpu().numpy()
                evals += len(phi_idxs)
                for row_k, j in enumerate(phi_idxs):
                    acts = acts_by_slot[j]
                    if len(acts) == 1:
                        chosen_act[j] = int(acts[0])
                    else:
                        p = pi_p[row_k, list(acts)]
                        p = p / max(1e-12, float(np.sum(p)))
                        chosen_act[j] = int(rng.choice(acts, p=p))

            for j, sl in enumerate(batch_slots):
                act = chosen_act[j]
                sl["tokens"].append(tok_by_slot[j])
                sl["masks"].append(msk_by_slot[j])
                sl["actions"].append(act)
                nxt = game.step(cur_states[j], act)
                term = game.terminal_value(nxt)
                if term is not None:
                    length = len(sl["actions"])
                    phi_outcome = float(term) if (length % 2 == sl["phi_parity"]) else -float(term)
                    if phi_outcome > 0.5:
                        phi_wins += 1
                    elif phi_outcome < -0.5:
                        phi_losses += 1
                    else:
                        draws += 1
                    term_tok = game.terminal_field_tokens(nxt)
                    completed.append(Trajectory(
                        tokens=np.stack(sl["tokens"], axis=0),
                        legal_masks=np.stack(sl["masks"], axis=0),
                        actions=np.array(sl["actions"], dtype=np.int64),
                        terminal_val=float(term),
                        terminal_tokens_even=term_tok,
                        terminal_tokens_odd=game.flip_tokens(term_tok),
                        phi_parity=int(sl["phi_parity"]),
                        phi_outcome=phi_outcome,
                    ))
                    active[j] = {
                        "state": game.initial_state(),
                        "ply": 0,
                        "phi_parity": 1 - sl["phi_parity"],
                        "greedy_theta": sl["greedy_theta"],
                        "tokens": [],
                        "masks": [],
                        "actions": [],
                    }
                else:
                    sl["state"] = nxt
                    sl["ply"] += 1

        n_games = phi_wins + draws + phi_losses
        phi_score = (phi_wins + 0.5 * draws) / max(1, n_games)
        return completed, evals, {
            "phi_wins": phi_wins,
            "draws": draws,
            "phi_losses": phi_losses,
            "phi_games": n_games,
            "phi_score": float(phi_score),
        }
    finally:
        theta_model.train(was_theta)
        phi_model.train(was_phi)


def _soft_reset_exploiter(
    phi_model: torch.nn.Module,
    phi_target: torch.nn.Module,
    theta_model: torch.nn.Module,
    *,
    noise_scale: float = 0.10,
) -> None:
    """Warm-reset exploiter phi from theta's torso with fresh output heads & weight noise."""
    with torch.no_grad():
        phi_model.load_state_dict(theta_model.state_dict())
        for name, param in phi_model.named_parameters():
            if any(h in name for h in ("v_head", "sigma_head", "field_head", "place_head", "pass_head", "move_q", "move_k")):
                if "sigma_head.bias" in name:
                    param.fill_(-0.5)
                elif ("field_head.weight" in name or "move_q.weight" in name or "move_k.weight" in name) and param.ndim >= 2:
                    torch.nn.init.xavier_uniform_(param)
                else:
                    param.zero_()
            elif param.ndim >= 2:
                param.add_(torch.randn_like(param) * (noise_scale * param.std().clamp(min=1e-4)))
        phi_target.load_state_dict(phi_model.state_dict())


def evaluate_posthoc_exploiter(
    game: Game,
    frozen_theta: torch.nn.Module,
    device: torch.device,
    *,
    rounds: int = 10,
    evals_per_round: int = 2400,
    train_steps: int = 100,
    field_weight: float = 0.05,
    seed: int = 999,
    n_eval_openings: int = 50,
    tau_eval: float = 0.025,
) -> dict[str, float]:
    """Train a held-out fresh exploiter against frozen_theta and measure color-balanced win score."""
    was_theta = frozen_theta.training
    frozen_theta.eval()
    try:
        rng = np.random.default_rng(seed)
        with torch.random.fork_rng():
            torch.manual_seed(seed)
            phi = BoardTransformer(
                game,
                d_model=frozen_theta.d_model,
                n_heads=frozen_theta.blocks[0].attn.n_heads if hasattr(frozen_theta, "blocks") else 4,
                depth=frozen_theta.depth,
                weight_tied=frozen_theta.weight_tied,
                grad_steps=frozen_theta.grad_steps,
            ).to(device)
            with torch.no_grad():
                for p in phi.parameters():
                    if p.requires_grad and p.ndim >= 2:
                        torch.nn.init.normal_(p, mean=0.0, std=0.02)
            phi_tgt = copy.deepcopy(phi).to(device)
            phi_tgt.eval()
            phi_tgt.requires_grad_(False)
            phi_opt = torch.optim.AdamW(phi.parameters(), lr=1.5e-3, weight_decay=1e-4)

        phi_buf: deque[Trajectory] = deque(maxlen=6000)
        slots = _new_adv_slots(game, 64)
        for sl in slots:
            sl["greedy_theta"] = True

        for r in range(rounds):
            frac = r / max(1, rounds - 1)
            tau = _anneal_exp(0.15, 0.025, frac)
            tau_phi = _anneal_exp(0.45, 0.12, frac)
            trajs, _, _ = _play_adversarial_games(
                game, frozen_theta, phi, device,
                eval_budget=evals_per_round, tau_theta=tau_eval, tau_phi=tau_phi,
                rng=rng, active=slots,
            )
            phi_buf.extend(trajs)
            if not phi_buf:
                continue
            phi.train()
            for _ in range(train_steps):
                phi_opt.zero_grad(set_to_none=True)
                idxs = rng.integers(0, len(phi_buf), size=min(64, len(phi_buf)))
                batch = [phi_buf[int(idx)] for idx in idxs]
                res = batch_exploiter_td_loss(
                    phi, phi_tgt, batch, tau, device, huber_delta=0.5, field_weight=field_weight,
                )
                if not res["loss"].requires_grad:
                    continue
                res["loss"].backward()
                torch.nn.utils.clip_grad_norm_(phi.parameters(), 1.0)
                phi_opt.step()
                with torch.no_grad():
                    for pt, ps in zip(phi_tgt.parameters(), phi.parameters()):
                        pt.lerp_(ps, 0.08)

        openings = generate_diverse_openings(game, n_eval_openings, plies=4, seed=2027)
        a_phi = PolicyAgent(game, phi, device, tau=tau_eval, search_evals=0)
        a_theta = PolicyAgent(game, frozen_theta, device, tau=tau_eval, search_evals=0)
        match = play_paired_match(game, a_phi, a_theta, openings)
        return {
            "heldout_exploiter_score": float(match["score_a"]),
            "heldout_exploiter_wins": float(match["wins_a"]),
            "heldout_exploiter_draws": float(match["draws"]),
            "heldout_exploiter_losses": float(match["losses_a"]),
        }
    finally:
        frozen_theta.train(was_theta)


@torch.no_grad()
def _play_nosearch_games(
    game: Game,
    model: torch.nn.Module,
    device: torch.device,
    *,
    eval_budget: int,
    tau_play: float,
    rng: np.random.Generator,
    active: list[dict] | RustBatchedEnv | None = None,
    n_parallel: int = 64,
) -> tuple[list[Trajectory], int]:
    """Generate complete off-policy games using only direct policy network sampling (1 eval/move)."""
    if isinstance(active, RustBatchedEnv) or (active is None and can_use_rust(game)):
        handle = active if isinstance(active, RustBatchedEnv) else None
        return play_nosearch_games_rust(
            game, model, device, eval_budget=eval_budget, tau_play=tau_play,
            env_handle=handle, n_parallel=n_parallel,
        )
    was_training = model.training
    model.eval()
    try:
        completed: list[Trajectory] = []
        if active is None:
            active = _new_nosearch_slots(game, n_parallel)
        evals = 0
        while evals < eval_budget:
            rem = eval_budget - evals
            batch_slots = active[:min(len(active), rem)]
            cur_states = [slot["states"][-1] for slot in batch_slots]
            tok_np = np.stack([game.encode_tokens(s) for s in cur_states], axis=0)
            msk_np = np.stack([game.legal_mask(s) for s in cur_states], axis=0)
            out = model(
                torch.from_numpy(tok_np).to(device),
                torch.from_numpy(msk_np).to(device),
                tau=tau_play,
            )
            pi_np = out["pi"].cpu().numpy()
            evals += len(cur_states)

            for i, slot in enumerate(batch_slots):
                acts = game.legal_actions(cur_states[i])
                probs = pi_np[i, list(acts)]
                probs = probs / max(1e-12, float(np.sum(probs)))
                act = int(rng.choice(acts, p=probs))
                slot["tokens"].append(tok_np[i])
                slot["masks"].append(msk_np[i])
                slot["actions"].append(act)
                nxt = game.step(cur_states[i], act)
                term = game.terminal_value(nxt)
                if term is not None:
                    term_tok = game.terminal_field_tokens(nxt)
                    completed.append(Trajectory(
                        tokens=np.stack(slot["tokens"], axis=0),
                        legal_masks=np.stack(slot["masks"], axis=0),
                        actions=np.array(slot["actions"], dtype=np.int64),
                        terminal_val=float(term),
                        terminal_tokens_even=term_tok,
                        terminal_tokens_odd=game.flip_tokens(term_tok),
                    ))
                    active[i] = {"states": [game.initial_state()], "tokens": [], "masks": [], "actions": []}
                else:
                    slot["states"].append(nxt)
        return completed, evals
    finally:
        model.train(was_training)


@torch.no_grad()
def _play_uncertainty_fork_games(
    game: Game,
    model: torch.nn.Module,
    device: torch.device,
    *,
    eval_budget: int,
    tau_play: float,
    tau_fork: float = 1.0,
    rng: np.random.Generator,
    active: list[dict] | None = None,
    n_parallel: int = 64,
) -> tuple[list[Trajectory], int]:
    """Arm 2 v2: 50% eval budget for anchor full games + 50% budget for sigma-proportional
    counterfactual terminal rollouts (zero if-else thresholds, 100% terminal-anchored).
    """
    was_training = model.training
    model.eval()
    try:
        completed: list[Trajectory] = []
        if active is None:
            active = _new_nosearch_slots(game, n_parallel)

        anchor_budget = eval_budget // 2
        candidates: list[tuple[tuple[int, int], float]] = []
        evals = 0

        # Phase 1: Anchor full games from initial_state() and record per-state sigma
        while evals < anchor_budget:
            rem = anchor_budget - evals
            batch_slots = active[:min(len(active), rem)]
            cur_states = [slot["states"][-1] for slot in batch_slots]
            tok_np = np.stack([game.encode_tokens(s) for s in cur_states], axis=0)
            msk_np = np.stack([game.legal_mask(s) for s in cur_states], axis=0)
            out = model(
                torch.from_numpy(tok_np).to(device),
                torch.from_numpy(msk_np).to(device),
                tau=tau_play,
            )
            pi_np = out["pi"].cpu().numpy()
            sig_np = out["sigma"].cpu().numpy()
            evals += len(cur_states)

            for i, slot in enumerate(batch_slots):
                s = cur_states[i]
                candidates.append((s, float(sig_np[i])))
                acts = game.legal_actions(s)
                probs = pi_np[i, list(acts)]
                probs = probs / max(1e-12, float(np.sum(probs)))
                act = int(rng.choice(acts, p=probs))
                slot["tokens"].append(tok_np[i])
                slot["masks"].append(msk_np[i])
                slot["actions"].append(act)
                nxt = game.step(s, act)
                term = game.terminal_value(nxt)
                if term is not None:
                    term_tok = game.terminal_field_tokens(nxt)
                    completed.append(Trajectory(
                        tokens=np.stack(slot["tokens"], axis=0),
                        legal_masks=np.stack(slot["masks"], axis=0),
                        actions=np.array(slot["actions"], dtype=np.int64),
                        terminal_val=float(term),
                        terminal_tokens_even=term_tok,
                        terminal_tokens_odd=game.flip_tokens(term_tok),
                    ))
                    active[i] = {"states": [game.initial_state()], "tokens": [], "masks": [], "actions": []}
                else:
                    slot["states"].append(nxt)

        # Phase 2: Uncertainty-proportional counterfactual forks to exact terminal outcomes
        if evals >= eval_budget:
            return completed, evals

        if candidates:
            cand_states = [c[0] for c in candidates]
            w = np.array([c[1] for c in candidates], dtype=np.float64)
            w_sum = float(np.sum(w))
            cand_probs = (w / w_sum) if w_sum > 0.0 else np.full(len(w), 1.0 / len(w))
        else:
            cand_states = [game.initial_state()]
            cand_probs = np.array([1.0], dtype=np.float64)

        def _draw_fork_slot() -> dict:
            idx = int(rng.choice(len(cand_states), p=cand_probs))
            return {"states": [cand_states[idx]], "tokens": [], "masks": [], "actions": [], "is_fork_step": True}

        fork_slots = [_draw_fork_slot() for _ in range(n_parallel)]
        while evals < eval_budget:
            rem = eval_budget - evals
            batch_slots = fork_slots[:min(len(fork_slots), rem)]
            cur_states = [slot["states"][-1] for slot in batch_slots]
            tok_np = np.stack([game.encode_tokens(s) for s in cur_states], axis=0)
            msk_np = np.stack([game.legal_mask(s) for s in cur_states], axis=0)
            out = model(
                torch.from_numpy(tok_np).to(device),
                torch.from_numpy(msk_np).to(device),
                tau=tau_play,
            )
            u_np = out["u"].cpu().numpy()
            evals += len(cur_states)

            for i, slot in enumerate(batch_slots):
                s = cur_states[i]
                acts = game.legal_actions(s)
                u_acts = u_np[i, list(acts)]
                temp = tau_fork if slot["is_fork_step"] else tau_play
                scaled = (u_acts - float(np.max(u_acts))) / temp
                probs = np.exp(scaled)
                probs = probs / max(1e-12, float(np.sum(probs)))
                act = int(rng.choice(acts, p=probs))
                slot["is_fork_step"] = False
                slot["tokens"].append(tok_np[i])
                slot["masks"].append(msk_np[i])
                slot["actions"].append(act)
                nxt = game.step(s, act)
                term = game.terminal_value(nxt)
                if term is not None:
                    term_tok = game.terminal_field_tokens(nxt)
                    completed.append(Trajectory(
                        tokens=np.stack(slot["tokens"], axis=0),
                        legal_masks=np.stack(slot["masks"], axis=0),
                        actions=np.array(slot["actions"], dtype=np.int64),
                        terminal_val=float(term),
                        terminal_tokens_even=term_tok,
                        terminal_tokens_odd=game.flip_tokens(term_tok),
                    ))
                    fork_slots[i] = _draw_fork_slot()
                else:
                    slot["states"].append(nxt)

        return completed, evals
    finally:
        model.train(was_training)


@torch.no_grad()
def _play_paired_counterfactual_games(
    game: Game,
    model: torch.nn.Module,
    device: torch.device,
    *,
    eval_budget: int,
    tau_play: float,
    tau_fork: float = 0.5,
    rng: np.random.Generator,
    active: list[dict] | None = None,
    n_parallel: int = 64,
) -> tuple[list[tuple[Trajectory, Trajectory | None]], int]:
    """Generate paired trajectories: 1 full root-to-terminal main game followed immediately
    by 1 counterfactual terminal rollout forked from a sigma-sampled state s_k with a'_k != a_k.
    Eliminates budget-split hyperparameters and cross-round candidate pools.
    """
    was_training = model.training
    model.eval()
    try:
        completed_pairs: list[tuple[Trajectory, Trajectory | None]] = []
        if active is None:
            active = _new_paired_slots(game, n_parallel)
        evals = 0
        while evals < eval_budget:
            rem = eval_budget - evals
            batch_slots = active[:min(len(active), rem)]
            cur_states = [slot["state"] for slot in batch_slots]
            tok_np = np.stack([game.encode_tokens(s) for s in cur_states], axis=0)
            msk_np = np.stack([game.legal_mask(s) for s in cur_states], axis=0)
            out = model(
                torch.from_numpy(tok_np).to(device),
                torch.from_numpy(msk_np).to(device),
                tau=tau_play,
            )
            pi_np = out["pi"].cpu().numpy()
            sig_np = out["sigma"].cpu().numpy()
            u_np = out["u"].cpu().numpy()
            evals += len(cur_states)

            for i, slot in enumerate(batch_slots):
                s = cur_states[i]
                acts = game.legal_actions(s)
                probs = pi_np[i, list(acts)]
                probs = probs / max(1e-12, float(np.sum(probs)))
                act = int(rng.choice(acts, p=probs))
                slot["tokens"].append(tok_np[i])
                slot["masks"].append(msk_np[i])
                slot["actions"].append(act)
                if slot["mode"] == "main":
                    slot["states"].append(s)
                    slot["sigmas"].append(float(sig_np[i]))
                    slot["u_vecs"].append(u_np[i])

                nxt = game.step(s, act)
                term = game.terminal_value(nxt)
                if term is None:
                    slot["state"] = nxt
                    continue

                traj = Trajectory(
                    tokens=np.stack(slot["tokens"], axis=0),
                    legal_masks=np.stack(slot["masks"], axis=0),
                    actions=np.array(slot["actions"], dtype=np.int64),
                    terminal_val=float(term),
                )
                if slot["mode"] == "fork":
                    completed_pairs.append((slot["pending_main"], traj))
                    active[i] = _new_paired_slots(game, 1)[0]
                    continue

                # Main game ended: pick one decision step with >= 2 legal actions proportional to sigma
                fork_cands = [t for t, msk in enumerate(slot["masks"]) if int(np.sum(msk)) >= 2]
                if not fork_cands:
                    completed_pairs.append((traj, None))
                    active[i] = _new_paired_slots(game, 1)[0]
                    continue

                w = np.array([slot["sigmas"][t] for t in fork_cands], dtype=np.float64)
                w_sum = float(np.sum(w))
                p_step = (w / w_sum) if w_sum > 0.0 else np.full(len(w), 1.0 / len(w))
                k = fork_cands[int(rng.choice(len(fork_cands), p=p_step))]

                s_k = slot["states"][k]
                tok_k = slot["tokens"][k]
                msk_k = slot["masks"][k]
                a_k = slot["actions"][k]
                u_k = slot["u_vecs"][k]
                alt_acts = [a for a in game.legal_actions(s_k) if a != a_k]
                u_alt = u_k[alt_acts].astype(np.float64)
                scaled = (u_alt - float(np.max(u_alt))) / max(1e-4, tau_fork)
                p_alt = np.exp(scaled)
                p_alt = p_alt / max(1e-12, float(np.sum(p_alt)))
                a_alt = int(rng.choice(alt_acts, p=p_alt))

                nxt_fork = game.step(s_k, a_alt)
                term_fork = game.terminal_value(nxt_fork)
                if term_fork is not None:
                    fork_traj = Trajectory(
                        tokens=tok_k[None, :],
                        legal_masks=msk_k[None, :],
                        actions=np.array([a_alt], dtype=np.int64),
                        terminal_val=float(term_fork),
                    )
                    completed_pairs.append((traj, fork_traj))
                    active[i] = _new_paired_slots(game, 1)[0]
                else:
                    active[i] = {
                        "mode": "fork",
                        "state": nxt_fork,
                        "states": [],
                        "tokens": [tok_k],
                        "masks": [msk_k],
                        "actions": [a_alt],
                        "sigmas": [],
                        "u_vecs": [],
                        "pending_main": traj,
                    }

        return completed_pairs, evals
    finally:
        model.train(was_training)


def _play_search_games(
    game: Game,
    model: torch.nn.Module,
    device: torch.device,
    *,
    arm: str,
    eval_budget: int,
    n_evals_per_move: int,
    leaves_per_step: int,
    tau: float,
    tau_play: float,
    rng: np.random.Generator,
    active: list[dict] | None = None,
    n_parallel: int = 4,
    dirichlet_alpha: float | None = 0.3,
) -> tuple[list[Trajectory], list[tuple[np.ndarray, np.ndarray, np.ndarray, float]], list[tuple[tuple[int, int], int, tuple[int, int], float | None]], int]:
    """Generate complete search games up to `eval_budget` total NN evaluations (persistent active slots)."""
    completed_trajs: list[Trajectory] = []
    az_samples: list[tuple[np.ndarray, np.ndarray, np.ndarray, float]] = []
    harvested_edges: list[tuple[tuple[int, int], int, tuple[int, int], float | None]] = []

    if active is None:
        active = _new_search_slots(game, n_parallel)
    n_slots = len(active)
    evals = 0
    while evals < eval_budget:
        cur_states = [slot["state"] for slot in active]
        per_root = min(n_evals_per_move, max(4, (eval_budget - evals + n_slots - 1) // n_slots))
        if arm == "az":
            pis, used = az_search_batch(
                game, cur_states, model, device,
                n_evals_per_root=per_root, leaves_per_step=leaves_per_step,
                dirichlet_alpha=dirichlet_alpha, add_noise=True, rng=rng, tau_model=tau,
            )
        else:
            pis, _, edges, used = free_energy_search_batch(
                game, cur_states, model, device,
                n_evals_per_root=per_root, leaves_per_step=leaves_per_step,
                tau=tau,
            )
            harvested_edges.extend(edges)
        evals += used

        for i, slot in enumerate(active):
            s = slot["state"]
            tok = game.encode_tokens(s)
            msk = game.legal_mask(s)
            pi_full = pis[i]
            act = _sample_action(pi_full, tau_play if arm == "mf_full" else max(0.25, tau_play * 2.0), rng)
            slot["tokens"].append(tok)
            slot["masks"].append(msk)
            slot["actions"].append(act)
            slot["pis"].append(pi_full.astype(np.float32))
            nxt = game.step(s, act)
            term = game.terminal_value(nxt)
            if term is not None:
                length = len(slot["actions"])
                for idx in range(length):
                    sign = -1.0 if ((length - 1 - idx) % 2 == 0) else 1.0
                    az_samples.append((slot["tokens"][idx], slot["masks"][idx], slot["pis"][idx], sign * float(term)))
                completed_trajs.append(Trajectory(
                    tokens=np.stack(slot["tokens"], axis=0),
                    legal_masks=np.stack(slot["masks"], axis=0),
                    actions=np.array(slot["actions"], dtype=np.int64),
                    terminal_val=float(term),
                ))
                active[i] = {"state": game.initial_state(), "tokens": [], "masks": [], "actions": [], "pis": []}
            else:
                slot["state"] = nxt

    return completed_trajs, az_samples, harvested_edges, evals


def run_arm(
    game: Game,
    truth: dict[tuple[int, int], int] | None,
    eval_set: EvalSet | None,
    cfg: ArmConfig,
    *,
    seed: int,
    rounds: int,
    evals_per_round: int,
    train_steps_per_round: int,
    device: torch.device,
    eval_every: int = 4,
    double_k_eval: bool = False,
    checkpoint_path: str | None = None,
    checkpoint_every: int = 0,
) -> dict:
    """Train a single (game, arm, seed) run and return history, final model, and trajectory shard."""
    torch.manual_seed(seed)
    np.random.seed(seed)
    rng = np.random.default_rng(seed)

    model = BoardTransformer(
        game,
        d_model=cfg.d_model,
        n_heads=cfg.n_heads,
        depth=cfg.depth,
        weight_tied=cfg.weight_tied,
        grad_steps=cfg.grad_steps,
    ).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    target_model = None
    phi_model = None
    phi_target = None
    phi_opt = None
    if cfg.arm in ("naive_td", "pgrm_l1", "pgrm_l2", "shuffled_field"):
        target_model = copy.deepcopy(model).to(device)
        target_model.eval()
        target_model.requires_grad_(False)
    if cfg.arm == "pgrm_l2":
        phi_model = BoardTransformer(
            game,
            d_model=cfg.d_model,
            n_heads=cfg.n_heads,
            depth=cfg.depth,
            weight_tied=cfg.weight_tied,
            grad_steps=cfg.grad_steps,
        ).to(device)
        phi_target = copy.deepcopy(phi_model).to(device)
        phi_target.eval()
        phi_target.requires_grad_(False)
        phi_opt = torch.optim.AdamW(phi_model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)

    traj_buf: deque[Trajectory] = deque(maxlen=20000)
    adv_buf: deque[Trajectory] = deque(maxlen=8000)
    adv_win_buf: deque[Trajectory] = deque(maxlen=4000)
    phi_buf: deque[Trajectory] = deque(maxlen=6000)
    pair_buf: deque[tuple[Trajectory, Trajectory | None]] = deque(maxlen=10000)
    edge_buf: deque[tuple[tuple[int, int], int, tuple[int, int], float | None]] = deque(maxlen=65536)
    az_buf: deque[tuple[np.ndarray, np.ndarray, np.ndarray, float]] = deque(maxlen=24000)

    nosearch_slots = (
        RustBatchedEnv(game, 64)
        if (cfg.arm in ("naive_td", "pgrm_l1", "shuffled_field") and can_use_rust(game))
        else (
            _new_nosearch_slots(game, 64)
            if cfg.arm in ("mf_nosearch", "mf_full", "naive_td", "pgrm_l1", "pgrm_l2", "shuffled_field")
            else None
        )
    )
    adv_slots = _new_adv_slots(game, 64) if cfg.arm == "pgrm_l2" else None
    pair_slots = _new_paired_slots(game, 64) if cfg.arm == "mf_pair" else None
    search_slots = _new_search_slots(game, cfg.search_n_parallel if cfg.arm == "az_fixed" else 4) if cfg.arm in ("az", "az_fixed") else None

    cum_evals = 0
    wall_start = perf_counter()
    history: list[dict] = []
    latest_loss = 0.0
    phi_resets = 0
    rounds_since_reset = 0
    low_score_streak = 0
    last_phi_score = 0.5

    for r in range(rounds):
        frac = r / max(1, rounds - 1)
        tau = _anneal_exp(cfg.tau_start, cfg.tau_end, frac)
        tau_play = _anneal_exp(cfg.tau_play_start, cfg.tau_play_end, frac)

        # 1. Data collection under exact NN evaluation budget (persistent slots across rounds)
        if cfg.arm in ("mf_nosearch", "naive_td", "pgrm_l1", "shuffled_field"):
            new_trajs, used = _play_nosearch_games(
                game, model, device, eval_budget=evals_per_round,
                tau_play=tau_play, rng=rng, active=nosearch_slots,
            )
            traj_buf.extend(new_trajs)
            cum_evals += used
        elif cfg.arm == "pgrm_l2":
            assert phi_model is not None and phi_target is not None and phi_opt is not None
            adv_budget = 0 if r < 2 else int(round(evals_per_round * cfg.adv_eval_frac))
            sp_budget = evals_per_round - adv_budget
            new_sp, used_sp = _play_nosearch_games(
                game, model, device, eval_budget=sp_budget,
                tau_play=tau_play, rng=rng, active=nosearch_slots,
            )
            traj_buf.extend(new_sp)
            used_adv = 0
            if adv_budget > 0:
                new_adv, used_adv, adv_stats = _play_adversarial_games(
                    game, model, phi_model, device,
                    eval_budget=adv_budget, tau_theta=cfg.tau_theta_adv,
                    tau_phi=max(0.20, tau_play * 1.25), rng=rng, active=adv_slots,
                )
                adv_buf.extend(new_adv)
                phi_buf.extend(new_adv)
                for tr in new_adv:
                    if (tr.phi_outcome or 0.0) > 0.0:
                        adv_win_buf.append(tr)
                rounds_since_reset += 1
                if adv_stats["phi_games"] >= 8 and rounds_since_reset >= cfg.phi_min_grace_rounds:
                    last_phi_score = adv_stats["phi_score"]
                    low_score_streak = (low_score_streak + 1) if last_phi_score < 0.30 else 0
                elif adv_stats["phi_games"] >= 8:
                    last_phi_score = adv_stats["phi_score"]
                    low_score_streak = 0
                if r >= 4 and (
                    rounds_since_reset >= cfg.phi_reset_rounds
                    or (rounds_since_reset >= cfg.phi_min_grace_rounds and low_score_streak >= 2)
                ):
                    _soft_reset_exploiter(phi_model, phi_target, model, noise_scale=0.10)
                    phi_opt = torch.optim.AdamW(phi_model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
                    keep_n = max(32, len(phi_buf) // 4)
                    keep_trajs = list(phi_buf)[-keep_n:]
                    phi_buf.clear()
                    phi_buf.extend(keep_trajs)
                    rounds_since_reset = 0
                    low_score_streak = 0
                    phi_resets += 1
                if len(phi_buf) > 0:
                    phi_model.train()
                    n_phi_steps = max(16, int(round(train_steps_per_round * cfg.phi_steps_ratio)))
                    for _ in range(n_phi_steps):
                        phi_opt.zero_grad(set_to_none=True)
                        p_idxs = rng.integers(0, len(phi_buf), size=min(64, len(phi_buf)))
                        p_batch = [phi_buf[int(idx)] for idx in p_idxs]
                        p_res = batch_exploiter_td_loss(
                            phi_model, phi_target, p_batch, tau, device,
                            huber_delta=cfg.huber_delta, field_weight=cfg.field_weight,
                        )
                        if not p_res["loss"].requires_grad:
                            continue
                        p_res["loss"].backward()
                        torch.nn.utils.clip_grad_norm_(phi_model.parameters(), 1.0)
                        phi_opt.step()
                        with torch.no_grad():
                            for pt, ps in zip(phi_target.parameters(), phi_model.parameters()):
                                pt.lerp_(ps, 0.08)
            cum_evals += used_sp + used_adv
        elif cfg.arm == "mf_full":
            new_trajs, used = _play_uncertainty_fork_games(
                game, model, device, eval_budget=evals_per_round,
                tau_play=tau_play, tau_fork=1.0, rng=rng, active=nosearch_slots,
            )
            traj_buf.extend(new_trajs)
            cum_evals += used
        elif cfg.arm == "mf_pair":
            new_pairs, used = _play_paired_counterfactual_games(
                game, model, device, eval_budget=evals_per_round,
                tau_play=tau_play, tau_fork=cfg.tau_fork, rng=rng, active=pair_slots,
            )
            pair_buf.extend(new_pairs)
            cum_evals += used
        elif cfg.arm == "az_fixed":
            new_trajs, new_az, new_edges, used = _play_search_games(
                game, model, device, arm="az", eval_budget=evals_per_round,
                n_evals_per_move=cfg.n_evals_per_move, leaves_per_step=1,
                tau=1.0, tau_play=tau_play, rng=rng, active=search_slots,
                dirichlet_alpha=None,
            )
            traj_buf.extend(new_trajs)
            az_buf.extend(new_az)
            edge_buf.extend(new_edges)
            cum_evals += used
        else:
            new_trajs, new_az, new_edges, used = _play_search_games(
                game, model, device, arm=cfg.arm, eval_budget=evals_per_round,
                n_evals_per_move=cfg.n_evals_per_move, leaves_per_step=cfg.leaves_per_step,
                tau=tau, tau_play=tau_play, rng=rng, active=search_slots,
                dirichlet_alpha=cfg.dirichlet_alpha,
            )
            traj_buf.extend(new_trajs)
            az_buf.extend(new_az)
            edge_buf.extend(new_edges)
            cum_evals += used

        # 2. Training updates
        model.train()
        losses = []
        if cfg.arm == "az_fixed":
            # Prevent severe early-round replay overfitting when buffer holds few games
            n_steps = min(train_steps_per_round, max(16, len(az_buf) // 16))
        else:
            n_steps = train_steps_per_round

        for _ in range(n_steps):
            optimizer.zero_grad(set_to_none=True)
            if cfg.arm in ("az", "az_fixed"):
                if len(az_buf) == 0:
                    continue
                idxs = rng.integers(0, len(az_buf), size=min(256, len(az_buf)))
                batch = [az_buf[int(idx)] for idx in idxs]
                tok = torch.from_numpy(np.stack([b[0] for b in batch], axis=0)).to(device)
                msk = torch.from_numpy(np.stack([b[1] for b in batch], axis=0)).to(device)
                pi_tgt = torch.from_numpy(np.stack([b[2] for b in batch], axis=0)).to(device)
                z_tgt = torch.tensor([b[3] for b in batch], dtype=torch.float32, device=device)

                out = model(tok, msk, tau=1.0 if cfg.arm == "az_fixed" else tau)
                v_loss = F.mse_loss(out["v"], z_tgt)
                pi_loss = -(pi_tgt * out["log_pi"].masked_fill(~msk, 0.0)).sum(dim=-1).mean()
                loss = v_loss + pi_loss
            elif cfg.arm == "mf_pair":
                if len(pair_buf) == 0:
                    continue
                idxs = rng.integers(0, len(pair_buf), size=min(32, len(pair_buf)))
                batch_trajs: list[Trajectory] = []
                for idx in idxs:
                    main_t, fork_t = pair_buf[int(idx)]
                    batch_trajs.append(main_t)
                    if fork_t is not None:
                        batch_trajs.append(fork_t)
                res = batch_subtrajectory_loss(
                    model, batch_trajs, tau, device,
                    lam=cfg.lam, huber_delta=cfg.huber_delta, sigma_mode=cfg.sigma_mode,
                )
                loss = res["loss"]
            elif cfg.arm in ("naive_td", "pgrm_l1", "pgrm_l2", "shuffled_field"):
                if len(traj_buf) == 0:
                    continue
                if cfg.arm == "pgrm_l2" and len(adv_buf) > 0:
                    sp_idxs = rng.integers(0, len(traj_buf), size=40)
                    batch_trajs = [traj_buf[int(idx)] for idx in sp_idxs]
                    win_src = adv_win_buf if len(adv_win_buf) > 0 else adv_buf
                    w_idxs = rng.integers(0, len(win_src), size=12)
                    batch_trajs.extend(win_src[int(idx)] for idx in w_idxs)
                    a_idxs = rng.integers(0, len(adv_buf), size=12)
                    batch_trajs.extend(adv_buf[int(idx)] for idx in a_idxs)
                else:
                    idxs = rng.integers(0, len(traj_buf), size=min(cfg.td_batch_trajs, len(traj_buf)))
                    batch_trajs = [traj_buf[int(idx)] for idx in idxs]
                assert target_model is not None
                fw = cfg.field_weight if cfg.arm in ("pgrm_l1", "pgrm_l2", "shuffled_field") else 0.0
                res = batch_td1_loss(
                    model, target_model, batch_trajs, tau, device,
                    huber_delta=cfg.huber_delta, field_weight=fw,
                    shuffle_field=(cfg.arm == "shuffled_field"),
                )
                loss = res["loss"]
            else:  # mf_nosearch and mf_full both train via unified exact conservation loss
                if len(traj_buf) == 0:
                    continue
                idxs = rng.integers(0, len(traj_buf), size=min(64, len(traj_buf)))
                batch_trajs = [traj_buf[int(idx)] for idx in idxs]
                res = batch_subtrajectory_loss(
                    model, batch_trajs, tau, device,
                    lam=cfg.lam, huber_delta=cfg.huber_delta, sigma_mode=cfg.sigma_mode,
                )
                loss = res["loss"]

            if not loss.requires_grad:
                continue
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            if target_model is not None:
                with torch.no_grad():
                    for p_t, p_s in zip(target_model.parameters(), model.parameters()):
                        p_t.lerp_(p_s, 0.05)
            losses.append(float(loss.item()))

        if losses:
            latest_loss = float(np.mean(losses))

        # 3. Periodic pure-NN evaluation + WebSocket keepalive log
        if (r + 1) % eval_every == 0 or r == rounds - 1:
            n_trajs_logged = (
                sum(1 + (1 if f is not None else 0) for _, f in pair_buf)
                if cfg.arm == "mf_pair"
                else len(traj_buf)
            )
            entry: dict = {
                "round": r + 1,
                "cum_nn_evals": cum_evals,
                "wall_seconds": perf_counter() - wall_start,
                "tau": tau,
                "train_loss": latest_loss,
                "n_trajs": n_trajs_logged,
            }
            if cfg.arm == "pgrm_l2":
                entry["phi_score"] = last_phi_score
                entry["phi_resets"] = phi_resets
                entry["adv_win_count"] = len(adv_win_buf)
            if truth is not None and eval_set is not None:
                eval_tau = 1.0 if cfg.arm == "az_fixed" else tau
                metrics = evaluate_policy(
                    game, model, truth, eval_set, device, tau=eval_tau,
                    compute_exploitability=True,
                )
                entry.update(metrics)
                if double_k_eval and cfg.weight_tied:
                    m2 = evaluate_policy(
                        game, model, truth, eval_set, device, tau=eval_tau,
                        n_iters=cfg.depth * 2, compute_exploitability=True,
                    )
                    entry["k2_exploitability"] = m2["exploitability"]
                    entry["k2_move_regret"] = m2["move_regret"]
                    entry["k2_val_class_err"] = m2["val_class_err"]
                print(
                    f"  [{game.name}|{cfg.arm}{'|deq' if cfg.weight_tied else ''}|s{seed}] "
                    f"r={r+1}/{rounds} expl={metrics['exploitability']:.2f} "
                    f"err={metrics['val_class_err']:.3f} reg={metrics['move_regret']:.3f} "
                    f"loss={latest_loss:.4f} trajs={n_trajs_logged} t={entry['wall_seconds']:.1f}s",
                    flush=True,
                )
            else:
                print(
                    f"  [{game.name}|{cfg.arm}|s{seed}] "
                    f"r={r+1}/{rounds} loss={latest_loss:.4f} trajs={n_trajs_logged} t={entry['wall_seconds']:.1f}s",
                    flush=True,
                )
            history.append(entry)
        if checkpoint_path is not None and checkpoint_every > 0 and ((r + 1) % checkpoint_every == 0 or r == rounds - 1):
            torch.save(model.state_dict(), checkpoint_path)

    trajs_out = (
        [t for main_t, fork_t in pair_buf for t in ((main_t, fork_t) if fork_t is not None else (main_t,))]
        if cfg.arm == "mf_pair"
        else list(traj_buf)
    )
    return {
        "arm": cfg.arm,
        "seed": seed,
        "weight_tied": cfg.weight_tied,
        "param_count": sum(p.numel() for p in model.parameters()),
        "history": history,
        "model": model,
        "trajectories": trajs_out,
        "adv_win_trajectories": list(adv_win_buf),
    }
