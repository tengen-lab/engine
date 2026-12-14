"""Rule, network and statistical checks for schema-3 game records."""

from collections import Counter, defaultdict
from contextvars import ContextVar
import copy
from dataclasses import dataclass
import math
import secrets
from time import perf_counter
from typing import Any

import numpy as np
import torch

from minimax_flow.device_check import _rule as DEVICE_CHECK_RULE, tolerance
from minimax_flow.pb_bvw import (
    _forward_model,
    _new_sp_slot,
    compute_fast_move_temp,
    finished_game_rows,
    gumbel_search_batch,
)
from minimax_flow.shard_records import PRECISIONS, SOURCES, game_fingerprint, read_shard
from small_exact.py_gumbel import (
    _GNode,
    _admissible_gumbel_edges,
    _compute_root_ews_log_work,
    _compute_v_mix_and_completed,
    _softmax_list,
)


def require(condition, message):
    if not condition:
        raise ValueError(message)


_numeric = ContextVar("shard_numeric_discrepancies")


def close(actual, expected, measured, cfg, field, *, factor=1.0):
    d = float(np.max(np.abs(np.asarray(actual) - np.asarray(expected))))
    measurement = _numeric.get()
    tol = tolerance(measured, cfg, measurement["precision"]) * factor
    ratio = float(d / tol)
    if ratio > measurement["max_ratio"] or not np.isfinite(ratio):
        measurement["max_ratio"] = ratio
        if not d <= tol:
            measurement["reason"] = f"{field}: difference={d:.8g}, measured={measured:.8g}, tolerance={tol:.8g}"


def _cached_array(cache, state, compute):
    if cache is None:
        return compute(state)
    try:
        arr = cache.get(state)
    except TypeError:
        return compute(state)
    if arr is None:
        arr = compute(state)
        arr.setflags(write=False)
        cache[state] = arr
    return arr


def _populate_state_caches(game, states, token_cache, mask_cache):
    if token_cache is None or mask_cache is None or not hasattr(game, "encode_and_mask_batch"):
        return
    gdict = getattr(game, "__dict__", {})
    if "encode_tokens" in gdict or "legal_mask" in gdict:
        return
    missing = list(dict.fromkeys(s for s in states if s not in token_cache or s not in mask_cache))
    if not missing:
        return
    toks, msks = game.encode_and_mask_batch(missing)
    toks.setflags(write=False)
    msks.setflags(write=False)
    for i, s in enumerate(missing):
        if s not in token_cache:
            token_cache[s] = toks[i]
        if s not in mask_cache:
            mask_cache[s] = msks[i]


# A deferred audit still needs the measured float32-vs-low-precision spread of each precision for check_root;
# this many roots per precision measure it (one small batch), and a failing check re-measures every root.
DEFERRED_DELTA_PROBE_ROOTS = 16
# With the actor's own root outputs (an exempt shard), the learner forwards only this many full-search roots per
# shard, chosen at random, to check those outputs against an independent PyTorch implementation.
SPOT_ROOTS = 16


class PrefetchCancelled(Exception):
    pass


def _needs_fast_predictions(cfg) -> bool:
    return (
        (cfg.enable_aux_heads and cfg.st_value_weight > 0)
        or cfg.value_target_mode in ("td_lambda_full", "truncate_fast_boot")
        or (cfg.value_target_mode == "vmix" and cfg.train_fast_value_field)
    )


@dataclass(frozen=True)
class BackgroundCheck:
    """``verify_games`` of an exempt shard, run in the prefetch stage before its learning round was leased.

    The learner reuses it only while its lease agrees on every input of the verdict (exempt policy, audit, check
    level, verification config and weights); its duplicate history then only selects the games to admit.
    ``check`` is the ``ShardCheck``, ``error`` the message of the check the shard failed.
    """

    cfg: Any
    model_digest: str
    audit: bool
    check_level: str
    check: "ShardCheck | None"
    error: str | None
    seconds: float


@dataclass(frozen=True)
class PreparedShard:
    meta: dict[str, Any]
    arrays: dict[str, np.ndarray]
    unpacked: list[tuple]
    token_cache: dict[Any, np.ndarray]
    mask_cache: dict[Any, np.ndarray]
    est_bytes: int = 0
    background: BackgroundCheck | None = None


# Per-process secret: the background check and its foreground re-run draw the same spot roots, a producer cannot.
_SPOT_SALT = secrets.randbits(64)


def shard_rng(sha256):
    """The verification stream of one shard, so a background run and its foreground re-run draw the same roots."""
    return np.random.default_rng([int(str(sha256)[:16], 16), _SPOT_SALT])


def prepare_shard(path, game, cfg, target_evals, *, complete=False, cancel_event=None) -> PreparedShard:
    if cancel_event is not None and cancel_event.is_set():
        raise PrefetchCancelled()
    meta, arrays = read_shard(path, game, cfg, target_evals, complete=complete)
    unpacked = list(unpack_games(arrays, game, cfg, cancel_event=cancel_event))
    if cancel_event is not None and cancel_event.is_set():
        raise PrefetchCancelled()
    token_cache: dict[Any, np.ndarray] = {}
    mask_cache: dict[Any, np.ndarray] = {}
    needs_all = cfg.train_fast_value_field or _needs_fast_predictions(cfg)
    _populate_state_caches(
        game,
        (step[1] for steps, *_ in unpacked for step in steps if needs_all or step[4] != 0),
        token_cache,
        mask_cache,
    )
    arr_bytes = sum(int(v.nbytes) for v in arrays.values())
    cache_bytes = len(token_cache) * (game.n_cells * 8 + game.n_actions + 128)
    tuple_bytes = int(len(arrays["steps"])) * 160
    return PreparedShard(
        meta=meta,
        arrays=arrays,
        unpacked=unpacked,
        token_cache=token_cache,
        mask_cache=mask_cache,
        est_bytes=arr_bytes + cache_bytes + tuple_bytes,
    )


@torch.no_grad()
def forward_arrays(
    model,
    tok_np,
    legal_np,
    precision,
    *,
    iters,
    fixed_batch=False,
    measure_delta=True,
    value_bins=3,
):
    device = next(model.parameters()).device
    n_states = len(tok_np)
    tok = torch.from_numpy(tok_np).to(device)
    mask = torch.from_numpy(legal_np).to(device)
    if (
        fixed_batch
        and device.type == "cuda"
        and getattr(model, "_use_buckets", False)
        and n_states < 256
    ):
        pad = 256 - n_states
        tok = torch.cat((tok, tok[:1].expand(pad, -1)))
        mask = torch.cat((mask, mask[:1].expand(pad, -1)))
    dtype = getattr(torch, precision)
    is_cuda = device.type == "cuda"
    if is_cuda:
        prev_m = torch.backends.cuda.matmul.allow_tf32
        prev_c = torch.backends.cudnn.allow_tf32
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
    try:
        with torch.autocast(
            device.type,
            dtype=dtype if dtype != torch.float32 else torch.bfloat16,
            enabled=dtype != torch.float32,
        ):
            low = _forward_model(model, tok, mask, tau=1.0, amp_dtype=None, n_iters=iters)
        high = (
            low
            if (not measure_delta or dtype == torch.float32)
            else _forward_model(model, tok, mask, tau=1.0, amp_dtype=None, n_iters=iters)
        )
    finally:
        if is_cuda:
            torch.backends.cuda.matmul.allow_tf32 = prev_m
            torch.backends.cudnn.allow_tf32 = prev_c

    def values(out):
        lp = out["log_pi"][:n_states].float().cpu().numpy()
        v = out["v"][:n_states].float().flatten().cpu().numpy()
        draw = (
            torch.softmax(out["v_logits"][:n_states].float(), -1)[:, 1]
            .cpu()
            .numpy()
            if value_bins == 3
            else np.zeros(n_states)
        )
        return lp, v, draw

    lo = values(low)
    hi = lo if high is low else values(high)
    result = []
    for i, support in enumerate(legal_np):
        lp = lo[0][i, support].astype(np.float64)
        delta = (
            0.0
            if high is low
            else max(
                np.max(abs(lp - hi[0][i, support])),
                abs(float(lo[1][i]) - hi[1][i]),
                abs(float(lo[2][i]) - hi[2][i]),
            )
        )
        result.append((lp, float(lo[1][i]), float(lo[2][i]), float(delta)))
    return result


def forward(
    game,
    cfg,
    model,
    states,
    precision,
    *,
    leaf=False,
    fixed_batch=False,
    measure_delta=True,
    token_cache=None,
    mask_cache=None,
    cancel_event=None,
):
    iters = cfg.adaptive_loop_leaf_iters if leaf else cfg.adaptive_loop_root_iters
    tok_np = np.stack([_cached_array(token_cache, s, game.encode_tokens) for s in states])
    legal_np = np.stack([_cached_array(mask_cache, s, game.legal_mask) for s in states])
    remote = getattr(model, "forward_verification_batch", None)
    if remote is not None:
        return remote(
            tok_np,
            legal_np,
            precision,
            iters=iters,
            measure_delta=measure_delta,
            value_bins=cfg.value_bins,
            cancel_event=cancel_event,
        )
    return forward_arrays(
        model,
        tok_np,
        legal_np,
        precision,
        iters=iters,
        fixed_batch=fixed_batch,
        measure_delta=measure_delta,
        value_bins=cfg.value_bins,
    )


def rank_p(scores, rng, *, two_sided=False):
    scores = np.asarray(scores)
    # A random position within the tie block gives a continuous uniform rank under exchangeability.
    p = ((scores > scores[0]).sum() + rng.random() * (scores == scores[0]).sum()) / len(
        scores
    )
    return max(np.finfo(float).tiny, 2 * min(p, 1 - p) if two_sided else p)


def p_to_e(p):
    # Calibrator with finite variance: integral_0^1 (3/4) p^(-1/4) dp = 1.
    return 0.75 * p ** (-0.25)


def checked_policy(values, mask):
    require(
        len(values) == int(mask.sum())
        and np.all((values >= 0) & (values <= 1))
        and abs(float(values.sum(dtype=np.float64)) - 1)
        <= 2 * np.finfo(np.float32).eps,
        "policy has incorrect legal support or mass",
    )
    pi = np.zeros(mask.size, dtype=np.float32)
    pi[mask] = values
    return pi


class SearchTree:
    def __init__(self, game, cfg, root, edges, budget):
        self.nodes = []
        self.incoming = [0]
        states = [root]
        require(len(edges) <= 2 * budget, "search exceeds expansion budget")
        # Creation IDs are topological even when a batched expansion appends several siblings.
        for parent, action, child, count in sorted(edges.tolist(), key=lambda e: e[2]):
            require(
                child == len(states) and parent < child and 0 < count <= budget,
                "invalid tree parent, visits or node ID",
            )
            st = states[parent]
            require(
                game.terminal_value(st) is None and action in game.legal_actions(st),
                "illegal tree edge",
            )
            states.append(game.step(st, action))
            self.incoming.append(count)
        for st in states:
            term = game.terminal_value(st)
            acts = [] if term is not None else list(game.legal_actions(st))
            n = len(acts)
            node = _GNode(
                st,
                term is not None,
                term or 0.0,
                0.0,
                1,
                -1.0 if term is None else term,
                1.0 if term is None else term,
                acts,
                [],
                [],
                [0.0] * n,
                [0] * n,
                [-1.0] * n,
                [1.0] * n,
                [None] * n,
            )
            self.nodes.append(node)
        for p, a, c, n in edges.tolist():
            nd = self.nodes[p]
            k = nd.acts.index(a)
            require(nd.children[k] is None, "duplicate tree edge")
            nd.children[k], nd.visits[k] = c, n
        self.use_proof_bounds = cfg.use_proof_bounds
        self.nn_evals_used = sum(not n.is_terminal for n in self.nodes)
        self.synthetic = set()
        root_n = sum(self.nodes[0].visits)
        require(
            self.nn_evals_used <= budget and root_n <= max(1, budget - 1),
            "root visits exceed budget",
        )
        root = self.nodes[0]
        # Proof search refills eliminated (proven) edges; only the still-open set has the initial cap.
        if not cfg.use_proof_bounds:
            require(
                sum(v > 0 for v in root.visits) <= max(2, cfg.max_considered_actions),
                "too many searched root actions",
            )
        if len(root.acts) > 1 and budget > 1:
            require(root_n > 0, "no expansion for a multi-action search")
        for j in reversed(range(len(states))):
            nd = self.nodes[j]
            if nd.is_terminal:
                continue
            for k, c in enumerate(nd.children):
                if c is None:
                    continue
                ch = self.nodes[c]
                forced = (
                    j == 0
                    and len(nd.acts) == 1
                    and ch.is_terminal
                    and game.name
                    in ("gomoku15", "gomoku15_multirule", "othello8", "xiangqi", "go9")
                )
                if cfg.use_proof_bounds or forced:
                    nd.l_child[k], nd.u_child[k] = -ch.u, -ch.l
                    if forced:
                        nd.v_raw = -ch.v_raw
                        self.synthetic.add(j)
                    if (
                        cfg.use_proof_bounds
                        and game.name in ("gomoku15", "gomoku15_multirule")
                        and ch.is_terminal
                        and ch.v_raw == -1
                        and len([x for x in nd.children if x is not None]) == 1
                    ):
                        self.synthetic.add(j)
            nd.l, nd.u = max(nd.l_child), max(nd.u_child)
            if j:
                # Gomoku may attach a proven winning child during the first expansion at no visit cost.
                extra = self.incoming[j] - (
                    1 + sum(nd.visits) - int(j in self.synthetic)
                )
                require(
                    extra >= 0
                    and (extra == 0 or (cfg.use_proof_bounds and nd.l == nd.u)),
                    "tree visits do not conserve",
                )
        self.game, self.cfg = game, cfg

    @classmethod
    def from_xiangqi_proof(cls, data, state, cfg):
        tree = cls.__new__(cls)
        acts, counts, lo, hi = data.acts, data.visits, data.lower, data.upper
        n = len(acts)
        tree.cfg, tree.use_proof_bounds = cfg, cfg.use_proof_bounds
        tree.nn_evals_used = data.nn_evals
        tree.synthetic = {0} if data.forced else set()
        tree.nodes = [
            _GNode(
                state,
                False,
                0.0,
                0.0,
                1,
                max(lo),
                max(hi),
                acts,
                [],
                [],
                [0.0] * n,
                counts,
                lo,
                hi,
                [None] * n,
            )
        ]
        return tree

    def backup(self, outputs):
        delta = max(o[3] for o in outputs.values())
        for i in reversed(range(len(self.nodes))):
            nd = self.nodes[i]
            if nd.is_terminal:
                nd.node_v_sum = self.incoming[i] * nd.v_raw
                continue
            lp, v, _, _ = outputs[i]
            nd.logits, nd.pi_prior = lp.tolist(), _softmax_list(lp.tolist())
            nd.v_raw = (
                nd.l if i == 0 and i in self.synthetic and len(nd.acts) == 1 else v
            )
            for k, c in enumerate(nd.children):
                if c is not None:
                    nd.q_sum[k] = -self.nodes[c].node_v_sum
            extra = self.incoming[i] - 1 - sum(nd.visits)
            if i in self.synthetic:
                nd.node_v_sum = self.incoming[i] * nd.l
            else:
                nd.node_v_sum = nd.v_raw + sum(nd.q_sum) + max(0, extra) * nd.l
        return delta

    def set_root_q(self, edges, root_q):
        nd = self.nodes[0]
        nd.q_sum = [0.0] * len(nd.acts)
        keys = [nd.acts.index(a) for p, a, _, n in edges.tolist() if p == 0 and n]
        for k, q in zip(keys, root_q):
            require(nd.l_child[k] <= q <= nd.u_child[k], "root Q outside proof bounds")
            nd.q_sum[k] = float(q) * nd.visits[k]
        return keys

    def check_root(self, pi, vm, output, edges, root_q):
        cfg, nd = self.cfg, self.nodes[0]
        lp, raw, _, delta = output
        nd.logits, nd.pi_prior = lp.tolist(), _softmax_list(lp.tolist())
        nd.v_raw = nd.l if 0 in self.synthetic and len(nd.acts) == 1 else raw
        keys = self.set_root_q(edges, root_q)
        value, predicted, _ = _compute_v_mix_and_completed(
            nd, cfg.c_visit, cfg.c_scale, cfg.use_proof_bounds
        )
        self.compare_root(pi, vm, delta, value, predicted)
        return keys

    def compare_root(self, pi, vm, delta, value, predicted):
        cfg, nd = self.cfg, self.nodes[0]
        pred_arr = np.asarray(predicted, dtype=np.float64)
        if cfg.use_proof_bounds:
            admissible = np.asarray(_admissible_gumbel_edges(nd))
            require(np.all(pi[~admissible] == 0), "nonzero policy on a disproven move")
        solved = cfg.use_proof_bounds and nd.l == nd.u
        close(vm, value, 0.0 if solved else delta, cfg, "mixed value")
        scale = 1 + abs((cfg.c_visit + max(nd.visits)) * cfg.c_scale)
        close(pi, pred_arr, delta, cfg, "root policy", factor=self.policy_factor())
        visible = (pi >= np.finfo(np.float32).tiny) & (
            pred_arr >= np.finfo(np.float32).tiny
        )
        if visible.any():
            close(
                np.log(pi[visible]),
                np.log(pred_arr[visible]),
                delta,
                cfg,
                "root log policy",
                factor=scale,
            )

    def policy_factor(self):
        root = self.nodes[0]
        if self.cfg.use_proof_bounds and root.l == root.u:
            return 1.0
        return 1 + abs((self.cfg.c_visit + max(root.visits)) * self.cfg.c_scale)


def numerical_ties(distances, resolution):
    # Group symmetrically, including the submitted search. Each group's diameter fits the measured resolution.
    order = np.argsort(distances)
    grouped = np.empty_like(distances)
    start = 0
    while start < len(order):
        low = distances[order[start]]
        end = start + 1
        while end < len(order) and distances[order[end]] - low <= resolution:
            end += 1
        group = order[start:end]
        grouped[group] = distances[group].mean()
        start = end
    return grouped


def search_p(
    game, cfg, model, state, action, pi, value, rng, precision, *, delta, policy_factor
):
    device = next(model.parameters()).device
    # Include the submitted row in the centre so the score treats all K+1 searches symmetrically.
    actions, policies, values, _ = gumbel_search_batch(
        game,
        [state] * 15,
        model,
        device,
        n_evals_per_root=cfg.n_evals_full,
        max_considered_actions=cfg.max_considered_actions,
        c_visit=cfg.c_visit,
        c_scale=cfg.c_scale,
        use_proof_bounds=cfg.use_proof_bounds,
        use_dag=cfg.use_dag,
        amp_dtype=getattr(torch, precision),
        seed=int(rng.integers(1, 2**31)),
    )
    policies = np.vstack([pi, *policies])
    values = np.array([value, *values])
    policy_distance = np.abs(policies - np.median(policies, axis=0)).sum(axis=1)
    value_distance = np.abs(values - np.median(values))
    tol = tolerance(delta, cfg, getattr(torch, precision))
    choices = np.array([action, *actions])
    counts = Counter(choices)
    scores = numerical_ties(policy_distance, tol * policy_factor) + numerical_ties(
        value_distance, tol
    )
    scores += [1 - counts[a] / len(choices) for a in choices]
    return rank_p(scores, rng)


def fast_p(game, cfg, st, action, ply, lp, tau, rng, delta):
    legal_mask = game.legal_mask(st)
    acts = np.flatnonzero(legal_mask)
    if cfg.fast_move_temp_early > 0 or cfg.fast_move_temp_end > 0:
        tau = compute_fast_move_temp(
            ply,
            temp_early=cfg.fast_move_temp_early,
            temp_end=cfg.fast_move_temp_end,
            halflife=cfg.fast_move_temp_halflife,
            board_rows=game.rows,
            board_cols=game.cols,
        )
    if cfg.use_proof_bounds:
        d_valid = np.asarray(
            game.admissible_fast_masks([st], legal_mask[None, :])[0][acts],
            dtype=bool,
        )
    else:
        d_valid = np.ones(len(acts), dtype=bool)
    if cfg.promote_voluntary_end_fast:
        vol_end = np.asarray(
            [game.is_voluntary_end_step(st, int(a), legal_mask) for a in acts],
            dtype=bool,
        )
        unpromoted = d_valid & (~vol_end)
    else:
        unpromoted = d_valid
    k = int(np.searchsorted(acts, action))
    require(
        0 <= k < len(acts) and int(acts[k]) == int(action) and bool(unpromoted[k]),
        "unpromoted voluntary end or disproven fast move",
    )
    if tau <= 1e-4:
        close(lp[k], float(lp[d_valid].max()), delta, cfg, "greedy fast move")
        return None
    probs = np.zeros(len(acts))
    scaled = lp[unpromoted] / tau
    probs[unpromoted] = np.exp(scaled - scaled.max())
    probs /= probs.sum()
    sample = rng.choice(len(acts), 255, p=probs)
    return rank_p(-lp[np.r_[k, sample]], rng, two_sided=True)


def fast_search_p(game, cfg, root, action, ply, pred_pi, tau, rng):
    acts = root.acts
    if cfg.fast_move_temp_early > 0 or cfg.fast_move_temp_end > 0:
        tau = compute_fast_move_temp(
            ply,
            temp_early=cfg.fast_move_temp_early,
            temp_end=cfg.fast_move_temp_end,
            halflife=cfg.fast_move_temp_halflife,
            board_rows=game.rows,
            board_cols=game.cols,
        )
    k = acts.index(action)
    pi_arr = np.asarray(pred_pi, dtype=np.float64)
    valid = (pi_arr > 0.0) & np.isfinite(pi_arr)
    require(bool(valid[k]), "disproven or zero-probability fast search move")
    if tau <= 1e-4 or int(valid.sum()) <= 1:
        if tau <= 1e-4 and root.visits and not (cfg.use_proof_bounds and root.l == root.u):
            require(root.visits[k] > 0, "greedy fast search move was unvisited")
        return None
    probs = np.zeros(len(acts), dtype=np.float64)
    scaled = np.log(pi_arr[valid]) / float(tau)
    probs[valid] = np.exp(scaled - float(scaled.max()))
    probs /= float(probs.sum())
    log_probs = np.full(len(acts), -np.inf, dtype=np.float64)
    pos = probs > 0.0
    log_probs[pos] = np.log(probs[pos])
    sample = rng.choice(len(acts), 255, p=probs)
    return rank_p(-log_probs[np.r_[k, sample]], rng, two_sided=True)


def unpack_games(arrays, game, cfg, *, digests=None, cancel_event=None):
    offsets = dict(moves=0, steps=0, edges=0, policies=0, root_q=0)

    def take(name, n):
        i = offsets[name]
        require(n <= len(arrays[name]) - i, f"truncated {name} array")
        offsets[name] += n
        return arrays[name][i : i + n]

    require(len(arrays["moves"]) == len(arrays["rounds"]), "round/move count mismatch")
    games_list = arrays["games"].tolist()
    steps_arr = arrays["steps"]
    n_steps_arr = len(steps_arr)
    s_modes = steps_arr["mode"].tolist()
    s_precs = steps_arr["precision"].tolist()
    s_nes = steps_arr["edges"].tolist()
    s_inodes = steps_arr["intra"].tolist()
    s_nps = steps_arr["pi_size"].tolist()
    s_nis = steps_arr["intra_size"].tolist()
    s_vals = steps_arr["value"].tolist()
    s_weights = steps_arr["weight"].tolist()

    edges_arr = arrays["edges"]
    is_root_edge = (edges_arr["parent"] == 0) & (edges_arr["visits"] > 0)
    root_edge_csum = [0] + np.cumsum(is_root_edge, dtype=np.int64).tolist()
    bad_q = np.flatnonzero(~(np.abs(arrays["root_q"]) <= 1))
    first_bad_q = int(bad_q[0]) if len(bad_q) else len(arrays["root_q"])

    replayed_batch = None
    if game.name == "xiangqi" and games_list and hasattr(game._core, "xiangqi_replay_games_batch"):
        starts_list = [int(g[2]) for g in games_list]
        lengths_list = [int(g[3]) for g in games_list]
        if (
            all(0 <= s < ln for s, ln in zip(starts_list, lengths_list))
            and sum(lengths_list) == len(arrays["moves"])
            and sum(ln - s for s, ln in zip(starts_list, lengths_list)) == n_steps_arr
        ):
            replayed_batch = game._core.xiangqi_replay_games_batch(
                np.asarray(arrays["moves"], dtype="<u2").tobytes(),
                starts_list,
                lengths_list,
                game.max_moves,
            )

    for g_idx, (rule, source, start, length, result) in enumerate(games_list):
        if cancel_event is not None and (g_idx & 31) == 0 and cancel_event.is_set():
            raise PrefetchCancelled()
        require(
            0 <= rule < (3 if game.name == "gomoku15_multirule" else 1),
            "unknown initial rule",
        )
        require(
            source < len(SOURCES) and start < length, "invalid self-play starting ply"
        )
        label = SOURCES[source]
        if label == "initial":
            require(start == 0, "nonempty initial opening")
        if label in ("random", "balanced"):
            require(start <= cfg.random_opening_max_plies, "opening exceeds recipe")
        if label == "rgsc":
            require(start >= 4 and cfg.rgsc_prob > 0, "invalid regret restart")
        off = offsets["moves"]
        moves = take("moves", length)
        rounds = arrays["rounds"][off : off + length]
        require(
            (rounds >= -1).all()
            and (rounds[start:] >= 0).all()
            and (np.diff(rounds[start:]) >= 0).all(),
            "invalid per-move model round",
        )
        digest = digests[g_idx] if digests is not None else game_fingerprint(game, rule, start, moves)
        replay = None
        replay_base = 0
        term = None
        if replayed_batch is not None:
            batch_item = replayed_batch[g_idx]
            if isinstance(batch_item, str):
                raise ValueError(batch_item)
            replay, term = batch_item
            replay_base = start
        elif game.name == "xiangqi":
            replay = game._core.xiangqi_replay_game(moves.tolist(), game.max_moves)
        steps = []
        if replay is not None:
            for rel_ply, (act, r) in enumerate(zip(moves[start:].tolist(), rounds[start:].tolist())):
                ply = start + rel_ply
                st = replay[ply - replay_base]
                step_idx = offsets["steps"]
                require(step_idx < n_steps_arr, "truncated steps array")
                offsets["steps"] = step_idx + 1
                mode = s_modes[step_idx]
                precision = s_precs[step_idx]
                ne = s_nes[step_idx]
                inode = s_inodes[step_idx]
                np_ = s_nps[step_idx]
                ni = s_nis[step_idx]
                v = s_vals[step_idx]
                w = s_weights[step_idx]
                require(
                    mode <= 2 and precision < len(PRECISIONS),
                    "invalid search mode or precision",
                )
                require(
                    mode != 2 or cfg.promote_voluntary_end_fast,
                    "unexpected fast-move promotion",
                )
                if cfg.promote_voluntary_end_fast:
                    mask = game.legal_mask(st)
                if mode == 2:
                    d_mask = (
                        game.admissible_fast_masks([st], mask[None, :])[0]
                        if cfg.use_proof_bounds
                        else mask
                    )
                    require(
                        any(
                            game.is_voluntary_end_step(st, int(a), mask)
                            for a in np.flatnonzero(d_mask).tolist()
                        ),
                        "no move eligible for promotion",
                    )
                elif mode == 0:
                    require(
                        not (
                            cfg.promote_voluntary_end_fast
                            and game.is_voluntary_end_step(st, act, mask)
                        ),
                        "voluntary end marked fast",
                    )
                e_off = offsets["edges"]
                edges = take("edges", ne)
                nq = root_edge_csum[e_off + ne] - root_edge_csum[e_off] if ne else 0
                q_off = offsets["root_q"]
                q = take("root_q", nq) if ne else ()
                if nq:
                    require(q_off + nq <= first_bad_q, "root Q outside value range")
                root_pi, inner = take("policies", np_), take("policies", ni)
                require(
                    (mode != 0 or (np_ == ni == inode == w == v == 0))
                    and (inode != 0 or (ni == w == 0)),
                    "unexpected fast/intra payload",
                )
                require(abs(v) <= 1, "search value out of range")
                steps.append(
                    (
                        r,
                        st,
                        act,
                        ply,
                        mode,
                        PRECISIONS[precision],
                        edges,
                        inode,
                        root_pi,
                        inner,
                        v,
                        w,
                        q,
                    )
                )
            st = replay[length - replay_base]
        else:
            st = (
                game.initial_state(rule)
                if game.name == "gomoku15_multirule"
                else game.initial_state()
            )
            for ply, (act, r) in enumerate(zip(moves.tolist(), rounds.tolist())):
                require(
                    game.terminal_value(st) is None and act in game.legal_actions(st),
                    f"illegal move {act} at ply {ply}",
                )
                if ply >= start:
                    step_idx = offsets["steps"]
                    require(step_idx < n_steps_arr, "truncated steps array")
                    offsets["steps"] = step_idx + 1
                    mode = s_modes[step_idx]
                    precision = s_precs[step_idx]
                    ne = s_nes[step_idx]
                    inode = s_inodes[step_idx]
                    np_ = s_nps[step_idx]
                    ni = s_nis[step_idx]
                    v = s_vals[step_idx]
                    w = s_weights[step_idx]
                    require(
                        mode <= 2 and precision < len(PRECISIONS),
                        "invalid search mode or precision",
                    )
                    require(
                        mode != 2 or cfg.promote_voluntary_end_fast,
                        "unexpected fast-move promotion",
                    )
                    if cfg.promote_voluntary_end_fast:
                        mask = game.legal_mask(st)
                    if mode == 2:
                        d_mask = (
                            game.admissible_fast_masks([st], mask[None, :])[0]
                            if cfg.use_proof_bounds
                            else mask
                        )
                        require(
                            any(
                                game.is_voluntary_end_step(st, int(a), mask)
                                for a in np.flatnonzero(d_mask).tolist()
                            ),
                            "no move eligible for promotion",
                        )
                    elif mode == 0:
                        require(
                            not (
                                cfg.promote_voluntary_end_fast
                                and game.is_voluntary_end_step(st, act, mask)
                            ),
                            "voluntary end marked fast",
                        )
                    e_off = offsets["edges"]
                    edges = take("edges", ne)
                    nq = root_edge_csum[e_off + ne] - root_edge_csum[e_off] if ne else 0
                    q_off = offsets["root_q"]
                    q = take("root_q", nq) if ne else ()
                    if nq:
                        require(q_off + nq <= first_bad_q, "root Q outside value range")
                    root_pi, inner = take("policies", np_), take("policies", ni)
                    require(
                        (mode != 0 or (np_ == ni == inode == w == v == 0))
                        and (inode != 0 or (ni == w == 0)),
                        "unexpected fast/intra payload",
                    )
                    require(abs(v) <= 1, "search value out of range")
                    steps.append(
                        (
                            r,
                            st,
                            act,
                            ply,
                            mode,
                            PRECISIONS[precision],
                            edges,
                            inode,
                            root_pi,
                            inner,
                            v,
                            w,
                            q,
                        )
                    )
                st = game.step(st, act)
        if term is None:
            term = game.terminal_value(st)
        require(
            term is not None and term == result,
            "incomplete game or incorrect terminal result",
        )
        yield steps, st, rule, label, result, digest
    require(
        all(len(arrays[k]) == off for k, off in offsets.items()),
        "unreferenced records at end of shard",
    )


def verify_games(
    arrays,
    game,
    cfg,
    load_model,
    recent,
    *,
    check_level,
    tau_play,
    rng,
    stage_batch=None,
    pre_unpacked=None,
    audit=True,
    collect_outputs=True,
    root_outputs=None,
    cancel_event=None,
):
    """Replay, root-check and (with ``audit``) statistically audit one shard.

    ``audit=False`` is the learner side of a deferred audit: the CPU replay, every root forward and ``check_root``
    still run, so training rows, digests, row counts and outcomes are bitwise identical to ``audit=True``, but the
    sampled leaf trees, fast-move spot checks and re-searches are left to the evaluator.
    ``collect_outputs=False`` runs every check and count without building training rows (evaluator side).
    ``root_outputs`` (from ``shard_records.root_outputs_by_step``) are the producer's own root network outputs. When
    the recipe needs no fast-root predictions they replace the learner's root forward: every root formula check and
    training target uses them, and only ``SPOT_ROOTS`` random roots are forwarded to check them against this model;
    ``DEVICE_CHECK_RULE["outliers_to_fail"]`` roots beyond tolerance reject the shard as numeric.
    ``cancel_event`` stops a background run between games with ``PrefetchCancelled``.

    Equivalent to ``admit(check_games(...), recent)``: the verdict never depends on ``recent``.
    """
    check = check_games(
        arrays,
        game,
        cfg,
        load_model,
        check_level=check_level,
        tau_play=tau_play,
        rng=rng,
        pre_unpacked=pre_unpacked,
        audit=audit,
        collect_outputs=collect_outputs,
        root_outputs=root_outputs,
        cancel_event=cancel_event,
    )
    return admit(check, recent, stage_batch=stage_batch)


@dataclass(frozen=True)
class CheckedGame:
    """One game of a checked shard, first of its kind in the shard."""

    digest: bytes
    evals: int
    roots: int
    fast_steps: int
    steps: int
    length: int
    end_pieces: int
    # (model_round, rule name, first player's result); None for an RGSC restart, which is not compared.
    outcome: tuple | None
    # Training rows (``finished_game_rows``, possibly None) and ``(length, first result)`` when rows were built.
    batch: Any = None
    replay: tuple | None = None


@dataclass(frozen=True)
class ShardCheck:
    """The verdict on one shard file, a function of the file, the weights and the check policy only.

    The shard's checks and samples never look at the learner's duplicate history; ``admit`` applies it afterwards and
    only decides which of the checked games enter training and earn credit.
    """

    games: tuple
    duplicates: int
    log_e: float | None
    numeric_error: str | None
    max_numeric_ratio: float
    rows_submitted: int
    rows_built: bool
    costs: dict


def admit(check: ShardCheck, recent, *, stage_batch=None):
    """Training rows, digests, credit and stats of a checked shard, skipping games already in ``recent``.

    ``stage_batch`` sees only the rows of admitted games, once each.

    A shard with no new game keeps no evidence unless it failed a numeric check: duplicates earn nothing, but a
    numeric failure is a property of the file.
    """
    games = [g for g in check.games if g.digest not in recent]
    outcomes = Counter(g.outcome for g in games if g.outcome is not None)
    keys = sorted({(r, rule) for r, rule, _ in outcomes})
    distribution = [
        dict(
            model_round=r,
            rule=rule,
            first_wins=outcomes[r, rule, 1],
            draws=outcomes[r, rule, 0],
            second_wins=outcomes[r, rule, -1],
        )
        for r, rule in keys
    ]
    evals = sum(g.evals for g in games)
    roots = sum(g.roots for g in games)
    lengths = [g.length for g in games]
    log_e = check.log_e if games or check.numeric_error else None
    return (
        [stage_batch(g.batch) if stage_batch is not None else g.batch for g in games] if check.rows_built else [],
        [g.digest for g in games],
        dict(evals_verified=evals, games_verified=len(games), log_e=log_e, outcomes=distribution),
        dict(
            **check.costs,
            root_evals=roots,
            leaf_evals=evals - roots,
            sp_steps=sum(g.steps for g in games),
            sp_fast_steps=sum(g.fast_steps for g in games),
            rows_submitted=check.rows_submitted,
            duplicates=check.duplicates + len(check.games) - len(games),
            numeric_error=check.numeric_error,
            max_numeric_ratio=check.max_numeric_ratio,
            sp_lengths=lengths,
            replay_games=[g.replay for g in games if g.replay is not None],
            sp_end_pieces=[g.end_pieces for g in games],
            sp_lt60=sum(n < 60 for n in lengths),
        ),
    )


def check_games(
    arrays,
    game,
    cfg,
    load_model,
    *,
    check_level,
    tau_play,
    rng,
    pre_unpacked=None,
    audit=True,
    collect_outputs=True,
    root_outputs=None,
    cancel_event=None,
) -> ShardCheck:
    """Replay, root-check and (with ``audit``) statistically audit one shard; see ``verify_games``.

    Samples are drawn from the shard's own games (a repeat inside the shard counts once), so the same file, weights,
    policy and ``rng`` state give the same verdict whatever the learner has already ingested.
    """
    errors = {"max_ratio": 0.0, "reason": None}
    token = _numeric.set(errors)
    try:
        return _verify_games(
            arrays,
            game,
            cfg,
            load_model,
            check_level,
            tau_play,
            rng,
            errors,
            pre_unpacked,
            audit,
            collect_outputs,
            root_outputs,
            cancel_event,
        )
    finally:
        _numeric.reset(token)


def _verify_games(
    arrays,
    game,
    cfg,
    load_model,
    check_level,
    tau_play,
    rng,
    errors,
    pre_unpacked,
    audit,
    collect_outputs,
    root_outputs,
    cancel_event,
):
    def check_cancel():
        if cancel_event is not None and cancel_event.is_set():
            raise PrefetchCancelled()

    root_seconds = tree_seconds = research_seconds = 0.0
    root_positions = leaf_positions = 0
    n_trees = 0
    new_steps = np.zeros(len(arrays["steps"]), dtype=bool)
    shard_delta = {}
    seen = set()
    offset = 0
    precomputed_digests = None
    if pre_unpacked is not None:
        unpacked, token_cache, mask_cache = pre_unpacked
        for steps, *_, digest in unpacked:
            n = len(steps)
            if digest not in seen:
                new_steps[offset : offset + n] = True
                seen.add(digest)
            offset += n
    else:
        precomputed_digests = []
        move_offset = 0
        for rule, _, start, length, _ in arrays["games"].tolist():
            moves = arrays["moves"][move_offset : move_offset + length]
            digest = game_fingerprint(game, rule, start, moves)
            precomputed_digests.append(digest)
            n = length - start
            if digest not in seen:
                new_steps[offset : offset + n] = True
                seen.add(digest)
            offset += n
            move_offset += length

    full_steps = np.flatnonzero(new_steps & (arrays["steps"]["mode"] != 0))
    fast_steps = np.flatnonzero(new_steps & (arrays["steps"]["mode"] == 0))
    multiplier = 4 if check_level == "high" else 1
    research = set(
        rng.choice(full_steps, min(multiplier, len(full_steps)), replace=False).tolist()
    )
    fast_sample = set(
        rng.choice(fast_steps, min(multiplier, len(fast_steps)), replace=False).tolist()
    )
    audit_count = min(
        len(full_steps), multiplier * min(64, max(4, math.ceil(len(full_steps) / 16)))
    )
    remainder = sorted(set(full_steps) - research)
    audited = research | set(
        rng.choice(remainder, audit_count - len(research), replace=False).tolist()
    )
    # The samples are drawn either way so the random stream and the routing of audited steps (Python trees on
    # xiangqi) stay identical; a deferred audit only drops the neural work on them.
    tree_audit = audited if audit else frozenset()
    sampled_fast_trees = frozenset(fast_sample) if cfg.n_evals_fast > 1 else frozenset()
    if not audit:
        research = fast_sample = frozenset()
    delta_probe = defaultdict(lambda: DEFERRED_DELTA_PROBE_ROOTS)
    needs_fast = _needs_fast_predictions(cfg)
    selected = (arrays["steps"]["mode"] != 0).copy()
    if needs_fast:
        selected[:] = True
    # Producer outputs cover full-search roots only; a recipe that also needs fast-root predictions forwards all.
    shipped = root_outputs is not None and not needs_fast
    spot = frozenset()
    if shipped:
        full_roots = np.flatnonzero(selected)
        spot = frozenset(rng.choice(full_roots, min(SPOT_ROOTS, len(full_roots)), replace=False).tolist())
    spot_batches = defaultdict(list)
    measure_roots = audited | fast_sample if audit else frozenset()
    unmeasured_roots = np.zeros(len(arrays["steps"]), dtype=bool)
    if pre_unpacked is None:
        unpacked = list(unpack_games(arrays, game, cfg, digests=precomputed_digests))
        token_cache = {}
        mask_cache = {}
        needs_all = bool(cfg.train_fast_value_field or needs_fast)
        _populate_state_caches(
            game,
            (step[1] for steps, *_ in unpacked for step in steps if needs_all or step[4] != 0),
            token_cache,
            mask_cache,
        )
    def get_tokens(st):
        return _cached_array(token_cache, st, game.encode_tokens)

    def get_mask(st):
        return _cached_array(mask_cache, st, game.legal_mask)

    outputs_by_step: list[tuple[np.ndarray, float, float] | None] = [None] * len(arrays["steps"])
    fast_out_by_step: dict[int, tuple[np.ndarray, float]] = {}
    fast_sample_steps: list[tuple[int, Any]] = []
    chunk = []

    def flush():
        nonlocal root_positions, root_seconds
        if not chunk:
            return
        started = perf_counter()
        for key in dict.fromkeys((s[1][0], s[1][5]) for s in chunk):
            indices = [i for i, s in enumerate(chunk) if (s[1][0], s[1][5]) == key]
            r, precision = key
            outputs = forward(
                game,
                cfg,
                load_model(r),
                [chunk[i][1][1] for i in indices],
                precision,
                fixed_batch=True,
                measure_delta=False,
                token_cache=token_cache,
                mask_cache=mask_cache,
            )
            for i, (lp, raw, draw, _) in zip(indices, outputs):
                outputs_by_step[chunk[i][0]] = (lp, raw, draw)
        root_positions += len(chunk)
        chunk.clear()
        root_seconds += perf_counter() - started

    delta_batches = defaultdict(list)

    def flush_delta_roots(key):
        nonlocal root_seconds
        batch = delta_batches[key]
        if not batch:
            return
        started = perf_counter()
        r, precision = key
        outputs = forward(
            game,
            cfg,
            load_model(r),
            batch,
            precision,
            fixed_batch=True,
            measure_delta=True,
            token_cache=token_cache,
            mask_cache=mask_cache,
        )
        for _, _, _, delta in outputs:
            shard_delta[precision] = max(shard_delta.get(precision, 0.0), delta)
        batch.clear()
        root_seconds += perf_counter() - started

    audit_trees = {}
    fast_audit_trees = {}
    leaf_batches = defaultdict(list)

    def flush_leaves(key):
        nonlocal leaf_positions, tree_seconds
        batch = leaf_batches[key]
        if not batch:
            return
        started = perf_counter()
        r, prec = key
        leaf_states = [t[2] for t in batch]
        _populate_state_caches(game, leaf_states, token_cache, mask_cache)
        for (out, i, _), value in zip(
            batch,
            forward(
                game,
                cfg,
                load_model(r),
                leaf_states,
                prec,
                leaf=True,
                fixed_batch=True,
                measure_delta=True,
                token_cache=token_cache,
                mask_cache=mask_cache,
            ),
        ):
            out[i] = value
        leaf_positions += len(batch)
        tree_seconds += perf_counter() - started
        batch.clear()

    index = 0
    for steps, *_ in unpacked:
        check_cancel()
        for step in steps:
            key = (step[0], step[5])
            if index in tree_audit:
                tree = SearchTree(game, cfg, step[1], step[6], cfg.n_evals_full)
                outputs = {}
                audit_trees[index] = (tree, outputs)
                for i, node in enumerate(tree.nodes[1:], 1):
                    if not node.is_terminal:
                        leaf_batches[key].append((outputs, i, node.state))
                        if len(leaf_batches[key]) == 256:
                            flush_leaves(key)
            elif cfg.n_evals_fast > 1 and index in fast_sample:
                tree = SearchTree(game, cfg, step[1], step[6], cfg.n_evals_fast)
                outputs = {}
                fast_audit_trees[index] = (tree, outputs)
                for i, node in enumerate(tree.nodes[1:], 1):
                    if not node.is_terminal:
                        leaf_batches[key].append((outputs, i, node.state))
                        if len(leaf_batches[key]) == 256:
                            flush_leaves(key)
            if selected[index]:
                if shipped:
                    outputs_by_step[index] = root_outputs[index]
                    if index in spot:
                        spot_batches[key].append((index, step[1]))
                else:
                    chunk.append((index, step))
                    if len(chunk) == 256:
                        flush()
                if step[5] != "float32":
                    if index in measure_roots or (not audit and not shipped and delta_probe[step[5]] > 0):
                        delta_probe[step[5]] -= 1
                        delta_batches[key].append(step[1])
                        if len(delta_batches[key]) == 256:
                            flush_delta_roots(key)
                    elif not shipped:
                        # The spot roots measure the spread of a shard checked against its producer's outputs.
                        unmeasured_roots[index] = True
            elif index in fast_sample:
                fast_sample_steps.append((index, step))
                if step[5] != "float32":
                    delta_batches[key].append(step[1])
                    if len(delta_batches[key]) == 256:
                        flush_delta_roots(key)
            index += 1
    flush()
    if fast_sample_steps:
        started = perf_counter()
        _populate_state_caches(game, (s[1][1] for s in fast_sample_steps), token_cache, mask_cache)
        for key in dict.fromkeys((s[1][0], s[1][5]) for s in fast_sample_steps):
            indices = [i for i, s in enumerate(fast_sample_steps) if (s[1][0], s[1][5]) == key]
            r, precision = key
            outputs = forward(
                game,
                cfg,
                load_model(r),
                [fast_sample_steps[i][1][1] for i in indices],
                precision,
                fixed_batch=True,
                measure_delta=False,
                token_cache=token_cache,
                mask_cache=mask_cache,
            )
            for i, (lp, raw_v, _, _) in zip(indices, outputs):
                fast_out_by_step[fast_sample_steps[i][0]] = (lp, raw_v)
        root_positions += len(fast_sample_steps)
        root_seconds += perf_counter() - started
    for key in list(delta_batches):
        flush_delta_roots(key)
    for key in list(leaf_batches):
        flush_leaves(key)
    spot_outputs = {}
    for (r, precision), items in spot_batches.items():
        check_cancel()
        started = perf_counter()
        outputs = forward(
            game,
            cfg,
            load_model(r),
            [state for _, state in items],
            precision,
            fixed_batch=True,
            measure_delta=True,
            token_cache=token_cache,
            mask_cache=mask_cache,
            cancel_event=cancel_event,
        )
        for (i, _), out in zip(items, outputs):
            spot_outputs[i] = (precision, out)
            if precision != "float32":
                shard_delta[precision] = max(shard_delta.get(precision, 0.0), out[3])
        root_positions += len(items)
        root_seconds += perf_counter() - started

    def compare_spot_roots():
        # Like the producer's device self-check: a lone root beyond tolerance is cross-device rounding, so it is
        # neither a rejection nor folded into max_numeric_ratio; outliers_to_fail such roots reject the shard.
        outlier_steps, first = [], None
        changed_best = 0
        probability_gap = value_gap = draw_gap = 0.0
        for i in sorted(spot_outputs):
            precision, (lp, raw, draw, _) = spot_outputs[i]
            claimed_lp, claimed_raw, claimed_draw = root_outputs[i]
            require(len(claimed_lp) == len(lp), "root_outputs differ from the legal moves")
            measured = shard_delta.get(precision, 0.0)
            tol = float(tolerance(measured, cfg, torch_prec_by_name[precision]))
            field, d = max(
                ("spot root log policy", float(np.max(np.abs(claimed_lp - lp), initial=0.0))),
                ("spot root value", abs(claimed_raw - raw)),
                ("spot root draw", abs(claimed_draw - draw)),
                key=lambda x: x[1],
            )
            ratio = d / tol
            if d <= tol:
                errors["max_ratio"] = max(errors["max_ratio"], ratio)
                continue
            outlier_steps.append(i)
            # A large log-policy gap can correspond to a very small change in probability.
            changed_best += int(np.argmax(claimed_lp) != np.argmax(lp))
            probability_gap = max(probability_gap, float(np.max(np.abs(np.exp(claimed_lp) - np.exp(lp)))))
            value_gap = max(value_gap, abs(claimed_raw - raw))
            draw_gap = max(draw_gap, abs(claimed_draw - draw))
            if first is None or ratio > first[0]:
                first = (ratio, field, d, measured, tol)
        if len(outlier_steps) >= DEVICE_CHECK_RULE["outliers_to_fail"]:
            ratio, field, d, measured, tol = first
            errors["max_ratio"] = max(errors["max_ratio"], ratio)
            errors["reason"] = (
                f"{field}: difference={d:.8g}, measured={measured:.8g}, tolerance={tol:.8g}, "
                f"outlier roots={len(outlier_steps)}/{len(spot_outputs)}, changed best={changed_best}, "
                f"outlier steps=[{','.join(map(str, outlier_steps))}], "
                f"max probability gap={probability_gap:.8g}, max value gap={value_gap:.8g}, max draw gap={draw_gap:.8g}"
            )

    def measure_remaining_deltas():
        nonlocal root_seconds
        shard_delta.clear()
        fb_chunk = []

        def flush_fb():
            nonlocal root_seconds
            if not fb_chunk:
                return
            started = perf_counter()
            for key in dict.fromkeys((s[0], s[5]) for s in fb_chunk):
                r, precision = key
                if precision == "float32":
                    continue
                indices = [i for i, s in enumerate(fb_chunk) if (s[0], s[5]) == key]
                outputs = forward(
                    game,
                    cfg,
                    load_model(r),
                    [fb_chunk[i][1] for i in indices],
                    precision,
                    fixed_batch=True,
                    measure_delta=True,
                    token_cache=token_cache,
                    mask_cache=mask_cache,
                )
                for _, _, _, delta in outputs:
                    shard_delta[precision] = max(shard_delta.get(precision, 0.0), delta)
            fb_chunk.clear()
            root_seconds += perf_counter() - started

        idx = 0
        for steps, *_ in unpacked:
            for step in steps:
                if selected[idx]:
                    fb_chunk.append(step)
                    if len(fb_chunk) == 256:
                        flush_fb()
                idx += 1
        flush_fb()

    check_rng_state = copy.deepcopy(rng.bit_generator.state)
    # Rows are built once, on the first pass, for every game first of its kind in the shard.
    game_rows = []
    game_records = []
    verified = roots = rows_submitted = fast_steps = skips = 0
    zero_tokens = np.zeros(game.n_cells, np.uint8)
    zero_mask = np.zeros(game.n_actions, bool)
    zero_policy = np.zeros(game.n_actions, np.float32)

    torch_prec_by_name = {p: getattr(torch, p) for p in PRECISIONS}

    def _record_ratio(d: float, measured: float, tol: float, ratio: float, field: str) -> None:
        errors["max_ratio"] = ratio
        if not d <= tol:
            errors["reason"] = (
                f"{field}: difference={d:.8g}, measured={measured:.8g}, tolerance={tol:.8g}"
            )

    def run_check_pass(*, emit_rows):
        # Every pass recounts what it checks; only a pass with ``emit_rows`` builds training rows.
        nonlocal tree_seconds, research_seconds
        nonlocal verified, roots, rows_submitted, fast_steps, skips, game_records
        verified = roots = rows_submitted = fast_steps = skips = 0
        game_records = []
        errors["max_ratio"] = 0.0
        errors["reason"] = None
        pass_p_values = []
        pass_trees = 0
        tol_zero_by_prec = {
            p: float(tolerance(0.0, cfg, torch_prec_by_name[p])) for p in PRECISIONS
        }
        tol_delta_by_prec = {
            p: float(tolerance(shard_delta.get(p, 0.0), cfg, torch_prec_by_name[p]))
            for p in PRECISIONS
        }
        compare_spot_roots()
        c_visit_f = float(cfg.c_visit)
        c_scale_f = float(cfg.c_scale)

        fast_slots: list[int] | None = None
        sum_u32_list: list[list[int]] = []
        sum_f64_list: list[list[float]] = []
        r_offs = r_acts = i_offs = i_acts = i_toks = None
        intra_slot_list: list[int] = []
        pis_table = imasks_present = ipis_present = None

        if game.name == "xiangqi" and hasattr(game._core, "xiangqi_verify_trees_fast"):
            step_indices = []
            states_list = []
            meta_u64_rows = []
            meta_f64_rows = []
            edge_parts = []
            lp_parts = []
            q_parts = []
            pi_parts = []
            intra_pi_parts = []
            e_cur = lp_cur = q_cur = pi_cur = ipi_cur = 0
            scan_idx = 0
            for steps, *_ in unpacked:
                for step in steps:
                    r, st, act_i, _, mode, prec, edges, inode, sparse, inner, vm, w_i, q = step
                    if scan_idx not in audited and scan_idx not in sampled_fast_trees and (mode or cfg.n_evals_fast > 1):
                        step_indices.append(scan_idx)
                        states_list.append(st)
                        ne_i = len(edges)
                        if ne_i:
                            edge_parts.append(edges)
                        n_q = len(q)
                        if n_q:
                            q_parts.append(q)
                        budget_i = cfg.n_evals_full if mode else cfg.n_evals_fast
                        if mode:
                            lp_arr, raw_v, _ = outputs_by_step[scan_idx]
                            n_lp = len(lp_arr)
                            n_pi = len(sparse)
                            n_ipi = len(inner)
                            if n_lp:
                                lp_parts.append(lp_arr)
                            if n_pi:
                                pi_parts.append(sparse)
                            if n_ipi:
                                intra_pi_parts.append(inner)
                            meta_u64_rows.append(
                                (
                                    e_cur,
                                    ne_i,
                                    budget_i,
                                    inode,
                                    1,
                                    lp_cur,
                                    n_lp,
                                    q_cur,
                                    n_q,
                                    pi_cur,
                                    n_pi,
                                    int(act_i),
                                    ipi_cur,
                                    n_ipi,
                                )
                            )
                            meta_f64_rows.append((float(raw_v), float(vm), float(w_i)))
                            lp_cur += n_lp
                            pi_cur += n_pi
                            ipi_cur += n_ipi
                        else:
                            meta_u64_rows.append(
                                (
                                    e_cur,
                                    ne_i,
                                    budget_i,
                                    inode,
                                    0,
                                    0,
                                    0,
                                    q_cur,
                                    n_q,
                                    0,
                                    0,
                                    int(act_i),
                                    0,
                                    0,
                                )
                            )
                            meta_f64_rows.append((0.0, 0.0, 0.0))
                        e_cur += ne_i
                        q_cur += n_q
                    scan_idx += 1
            if step_indices:
                n_fast = len(step_indices)
                flat_pi = (
                    np.concatenate(pi_parts).astype("<f8", copy=False)
                    if pi_parts
                    else np.empty(0, dtype="<f8")
                )
                flat_ipi = (
                    np.concatenate(intra_pi_parts).astype("<f8", copy=False)
                    if intra_pi_parts
                    else np.empty(0, dtype="<f8")
                )
                (
                    sum_u32_b,
                    sum_f64_b,
                    r_offs_b,
                    r_acts_b,
                    i_offs_b,
                    i_acts_b,
                    i_toks_b,
                ) = game._core.xiangqi_verify_trees_fast(
                    states_list,
                    np.asarray(meta_u64_rows, dtype="<u8").tobytes(),
                    np.asarray(meta_f64_rows, dtype="<f8").tobytes(),
                    np.concatenate(edge_parts).tobytes() if edge_parts else b"",
                    np.concatenate(lp_parts).astype("<f8", copy=False).tobytes()
                    if lp_parts
                    else b"",
                    np.concatenate(q_parts).astype("<f4", copy=False).tobytes()
                    if q_parts
                    else b"",
                    flat_pi.tobytes(),
                    flat_ipi.tobytes(),
                    game.max_moves,
                    cfg.use_proof_bounds,
                    cfg.max_considered_actions,
                    cfg.intra_tree_min_visits,
                    bool(cfg.intra_tree_policy),
                    c_visit_f,
                    c_scale_f,
                    bool(emit_rows),
                )
                fast_slot_arr = np.full(len(arrays["steps"]), -1, dtype=np.int32)
                fast_slot_arr[step_indices] = np.arange(n_fast, dtype=np.int32)
                fast_slots = fast_slot_arr.tolist()
                sum_u32_list = (
                    np.frombuffer(sum_u32_b, dtype="<u4").reshape(n_fast, 3).tolist()
                )
                sum_f64_list = (
                    np.frombuffer(sum_f64_b, dtype="<f8").reshape(n_fast, 5).tolist()
                )
                if emit_rows:
                    r_offs = np.frombuffer(r_offs_b, dtype="<u4")
                    r_acts = np.frombuffer(r_acts_b, dtype="<u2")
                    i_offs = np.frombuffer(i_offs_b, dtype="<u4")
                    i_acts = np.frombuffer(i_acts_b, dtype="<u2")
                    i_toks = np.frombuffer(i_toks_b, dtype=np.uint8).reshape(
                        -1, game.n_cells
                    )
                    i_present = np.diff(i_offs) > 0
                    intra_slot_arr = np.full(n_fast, -1, dtype=np.int32)
                    intra_slot_arr[i_present] = np.arange(
                        int(i_present.sum()), dtype=np.int32
                    )
                    intra_slot_list = intra_slot_arr.tolist()
                    if n_fast <= 16_384:
                        pis_table = np.zeros(
                            (n_fast, game.n_actions), dtype=np.float32
                        )
                        if len(r_acts):
                            r_rows = np.repeat(
                                np.arange(n_fast, dtype=np.intp), np.diff(r_offs)
                            )
                            pis_table[r_rows, r_acts] = flat_pi.astype(np.float32)
                        n_intra = len(i_toks)
                        imasks_present = np.zeros(
                            (n_intra, game.n_actions), dtype=bool
                        )
                        ipis_present = np.zeros(
                            (n_intra, game.n_actions), dtype=np.float32
                        )
                        if len(i_acts):
                            i_rows = np.repeat(
                                np.arange(n_intra, dtype=np.intp),
                                np.diff(i_offs)[i_present],
                            )
                            imasks_present[i_rows, i_acts] = True
                            ipis_present[i_rows, i_acts] = flat_ipi.astype(np.float32)

        empty_policy = np.empty(0, np.float32)
        index = 0
        for steps, terminal, rule, source, result, digest in unpacked:
            check_cancel()
            pending = defaultdict(list)
            pending_fast = defaultdict(list)
            include = bool(new_steps[index])
            emit_game = emit_rows and include
            game_full_steps = 0
            before = (verified, roots, fast_steps)
            if emit_game:
                sl = _new_sp_slot(steps[0][1], steps[0][3])
                ap_tok = sl["tokens"].append
                ap_msk = sl["masks"].append
                ap_full = sl["is_full"].append
                ap_pis = sl["pis"].append
                ap_vmix = sl["vmix"].append
                ap_vraw = sl["vraw"].append
                ap_draw = sl["draw_raw"].append
                ap_lw = sl["log_work"].append
                ap_kl = sl["kl"].append
                ap_itok = sl["intra_tokens"].append
                ap_imsk = sl["intra_masks"].append
                ap_ipis = sl["intra_pis"].append
                ap_iw = sl["intra_w"].append
            else:
                sl = None

            for (
                r,
                st,
                act,
                ply,
                mode,
                precision,
                edges,
                inode,
                sparse,
                inner,
                value,
                weight,
                root_q,
            ) in steps:
                if mode:
                    game_full_steps += 1
                delta = shard_delta.get(precision, 0.0)
                needs_row = mode or cfg.train_fast_value_field
                raw = draw = 0.0
                if selected[index]:
                    lp, step_raw, step_draw = outputs_by_step[index]
                    if mode or needs_fast:
                        raw, draw = step_raw, step_draw
                work = kl = 0.0
                pi = empty_policy
                itok, imask, ipi = zero_tokens, zero_mask, zero_policy
                fslot = fast_slots[index] if fast_slots is not None else -1

                if fslot >= 0:
                    mask = get_mask(st) if (emit_game and needs_row) else None
                    nn_evals_t, max_vis_t, flags_t = sum_u32_list[fslot]
                    if include:
                        verified += nn_evals_t + (1 if mode == 2 else 0)
                    if mode:
                        val_d, pi_d, lpi_d, work, kl = sum_f64_list[fslot]
                        solved = bool(flags_t & 1)
                        max_r = errors["max_ratio"]
                        tol_v = (
                            tol_zero_by_prec[precision]
                            if solved
                            else tol_delta_by_prec[precision]
                        )
                        rv = val_d / tol_v
                        if rv > max_r or not math.isfinite(rv):
                            _record_ratio(
                                val_d,
                                0.0 if solved else delta,
                                tol_v,
                                rv,
                                "mixed value",
                            )
                            max_r = errors["max_ratio"]
                        scale = 1.0 + abs((c_visit_f + max_vis_t) * c_scale_f)
                        pf = 1.0 if solved else scale
                        tol_d = tol_delta_by_prec[precision]
                        tol_p = tol_d * pf
                        rp = pi_d / tol_p
                        if rp > max_r or not math.isfinite(rp):
                            _record_ratio(pi_d, delta, tol_p, rp, "root policy")
                            max_r = errors["max_ratio"]
                        if flags_t & 2:
                            tol_lp = tol_d * scale
                            rl = lpi_d / tol_lp
                            if rl > max_r or not math.isfinite(rl):
                                _record_ratio(
                                    lpi_d, delta, tol_lp, rl, "root log policy"
                                )
                        if emit_game:
                            if pis_table is not None:
                                pi = pis_table[fslot]
                                if inode:
                                    islt = intra_slot_list[fslot]
                                    itok = i_toks[islt]
                                    imask = imasks_present[islt]
                                    ipi = ipis_present[islt]
                            else:
                                pi = np.zeros(game.n_actions, dtype=np.float32)
                                pi[r_acts[r_offs[fslot] : r_offs[fslot + 1]]] = sparse
                                if inode:
                                    islt = intra_slot_list[fslot]
                                    itok = i_toks[islt]
                                    i_idx = i_acts[i_offs[fslot] : i_offs[fslot + 1]]
                                    imask = np.zeros(game.n_actions, dtype=bool)
                                    imask[i_idx] = True
                                    ipi = np.zeros(game.n_actions, dtype=np.float32)
                                    ipi[i_idx] = inner
                elif mode or cfg.n_evals_fast > 1:
                    errors["precision"] = torch_prec_by_name[precision]
                    mask = (
                        get_mask(st)
                        if (mode or (emit_game and cfg.train_fast_value_field))
                        else None
                    )
                    tree = (
                        audit_trees[index][0]
                        if index in tree_audit
                        else fast_audit_trees[index][0]
                        if index in fast_audit_trees
                        else SearchTree(
                            game,
                            cfg,
                            st,
                            edges,
                            cfg.n_evals_full if mode else cfg.n_evals_fast,
                        )
                    )
                    if include:
                        verified += tree.nn_evals_used + int(mode == 2)
                    if not mode:
                        keys = tree.set_root_q(edges, root_q)
                        root = tree.nodes[0]
                        require(act in root.acts, "illegal move")
                        if cfg.use_proof_bounds:
                            require(
                                _admissible_gumbel_edges(root)[root.acts.index(act)],
                                "played a disproven move",
                            )
                        if index in fast_sample:
                            spot_lp, spot_raw = (
                                fast_out_by_step[index]
                                if index in fast_out_by_step
                                else (lp, step_raw)
                            )
                            _, outputs = fast_audit_trees[index]
                            outputs[0] = (spot_lp, spot_raw, 0.0, delta)
                            pending_fast[r, precision].append(
                                (tree, outputs, keys, root_q, act, ply)
                            )
                    if mode:
                        pi = checked_policy(sparse, mask)
                        root = tree.nodes[0]
                        if cfg.use_proof_bounds:
                            require(
                                _admissible_gumbel_edges(root)[root.acts.index(act)],
                                "played a disproven move",
                            )
                        elif root.visits:
                            require(
                                root.visits[root.acts.index(act)] == max(root.visits),
                                "played move contradicts visits",
                            )
                        elig = {
                            i: sum(n.visits)
                            for i, n in enumerate(tree.nodes)
                            if i and sum(n.visits) >= cfg.intra_tree_min_visits
                        }
                        require(
                            bool(inode) == (cfg.intra_tree_policy and bool(elig)),
                            "intra sample missing or unexpected",
                        )
                        if inode:
                            require(inode in elig, "intra sample outside eligible tree")
                            expected_w = float(
                                np.float32(sum(elig.values()) / sum(root.visits))
                            )
                            require(
                                weight == expected_w, "intra weight differs from visits"
                            )
                            inside = tree.nodes[inode].state
                            imask = get_mask(inside)
                            if emit_game:
                                itok = get_tokens(inside)
                            ipi = checked_policy(inner, imask)
                        subset = sparse.astype(float)
                        keys = tree.check_root(
                            subset, value, (lp, raw, draw, delta), edges, root_q
                        )
                        if emit_game:
                            work = _compute_root_ews_log_work(tree, subset, value)
                        if index in tree_audit:
                            _, outputs = audit_trees[index]
                            outputs[0] = (lp, raw, draw, delta)
                            pending[r, precision].append(
                                (tree, outputs, inode, subset, ipi, value, keys, root_q)
                            )
                        if emit_game:
                            pos = subset > 1e-8
                            kl = np.clip(
                                np.sum(subset[pos] * (np.log(subset[pos]) - lp[pos])),
                                0,
                                5,
                            )
                        if index in research:
                            started = perf_counter()
                            pass_p_values.append(
                                search_p(
                                    game,
                                    cfg,
                                    load_model(r),
                                    st,
                                    act,
                                    pi,
                                    value,
                                    rng,
                                    precision,
                                    delta=delta,
                                    policy_factor=tree.policy_factor(),
                                )
                            )
                            research_seconds += perf_counter() - started
                else:
                    if len(edges) != 0:
                        raise ValueError("fast move contains search tree")
                    mask = get_mask(st) if (emit_game and needs_row) else None
                    if include:
                        verified += 1
                    if index in fast_sample:
                        errors["precision"] = torch_prec_by_name[precision]
                        spot_lp = fast_out_by_step[index][0] if index in fast_out_by_step else lp
                        p = fast_p(game, cfg, st, act, ply, spot_lp, tau_play, rng, delta)
                        if p is not None:
                            pass_p_values.append(p)

                if include:
                    roots += 1 + (1 if mode == 2 else 0)
                    if mode != 1:
                        fast_steps += 1
                if emit_game:
                    ap_tok(get_tokens(st) if needs_row else None)
                    ap_msk(mask)
                    ap_full(bool(mode))
                    ap_pis(pi)
                    ap_vmix(value)
                    ap_vraw(raw)
                    ap_draw(draw)
                    ap_lw(work)
                    ap_kl(kl)
                    ap_itok(itok)
                    ap_imsk(imask)
                    ap_ipis(ipi)
                    ap_iw(weight)
                index += 1

            started = perf_counter() if (pending or pending_fast) else None
            for (r, precision), trees in pending.items():
                errors["precision"] = torch_prec_by_name[precision]
                for tree, outputs, inode, subset, ipi, value, keys, claimed_q in trees:
                    delta = tree.backup(outputs)
                    root = tree.nodes[0]
                    predicted, pred_pi, _ = _compute_v_mix_and_completed(
                        root, cfg.c_visit, cfg.c_scale, cfg.use_proof_bounds
                    )
                    close(value, predicted, delta, cfg, "tree value")
                    scale = 1 + abs((cfg.c_visit + max(root.visits)) * cfg.c_scale)
                    close(
                        subset, np.asarray(pred_pi), delta, cfg, "tree policy", factor=scale
                    )
                    if inode:
                        inner_nd = tree.nodes[inode]
                        cv = cfg.c_visit * (
                            sum(inner_nd.visits) / sum(root.visits)
                            if cfg.intra_scale_mode == "prop"
                            else 1
                        )
                        _, pred_inner, _ = _compute_v_mix_and_completed(
                            inner_nd, cv, cfg.c_scale, cfg.use_proof_bounds
                        )
                        close(
                            ipi[get_mask(inner_nd.state)],
                            pred_inner,
                            delta,
                            cfg,
                            "intra policy",
                            factor=scale,
                        )
                    for k, q in zip(keys, claimed_q):
                        backed = np.clip(
                            root.q_sum[k] / root.visits[k], root.l_child[k], root.u_child[k]
                        )
                        close(q, backed, delta, cfg, "audited root Q")
                pass_trees += len(trees)
            for (r, precision), trees in pending_fast.items():
                errors["precision"] = torch_prec_by_name[precision]
                for tree, outputs, keys, claimed_q, act_f, ply_f in trees:
                    leaf_delta = tree.backup(outputs)
                    root = tree.nodes[0]
                    for k, q in zip(keys, claimed_q):
                        backed = np.clip(
                            root.q_sum[k] / root.visits[k], root.l_child[k], root.u_child[k]
                        )
                        close(q, backed, leaf_delta, cfg, "audited root Q")
                    _, pred_pi, _ = _compute_v_mix_and_completed(
                        root, cfg.c_visit, cfg.c_scale, cfg.use_proof_bounds
                    )
                    p = fast_search_p(game, cfg, root, act_f, ply_f, pred_pi, tau_play, rng)
                    if p is not None:
                        pass_p_values.append(p)
                pass_trees += len(trees)
            if started is not None:
                tree_seconds += perf_counter() - started
            rows_submitted += (
                len(steps) if cfg.train_fast_value_field else game_full_steps
            )
            if not include:
                skips += 1
                continue
            length = steps[-1][3] + 1
            first_result = -result if length % 2 else result
            if emit_rows:
                batch = finished_game_rows(game, cfg, sl, terminal)
                game_rows.append((batch, (length, first_result) if batch is not None else None))
            outcome = None
            if source != "rgsc":
                rule_name = (
                    ("freestyle", "standard", "renju")[rule]
                    if game.name == "gomoku15_multirule"
                    else "standard"
                )
                outcome = (steps[-1][0], rule_name, first_result)
            game_records.append(
                dict(
                    digest=digest,
                    evals=verified - before[0],
                    roots=roots - before[1],
                    fast_steps=fast_steps - before[2],
                    steps=len(steps),
                    length=length,
                    end_pieces=int(game.piece_count(terminal)),
                    outcome=outcome,
                )
            )
        return pass_p_values, pass_trees

    p_values, n_trees = run_check_pass(emit_rows=collect_outputs)
    if errors["reason"] is not None and bool(unmeasured_roots.any()):
        measure_remaining_deltas()
        rng.bit_generator.state = copy.deepcopy(check_rng_state)
        p_values, n_trees = run_check_pass(emit_rows=False)
    evidence = [p_to_e(p) for p in p_values]
    if new_steps.any():
        evidence.append(50.0 if errors["reason"] else 0.5 / 0.99)
    rows = game_rows if collect_outputs else [(None, None)] * len(game_records)
    return ShardCheck(
        games=tuple(
            CheckedGame(**record, batch=batch, replay=replay) for record, (batch, replay) in zip(game_records, rows, strict=True)
        ),
        duplicates=skips,
        log_e=math.log(sum(evidence) / len(evidence)) if evidence else None,
        numeric_error=errors["reason"],
        max_numeric_ratio=errors["max_ratio"],
        rows_submitted=rows_submitted,
        rows_built=bool(collect_outputs),
        costs=dict(
            verify_forward_sec=root_seconds, verify_tree_sec=tree_seconds, verify_research_sec=research_seconds,
            spotcheck_moves=len(tree_audit), trees_recomputed=n_trees,
            verify_root_positions=root_positions, verify_leaf_positions=leaf_positions,
        ),
    )


class VerifierSelfTestFailed(RuntimeError):
    pass


_verified_configs = set()


def verifier_self_test(game, cfg, model, device):
    from dataclasses import asdict
    import json
    from pathlib import Path
    from tempfile import TemporaryDirectory
    from minimax_flow.pb_bvw import CompiledEvalWrapper, collect_gumbel_selfplay_batch, select_amp_dtype
    from minimax_flow.shard_records import encode, read_shard

    version = (Path(__file__).resolve().parents[1] / "hub_client_version").read_text().strip()
    eval_mode = str(model.mode) if isinstance(model, CompiledEvalWrapper) else "eager"
    key = (
        version,
        str(device),
        game.name,
        getattr(game, "max_moves", None),
        eval_mode,
        json.dumps(asdict(cfg), sort_keys=True),
    )
    if key in _verified_configs:
        return
    try:
        rng = np.random.default_rng(87311)
        initial = game.sample_initial_state(rng)
        # Start the control near the end of a *legal* rollout; actual tested moves use the normal search.
        states, history = [initial], []
        while game.terminal_value(states[-1]) is None:
            a = int(rng.choice(game.legal_actions(states[-1])))
            history.append(a)
            states.append(game.step(states[-1], a))
        start = max(0, len(history) - 6)
        sl = _new_sp_slot(
            states[start], start, source="book", opening=history[:start], opening_rounds=[-1] * start
        )
        slots = [sl]
        records = []
        precision, _ = select_amp_dtype(device, allow_fp16=cfg.allow_fp16)

        budget = max(32, 8 * max(cfg.n_evals_full, cfg.n_evals_fast))
        previous = model.training
        model.eval()
        try:
            with torch.random.fork_rng(devices=[device] if device.type == "cuda" else []):
                torch.manual_seed(87311)
                while not records:
                    collect_gumbel_selfplay_batch(
                        game,
                        cfg,
                        model,
                        device,
                        precision,
                        slots,
                        target_evals=budget,
                        tau_play=cfg.tau_play_start,
                        tau_m=1.0,
                        model_round=0,
                        rng=rng,
                        out_records=records,
                        emit_trajectory=lambda _: None,
                    )
                with TemporaryDirectory() as tmp:
                    p = Path(tmp) / "control.npz"
                    data = encode(
                        dict(
                            schema_version=3,
                            model_round=0,
                            evals=0,
                            actor_id="control",
                            game_name=game.name,
                            arch=cfg.arch,
                            tau_play=cfg.tau_play_start,
                            model_rounds=[0],
                            rows=len(records[0]["steps"]),
                            n_trajs_added=1,
                        ),
                        records[:1],
                    )
                    np.savez(p, **data)
                    _, arrays = read_shard(p, game, cfg, budget)
                    _, _, _, stats = verify_games(
                        arrays,
                        game,
                        cfg,
                        lambda _: model,
                        {},
                        check_level="high",
                        tau_play=cfg.tau_play_start,
                        rng=rng,
                    )
                    require(not stats["numeric_error"], f"local control: {stats['numeric_error']}")
                    data["games"]["result"][0] = 5
                    np.savez(p, **data)
                    _, changed = read_shard(p, game, cfg, budget)
                    try:
                        verify_games(
                            changed,
                            game,
                            cfg,
                            lambda _: model,
                            {},
                            check_level="high",
                            tau_play=cfg.tau_play_start,
                            rng=rng,
                        )
                    except ValueError as exc:
                        require("terminal result" in str(exc), f"unexpected control violation: {exc}")
                    else:
                        raise ValueError("altered terminal result passed verification")
        finally:
            model.train(previous)
    except Exception as exc:
        raise VerifierSelfTestFailed(f"verifier_self_test_failed {exc}") from exc
    _verified_configs.add(key)
