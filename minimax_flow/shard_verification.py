"""Rule, network and statistical checks for schema-3 game records."""

from collections import Counter, defaultdict
from contextvars import ContextVar
import copy
import math
import tempfile
import struct
from time import perf_counter

import numpy as np
import torch

from minimax_flow.device_check import tolerance
from minimax_flow.pb_bvw import (
    _forward_model,
    _new_sp_slot,
    compute_fast_move_temp,
    finished_game_rows,
    gumbel_search_batch,
)
from minimax_flow.shard_records import PRECISIONS, SOURCES, game_fingerprint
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


@torch.no_grad()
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
):
    device = next(model.parameters()).device
    iters = cfg.adaptive_loop_leaf_iters if leaf else cfg.adaptive_loop_root_iters
    tok = torch.from_numpy(
        np.stack([_cached_array(token_cache, s, game.encode_tokens) for s in states])
    ).to(device)
    legal = np.stack([_cached_array(mask_cache, s, game.legal_mask) for s in states])
    mask = torch.from_numpy(legal).to(device)
    if (
        fixed_batch
        and device.type == "cuda"
        and getattr(model, "_use_buckets", False)
        and len(states) < 256
    ):
        pad = 256 - len(states)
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
        lp = out["log_pi"][: len(states)].float().cpu().numpy()
        v = out["v"][: len(states)].float().flatten().cpu().numpy()
        draw = (
            torch.softmax(out["v_logits"][: len(states)].float(), -1)[:, 1]
            .cpu()
            .numpy()
            if cfg.value_bins == 3
            else np.zeros(len(states))
        )
        return lp, v, draw

    lo = values(low)
    hi = lo if high is low else values(high)
    result = []
    for i, support in enumerate(legal):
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
        if cfg.use_proof_bounds:
            admissible = np.asarray(_admissible_gumbel_edges(nd))
            require(np.all(pi[~admissible] == 0), "nonzero policy on a disproven move")
        solved = cfg.use_proof_bounds and nd.l == nd.u
        close(vm, value, 0.0 if solved else delta, cfg, "mixed value")
        scale = 1 + abs((cfg.c_visit + max(nd.visits)) * cfg.c_scale)
        close(pi, predicted, delta, cfg, "root policy", factor=self.policy_factor())
        visible = (pi >= np.finfo(np.float32).tiny) & (
            np.asarray(predicted) >= np.finfo(np.float32).tiny
        )
        if visible.any():
            close(
                np.log(pi[visible]),
                np.log(np.asarray(predicted)[visible]),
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
    acts = np.flatnonzero(game.legal_mask(st))
    if cfg.fast_move_temp_early > 0 or cfg.fast_move_temp_end > 0:
        tau = compute_fast_move_temp(
            ply,
            temp_early=cfg.fast_move_temp_early,
            temp_end=cfg.fast_move_temp_end,
            halflife=cfg.fast_move_temp_halflife,
            board_rows=game.rows,
            board_cols=game.cols,
        )
    valid = np.ones(len(acts), dtype=bool)
    if cfg.promote_voluntary_end_fast:
        valid = np.asarray([not game.is_voluntary_end_step(st, int(a)) for a in acts])
    k = int(np.searchsorted(acts, action))
    require(valid[k], "unpromoted voluntary end")
    if tau <= 1e-4:
        close(lp[k], float(lp.max()), delta, cfg, "greedy fast move")
        return None
    probs = np.zeros(len(acts))
    scaled = lp[valid] / tau
    probs[valid] = np.exp(scaled - scaled.max())
    probs /= probs.sum()
    sample = rng.choice(len(acts), 255, p=probs)
    return rank_p(-lp[np.r_[k, sample]], rng, two_sided=True)


def unpack_games(arrays, game, cfg):
    offsets = dict(moves=0, steps=0, edges=0, policies=0, root_q=0)

    def take(name, n):
        i = offsets[name]
        require(n <= len(arrays[name]) - i, f"truncated {name} array")
        offsets[name] += n
        return arrays[name][i : i + n]

    require(len(arrays["moves"]) == len(arrays["rounds"]), "round/move count mismatch")
    for rule, source, start, length, result in arrays["games"].tolist():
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
        initial = (
            game.initial_state(rule)
            if game.name == "gomoku15_multirule"
            else game.initial_state()
        )
        off = offsets["moves"]
        moves = take("moves", length)
        rounds = arrays["rounds"][off : off + length]
        require(
            (rounds >= -1).all()
            and (rounds[start:] >= 0).all()
            and (np.diff(rounds[start:]) >= 0).all(),
            "invalid per-move model round",
        )
        digest = game_fingerprint(game, rule, start, moves)
        replay = (
            game._core.xiangqi_replay_game(moves.tolist(), game.max_moves)
            if game.name == "xiangqi"
            else None
        )
        st, steps = initial, []
        for ply, (act, r) in enumerate(zip(moves.tolist(), rounds.tolist())):
            if replay is None:
                require(
                    game.terminal_value(st) is None and act in game.legal_actions(st),
                    f"illegal move {act} at ply {ply}",
                )
            if ply >= start:
                mode, precision, ne, inode, np_, ni, v, w = take("steps", 1)[0].tolist()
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
                    require(
                        any(
                            game.is_voluntary_end_step(st, a, mask)
                            for a in np.flatnonzero(mask)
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
                edges = take("edges", ne)
                q = (
                    take(
                        "root_q",
                        np.count_nonzero(
                            (edges["parent"] == 0) & (edges["visits"] > 0)
                        ),
                    )
                    if ne
                    else ()
                )
                if len(q):
                    require(np.all(np.abs(q) <= 1), "root Q outside value range")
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
            st = replay[ply + 1] if replay is not None else game.step(st, act)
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
):
    errors = {"max_ratio": 0.0, "reason": None}
    token = _numeric.set(errors)
    try:
        with tempfile.TemporaryFile() as predictions:
            return _verify_games(
                arrays,
                game,
                cfg,
                load_model,
                recent,
                check_level,
                tau_play,
                rng,
                errors,
                predictions,
                stage_batch,
            )
    finally:
        _numeric.reset(token)


def _verify_games(
    arrays,
    game,
    cfg,
    load_model,
    recent,
    check_level,
    tau_play,
    rng,
    errors,
    predictions,
    stage_batch,
):
    root_seconds = tree_seconds = research_seconds = 0.0
    root_positions = leaf_positions = 0
    n_trees = 0
    # The tolerance and audit draw belong to the whole shard. Spool only legal
    # root predictions while replaying one game at a time, then check with that tolerance.
    new_steps = np.zeros(len(arrays["steps"]), dtype=bool)
    shard_delta = {}
    seen = set()
    offset = 0
    # Select the audit positions before scheduling inference. Legal prefixes and
    # digests do not depend on model output.
    move_offset = 0
    for rule, _, start, length, _ in arrays["games"].tolist():
        moves = arrays["moves"][move_offset : move_offset + length]
        digest = game_fingerprint(game, rule, start, moves)
        n = length - start
        if digest not in recent and digest not in seen:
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
    needs_fast = (cfg.enable_aux_heads and cfg.st_value_weight > 0) or (
        not cfg.train_fast_value_field
        and cfg.value_target_mode in ("td_lambda_full", "truncate_fast_boot")
    )
    selected = (arrays["steps"]["mode"] != 0).copy()
    if needs_fast:
        selected[:] = True
    else:
        selected[list(fast_sample)] = True
    measure_roots = audited | fast_sample
    unmeasured_roots = np.zeros(len(arrays["steps"]), dtype=bool)
    token_cache = {}
    mask_cache = {}

    def get_tokens(st):
        return _cached_array(token_cache, st, game.encode_tokens)

    def get_mask(st):
        return _cached_array(mask_cache, st, game.legal_mask)

    unpacked = list(unpack_games(arrays, game, cfg))
    chunk = []

    def flush():
        nonlocal root_positions, root_seconds
        if not chunk:
            return
        started = perf_counter()
        for key in dict.fromkeys((s[0], s[5]) for s in chunk):
            indices = [i for i, s in enumerate(chunk) if (s[0], s[5]) == key]
            r, precision = key
            outputs = forward(
                game,
                cfg,
                load_model(r),
                [chunk[i][1] for i in indices],
                precision,
                fixed_batch=True,
                measure_delta=False,
                token_cache=token_cache,
                mask_cache=mask_cache,
            )
            for i, (lp, raw, draw, _) in zip(indices, outputs):
                chunk[i] = (
                    *chunk[i],
                    struct.pack("<I", len(lp) + 2)
                    + np.append(lp, (raw, draw)).tobytes(),
                )
        predictions.writelines(s[-1] for s in chunk)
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
    leaf_batches = defaultdict(list)

    def flush_leaves(key):
        nonlocal leaf_positions, tree_seconds
        batch = leaf_batches[key]
        if not batch:
            return
        started = perf_counter()
        r, prec = key
        for (out, i, _), value in zip(
            batch,
            forward(
                game,
                cfg,
                load_model(r),
                [t[2] for t in batch],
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
        for step in steps:
            key = (step[0], step[5])
            if index in audited:
                tree = SearchTree(game, cfg, step[1], step[6], cfg.n_evals_full)
                outputs = {}
                audit_trees[index] = (tree, outputs)
                for i, node in enumerate(tree.nodes[1:], 1):
                    if not node.is_terminal:
                        leaf_batches[key].append((outputs, i, node.state))
                        if len(leaf_batches[key]) == 256:
                            flush_leaves(key)
            if selected[index]:
                chunk.append(step)
                if len(chunk) == 256:
                    flush()
                if step[5] != "float32":
                    if index in measure_roots:
                        delta_batches[key].append(step[1])
                        if len(delta_batches[key]) == 256:
                            flush_delta_roots(key)
                    else:
                        unmeasured_roots[index] = True
            index += 1
    flush()
    for key in list(delta_batches):
        flush_delta_roots(key)
    for key in list(leaf_batches):
        flush_leaves(key)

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
    batches, outcomes, digests = [], Counter(), []
    verified = roots = 0
    lengths, ends = [], []
    rows_submitted = fast_steps = skips = 0
    zero_tokens = np.zeros(game.n_cells, np.uint8)
    zero_mask = np.zeros(game.n_actions, bool)
    zero_policy = np.zeros(game.n_actions, np.float32)

    predictions.seek(0)
    outputs_by_step = {}
    read_idx = 0
    for steps, *_ in unpacked:
        for _ in steps:
            if selected[read_idx]:
                (size,) = struct.unpack("<I", predictions.read(4))
                outputs_by_step[read_idx] = np.frombuffer(
                    predictions.read(8 * size), dtype=np.float64
                )
            read_idx += 1

    def run_check_pass(*, collect_outputs):
        nonlocal tree_seconds, research_seconds
        nonlocal verified, roots, rows_submitted, fast_steps, skips
        errors["max_ratio"] = 0.0
        errors["reason"] = None
        pass_p_values = []
        pass_trees = 0
        proofs = {}
        if game.name == "xiangqi":
            items = []
            scan_idx = 0
            for steps, *_ in unpacked:
                for step in steps:
                    r, st, _, _, mode, prec, edges, inode, sparse, _, vm, _, q = step
                    if scan_idx not in audited and (mode or cfg.n_evals_fast > 1):
                        out = outputs_by_step.get(scan_idx)
                        witness = (
                            (out[:-2].tolist(), out[-2], list(q), sparse.tolist(), vm)
                            if mode
                            else None
                        )
                        items.append(
                            (
                                scan_idx,
                                (
                                    st,
                                    edges.tolist(),
                                    cfg.n_evals_full if mode else cfg.n_evals_fast,
                                    inode,
                                    witness,
                                ),
                            )
                        )
                    scan_idx += 1
            if items:
                proofs = dict(
                    zip(
                        (i for i, _ in items),
                        game._core.xiangqi_verify_trees(
                            [item for _, item in items],
                            game.max_moves,
                            cfg.use_proof_bounds,
                            cfg.max_considered_actions,
                            cfg.intra_tree_min_visits,
                            cfg.c_visit,
                            cfg.c_scale,
                        ),
                    )
                )
        index = 0
        for steps, terminal, rule, source, result, digest in unpacked:
            pending = defaultdict(list)
            include = new_steps[index]
            sl = _new_sp_slot(steps[0][1], steps[0][3]) if collect_outputs else None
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
                delta = shard_delta.get(precision, 0.0)
                errors["precision"] = getattr(torch, precision)
                needs_row = mode or cfg.train_fast_value_field
                mask = get_mask(st) if (mode or (collect_outputs and cfg.train_fast_value_field)) else None
                raw = draw = 0.0
                if selected[index]:
                    output = outputs_by_step[index]
                    lp, raw, draw = output[:-2], output[-2], output[-1]
                work = kl = 0.0
                pi = np.empty(0, np.float32)
                itok, imask, ipi = zero_tokens, zero_mask, zero_policy
                if mode or cfg.n_evals_fast > 1:
                    proof = proofs.get(index)
                    tree = (
                        audit_trees[index][0]
                        if index in audited
                        else SearchTree.from_xiangqi_proof(proof, st, cfg)
                        if proof is not None
                        else SearchTree(
                            game,
                            cfg,
                            st,
                            edges,
                            cfg.n_evals_full if mode else cfg.n_evals_fast,
                        )
                    )
                    if collect_outputs:
                        verified += (tree.nn_evals_used + int(mode == 2)) if include else 0
                    if not mode:
                        tree.set_root_q(edges, root_q)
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
                        elig = (
                            dict(proof.eligible)
                            if proof is not None
                            else {
                                i: sum(n.visits)
                                for i, n in enumerate(tree.nodes)
                                if i and sum(n.visits) >= cfg.intra_tree_min_visits
                            }
                        )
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
                            inside = (
                                bytes(proof.intra_state)
                                if proof is not None
                                else tree.nodes[inode].state
                            )
                            imask = get_mask(inside)
                            if collect_outputs:
                                itok = get_tokens(inside)
                            ipi = checked_policy(inner, imask)
                        subset = sparse.astype(float)
                        if proof is None:
                            keys = tree.check_root(
                                subset, value, (lp, raw, draw, delta), edges, root_q
                            )
                            if collect_outputs:
                                work = _compute_root_ews_log_work(tree, subset, value)
                        else:
                            predicted_value, predicted_pi, work = proof.targets
                            tree.compare_root(
                                subset, value, delta, predicted_value, predicted_pi
                            )
                        if index in audited:
                            _, outputs = audit_trees[index]
                            outputs[0] = (lp, raw, draw, delta)
                            pending[r, precision].append(
                                (tree, outputs, inode, subset, ipi, value, keys, root_q)
                            )
                        if collect_outputs:
                            pos = subset > 1e-8
                            kl = np.clip(
                                np.sum(subset[pos] * (np.log(subset[pos]) - lp[pos])), 0, 5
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
                    require(len(edges) == 0, "fast move contains search tree")
                    if collect_outputs:
                        verified += int(include)
                    if index in fast_sample:
                        p = fast_p(game, cfg, st, act, ply, lp, tau_play, rng, delta)
                        if p is not None:
                            pass_p_values.append(p)
                if collect_outputs:
                    roots += (1 + int(mode == 2)) if include else 0
                    fast_steps += int(include and mode != 1)
                    for k, item in (
                        ("tokens", get_tokens(st) if needs_row else None),
                        ("masks", mask),
                        ("is_full", bool(mode)),
                        ("pis", pi),
                        ("vmix", value),
                        ("vraw", raw),
                        ("draw_raw", draw),
                        ("log_work", work),
                        ("kl", kl),
                        ("intra_tokens", itok),
                        ("intra_masks", imask),
                        ("intra_pis", ipi),
                        ("intra_w", weight),
                    ):
                        sl[k].append(item)
                index += 1
            started = perf_counter()
            for (r, precision), trees in pending.items():
                errors["precision"] = getattr(torch, precision)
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
                        inner = tree.nodes[inode]
                        cv = cfg.c_visit * (
                            sum(inner.visits) / sum(root.visits)
                            if cfg.intra_scale_mode == "prop"
                            else 1
                        )
                        _, pred_inner, _ = _compute_v_mix_and_completed(
                            inner, cv, cfg.c_scale, cfg.use_proof_bounds
                        )
                        close(
                            ipi[get_mask(inner.state)],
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
            tree_seconds += perf_counter() - started
            if not collect_outputs:
                continue
            rows_submitted += (
                len(steps) if cfg.train_fast_value_field else sum(sl["is_full"])
            )
            if not include:
                skips += 1
                continue
            batch = finished_game_rows(game, cfg, sl, terminal)
            batches.append(stage_batch(batch) if stage_batch is not None else batch)
            length = steps[-1][3] + 1
            lengths.append(length)
            ends.append(int(game.piece_count(terminal)))
            digests.append(digest)
            if source != "rgsc":
                first_result = -result if length % 2 else result
                rule_name = (
                    ("freestyle", "standard", "renju")[rule]
                    if game.name == "gomoku15_multirule"
                    else "standard"
                )
                outcomes[steps[-1][0], rule_name, first_result] += 1
        return pass_p_values, pass_trees

    p_values, n_trees = run_check_pass(collect_outputs=True)
    if errors["reason"] is not None and bool(unmeasured_roots.any()):
        measure_remaining_deltas()
        rng.bit_generator.state = copy.deepcopy(check_rng_state)
        p_values, n_trees = run_check_pass(collect_outputs=False)
    distribution = [
        dict(
            model_round=r,
            rule=rule,
            first_wins=outcomes[r, rule, 1],
            draws=outcomes[r, rule, 0],
            second_wins=outcomes[r, rule, -1],
        )
        for r, rule in sorted({(r, rule) for r, rule, _ in outcomes})
    ]
    evidence = [p_to_e(p) for p in p_values]
    if new_steps.any():
        evidence.append(50.0 if errors["reason"] else 0.5 / 0.99)
    log_e = math.log(sum(evidence) / len(evidence)) if evidence else None
    return (
        batches,
        digests,
        dict(evals_verified=verified, games_verified=len(digests), log_e=log_e, outcomes=distribution),
        dict(
            verify_forward_sec=root_seconds, verify_tree_sec=tree_seconds, verify_research_sec=research_seconds,
            spotcheck_moves=len(audited), trees_recomputed=n_trees,
            verify_root_positions=root_positions, verify_leaf_positions=leaf_positions,
            root_evals=roots,
            leaf_evals=verified - roots,
            sp_steps=int(new_steps.sum()),
            sp_fast_steps=fast_steps,
            rows_submitted=rows_submitted,
            duplicates=skips,
            numeric_error=errors["reason"],
            max_numeric_ratio=errors["max_ratio"],
            sp_lengths=lengths,
            sp_end_pieces=ends,
            sp_lt60=sum(n < 60 for n in lengths),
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
    from minimax_flow.pb_bvw import collect_gumbel_selfplay_batch, select_amp_dtype
    from minimax_flow.shard_records import encode, read_shard

    version = (Path(__file__).resolve().parents[1] / "hub_client_version").read_text().strip()
    key = (
        version,
        str(device),
        game.name,
        getattr(game, "max_moves", None),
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

        budget = max(32, 8 * cfg.n_evals_full)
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
