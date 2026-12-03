"""Rule, network and statistical checks for schema-2 game records."""

from collections import Counter
from contextvars import ContextVar
import math
import tempfile
from time import perf_counter
from collections import defaultdict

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


@torch.no_grad()
def forward(game, cfg, model, states, precision, *, leaf=False):
    device = next(model.parameters()).device
    iters = cfg.adaptive_loop_leaf_iters if leaf else cfg.adaptive_loop_root_iters
    tok = torch.from_numpy(np.stack([game.encode_tokens(s) for s in states])).to(device)
    mask = torch.from_numpy(np.stack([game.legal_mask(s) for s in states])).to(device)
    dtype = getattr(torch, precision)
    with torch.autocast(
        device.type, dtype=dtype if dtype != torch.float32 else torch.bfloat16, enabled=dtype != torch.float32
    ):
        low = _forward_model(model, tok, mask, tau=1.0, amp_dtype=None, n_iters=iters)
    high = low if dtype == torch.float32 else _forward_model(model, tok, mask, tau=1.0, amp_dtype=None, n_iters=iters)
    result = []
    for i in range(len(states)):

        def values(out):
            lp = out["log_pi"][i].float()[mask[i]].cpu().numpy().astype(np.float64)
            raw = out["v"][i].item()
            draw = torch.softmax(out["v_logits"][i].float(), -1)[1].item() if cfg.value_bins == 3 else 0.0
            return lp, raw, draw

        lp, v, d = values(low)
        hp, hv, hd = values(high)
        result.append((lp, v, d, max(float(np.max(abs(lp - hp))), abs(v - hv), abs(d - hd))))
    return result


def rank_p(scores, rng, *, two_sided=False):
    scores = np.asarray(scores)
    # A random position within the tie block gives a continuous uniform rank under exchangeability.
    p = ((scores > scores[0]).sum() + rng.random() * (scores == scores[0]).sum()) / len(scores)
    return max(np.finfo(float).tiny, 2 * min(p, 1 - p) if two_sided else p)


def p_to_e(p):
    # Calibrator with finite variance: integral_0^1 (3/4) p^(-1/4) dp = 1.
    return 0.75 * p ** (-0.25)


def checked_policy(values, mask):
    require(
        len(values) == int(mask.sum())
        and np.all((values >= 0) & (values <= 1))
        and abs(float(values.sum(dtype=np.float64)) - 1) <= 2 * np.finfo(np.float32).eps,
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
            require(game.terminal_value(st) is None and action in game.legal_actions(st), "illegal tree edge")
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
        require(self.nn_evals_used <= budget and root_n <= max(1, budget - 1), "root visits exceed budget")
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
                    and game.name in ("gomoku15", "gomoku15_multirule", "othello8", "xiangqi", "go9")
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
                extra = self.incoming[j] - (1 + sum(nd.visits) - int(j in self.synthetic))
                require(
                    extra >= 0 and (extra == 0 or (cfg.use_proof_bounds and nd.l == nd.u)),
                    "tree visits do not conserve",
                )
        self.game, self.cfg = game, cfg

    def backup(self, outputs):
        delta = max(o[3] for o in outputs.values())
        for i in reversed(range(len(self.nodes))):
            nd = self.nodes[i]
            if nd.is_terminal:
                nd.node_v_sum = self.incoming[i] * nd.v_raw
                continue
            lp, v, _, _ = outputs[i]
            nd.logits, nd.pi_prior = lp.tolist(), _softmax_list(lp.tolist())
            nd.v_raw = nd.l if i == 0 and i in self.synthetic and len(nd.acts) == 1 else v
            for k, c in enumerate(nd.children):
                if c is not None:
                    nd.q_sum[k] = -self.nodes[c].node_v_sum
            extra = self.incoming[i] - 1 - sum(nd.visits)
            if i in self.synthetic:
                nd.node_v_sum = self.incoming[i] * nd.l
            else:
                nd.node_v_sum = nd.v_raw + sum(nd.q_sum) + max(0, extra) * nd.l
        return delta

    def root_estimate(self, pi, vm, output):
        cfg, nd = self.cfg, self.nodes[0]
        lp, raw, _, delta = output
        nd.logits, nd.pi_prior = lp.tolist(), _softmax_list(lp.tolist())
        nd.v_raw = nd.l if 0 in self.synthetic and len(nd.acts) == 1 else raw
        counts = np.asarray(nd.visits)
        adm = np.asarray(_admissible_gumbel_edges(nd) if cfg.use_proof_bounds else [True] * len(lp))
        require(np.all(pi[~adm] == 0), "nonzero policy on a disproven move")
        if cfg.use_proof_bounds and nd.l == nd.u:
            value, predicted, _ = _compute_v_mix_and_completed(nd, cfg.c_visit, cfg.c_scale, True)
            close(pi, predicted, delta, cfg, "solved policy")
            close(vm, value, 0, cfg, "proven value")
            return True
        # On every admissible edge log(pi)-log(prior) = C + scale*q/2.
        # An unvisited edge fixes C via completed Q = clamp(v_mix,L,U).
        # If the normalizer is not identifiable or a visited edge is hidden, recompute the tree.
        free = (counts == 0) & adm
        scale = (cfg.c_visit + max(nd.visits)) * cfg.c_scale / 2
        if not free.any() or not scale or np.any(pi[adm] < np.finfo(np.float32).tiny) or not adm.all():
            return False
        diff = np.log(pi.astype(float)) - lp
        completion = np.clip(vm, nd.l_child, nd.u_child)
        offset = float(np.median((diff - scale * completion)[free]))
        q = (diff - offset) / scale
        close(q[free], completion[free], delta, cfg, "unvisited Q", factor=2 + 2 / scale)
        close(q, np.clip(q, nd.l_child, nd.u_child), delta, cfg, "Q bounds", factor=2 + 2 / scale)
        nd.q_sum = (counts * q).tolist()
        value, _, _ = _compute_v_mix_and_completed(nd, cfg.c_visit, cfg.c_scale, cfg.use_proof_bounds)
        close(vm, value, delta, cfg, "mixed value", factor=3 + 2 / scale)
        return True


def search_p(game, cfg, model, state, action, pi, value, rng, precision):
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
    obs = np.column_stack((np.vstack([pi, *policies]), np.array([value, *values])))
    choices = np.array([action, *actions])
    counts = Counter(choices)
    scores = np.abs(obs - np.median(obs, axis=0)).sum(axis=1) + [1 - counts[a] / len(choices) for a in choices]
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
    offsets = dict(moves=0, steps=0, edges=0, policies=0)

    def take(name, n):
        i = offsets[name]
        require(n <= len(arrays[name]) - i, f"truncated {name} array")
        offsets[name] += n
        return arrays[name][i : i + n]

    require(len(arrays["moves"]) == len(arrays["rounds"]), "round/move count mismatch")
    for rule, source, start, length, result in arrays["games"].tolist():
        require(0 <= rule < (3 if game.name == "gomoku15_multirule" else 1), "unknown initial rule")
        require(source < len(SOURCES) and start < length, "invalid self-play starting ply")
        label = SOURCES[source]
        if label == "initial":
            require(start == 0, "nonempty initial opening")
        if label in ("random", "balanced"):
            require(start <= cfg.random_opening_max_plies, "opening exceeds recipe")
        if label == "rgsc":
            require(start >= 4 and cfg.rgsc_prob > 0, "invalid regret restart")
        initial = game.initial_state(rule) if game.name == "gomoku15_multirule" else game.initial_state()
        off = offsets["moves"]
        moves = take("moves", length)
        rounds = arrays["rounds"][off : off + length]
        require(
            (rounds >= -1).all() and (rounds[start:] >= 0).all() and (np.diff(rounds[start:]) >= 0).all(),
            "invalid per-move model round",
        )
        digest = game_fingerprint(game, rule, start, moves)
        st, steps = initial, []
        for ply, (act, r) in enumerate(zip(moves.tolist(), rounds.tolist())):
            require(
                game.terminal_value(st) is None and act in game.legal_actions(st),
                f"illegal move {act} at ply {ply}",
            )
            if ply >= start:
                mode, precision, ne, inode, np_, ni, v, w = take("steps", 1)[0].tolist()
                require(mode <= 2 and precision < len(PRECISIONS), "invalid search mode or precision")
                require(mode != 2 or cfg.promote_voluntary_end_fast, "unexpected fast-move promotion")
                mask = game.legal_mask(st)
                if mode == 2:
                    require(
                        any(game.is_voluntary_end_step(st, a, mask) for a in np.flatnonzero(mask)),
                        "no move eligible for promotion",
                    )
                elif mode == 0:
                    require(
                        not (cfg.promote_voluntary_end_fast and game.is_voluntary_end_step(st, act, mask)),
                        "voluntary end marked fast",
                    )
                edges = take("edges", ne)
                root_pi, inner = take("policies", np_), take("policies", ni)
                require(
                    (mode != 0 or (np_ == ni == inode == w == v == 0)) and (inode != 0 or (ni == w == 0)),
                    "unexpected fast/intra payload",
                )
                require(abs(v) <= 1, "search value out of range")
                steps.append((r, st, act, ply, mode, PRECISIONS[precision], edges, inode, root_pi, inner, v, w))
            st = game.step(st, act)
        term = game.terminal_value(st)
        require(term is not None and term == result, "incomplete game or incorrect terminal result")
        yield steps, st, rule, label, result, digest
    require(all(len(arrays[k]) == off for k, off in offsets.items()), "unreferenced records at end of shard")


def verify_games(arrays, game, cfg, load_model, recent, *, check_level, tau_play, rng, stage_batch=None):
    errors = {"max_ratio": 0.0, "reason": None}
    token = _numeric.set(errors)
    try:
        with tempfile.TemporaryFile() as predictions:
            return _verify_games(arrays, game, cfg, load_model, recent, check_level, tau_play, rng, errors, predictions, stage_batch)
    finally:
        _numeric.reset(token)


def _verify_games(arrays, game, cfg, load_model, recent, check_level, tau_play, rng, errors, predictions, stage_batch):
    root_seconds = tree_seconds = research_seconds = 0.0
    n_trees = 0
    # The tolerance and audit draw belong to the whole shard. Spool only legal
    # root predictions while replaying one game at a time, then check with that tolerance.
    new_steps = np.zeros(len(arrays["steps"]), dtype=bool)
    shard_delta = {}
    seen = set()
    offset = 0
    for steps, *_, digest in unpack_games(arrays, game, cfg):
        if digest not in recent and digest not in seen:
            new_steps[offset:offset + len(steps)] = True
            seen.add(digest)
        offset += len(steps)
        started = perf_counter()
        roots = [None] * len(steps)
        for r, precision in sorted({(s[0], s[5]) for s in steps}):
            indices = [i for i, s in enumerate(steps) if (s[0], s[5]) == (r, precision)]
            model = load_model(r)
            for start in range(0, len(indices), 256):
                chunk = indices[start:start + 256]
                for i, (lp, value, draw, delta) in zip(chunk, forward(game, cfg, model, [steps[i][1] for i in chunk], precision)):
                    shard_delta[precision] = max(shard_delta.get(precision, 0.0), delta)
                    roots[i] = np.append(lp, (value, draw)).tobytes()
        predictions.writelines(roots)
        root_seconds += perf_counter() - started
    predictions.seek(0)
    full_steps = np.flatnonzero(new_steps & (arrays["steps"]["mode"] != 0))
    fast_steps = np.flatnonzero(new_steps & (arrays["steps"]["mode"] == 0))
    multiplier = 4 if check_level == "high" else 1
    research = set(rng.choice(full_steps, min(multiplier, len(full_steps)), replace=False).tolist())
    fast_sample = set(rng.choice(fast_steps, min(multiplier, len(fast_steps)), replace=False).tolist())
    audit_count = min(len(full_steps), multiplier * min(64, max(4, math.ceil(len(full_steps) / 16))))
    remainder = sorted(set(full_steps) - research)
    audited = research | set(rng.choice(remainder, audit_count - len(research), replace=False).tolist())
    batches, p_values, outcomes, digests = [], [], Counter(), []
    verified = roots = index = 0
    lengths, ends = [], []
    rows_submitted = fast_steps = skips = 0
    for steps, terminal, rule, source, result, digest in unpack_games(arrays, game, cfg):
        pending = defaultdict(list)
        include = new_steps[index]
        sl = _new_sp_slot(steps[0][1], steps[0][3])
        for r, st, act, ply, mode, precision, edges, inode, sparse, inner, value, weight in steps:
            delta = shard_delta[precision]
            errors["precision"] = getattr(torch, precision)
            mask = game.legal_mask(st)
            output = np.frombuffer(predictions.read(8 * (int(mask.sum()) + 2)), dtype=np.float64)
            lp, raw, draw = output[:-2], output[-2], output[-1]
            model = load_model(r)
            work = kl = 0.0
            pi = np.empty(0, np.float32)
            itok = np.zeros(game.n_cells, np.uint8)
            imask = np.zeros(game.n_actions, bool)
            ipi = np.zeros(game.n_actions, np.float32)
            if mode or cfg.n_evals_fast > 1:
                tree = SearchTree(game, cfg, st, edges, cfg.n_evals_full if mode else cfg.n_evals_fast)
                verified += (tree.nn_evals_used + int(mode == 2)) if include else 0
                if mode:
                    pi = checked_policy(sparse, mask)
                    root = tree.nodes[0]
                    if cfg.use_proof_bounds:
                        require(_admissible_gumbel_edges(root)[root.acts.index(act)], "played a disproven move")
                    elif root.visits:
                        require(
                            root.visits[root.acts.index(act)] == max(root.visits), "played move contradicts visits"
                        )
                    elig = {
                        i: sum(n.visits)
                        for i, n in enumerate(tree.nodes)
                        if i and sum(n.visits) >= cfg.intra_tree_min_visits
                    }
                    require(
                        bool(inode) == (cfg.intra_tree_policy and bool(elig)), "intra sample missing or unexpected"
                    )
                    if inode:
                        require(inode in elig, "intra sample outside eligible tree")
                        expected_w = float(np.float32(sum(elig.values()) / sum(root.visits)))
                        require(weight == expected_w, "intra weight differs from visits")
                        inside = tree.nodes[inode]
                        itok, imask = game.encode_tokens(inside.state), game.legal_mask(inside.state)
                        ipi = checked_policy(inner, imask)
                    subset = sparse.astype(float)
                    identifiable = tree.root_estimate(subset, value, (lp, raw, draw, delta))
                    if identifiable:
                        work = _compute_root_ews_log_work(tree, subset, value)
                    if index in audited or not identifiable:
                        pending[r, precision].append((tree, {0: (lp, raw, draw, delta)}, inode, subset, ipi,
                                                        value, identifiable, len(sl["log_work"])))
                    pos = subset > 1e-8
                    kl = np.clip(np.sum(subset[pos] * (np.log(subset[pos]) - lp[pos])), 0, 5)
                    if index in research:
                        started = perf_counter()
                        p_values.append(search_p(game, cfg, model, st, act, pi, value, rng, precision))
                        research_seconds += perf_counter() - started
            else:
                require(len(edges) == 0, "fast move contains search tree")
                verified += int(include)
                if index in fast_sample:
                    p = fast_p(game, cfg, st, act, ply, lp, tau_play, rng, delta)
                    if p is not None:
                        p_values.append(p)
            roots += (1 + int(mode == 2)) if include else 0
            fast_steps += int(include and mode != 1)
            for k, item in (
                ("tokens", game.encode_tokens(st)),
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
            model = load_model(r)
            leaves = [(outputs, i, n.state) for tree, outputs, *_ in trees
                      for i, n in enumerate(tree.nodes) if i and not n.is_terminal]
            for start in range(0, len(leaves), 256):
                chunk = leaves[start:start + 256]
                for (outputs, i, _), out in zip(chunk, forward(game, cfg, model, [x[2] for x in chunk], precision, leaf=True)):
                    outputs[i] = out
            errors["precision"] = getattr(torch, precision)
            for tree, outputs, inode, subset, ipi, value, identifiable, j in trees:
                delta = tree.backup(outputs)
                root = tree.nodes[0]
                predicted, pred_pi, _ = _compute_v_mix_and_completed(root, cfg.c_visit, cfg.c_scale, cfg.use_proof_bounds)
                close(value, predicted, delta, cfg, "tree value")
                scale = 1 + abs((cfg.c_visit + max(root.visits)) * cfg.c_scale)
                close(subset, np.asarray(pred_pi), delta, cfg, "tree policy", factor=scale)
                if inode:
                    inner = tree.nodes[inode]
                    cv = cfg.c_visit * (sum(inner.visits) / sum(root.visits) if cfg.intra_scale_mode == "prop" else 1)
                    _, pred_inner, _ = _compute_v_mix_and_completed(inner, cv, cfg.c_scale, cfg.use_proof_bounds)
                    close(ipi[game.legal_mask(inner.state)], pred_inner, delta, cfg, "intra policy", factor=scale)
                if not identifiable:
                    sl["log_work"][j] = _compute_root_ews_log_work(tree, subset, value)
            n_trees += len(trees)
        tree_seconds += perf_counter() - started
        rows_submitted += len(steps) if cfg.train_fast_value_field else sum(sl["is_full"])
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
                ("freestyle", "standard", "renju")[rule] if game.name == "gomoku15_multirule" else "standard"
            )
            outcomes[steps[-1][0], rule_name, first_result] += 1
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
                            schema_version=2,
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
