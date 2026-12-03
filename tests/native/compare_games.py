"""Compare independent complete Python and candidate Xiangqi leases."""

import argparse
import itertools
import math
from collections import Counter
from pathlib import Path
from statistics import NormalDist

import numpy as np

from reference import report, setup, sha256, shard
from minimax_flow.shard_records import PRECISIONS, SOURCES
from minimax_flow.shard_verification import unpack_games


def ranges(arrays):
    result = {}
    for name, array in arrays.items():
        for k in array.dtype.names or [None]:
            v = array[k] if k else array
            result[name + ("." + k if k else "")] = dict(
                dtype=v.dtype.str,
                count=len(v),
                min=v.min().item() if v.size else None,
                max=v.max().item() if v.size else None,
            )
    return result


def summarize(path, recipe, target, model_round, precision):
    meta, arrays = shard(path, recipe, target, model_round)
    g, cfg = recipe.game, recipe.cfg
    wire = ranges(arrays)
    counts = np.bincount(arrays["steps"]["precision"], minlength=len(PRECISIONS))
    tags = {name: int(counts[i]) for i, name in enumerate(PRECISIONS)}
    if tags[precision] != len(arrays["steps"]):
        raise ValueError(f"{path}: expected {precision}, got {tags}")
    stats = Counter()
    played = np.zeros(g.n_actions)
    results, sources = np.zeros(3), np.zeros(len(SOURCES))
    lengths = []
    for steps, terminal, _, source, outcome, _ in unpack_games(arrays, g, cfg):
        _, last, act, end_ply, *_ = steps[-1]
        length = end_ply + 1
        lengths.append(length)
        results[1 + (-outcome if length % 2 else outcome)] += 1
        sources[SOURCES.index(source)] += 1
        stats["voluntary"] += int(g.is_voluntary_termination(last, act, terminal))
        trees = []
        for _, st, act, _, mode, _, edges, inode, pi, _, _, _, _ in steps:
            stats["steps"] += 1
            played[act] += 1
            if mode or cfg.n_evals_fast > 1:
                trees.append(
                    (
                        st,
                        edges.tolist(),
                        cfg.n_evals_full if mode else cfg.n_evals_fast,
                        inode,
                        None,
                    )
                )
            else:
                stats["evals"] += 1
            stats["evals"] += int(mode == 2)
            if mode:
                stats["full"] += 1
                positive = pi[pi > 0]
                stats["entropy"] -= (positive * np.log(positive)).sum()
                stats["visits"] += int(edges["visits"][edges["parent"] == 0].sum())
                stats["intra"] += bool(inode)
        if trees:
            proofs = g._core.xiangqi_verify_trees(
                trees,
                g.max_moves,
                cfg.use_proof_bounds,
                cfg.max_considered_actions,
                cfg.intra_tree_min_visits,
                cfg.c_visit,
                cfg.c_scale,
            )
            stats["evals"] += sum(t.nn_evals for t in proofs)
    if not stats["full"]:
        raise ValueError(
            f"{path}: no full roots available to compare entropy, visits and intra samples"
        )
    games = len(lengths)
    distribution = np.histogram(lengths, bins=[0, 30, 60, 90, 120, 180, np.inf])[0]
    metrics = dict(
        length=np.mean(lengths),
        length_distribution=distribution / games,
        result_distribution=results / games,
        full_fraction=stats["full"] / stats["steps"],
        evals_per_game=stats["evals"] / games,
        spent_per_game=meta["evals"] / games,
        policy_entropy=stats["entropy"] / stats["full"],
        root_visits=stats["visits"] / stats["full"],
        move_distribution=played / stats["steps"],
        intra_fraction=stats["intra"] / stats["full"],
        opening_distribution=sources / games,
        voluntary_ends_per_game=stats["voluntary"] / games,
    )
    return metrics, dict(
        path=str(path.name),
        games=games,
        steps=stats["steps"],
        full_roots=stats["full"],
        voluntary_ends=stats["voluntary"],
        first_losses_draws_wins=results.astype(int).tolist(),
        opening_sources=dict(zip(SOURCES, sources.astype(int).tolist())),
        precisions=tags,
        submitted_ranges=wire,
    )


def holm(pvalues):
    ordered = sorted(pvalues, key=pvalues.get)
    last, adjusted = 0, {}
    for i, k in enumerate(ordered):
        last = max(last, min(1.0, (len(ordered) - i) * pvalues[k]))
        adjusted[k] = last
    return adjusted


def splits(n, nx, iterations, rng):
    total = math.comb(n, nx)
    exact = total <= iterations
    groups = (
        itertools.combinations(range(n), nx)
        if exact
        else (rng.choice(n, nx, replace=False) for _ in range(iterations))
    )
    weights = np.full((total if exact else iterations, n), 1 / (n - nx))
    for w, selected in zip(weights, groups):
        w[list(selected)] = -1 / nx
    return weights, exact


def test_metrics(ref, candidate, iterations, alpha, seed):
    nx, ny = len(ref), len(candidate)
    perms, exact = splits(nx + ny, nx, iterations, np.random.default_rng(seed))
    result = {}
    normal = NormalDist()
    z = normal.inv_cdf(1 - alpha / (2 * len(ref[0]))) + normal.inv_cdf(0.8)
    for k in ref[0]:
        x, y = np.asarray([s[k] for s in ref]), np.asarray([s[k] for s in candidate])
        delta = y.mean(axis=0) - x.mean(axis=0)
        scalar = x.ndim == 1
        effect = float(delta) if scalar else float(0.5 * np.abs(delta).sum())
        total = 0
        data = np.concatenate((x, y))
        # Center first so constant metrics have exactly zero permutation distance.
        data = data - data[0]
        for start in range(0, len(perms), 128):
            permuted = perms[start : start + 128] @ data
            distances = (
                np.abs(permuted) if scalar else 0.5 * np.abs(permuted).sum(axis=1)
            )
            total += int(
                np.count_nonzero(distances >= abs(effect) - 1e-12 * max(1, abs(effect)))
            )
        p = total / len(perms) if exact else (1 + total) / (1 + len(perms))
        row = dict(
            effect=effect,
            effect_unit="mean change" if scalar else "total variation distance",
            p=p,
        )
        if scalar:
            mu, sigma = float(x.mean()), float(x.std(ddof=1))
            mde = z * sigma * math.sqrt(1 / nx + 1 / ny)
            row.update(
                reference_mean=mu,
                candidate_mean=float(y.mean()),
                reference_between_shard_sd=sigma,
                mde80_absolute=mde if sigma else None,
                mde80_pct_of_reference=100 * mde / abs(mu) if mu and sigma else None,
            )
            if k == "length":
                row["estimated_shards_per_arm_for_3pct"] = (
                    max(2, math.ceil(2 * (z * sigma / (0.03 * mu)) ** 2))
                    if sigma
                    else None
                )
        elif x.shape[1] <= 10:
            row.update(
                reference_proportions=x.mean(axis=0).tolist(),
                candidate_proportions=y.mean(axis=0).tolist(),
            )
        else:
            row["largest_action_shifts"] = {
                str(i): float(delta[i]) for i in np.argsort(np.abs(delta))[-10:][::-1]
            }
        result[k] = row
    adjusted = holm({k: v["p"] for k, v in result.items()})
    for k, row in result.items():
        row.update(holm_p=adjusted[k], reject=adjusted[k] <= alpha)
    minimum_p = (2 if nx == ny else 1) / len(perms) if exact else 1 / (len(perms) + 1)
    return dict(
        metrics=result,
        minimum_attainable_p=minimum_p,
        can_reject_at_this_resolution=minimum_p * len(result) <= alpha,
        exact=exact,
        permutations=len(perms),
        alpha=alpha,
        rejected=[k for k, v in result.items() if v["reject"]],
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--python", nargs="+", type=Path, required=True)
    p.add_argument("--candidate", nargs="+", type=Path, required=True)
    p.add_argument("--precision", choices=PRECISIONS, default="float16")
    p.add_argument("--reference-precision", choices=PRECISIONS, default="float16")
    p.add_argument("--target", type=int, default=150000)
    p.add_argument("--round", type=int, default=1)
    p.add_argument("--permutations", type=int, default=9999)
    p.add_argument("--seed", type=int, default=3327)
    p.add_argument("--report", type=Path)
    a = p.parse_args()
    if min(len(a.python), len(a.candidate)) < 2 or a.permutations < 1:
        p.error("need >=2 independent shards per arm and positive permutations")
    files = a.python + a.candidate
    if len(set(map(sha256, files))) != len(files):
        p.error("repeated shard content within or across arms")
    recipe = setup()
    samples, details = [], []
    for paths, prec in [(a.python, a.reference_precision), (a.candidate, a.precision)]:
        rows = [summarize(path, recipe, a.target, a.round, prec) for path in paths]
        samples.append([x[0] for x in rows])
        details.append([x[1] for x in rows])
    result = test_metrics(*samples, a.permutations, 0.025, a.seed)
    result.update(python=details[0], candidate=details[1], seed=a.seed)
    report(result, a.report)
    return int(bool(result["rejected"]))


if __name__ == "__main__":
    raise SystemExit(main())
