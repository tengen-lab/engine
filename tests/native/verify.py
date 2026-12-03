"""Replay complete submissions at high intensity using the existing learner."""

import argparse
import json
import math
import zipfile
import zlib
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

from compare_games import holm
from reference import report, setup, sha256, shard
from scripts.run_hub_task import HubExecutor
from minimax_flow import shard_verification as sv


def collect_ranges(stats, batch):
    for k, values in (batch or {}).items():
        if values is None:
            continue
        v = np.asarray(values)
        if not v.size:
            continue
        lo, hi = v.min().item(), v.max().item()
        bound = stats.setdefault(k, dict(min=lo, max=hi, dtype=v.dtype.str))
        bound.update(min=min(bound["min"], lo), max=max(bound["max"], hi))


def record_p(func, values):
    def call(*args, **kwargs):
        p = func(*args, **kwargs)
        if p is not None:
            values.append(float(p))
        return p

    return call


def audit_file(path, recipe, model, target, model_round, seed, recent):
    ranks = dict(search_p=[], fast_p=[])
    bounds = {}
    row = dict(shard=path.name, ranks=ranks, numeric_ratio=None, log_e=None)
    try:
        _, arrays = shard(path, recipe, target, model_round)
        with (
            patch.object(sv, "search_p", record_p(sv.search_p, ranks["search_p"])),
            patch.object(sv, "fast_p", record_p(sv.fast_p, ranks["fast_p"])),
        ):
            _, digests, verified, stats = sv.verify_games(
                arrays,
                recipe.game,
                recipe.cfg,
                lambda _: model,
                recent,
                check_level="high",
                tau_play=recipe.cfg.tau_play_start,
                rng=np.random.default_rng(seed),
                stage_batch=lambda batch: collect_ranges(bounds, batch),
            )
        row.update(
            log_e=verified["log_e"],
            numeric_ratio=stats["max_numeric_ratio"],
            games_verified=verified["games_verified"],
            evals_verified=verified["evals_verified"],
            duplicates=stats["duplicates"],
            full_roots_audited=stats["trees_recomputed"],
            reason=stats["numeric_error"],
            training_fields=bounds,
        )
        row["outcome"] = "numeric" if row["reason"] else "accepted"
        if row["outcome"] == "accepted":
            recent.update(dict.fromkeys(digests))
    except (zipfile.BadZipFile, EOFError, zlib.error) as exc:
        row.update(outcome="corrupt", reason=str(exc))
    except (ValueError, KeyError, TypeError, IndexError, OverflowError) as exc:
        row.update(outcome="violation", reason=str(exc))
    return row


def uniformity(values, primary, seed):
    stats = dict(
        count=len(values),
        deciles=np.histogram(values, bins=10, range=(0, 1))[0].tolist(),
        mean=float(np.mean(values)) if values else None,
        independent_shards=len(primary),
        ks_distance=None,
        p=None,
    )
    n = len(primary)
    if not n:
        return stats
    grid = np.arange(n) / n

    def distance(x):
        x = np.sort(x)
        return np.maximum(np.max(x - grid, axis=-1), np.max(grid + 1 / n - x, axis=-1))

    observed = distance(primary)
    rng = np.random.default_rng(seed)
    total = 0
    for _ in range(100):
        total += int((distance(rng.random((100, n))) >= observed).sum())
    stats.update(ks_distance=float(observed), p=(total + 1) / 10001)
    return stats


def summarize(records, seed):
    cumulative = mark = maximum = 0.0
    primary = [r for r in records if r["repeat"] == 0]
    for r in primary:
        if r["log_e"] is not None:
            cumulative += r["log_e"]
            mark = r["log_e"] + max(0.0, mark)
            maximum = max(mark, maximum)
        r.update(cumulative_log_e=cumulative, hub_mark=mark)
    ranks = {}
    for name in ["search_p", "fast_p"]:
        all_p = [p for r in records for p in r["ranks"][name]]
        # One randomized audit draw per independent lease for the inferential KS.
        first = [r["ranks"][name][0] for r in primary if r["ranks"][name]]
        ranks[name] = uniformity(all_p, first, seed)
    adjusted = holm({k: v["p"] for k, v in ranks.items() if v["p"] is not None})
    for k, r in ranks.items():
        r["holm_p"] = adjusted.get(k)
    return dict(
        shards=len(primary),
        audit_runs=len(records),
        cumulative_log_e=cumulative,
        hub_peak=maximum,
        hub_alarm=maximum >= math.log(1_000_000),
        uniformity=ranks,
        rank_rejections=[k for k, p in adjusted.items() if p <= 0.025],
        rejected_shards=sorted(
            {r["shard"] for r in records if r["outcome"] != "accepted"}
        ),
        records=records,
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--shards", nargs="+", type=Path)
    p.add_argument(
        "--merge",
        nargs="+",
        type=Path,
        help="summarize independent per-lease audit reports in order",
    )
    p.add_argument("--weights", type=Path)
    p.add_argument("--device", choices=["cpu", "cuda:0"], default="cpu")
    p.add_argument("--repeats", type=int, default=2)
    p.add_argument("--target", type=int, default=150000)
    p.add_argument("--round", type=int, default=1)
    p.add_argument("--seed", type=int, default=4183)
    p.add_argument("--report", type=Path)
    a = p.parse_args()
    if bool(a.shards) == bool(a.merge) or (a.shards and not a.weights) or a.repeats < 1:
        p.error("supply --shards and --weights, or --merge; repeats must be positive")
    records = []
    if a.merge:
        runs = [json.loads(f.read_text()) for f in a.merge]
        if (
            len(
                {
                    (r["weights_sha256"], r["model_round"], r["target"], r["seed"])
                    for r in runs
                }
            )
            != 1
        ):
            p.error("reports used different weights, rounds, lease budgets or seeds")
        records = [row for run in runs for row in run["records"]]
        weight_hash, a.round, a.target, a.seed = (
            runs[0][k] for k in ["weights_sha256", "model_round", "target", "seed"]
        )
    else:
        torch.set_num_threads(min(4, torch.get_num_threads()))
        if a.device == "cuda:0":
            torch.cuda.set_per_process_memory_fraction(
                min(1, 3 * 2**30 / torch.cuda.get_device_properties(0).total_memory), 0
            )
        recipe = setup(a.device)
        weight_hash = sha256(a.weights)
        model = HubExecutor().model(
            recipe, a.weights, torch.device(a.device), weight_hash
        )
        files = [(f, sha256(f)) for f in a.shards]
        for rep in range(a.repeats):
            recent = {}
            for path, digest in files:
                seed = np.random.SeedSequence([a.seed, rep, int(digest[:16], 16)])
                r = audit_file(path, recipe, model, a.target, a.round, seed, recent)
                records.append(dict(r, repeat=rep, sha256=digest))
    if len({(r["sha256"], r["repeat"]) for r in records}) != len(records):
        p.error("repeated shard and repeat number")
    summary = summarize(records, a.seed)
    summary.update(
        weights_sha256=weight_hash, model_round=a.round, target=a.target, seed=a.seed
    )
    report(summary, a.report)
    return int(
        bool(
            summary["rejected_shards"]
            or summary["hub_alarm"]
            or summary["rank_rejections"]
        )
    )


if __name__ == "__main__":
    raise SystemExit(main())
