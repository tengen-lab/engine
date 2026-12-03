"""Resample device-check groups and count exact rejection probabilities on a fixed corpus."""

import argparse
import gzip
import json
import math
from pathlib import Path

import numpy as np


def groups(n, count, rng, size):
    g = rng.integers(n, size=(count, size))
    duplicate = np.any(np.diff(np.sort(g, axis=1), axis=1) == 0, axis=1)
    while duplicate.any():
        g[duplicate] = rng.integers(n, size=(int(duplicate.sum()), size))
        duplicate = np.any(np.diff(np.sort(g, axis=1), axis=1) == 0, axis=1)
    return g


def exact_rates(tol, errors, size):
    # Give every group a unique last row, sorted by calibration tolerance (ties by row).
    # Its other size-1 rows then face this same threshold. Count their possible subsets.
    order = np.argsort(tol, kind="stable")
    tol, errors = tol[order], errors[order]
    histogram = [0] * (size + 1)
    for i in range(size - 1, len(tol)):
        if not np.isfinite(errors[i]):
            continue
        earlier = errors[:i]
        finite = np.isfinite(earlier)
        bad = int(np.count_nonzero(finite & (earlier > tol[i])))
        good = int(finite.sum()) - bad
        for j in range(max(0, size - 1 - good), min(size - 1, bad) + 1):
            histogram[j + int(errors[i] > tol[i])] += math.comb(bad, j) * math.comb(
                good, size - 1 - j
            )
    total = math.comb(len(tol), size)
    # Nonfinite groups never enter the histogram, so they reject at every threshold.
    return {k: (total - sum(histogram[:k])) / total for k in range(1, size + 1)}


def calculate(profile, count, seed):
    tol = np.asarray(profile["row_tolerance"])
    errors = {k: np.asarray(v, dtype=float) for k, v in profile["errors"].items()}
    rng = np.random.default_rng(seed)
    trials = {}
    exact = {}
    for size in range(4, min(16, len(tol)) + 1):
        exact[size] = {k: exact_rates(tol, e, size) for k, e in errors.items()}
        if size not in (4, 8):
            continue
        g = groups(len(tol), count, rng, size)
        group_tol = tol[g].max(axis=1)
        for threshold in (1, 2) if size == 4 else (2, 3):
            records = {}
            for k, e in errors.items():
                d = e[g]
                nonfinite = ~np.isfinite(d).all(axis=1)
                over = (d > group_tol[:, None]).sum(axis=1)
                reject = nonfinite | (over >= threshold)
                records[k] = dict(
                    rejections=int(reject.sum()),
                    rate=float(reject.mean()),
                    exact_rate=exact[size][k][threshold],
                    nonfinite_groups=int(nonfinite.sum()),
                )
            trials[f"{size}/{threshold}"] = records
    faults = set(errors) - {"clean", "one_nonfinite_row"}
    feasible = []
    for size, rates in exact.items():
        for k in range(1, size + 1):
            if rates["clean"][k] < 1e-5 and all(
                rates[f][k] >= exact[4][f][2] for f in faults
            ):
                feasible.append(
                    dict(
                        size=size,
                        threshold=k,
                        exact_rates={f: r[k] for f, r in rates.items()},
                    )
                )
                break
    return dict(
        positions=len(tol),
        groups=count,
        seed=seed,
        trials=trials,
        smallest_meeting_both_targets=feasible[0] if feasible else None,
        smallest_feasible_threshold_by_size=feasible,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("profile", type=Path)
    p.add_argument("--groups", type=int, default=100000)
    p.add_argument("--seed", type=int, default=61027)
    p.add_argument("--report", type=Path)
    a = p.parse_args()
    data = calculate(
        json.loads(gzip.decompress(a.profile.read_bytes())), a.groups, a.seed
    )
    text = json.dumps(data, indent=2, allow_nan=False)
    if a.report:
        a.report.write_text(text + "\n")
    else:
        print(text)
