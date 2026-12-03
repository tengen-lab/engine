"""Replay the four-root device check with real activations and injected inference faults."""

import argparse
from pathlib import Path

import numpy as np
import torch

from inference import FIELDS, forward, inputs, outputs, sample_groups
from minimax_flow.device_check import tolerance
from reference import model_for, report, setup, sha256


def read_outputs(folder, n, actions):
    return {
        k: np.fromfile(folder / (k + ".f32"), "<f4").reshape(
            (n, actions) if k == "log_pi" else n
        )
        for k in FIELDS
    }


def row_errors(actual, high, legal, fields):
    diffs = []
    for k in fields:
        if k == "log_pi":
            d = np.zeros(legal.shape, dtype="f8")
            d[legal] = abs(
                actual[k][legal].astype(float) - high[k][legal].astype(float)
            )
            diffs.append(np.max(d, axis=1))
        else:
            diffs.append(np.abs(actual[k].astype(float) - high[k].astype(float)))
    return np.maximum.reduce(diffs)


def groups(n, count, rng):
    # Rejection sampling gives four distinct roots without changing their distribution.
    g = rng.integers(n, size=(count, 4))
    duplicate = np.any(np.diff(np.sort(g, axis=1), axis=1) == 0, axis=1)
    while duplicate.any():
        g[duplicate] = rng.integers(n, size=(int(duplicate.sum()), 4))
        duplicate = np.any(np.diff(np.sort(g, axis=1), axis=1) == 0, axis=1)
    return g


def evaluate(actual, high, legal, g, tol):
    # The production observation contains policy and value; CPU draw enters calibration.
    diff = row_errors(actual, high, legal, ("log_pi", "value"))[g]
    finite = np.isfinite(diff)
    nonfinite = ~finite.all(axis=1)
    over = (diff > tol[:, None]).sum(axis=1)
    old = nonfinite | (over >= 1)
    new = nonfinite | (over >= 2)
    return dict(
        groups=len(g),
        old_rejections=int(old.sum()),
        new_rejections=int(new.sum()),
        old_rate=float(old.mean()),
        new_rate=float(new.mean()),
        single_finite_overrun=int(np.count_nonzero((over == 1) & ~nonfinite)),
        groups_with_nonfinite=int(nonfinite.sum()),
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("fixture", "weights", "cpu-low", "cuda"):
        p.add_argument("--" + name, required=True, type=Path)
    p.add_argument("--device", default="cuda:0", choices=["cpu", "cuda:0"])
    p.add_argument("--groups", type=int, default=100000)
    p.add_argument("--seed", type=int, default=61027)
    p.add_argument("--report", type=Path)
    a = p.parse_args()
    torch.set_num_threads(min(4, torch.get_num_threads()))
    if a.device == "cuda:0":
        torch.cuda.set_per_process_memory_fraction(
            min(1, 3 * 2**30 / torch.cuda.get_device_properties(0).total_memory), 0
        )
    m, tokens, legal, tau = inputs(a.fixture)
    if sha256(a.weights) != m["weights_sha256"]:
        raise ValueError("weights differ from the reference")
    n, actions = legal.shape
    legal = legal.astype(bool)
    with np.load(a.fixture / "reference.npz", allow_pickle=False) as f:
        high = {k: f[k] for k in FIELDS}
        frozen = f["tol_float16"]
    low = read_outputs(a.cpu_low, n, actions)
    cfg = setup().cfg
    delta = row_errors(low, high, legal, FIELDS)
    # tolerance is monotone, so max(tol(row)) is exactly tol(max(delta)).
    individual = np.array([tolerance(d, cfg, torch.float16) for d in delta])
    replay = np.repeat(np.maximum.reduceat(individual, np.arange(0, n, 4)), 4)[:n]
    np.testing.assert_allclose(replay, frozen, rtol=2e-6, atol=1e-7)
    rng = np.random.default_rng(a.seed)
    g = groups(n, a.groups, rng)
    tol = individual[g].max(axis=1)
    cuda = read_outputs(a.cuda, n, actions)
    results = {"clean": evaluate(cuda, high, legal, g, tol)}
    results["value_sign"] = evaluate(
        dict(cuda, value=-cuda["value"]), high, legal, g, tol
    )
    reduced = {}
    for k, v in cuda.items():
        finite = np.isfinite(v)
        q = v.copy()
        frac, exp = np.frexp(v[finite])
        q[finite] = np.ldexp(np.round(frac * 16) / 16, exp)
        reduced[k] = q
    results["three_mantissa_bits"] = evaluate(reduced, high, legal, g, tol)
    corrupt = cuda["value"].copy()
    corrupt[0] = np.nan
    results["one_nonfinite_row"] = evaluate(
        dict(cuda, value=corrupt), high, legal, g, tol
    )
    assert results["one_nonfinite_row"]["groups_with_nonfinite"] == int(
        np.any(g == 0, axis=1).sum()
    )
    model = model_for(setup(), a.weights, a.device)
    channel = int(rng.integers(model.token_emb.embedding_dim))
    for fault in ("zero_embedding_channel", "wrong_projection_layer"):
        with torch.no_grad():
            if fault == "zero_embedding_channel":
                param = model.token_emb.weight[:, channel]
                previous = param.clone()
                param.zero_()
            else:
                param = model.outer_blocks[0].down_proj.weight
                previous = param.clone()
                param.copy_(model.outer_blocks[1].down_proj.weight)
        candidate = outputs(n, actions)
        for ix, t in sample_groups(tau, 32):
            for k, v in forward(
                model, tokens[ix], legal[ix], t, a.device, "float16"
            ).items():
                candidate[k][ix] = v
        results[fault] = evaluate(candidate, high, legal, g, tol)
        with torch.no_grad():
            param.copy_(previous)
    report(
        dict(
            rows=n,
            groups=a.groups,
            seed=a.seed,
            zeroed_channel=channel,
            perturbed_model_device=a.device,
            tests=results,
        ),
        a.report,
    )
    return int(
        any(
            results[k]["new_rejections"] == 0
            for k in (
                "value_sign",
                "three_mantissa_bits",
                "zero_embedding_channel",
                "wrong_projection_layer",
            )
        )
    )


if __name__ == "__main__":
    raise SystemExit(main())
