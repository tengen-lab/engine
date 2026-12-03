"""Measure device-check calibration and fault errors on the reference corpus."""

import argparse
import gzip
import json
from pathlib import Path

import numpy as np
import torch

from device_rates import calculate, groups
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


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("fixture", "weights", "cpu-low", "cuda"):
        p.add_argument("--" + name, required=True, type=Path)
    p.add_argument("--device", default="cuda:0", choices=["cpu", "cuda:0"])
    p.add_argument("--groups", type=int, default=100000)
    p.add_argument("--seed", type=int, default=61027)
    p.add_argument("--profile", type=Path, required=True)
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
    # Keep the same randomly chosen embedding channel as the original four-root trial.
    groups(n, 100000, rng, 4)
    cuda = read_outputs(a.cuda, n, actions)

    def measure(out):
        return row_errors(out, high, legal, ("log_pi", "value"))

    errors = {
        "clean": measure(cuda),
        "value_sign": measure(dict(cuda, value=-cuda["value"])),
    }
    reduced = {}
    for k, v in cuda.items():
        finite = np.isfinite(v)
        q = v.copy()
        frac, exp = np.frexp(v[finite])
        q[finite] = np.ldexp(np.round(frac * 16) / 16, exp)
        reduced[k] = q
    errors["three_mantissa_bits"] = measure(reduced)
    corrupt = cuda["value"].copy()
    corrupt[0] = np.nan
    errors["one_nonfinite_row"] = measure(dict(cuda, value=corrupt))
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
        errors[fault] = measure(candidate)
        with torch.no_grad():
            param.copy_(previous)
    profile = dict(
        weights_sha256=m["weights_sha256"],
        rows=n,
        zeroed_channel=channel,
        perturbed_model_device=a.device,
        row_tolerance=individual.tolist(),
        errors={
            k: [float(v) if np.isfinite(v) else None for v in arr]
            for k, arr in errors.items()
        },
    )
    a.profile.write_bytes(
        gzip.compress(
            json.dumps(profile, allow_nan=False, separators=(",", ":")).encode(),
            mtime=0,
        )
    )
    report(calculate(profile, a.groups, a.seed), a.report)


if __name__ == "__main__":
    raise SystemExit(main())
