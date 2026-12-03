"""Make, replay, or compare independent Xiangqi inference fixtures."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from reference import model_for, report, setup, sha256, shard
from minimax_flow.device_check import tolerance
from minimax_flow.shard_verification import unpack_games

FIELDS = ("log_pi", "value", "draw")
ABSOLUTE_ERROR_FLOOR = 4.9e-4
QUANTILES = (0.5, 0.9, 0.95, 0.99, 0.999, 1)


def positions(paths, recipe, n, seed, target, model_round):
    rng = np.random.default_rng(seed)
    labels = ["few_legal", "check", "endgame", "opening", "middle"]
    rows, pools = {}, {label: [] for label in labels}
    g = recipe.game
    for path in paths:
        _, arrays = shard(path, recipe, target, model_round)
        for steps, _, _, _, _, digest in unpack_games(arrays, g, recipe.cfg):
            for _, st, _, ply, *_ in steps:
                tok = g.encode_tokens(st).astype("u1")
                moves = np.asarray(g.legal_actions(st), dtype="<u2")
                key = tok.tobytes(), moves.tobytes()
                if key in rows:
                    continue
                pieces = np.count_nonzero(tok)
                flags = (
                    moves.size <= 3,
                    g.state_info(st)[-1],
                    pieces <= 14,
                    ply < 12,
                    ply >= 12 and pieces > 14,
                )
                tags = [name for name, yes in zip(labels, flags) if yes]
                rows[key] = (ply, digest.hex(), tags)
                for label in tags:
                    pools[label].append(key)
        if len(rows) >= n and min(map(len, pools.values())) >= max(1, n // 5):
            break
    if len(rows) < n or any(not v for v in pools.values()):
        raise ValueError(
            f"need {n} distinct live positions and all strata; have {len(rows)}: "
            f"{ {k: len(v) for k, v in pools.items()} }"
        )
    chosen = {}
    for label in labels:
        avail = [k for k in pools[label] if k not in chosen]
        chosen.update(
            (avail[i], None)
            for i in rng.permutation(len(avail))[: min(max(1, n // 5), n - len(chosen))]
        )
    rest = [k for k in rows if k not in chosen]
    chosen.update(
        (rest[i], None) for i in rng.permutation(len(rest))[: n - len(chosen)]
    )
    keys = list(chosen)
    rng.shuffle(keys)
    tokens = np.stack([np.frombuffer(k[0], dtype="u1") for k in keys])
    legal = np.zeros((n, g.n_actions), dtype="u1")
    origins = []
    for i, k in enumerate(keys):
        legal[i, np.frombuffer(k[1], dtype="<u2")] = 1
        ply, digest, tags = rows[k]
        origins.append(dict(game_digest=digest, ply=ply, categories=tags))
    return tokens, legal, origins


@torch.inference_mode()
def forward(model, tok, mask, tau, device, precision):
    t = torch.from_numpy(tok.astype(np.int64)).to(device)
    m = torch.from_numpy(mask.astype(bool)).to(device)
    with torch.autocast(
        torch.device(device).type, dtype=torch.float16, enabled=precision == "float16"
    ):
        output = model(t, m, tau=float(tau))
    lp = output["log_pi"].float().masked_fill(~m, -torch.inf)
    v = output["v"].float().reshape(-1)
    draw = torch.softmax(output["v_logits"].float(), -1)[:, 1]
    return {k: x.cpu().numpy() for k, x in zip(FIELDS, (lp, v, draw))}


def sample_groups(taus, batch):
    for start in range(0, len(taus), batch):
        ix = np.arange(start, min(start + batch, len(taus)))
        for tau in np.unique(taus[ix]):
            yield ix[taus[ix] == tau], tau


def outputs(n, actions):
    return {k: np.empty((n, actions) if k == "log_pi" else n, "<f4") for k in FIELDS}


def generate(a):
    recipe = setup()
    if a.from_fixture:
        old, tok, legal, tau = inputs(a.from_fixture)
        origins = json.loads((a.from_fixture / "positions.json").read_text())
        seed = old["seed"]
    else:
        tok, legal, origins = positions(
            a.shards, recipe, a.positions, a.seed, a.target, a.round
        )
        tau = np.resize(
            np.array(
                [1, 1, recipe.cfg.tau_play_start, recipe.cfg.tau_play_start], "<f4"
            ),
            len(tok),
        )
        seed = a.seed
    model = model_for(recipe, a.weights, "cpu")
    n = len(tok)
    high, low = outputs(n, legal.shape[1]), outputs(n, legal.shape[1])
    for ix, temp in sample_groups(tau, 4):
        for precision, dest in [("float32", high), ("float16", low)]:
            for k, value in forward(
                model, tok[ix], legal[ix], temp, "cpu", precision
            ).items():
                dest[k][ix] = value
    tols = {p: np.empty(n, "<f8") for p in ("float16", "float32")}
    mask = legal.astype(bool)
    error = np.zeros(mask.shape, dtype=np.float64)
    error[mask] = abs(
        high["log_pi"][mask].astype(float) - low["log_pi"][mask].astype(float)
    )
    row_delta = np.maximum.reduce(
        [np.max(error, axis=1)]
        + [abs(high[k].astype(float) - low[k].astype(float)) for k in ("value", "draw")]
    )
    if not np.isfinite(row_delta).all():
        raise ValueError("nonfinite CPU calibration")
    row_tol = np.array(
        [tolerance(delta, recipe.cfg, torch.float16) for delta in row_delta],
        dtype="<f8",
    )
    tols["float16"][:] = np.repeat(np.maximum.reduceat(row_tol, np.arange(0, n, 4)), 4)[
        :n
    ]
    tols["float32"][:] = tolerance(0, recipe.cfg, torch.float32)
    a.out.mkdir(parents=True, exist_ok=False)
    tok.tofile(a.out / "tokens.u8")
    legal.tofile(a.out / "legal.u8")
    tau.tofile(a.out / "tau.f32")
    np.savez_compressed(
        a.out / "reference.npz",
        **high,
        row_tol_float16=row_tol,
        **{f"tol_{p}": v for p, v in tols.items()},
    )
    report(
        dict(
            n=n,
            n_cells=tok.shape[1],
            n_actions=legal.shape[1],
            weights_sha256=sha256(a.weights),
            seed=seed,
            torch_version=str(torch.__version__),
            categories={
                s: sum(s in r["categories"] for r in origins)
                for s in sorted({s for r in origins for s in r["categories"]})
            },
        ),
        a.out / "manifest.json",
    )
    report(origins, a.out / "positions.json")


def inputs(directory):
    m = json.loads((directory / "manifest.json").read_text())
    n = m["n"]
    return (
        m,
        np.fromfile(directory / "tokens.u8", "u1").reshape(n, m["n_cells"]),
        np.fromfile(directory / "legal.u8", "u1").reshape(n, m["n_actions"]),
        np.fromfile(directory / "tau.f32", "<f4").reshape(n),
    )


def predict(a):
    m, tok, legal, taus = inputs(a.fixture)
    if sha256(a.weights) != m["weights_sha256"]:
        raise ValueError("weight fingerprint differs from the reference")
    if torch.device(a.device).type == "cuda":
        torch.cuda.set_per_process_memory_fraction(
            min(1, 3 * 2**30 / torch.cuda.get_device_properties(0).total_memory), 0
        )
    model = model_for(setup(), a.weights, a.device)
    result = outputs(m["n"], m["n_actions"])
    for ix, tau in sample_groups(taus, a.batch):
        for k, v in forward(
            model, tok[ix], legal[ix], tau, a.device, a.precision
        ).items():
            result[k][ix] = v
    a.out.mkdir(parents=True, exist_ok=False)
    for k, arr in result.items():
        arr.tofile(a.out / (k + ".f32"))
    return compare(a.fixture, a.out, a.precision, a.report, baseline_path=None)


def compare(fixture, candidate, precision, destination, baseline_path):
    _, _, legal, tau = inputs(fixture)
    legal = legal.astype(bool)
    stats = {}
    failed = np.zeros(len(legal), bool)
    digest = hashlib.sha256()
    for file in ("tokens.u8", "legal.u8", "tau.f32"):
        digest.update((fixture / file).read_bytes())
    with np.load(fixture / "reference.npz", allow_pickle=False) as ref:
        for field in (*FIELDS, "tol_float16", "tol_float32"):
            digest.update(ref[field].tobytes())
        tol = ref[f"tol_{precision}"]
        for k in FIELDS:
            expected = ref[k]
            path = candidate / (k + ".f32")
            if path.stat().st_size != expected.size * 4:
                raise ValueError(
                    f"{k}: expected {expected.size * 4} bytes, got {path.stat().st_size}"
                )
            actual = np.fromfile(path, "<f4").reshape(expected.shape)
            mask = legal if k == "log_pi" else np.ones(len(tol), bool)
            row = np.nonzero(mask)[0]
            diff = np.abs(actual[mask].astype(float) - expected[mask].astype(float))
            finite = np.isfinite(diff)
            bad = (~finite) | (diff > tol[row])
            failed[row[bad]] = True
            qs = (
                dict(
                    zip(
                        map(str, QUANTILES),
                        np.quantile(diff[finite], QUANTILES).tolist(),
                    )
                )
                if finite.any()
                else {}
            )
            stats[k] = dict(
                elements=len(diff),
                nonfinite=int((~finite).sum()),
                over_tolerance=int(bad.sum()),
                rows_over_tolerance=int(np.unique(row[bad]).size),
                absolute_error_quantiles=qs,
                max_abs_error=float(diff.max()) if finite.all() else None,
            )
            violations = np.flatnonzero(bad & finite)
            worst = sorted(
                violations, key=lambda i: diff[i] / tol[row[i]], reverse=True
            )[:5]
            indices = np.nonzero(mask)
            stats[k]["largest_finite_violations"] = [
                dict(
                    row=int(row[i]),
                    tau=float(tau[row[i]]),
                    absolute_error=float(diff[i]),
                    tolerance=float(tol[row[i]]),
                    **({"action": int(indices[1][i])} if k == "log_pi" else {}),
                )
                for i in worst
            ]
            if k == "log_pi":
                with np.errstate(over="ignore", invalid="ignore"):
                    prob_diff = np.abs(
                        np.exp(actual[mask].astype(float))
                        - np.exp(expected[mask].astype(float))
                    )
                stats[k]["max_probability_error"] = (
                    float(prob_diff.max()) if np.isfinite(prob_diff).all() else None
                )
                illegal = (~legal) & (~np.isneginf(actual))
                stats[k]["invalid_illegal_outputs"] = int(illegal.sum())
                failed |= illegal.any(axis=1)
    result = dict(
        rows=len(failed),
        failed_rows=int(failed.sum()),
        precision=precision,
        fields=stats,
    )
    result["fixture_sha256"] = digest.hexdigest()
    errors = [k for k in FIELDS if stats[k]["nonfinite"]]
    if (
        stats["log_pi"]["invalid_illegal_outputs"]
        or stats["log_pi"]["max_probability_error"] is None
    ):
        errors.append("invalid log_pi")
    if baseline_path is not None:
        baseline = json.loads(baseline_path.read_text())
        if (
            baseline["fixture_sha256"] != result["fixture_sha256"]
            or baseline["precision"] != "float16"
        ):
            raise ValueError(
                "CUDA FP16 report differs in positions, reference values, tolerance or precision"
            )
        result["python_cuda_fp16"] = baseline
        result["quantile_multiplier"] = 1.5
        result["absolute_error_ratio_floor"] = ABSOLUTE_ERROR_FLOOR
        result["max_rows_over_tolerance"] = 2 * baseline["failed_rows"] + 1
        if result["failed_rows"] > result["max_rows_over_tolerance"]:
            errors.append("rows over device_check tolerance")
        for k in FIELDS:
            oracle = baseline["fields"][k]["absolute_error_quantiles"]
            stats[k]["ratio_exempt_quantiles"] = []
            for quantile in ("0.5", "0.99", "1"):
                observed = stats[k]["absolute_error_quantiles"].get(
                    quantile, float("inf")
                )
                if observed < ABSOLUTE_ERROR_FLOOR:
                    stats[k]["ratio_exempt_quantiles"].append(quantile)
                elif observed > 1.5 * oracle[quantile]:
                    errors.append(f"{k} absolute error quantile {quantile}")
    result["failures"] = errors
    report(result, destination)
    return int(bool(errors))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    s = p.add_subparsers(dest="cmd", required=True)
    gen = s.add_parser("generate")
    gen.add_argument("--weights", required=True, type=Path)
    source = gen.add_mutually_exclusive_group(required=True)
    source.add_argument("--shards", nargs="+", type=Path)
    source.add_argument(
        "--from-fixture",
        type=Path,
        help="reuse the same inputs, temperatures and provenance with new weights",
    )
    gen.add_argument("--out", required=True, type=Path)
    gen.add_argument("--positions", type=int, default=512)
    gen.add_argument("--seed", type=int, default=9137)
    gen.add_argument("--round", type=int, default=1)
    gen.add_argument("--target", type=int, default=150000)
    for name in ("pytorch", "compare"):
        sub = s.add_parser(name)
        sub.add_argument("--fixture", required=True, type=Path)
        sub.add_argument("--precision", required=True, choices=["float32", "float16"])
        sub.add_argument("--report", type=Path)
        if name == "pytorch":
            sub.add_argument("--weights", required=True, type=Path)
            sub.add_argument("--out", required=True, type=Path)
            sub.add_argument("--device", choices=["cpu", "cuda:0"], required=True)
            sub.add_argument("--batch", type=int, default=32)
        else:
            sub.add_argument("--candidate", required=True, type=Path)
            sub.add_argument("--python-report", type=Path)
    a = p.parse_args()
    torch.set_num_threads(min(4, torch.get_num_threads()))
    if a.cmd == "generate":
        if a.positions < 5:
            p.error("need at least five positions to cover the requested categories")
        generate(a)
        return 0
    return (
        predict(a)
        if a.cmd == "pytorch"
        else compare(
            a.fixture,
            a.candidate,
            a.precision,
            a.report,
            a.python_report or a.fixture / "cuda-fp16.json",
        )
    )


if __name__ == "__main__":
    raise SystemExit(main())
