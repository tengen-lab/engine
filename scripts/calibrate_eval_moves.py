"""Measure cross-device move agreement on the Tengen turns of a saved external evaluation."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from minimax_flow.idea30_kit import _clopper_pearson_lcb95, compute_file_sha256
from minimax_flow.pb_bvw import (
    GumbelSearchAgent,
    PBBVWConfig,
    _build_gumbel_model_and_eval,
)
from scripts.hub_external_eval import load_ladder
from scripts.hub_verify_eval import (
    LOG_REJECT,
    MOVE_SAMPLE_SIZE,
    MoveSample,
    move_log_e,
    tier_setup,
)
from scripts.run_hub_task import resolve_run_setup


def sample_positions(report, spec, count, seed):
    name = report["game"]
    tier_count = len(report[spec["rows_key"]])
    setups = [tier_setup(name, tier) for tier in spec["tiers"][:tier_count]]
    sample = MoveSample(count, np.random.default_rng(seed))
    for rec in report["games"]:
        if rec["tier"] >= tier_count:
            continue
        game, st, openings, _, _ = setups[rec["tier"]]
        prefix = len(openings[rec["opening_id"]])
        for ply, action in enumerate(rec["moves"]):
            if ply >= prefix and (ply % 2 == 0) == (rec["tengen_color"] == "black"):
                sample.add((st, action))
            st = game.step(st, action)
    if sample.seen < count:
        raise ValueError(f"requested {count} moves but report contains {sample.seen} Tengen turns")
    return setups[0][0], sample.moves


def actions(game, model, device, precision, budget, states, batch):
    agent = GumbelSearchAgent(game, model, device, budget_evals=budget, use_proof_bounds=game.name != "go9")
    agent.amp_dtype = getattr(torch, precision)
    start = perf_counter()
    if batch == 1:
        moves = [agent.select_action(st) for st in states]
    else:
        moves = agent.select_actions_batch(states, max_batch=batch)
    return {"moves": moves, "seconds": perf_counter() - start}


def rates(traces):
    refs = {k: v for k, v in traces.items() if k.endswith("/full/1")}
    normal, controls = {}, {}
    for ref, row in refs.items():
        a = np.array(row["moves"])
        for key, other in traces.items():
            if ref == key:
                continue
            mismatch = int(np.count_nonzero(a != other["moves"]))
            group = normal if "/full/" in key else controls.setdefault(key.split("/")[-2], {})
            group[f"{key} vs {ref}"] = mismatch
    n = len(next(iter(refs.values()))["moves"])
    worst = max(normal.values())
    upper = 1.0 - _clopper_pearson_lcb95(n - worst, n)
    p0 = max(0.05, 2 * upper)
    control_rates = {kind: min(rows.values()) / n for kind, rows in controls.items()}
    p1 = min(control_rates.values())
    separated = p1 >= 3 * p0
    result = dict(
        n=n,
        normal_mismatches=normal,
        anomaly_mismatches=controls,
        normal_rates={key: k / n for key, k in normal.items()},
        anomaly_rates={kind: {key: k / n for key, k in rows.items()} for kind, rows in controls.items()},
        worst_normal_rate=worst / n,
        worst_normal_upper95=upper,
        p0=p0,
        p1=p1,
        anomaly_min_rates=control_rates,
        separated=separated,
        conclusion="可分" if separated else "不可分",
    )
    rng = np.random.default_rng(117)
    simulated = {}
    for label, rate in {"normal": worst / n, **control_rates}.items():
        counts = rng.binomial(MOVE_SAMPLE_SIZE, rate, size=1000)
        if separated and p1 == 1:
            rejected = (counts == MOVE_SAMPLE_SIZE) & (-MOVE_SAMPLE_SIZE * np.log(p0) >= LOG_REJECT)
        elif separated:
            rejected = move_log_e(MOVE_SAMPLE_SIZE, counts, p0, p1) >= LOG_REJECT
        else:
            rejected = np.zeros_like(counts, dtype=bool)
        simulated[label] = {
            "mean_disagreements": float(np.mean(counts)),
            "rejected": int(np.sum(rejected)),
        }
    result["simulated_1000_reports"] = simulated
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report", required=True, type=Path)
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument("--previous-checkpoint", required=True, type=Path)
    arch = parser.add_mutually_exclusive_group(required=True)
    arch.add_argument("--arm")
    arch.add_argument("--config", type=Path, help="PBBVWConfig JSON for a small-network experiment")
    parser.add_argument("--devices", nargs="+", required=True)
    parser.add_argument(
        "--precisions",
        nargs="+",
        help="defaults to FP32, FP16 and native BF16 where available",
        choices=["float32", "float16", "bfloat16"],
    )
    parser.add_argument("--batch-sizes", nargs="+", type=int, default=[1, 8, 16])
    parser.add_argument("--samples", type=int, default=256)
    parser.add_argument("--seed", type=int, default=719)
    parser.add_argument("--label", required=True, help="machine name in comparison tables")
    parser.add_argument(
        "--include",
        action="append",
        type=Path,
        default=[],
        help="trace from another device",
    )
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    if args.samples < MOVE_SAMPLE_SIZE or 1 not in args.batch_sizes or any(b < 1 for b in args.batch_sizes):
        parser.error("calibration needs at least 64 turns and a serial reference")
    report = json.loads(args.report.read_text())
    name = report["game"]
    spec = load_ladder()["games"][name]
    budget = spec["our_evals"]
    game, sample = sample_positions(report, spec, args.samples, args.seed)
    states, recorded = zip(*sample)
    identity = {
        key: compute_file_sha256(getattr(args, key)) for key in ("report", "checkpoint", "previous_checkpoint")
    }
    identity.update(
        game=name,
        budget=budget,
        seed=args.seed,
        samples=len(states),
        model_config=compute_file_sha256(args.config) if args.config else args.arm,
    )
    traces = {}
    for device_name in args.devices:
        device = torch.device(device_name)
        precisions = args.precisions or ["float32", "float16", "bfloat16"]
        if args.precisions is None and device.type == "cuda" and torch.cuda.get_device_capability(device)[0] < 8:
            precisions = ["float32", "float16"]
        if args.config:
            cfg = PBBVWConfig(**json.loads(args.config.read_text()))
        else:
            run = dict(game=name, arm=args.arm, seed=args.seed, samples_per_round=65536)
            cfg = resolve_run_setup(run, {}, device).cfg
        model = _build_gumbel_model_and_eval(game, cfg, device)[0].eval()
        for path, searches in (
            (args.checkpoint, [("full", budget), ("half", budget // 2)]),
            (args.previous_checkpoint, [("previous", budget)]),
        ):
            from minimax_flow.actor_weights import load_actor_weights
            model.load_state_dict(load_actor_weights(path))
            for precision in precisions:
                for kind, evals in searches:
                    for batch in args.batch_sizes:
                        key = f"{args.label}/{device_name}/{precision}/{kind}/{batch}"
                        traces[key] = actions(game, model, device, precision, evals, states, batch)
                        print(f"{key} {traces[key]['seconds']:.3f}s", flush=True)
    rng = np.random.default_rng(args.seed + 1)
    for path in args.include:
        extra = json.loads(path.read_text())
        if extra["identity"] != identity:
            raise ValueError("weights, report, budget or sampled positions differ")
        for key, value in extra["traces"].items():
            if key not in ("control/random/1", "report/full/recorded"):
                if key in traces:
                    raise ValueError(f"duplicate trace {key}")
                traces[key] = value
    traces["report/full/recorded"] = {"moves": list(recorded)}
    traces["control/random/1"] = {"moves": [int(rng.choice(game.legal_actions(st))) for st in states]}
    summary = rates(traces)
    args.output.write_text(json.dumps(dict(identity=identity, traces=traces, summary=summary), indent=2, ensure_ascii=False) + "\n")
    print(
        json.dumps(
            {
                k: v
                for k, v in summary.items()
                if k
                not in (
                    "normal_rates",
                    "anomaly_rates",
                    "normal_mismatches",
                    "anomaly_mismatches",
                )
            },
            ensure_ascii=False,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
