#!/usr/bin/env python3
"""Benchmark the 160-game XQ_b6c512 ladder on 11 raw checkpoints."""

from argparse import SUPPRESS, ArgumentParser
from collections import Counter
from contextlib import nullcontext
import cProfile
import json
import os
from pathlib import Path
import pickle
import subprocess
import sys
from tempfile import TemporaryDirectory
from time import perf_counter
from unittest.mock import patch

import torch

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from minimax_flow.device_check import check_device, sample_roots
from minimax_flow.pb_bvw import GumbelSearchAgent
from scripts.hub_eval_inference import LadderInference
from scripts.hub_external_eval import INTERNAL_BATCH_SIZE, load_ladder, opening_setup, run_internal_ladder
from scripts.run_hub_task import HubExecutor, _load_opponent_model, resolve_run_setup


def profile_times(profile):
    seconds = Counter()
    for entry in profile.getstats():
        code = entry.code
        if isinstance(code, str):
            if "GumbelSearchForest" in code:
                seconds["rust_search"] += entry.totaltime
            if "TensorBase" in code and "'cpu'" in code:
                seconds["cpu_readback_and_wait"] += entry.totaltime
        elif code.co_name == "_forward_model" and code.co_filename.endswith("/pb_bvw.py"):
            seconds["forward_including_graph_readback"] += entry.totaltime
        elif code.co_name == "synchronize" and "/torch/cuda/" in code.co_filename:
            seconds["explicit_device_synchronize"] += entry.totaltime
        elif code.co_name == "observe" and code.co_filename.endswith("/device_check.py"):
            seconds["root_sampling"] += entry.totaltime
        elif code.co_name == "move_coordinate" or (
            code.co_name in ("step", "terminal_value") and code.co_filename.endswith("/xiangqi.py")
        ):
            seconds["game_records_and_rules"] += entry.totaltime
        elif code.co_filename.endswith("/hub_eval_inference.py"):
            labels = {"_capture": "graph_capture_and_warmup", "_stage_inputs": "graph_input_copy_and_padding",
                      "_load": "graph_weight_switch"}
            if code.co_name in labels:
                seconds[labels[code.co_name]] += entry.totaltime
    return dict(seconds)


def run_arm(args, arm, scratch):
    device = torch.device(args.device)
    started = perf_counter()
    cpu = torch.device("cpu")
    run = dict(game="xiangqi", arm="XQ_b6c512", seed=17, samples_per_round=2048)
    overrides = {"compile_eval": args.compile_eval} if args.compile_eval else {}
    setup = resolve_run_setup(run, overrides, device)
    executor = HubExecutor()
    model = executor.model(setup, args.weights[0], device, None)
    opponents = [dict(milestone=i, sha256=str(i), pairs=args.pairs, checkpoint_path=path)
                 for i, path in enumerate(args.weights[1:], 1)]
    models = [_load_opponent_model(setup, opponent, device) for opponent in opponents]
    torch.cuda.synchronize(device)
    loaded = perf_counter()
    spec = load_ladder()["games"]["xiangqi"]
    index = {id(weights): i for i, weights in enumerate((model, *models))}
    trace = []
    inference_counts = [0, 0]
    stats = Counter()
    search = LadderInference.select_actions
    replay = LadderInference._replay
    capture = LadderInference._capture

    def record(inference, agent, states, *, max_batch):
        actions = search(inference, agent, states, max_batch=max_batch)
        if arm == "baseline":
            trace.append((index[id(agent.model)], states, actions))
        return actions

    def count_replay(inference, tokens, legal, kwargs):
        out = replay(inference, tokens, legal, kwargs)
        stats["graph_replays"] += 1
        stats["graph_padded_rows"] += next(b for b in inference.buckets if b >= len(tokens)) - len(tokens)
        return out

    def time_capture(inference, tokens, legal, bucket, kwargs):
        start = perf_counter()
        result = capture(inference, tokens, legal, bucket, kwargs)
        stats["capture_seconds"] += perf_counter() - start
        stats["captures"] += 1
        return result

    profile = cProfile.Profile() if args.profile else nullcontext()
    with (
        profile, sample_roots(inference_counts=inference_counts) as current_samples,
        patch.object(LadderInference, "select_actions", record),
        patch.object(LadderInference, "_replay", count_replay),
        patch.object(LadderInference, "_capture", time_capture),
    ):
        _, records, samples = run_internal_ladder(
            "xiangqi", model, device, spec=spec, opponents=opponents, opponent_models=models,
            game_id_prefix="benchmark", first_tier=0, inference_counts=inference_counts,
            use_cuda_graphs=arm == "graphs", on_batch_done=lambda *_: None,
        )
    torch.cuda.synchronize(device)
    played = perf_counter()
    peak_bytes = torch.cuda.max_memory_allocated(device)
    reserved_bytes = torch.cuda.max_memory_reserved(device)
    cpu_setup = resolve_run_setup(run, overrides, cpu)
    check_device(current_samples, executor.model(cpu_setup, args.weights[0], cpu, None), cpu_setup.cfg)
    for opponent, roots in zip(opponents, samples):
        check_device(roots, _load_opponent_model(cpu_setup, opponent, cpu), cpu_setup.cfg)
    finished = perf_counter()
    rows, calls = inference_counts
    result = dict(
        games=len(records), total_seconds=finished - started, load_seconds=loaded - started,
        ladder_seconds=played - loaded, cpu_check_seconds=finished - played,
        rows=rows, forward_calls=calls, average_batch=rows / calls if calls else 0,
        peak_allocated_bytes=peak_bytes, peak_reserved_bytes=reserved_bytes,
        graph_replays=stats["graph_replays"], graph_padded_rows=stats["graph_padded_rows"],
        captures=stats["captures"], capture_seconds=stats["capture_seconds"],
    )
    if args.profile:
        result["overlapping_profile_wall_seconds"] = profile_times(profile)
    trace_file = scratch / "baseline.pickle"
    if arm == "baseline":
        with trace_file.open("wb") as stream:
            pickle.dump(trace, stream, protocol=pickle.HIGHEST_PROTOCOL)
    else:
        game, _, _ = opening_setup("xiangqi", "standard")
        agents = [GumbelSearchAgent(game, weights, device, budget_evals=spec["our_evals"], use_proof_bounds=True)
                  for weights in (model, *models)]
        inference = LadderInference("xiangqi", device)
        matches, totals = Counter(), Counter()
        with trace_file.open("rb") as stream:
            for i, states, original in pickle.load(stream):
                actions = inference.select_actions(agents[i], states, max_batch=INTERNAL_BATCH_SIZE)
                matches[i] += sum(a == b for a, b in zip(actions, original, strict=True))
                totals[i] += len(original)
        result["agreement_replay_used_graphs"] = inference.enabled and bool(inference._graphs)
        result["move_agreement"] = sum(matches.values()) / sum(totals.values())
        result["moves_compared"] = sum(totals.values())
        result["by_checkpoint"] = [dict(matches=matches[i], moves=totals[i]) for i in range(len(agents))]
    (scratch / f"{arm}.json").write_text(json.dumps(result))


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("weights", type=Path, nargs=11, metavar="WEIGHT",
                        help="current checkpoint, then ten historical checkpoints")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--pairs", type=int, default=8, help="opening pairs per opponent (8 gives 160 games)")
    parser.add_argument("--compile-eval", choices=("off", "on", "default", "reduce-overhead"),
                        help="match a Hub run with a compile_eval override")
    parser.add_argument("--profile", action="store_true", help="collect overlapping host timing categories")
    parser.add_argument("--worker", nargs=2, help=SUPPRESS)
    args = parser.parse_args()
    if torch.device(args.device).type != "cuda" or not torch.cuda.is_available():
        parser.error("this benchmark requires a CUDA device")
    if args.worker:
        arm, directory = args.worker
        run_arm(args, arm, Path(directory))
        return

    with TemporaryDirectory(prefix="tengen-ladder-") as directory:
        scratch = Path(directory)
        results = {}
        for arm in ("baseline", "graphs"):
            env = dict(os.environ,
                       TORCHINDUCTOR_CACHE_DIR=str(scratch / arm / "inductor"),
                       TRITON_CACHE_DIR=str(scratch / arm / "triton"))
            subprocess.run([sys.executable, __file__, *sys.argv[1:], "--worker", arm, directory],
                           env=env, check=True)
            results[arm] = json.loads((scratch / f"{arm}.json").read_text())
        results["total_speedup"] = results["baseline"]["total_seconds"] / results["graphs"]["total_seconds"]
        results["ladder_speedup"] = results["baseline"]["ladder_seconds"] / results["graphs"]["ladder_seconds"]
        print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
