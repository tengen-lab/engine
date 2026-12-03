"""Produce one independent reference lease using the Python Hub actor."""

import argparse
import json
import sys
import tempfile
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from scripts.run_hub_task import _handle_selfplay, _task_seed


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("weights", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--lease", required=True, type=int)
    p.add_argument("--target", type=int, default=150000)
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--compile-eval", choices=["off", "default", "reduce-overhead"])
    a = p.parse_args()
    if a.out.exists():
        p.error(f"{a.out} already exists")
    device = torch.device(a.device)
    if device.type == "cuda":
        # Reserve headroom for the CUDA context and libraries on a shared card.
        torch.cuda.set_per_process_memory_fraction(
            min(1, 3 * 2**30 / torch.cuda.get_device_properties(device).total_memory),
            device,
        )
    torch.set_num_threads(min(4, torch.get_num_threads()))
    run = dict(
        id="native-reference",
        game="xiangqi",
        arm="XQ_b4c384",
        seed=17,
        epoch=0,
        samples_per_round=65536,
        total_games=109,
        total_evals=105468,
    )
    task = dict(
        run=run,
        model_round=1,
        lease_id=f"reference-{a.lease}",
        target_evals=a.target,
        model_path=str(a.weights),
        output_shard_path=str(a.out),
        config_overrides={"compile_eval": a.compile_eval} if a.compile_eval else {},
    )
    torch.manual_seed(_task_seed(task))
    a.out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=a.out.parent) as scratch:
        produced = Path(scratch) / "lease.npz"
        task["output_shard_path"] = str(produced)
        result = _handle_selfplay(task, device)
        produced.rename(a.out)
    print(json.dumps(result, sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
