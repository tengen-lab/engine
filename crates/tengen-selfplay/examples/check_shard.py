"""Serve a CPU model to the Rust shard example, or verify its output with the learner."""

import argparse
import struct
import sys
from collections import OrderedDict
from pathlib import Path

import numpy as np
import torch

from minimax_flow.pb_bvw import _build_gumbel_model_and_eval
from minimax_flow.shard_records import read_shard
from minimax_flow.shard_verification import verify_games
from scripts.run_hub_task import resolve_run_setup


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("serve", "verify"))
    parser.add_argument("--shard", type=Path)
    parser.add_argument("--weights", type=Path)
    parser.add_argument("--uniform", action="store_true")
    parser.add_argument("--target", type=int, default=1)
    parser.add_argument("--evals", type=int, default=32)
    args = parser.parse_args()
    torch.set_num_threads(2)
    torch.manual_seed(37)
    cpu = torch.device("cpu")
    setup = resolve_run_setup(
        dict(game="xiangqi", arm="XQ_b4c384", seed=17, samples_per_round=512),
        dict(n_evals_full=args.evals, compile_eval="off"), cpu,
    )
    cfg, game = setup.cfg, setup.game
    if not args.weights:
        # A small network lets a CPU regression exercise the full 400-ply rule limit.
        cfg.arch, cfg.d_model, cfg.depth, cfg.n_heads = "transformer", 32, 2, 4
        cfg.cond_mode = "none"
    model = _build_gumbel_model_and_eval(game, cfg, cpu)[0].eval()
    if args.weights:
        from minimax_flow.actor_weights import load_actor_weights
        model.load_state_dict(load_actor_weights(args.weights))
    if args.uniform:
        for tensor in model.parameters():
            tensor.zero_()
    if args.mode == "verify":
        meta, arrays = read_shard(args.shard, game, cfg, args.target, complete=True)
        batches, _, verdict, stats = verify_games(
            arrays, game, cfg, lambda r: model, OrderedDict(),
            check_level="normal", tau_play=meta["tau_play"], rng=np.random.default_rng(17),
        )
        assert stats["numeric_error"] is None, stats["numeric_error"]
        assert sum(len(b["tokens"]) for b in batches if b is not None) == meta["rows"]
        assert verdict["games_verified"] == meta["n_trajs_added"]
        print(meta, verdict, stats)
        return
    src, dst = sys.stdin.buffer, sys.stdout.buffer
    while header := src.read(8):
        n, tau = struct.unpack("<If", header)
        def read(size):
            return torch.from_numpy(np.frombuffer(src.read(n * size), np.uint8).copy().reshape(n, size))
        result = model(read(game.n_cells).long(), read(game.n_actions).bool(), tau=tau)
        for tensor in (result["log_pi"], result["v"], result["v_logits"].float().softmax(-1)[:, 1]):
            dst.write(tensor.float().contiguous().numpy().astype("<f4", copy=False).tobytes())
        dst.flush()


if __name__ == "__main__":
    with torch.inference_mode():
        main()

