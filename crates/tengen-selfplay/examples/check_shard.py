"""Serve a CPU model to the Rust shard example, or verify its output with the learner."""

import argparse
import struct
import sys
from collections import OrderedDict
from pathlib import Path

import numpy as np
import torch

from minimax_flow.pb_bvw import _build_gumbel_model_and_eval
from minimax_flow.shard_records import ROOT_OUTPUTS, read_shard, root_outputs_by_step
from minimax_flow.shard_verification import verify_games
from scripts.run_hub_task import resolve_run_setup


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("serve", "verify"))
    parser.add_argument("--game", default="xiangqi")
    parser.add_argument("--arm", default="XQ_b4c384")
    parser.add_argument("--check-level", default="normal", choices=("fast", "normal", "high"))
    parser.add_argument("--shard", type=Path)
    parser.add_argument("--weights", type=Path)
    parser.add_argument("--uniform", action="store_true")
    parser.add_argument("--target", type=int, default=1)
    parser.add_argument("--evals", type=int, default=32)
    parser.add_argument("--fast-evals", type=int, default=1)
    parser.add_argument("--max-considered-actions", type=int, default=16)
    args = parser.parse_args()
    torch.set_num_threads(2)
    torch.manual_seed(37)
    cpu = torch.device("cpu")
    overrides = dict(n_evals_full=args.evals, compile_eval="off")
    if args.fast_evals != 1:
        overrides["n_evals_fast"] = args.fast_evals
    if args.max_considered_actions != 16:
        overrides["max_considered_actions"] = args.max_considered_actions
    setup = resolve_run_setup(
        dict(game=args.game, arm=args.arm, seed=17, samples_per_round=512),
        overrides, cpu,
    )
    cfg, game = setup.cfg, setup.game
    model = _build_gumbel_model_and_eval(game, cfg, cpu)[0].eval()
    if args.weights:
        from minimax_flow.actor_weights import load_actor_weights
        model.load_state_dict(load_actor_weights(args.weights))
    if args.uniform:
        for tensor in model.parameters():
            tensor.zero_()
    if args.mode == "verify":
        meta, arrays = read_shard(args.shard, game, cfg, args.target, complete=True)
        assert (meta["arch"], meta["d_model"], meta["depth"]) == (cfg.arch, cfg.d_model, cfg.depth)
        batches, _, verdict, stats = verify_games(
            arrays, game, cfg, lambda r: model, OrderedDict(),
            check_level=args.check_level, tau_play=meta["tau_play"], rng=np.random.default_rng(17),
        )
        assert stats["numeric_error"] is None, stats["numeric_error"]
        assert sum(len(b["tokens"]) for b in batches if b is not None) == meta["rows"]
        assert verdict["games_verified"] == meta["n_trajs_added"]
        if ROOT_OUTPUTS in arrays:
            # The learner's exempt path: the shard's own root outputs replace the root forward, same rows.
            own, _, own_verdict, own_stats = verify_games(
                arrays, game, cfg, lambda r: model, OrderedDict(), check_level=args.check_level, tau_play=meta["tau_play"],
                rng=np.random.default_rng(17), audit=False, root_outputs=root_outputs_by_step(arrays),
            )
            assert own_stats["numeric_error"] is None, own_stats["numeric_error"]
            assert own_verdict["evals_verified"] == verdict["evals_verified"]
            for a, b in zip(batches, own, strict=True):
                for k, v in (a or {}).items():
                    if isinstance(v, np.ndarray):
                        np.testing.assert_array_equal(v, b[k], err_msg=k)
            print("root_outputs", own_stats["verify_root_positions"], "spot roots")
        print(meta, verdict, stats)
        return
    src, dst = sys.stdin.buffer, sys.stdout.buffer
    while header := src.read(8):
        n, tau = struct.unpack("<If", header)
        def read(size):
            return torch.from_numpy(np.frombuffer(src.read(n * size), np.uint8).copy().reshape(n, size))
        tokens = read(game.n_cells).long()
        legal = read(game.n_actions).bool()
        result = model(tokens, legal, tau=tau)
        for tensor in (result["log_pi"].masked_fill(~legal, -torch.inf), result["v"], result["v_logits"].float().softmax(-1)[:, 1]):
            dst.write(tensor.float().contiguous().numpy().astype("<f4", copy=False).tobytes())
        dst.flush()


if __name__ == "__main__":
    with torch.inference_mode():
        main()
