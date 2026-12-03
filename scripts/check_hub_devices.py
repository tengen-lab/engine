"""Measure complete schema-2 shards on CPU/MPS using a small trained Othello model."""

import argparse
import json
import sys
import tempfile
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
from minimax_flow.games import GAMES
from minimax_flow.pb_bvw import (
    PBBVWConfig,
    _new_sp_slot,
    _build_gumbel_model_and_eval,
    collect_gumbel_selfplay_batch,
)
from minimax_flow.shard_records import encode, pack_game, read_shard
from minimax_flow.shard_verification import verify_games


def run(n_shards, producer, consumer, dtype, seed):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed + 7254)
    g = GAMES["othello4"]
    cfg = PBBVWConfig(
        arch="transformer",
        d_model=16,
        n_heads=2,
        depth=1,
        n_evals_full=4,
        n_parallel_sp=1,
        p_full_search=0.5,
        intra_tree_policy=True,
        intra_tree_min_visits=1,
        train_fast_value_field=True,
        compile_eval=False,
        compile_train=False,
    )
    weights = _build_gumbel_model_and_eval(g, cfg, torch.device("cpu"))[0].eval()
    st = g.initial_state()
    optimizer = torch.optim.Adam(weights.parameters(), lr=0.002)
    for _ in range(8):
        acts = g.legal_actions(st)
        action = int(rng.choice(acts))
        x = torch.from_numpy(g.encode_tokens(st))[None]
        mask = torch.from_numpy(g.legal_mask(st))[None]
        y = weights(x, mask, tau=1.0)
        optimizer.zero_grad()
        (-y["log_pi"][0, action] + (y["v"] - 0.25).square().sum()).backward()
        optimizer.step()
        st = g.step(st, action)
    cpu_weights = weights.state_dict()

    def model(device):
        net = _build_gumbel_model_and_eval(g, cfg, torch.device(device))[0]
        net.load_state_dict(cpu_weights)
        return net.eval()

    actor, learner = model(producer), model(consumer)
    ratios, errors, violations = [], [], []
    slots = [_new_sp_slot(g.initial_state(), 0)]
    start = perf_counter()
    with tempfile.TemporaryDirectory() as tmp:
        for i in range(n_shards):
            records = []
            spent = 0
            while not records:
                result = collect_gumbel_selfplay_batch(
                    g,
                    cfg,
                    actor,
                    torch.device(producer),
                    None if dtype == "float32" else getattr(torch, dtype),
                    slots,
                    target_evals=36,
                    tau_play=cfg.tau_play_start,
                    tau_m=1.0,
                    model_round=0,
                    rng=rng,
                    emit_trajectory=lambda t: records.append(pack_game(g, t["slot"], t["terminal"])),
                )
                spent += result["evals"]
            meta = dict(
                schema_version=2,
                epoch=0,
                actor_id="audit",
                game_name=g.name,
                arch=cfg.arch,
                model_round=0,
                model_rounds=[0],
                tau_play=cfg.tau_play_start,
                evals=spent,
                rows=sum(len(r["steps"]) for r in records),
                n_trajs_added=len(records),
            )
            path = Path(tmp) / "sample.npz"
            np.savez(path, **encode(meta, records))
            _, arr = read_shard(path, g, cfg, spent)
            try:
                _, _, _, stats = verify_games(
                    arr, g, cfg, lambda _: learner, {}, check_level="normal", tau_play=cfg.tau_play_start, rng=rng
                )
            except ValueError as e:
                violations.append(str(e))
                continue
            ratios.append(stats["max_numeric_ratio"])
            if stats["numeric_error"]:
                errors.append(stats["numeric_error"])
    print(
        json.dumps(
            dict(
                producer=producer,
                consumer=consumer,
                dtype=dtype,
                shards=n_shards,
                seconds=perf_counter() - start,
                median=float(np.median(ratios)),
                p99=float(np.quantile(ratios, 0.99)),
                maximum=float(max(ratios)),
                numeric=len(errors),
                violation=len(violations),
                example=(errors + violations)[:1],
            )
        ),
        flush=True,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--shards", type=int, default=300)
    parser.add_argument("--producer", choices=["cpu", "mps"], required=True)
    parser.add_argument("--dtype", choices=["float32", "bfloat16", "float16"], required=True)
    parser.add_argument("--seed", type=int, default=263)
    args = parser.parse_args()
    run(args.shards, args.producer, "mps" if args.producer == "cpu" else "cpu", args.dtype, args.seed)
