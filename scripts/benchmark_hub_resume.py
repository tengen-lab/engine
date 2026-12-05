"""Measure one full synthetic XQ_b4c384 resume save or restore in a fresh process."""

import argparse
import json
from pathlib import Path
import resource
import sys
from time import perf_counter

import numpy as np
import torch


def fill(buf, game):
    rng = np.random.default_rng(127)
    for start in range(0, buf.maxlen, 512):
        rows = slice(start, min(start + 512, buf.maxlen))
        count = rows.stop - start
        for tokens in (buf.tokens, buf.intra_tokens):
            tokens[rows] = rng.integers(0, 16, (count, game.n_cells), dtype=np.uint8)
        buf.field_tgt[rows] = rng.integers(0, 3, (count, game.n_cells), dtype=np.uint8)
        for mask, policy in (
            (buf.masks, buf.pi_tgt),
            (buf.intra_masks, buf.intra_pi_tgt),
        ):
            actions = np.stack(
                [rng.choice(game.n_actions, 32, replace=False) for _ in range(count)]
            )
            weights = rng.random((count, 32), dtype=np.float32)
            weights /= weights.sum(axis=1, keepdims=True)
            indices = np.arange(start, rows.stop)[:, None], actions
            mask[indices] = True
            policy[indices] = weights
        for field in (
            buf.v_tgt,
            buf.log_work_tgt,
            buf.draw_prob,
            buf.score_tgt,
            buf.st_v_tgt,
            buf.surprise_w,
            buf.intra_w,
        ):
            field[rows] = rng.random(count, dtype=np.float32)
        buf.has_pi[rows] = True
        buf.traj_id[rows] = np.arange(start, rows.stop) // 160
    buf.size = buf.total_rows_added = buf.maxlen


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("save", "load"))
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument(
        "--engine-dir", type=Path, default=Path(__file__).resolve().parents[1]
    )
    args = parser.parse_args()
    sys.path.insert(0, str(args.engine_dir.resolve()))
    from minimax_flow.pb_bvw import (
        RootReplayBuffer,
        _build_adamw_optimizer,
        _build_gumbel_model_and_eval,
    )
    from scripts.run_hub_task import resolve_run_setup

    torch.set_num_threads(1)
    torch.manual_seed(127)
    cpu = torch.device("cpu")
    setup = resolve_run_setup(
        dict(game="xiangqi", arm="XQ_b4c384", seed=17, samples_per_round=65536),
        {"root_buf_cap": 250000},
        cpu,
    )
    cfg, game = setup.cfg, setup.game
    buf = RootReplayBuffer(
        cfg.root_buf_cap, game.n_cells, game.n_actions, store_intra=True
    )
    model = _build_gumbel_model_and_eval(game, cfg, cpu)[0]
    opt = _build_adamw_optimizer(
        model,
        lr=cfg.lr,
        weight_decay=cfg.weight_decay,
        gate_lr_mult=cfg.gate_lr_mult,
        gate_weight_decay=cfg.gate_weight_decay,
        decouple_wd_groups=cfg.decouple_wd_groups,
        adam_beta2=cfg.adam_beta2,
    )
    if args.phase == "save":
        for parameter in model.parameters():
            parameter.grad = torch.randn_like(parameter) * 0.01
        opt.step()
        opt.zero_grad(set_to_none=True)
        fill(buf, game)
        state = dict(
            model=model.state_dict(),
            optimizer=opt.state_dict(),
            swa_params=[p.detach().clone() for p in model.parameters()],
        )
        start = perf_counter()
        state["buf"] = buf.state_dict()
        torch.save(state, args.checkpoint)
    else:
        start = perf_counter()
        state = torch.load(args.checkpoint, map_location=cpu, weights_only=False)
        buf.load_state_dict(state["buf"])
        model.load_state_dict(state["model"])
        opt.load_state_dict(state["optimizer"])
        assert buf.size == 250000 and np.all(
            buf.masks[[0, 12345, -1]].sum(axis=1) == 32
        )
    elapsed = perf_counter() - start
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    print(
        json.dumps(
            dict(
                phase=args.phase,
                seconds=elapsed,
                peak_bytes=peak if sys.platform == "darwin" else peak * 1024,
                file_bytes=args.checkpoint.stat().st_size,
            )
        )
    )


if __name__ == "__main__":
    main()
