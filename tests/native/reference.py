"""Shared Xiangqi reference recipe and submission boundaries."""

import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from minimax_flow.shard_records import read_shard
from scripts.run_hub_task import _load_eval_model, resolve_run_setup


def setup(device="cpu"):
    run = dict(game="xiangqi", arm="XQ_b4c384", seed=17, samples_per_round=65536)
    return resolve_run_setup(run, {}, torch.device(device))


def model_for(recipe, path, device):
    return _load_eval_model(recipe, Path(path), torch.device(device))


def sha256(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def shard(path, recipe, target, model_round=1):
    meta, arrays = read_shard(path, recipe.game, recipe.cfg, target, complete=True)
    expected = dict(
        game_name=recipe.game.name,
        arch=recipe.cfg.arch,
        depth=recipe.cfg.depth,
        d_model=recipe.cfg.d_model,
        continual=bool(recipe.cfg.replay_window_enabled),
        model_round=model_round,
        model_rounds=[model_round],
        n_trajs_added=len(arrays["games"]),
        tau_play=recipe.cfg.tau_play_start,
    )
    for name, value in expected.items():
        if meta.get(name) != value:
            raise ValueError(
                f"{name}: submission {meta.get(name)!r}, reference {value!r}"
            )
    if not len(arrays["games"]) or set(map(int, np.unique(arrays["rounds"]))) - {
        -1
    } != {model_round}:
        raise ValueError("empty games or per-move rounds differ from lease")
    rows = (
        len(arrays["steps"])
        if recipe.cfg.train_fast_value_field
        else np.count_nonzero(arrays["steps"]["mode"])
    )
    if rows != meta["rows"]:
        raise ValueError("declared rows differ from modes")
    return meta, arrays


def report(obj, destination=None):
    data = json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False)
    if destination:
        Path(destination).write_text(data + "\n")
    else:
        print(data)
