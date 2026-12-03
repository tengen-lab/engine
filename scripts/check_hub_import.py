"""Train the migration fixture with an independent legacy checkout and compare the first restored update."""

import argparse
from dataclasses import asdict
import json
from pathlib import Path
import struct
import subprocess
import sys

import numpy as np
import torch

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
from scripts.run_hub_task import _handle_learn, _handle_selfplay, resolve_run_setup
from scripts.hub_import import prepare_import

LEGACY = """
import json,sys,torch
from pathlib import Path
from minimax_flow.games import GAMES
from minimax_flow.pb_bvw import PBBVWConfig,train_gumbel_az
out = Path(sys.argv[1])
cfg = PBBVWConfig(**json.loads((out/'recipe.json').read_text()))
train_gumbel_az(GAMES['othello8'],cfg,seed=17,rounds=3,evals_per_round=1800,train_steps_per_round=2,
                device=torch.device('cpu'),save_dir=out,arm_name='mini_cont_s17',eval_every=1,checkpoint_every=1)
"""


def same(a, b):
    if torch.is_tensor(a):
        assert a.shape == b.shape and a.dtype == b.dtype
        assert torch.equal(a.contiguous().reshape(-1).view(torch.uint8), b.contiguous().reshape(-1).view(torch.uint8))
    elif isinstance(a, np.ndarray):
        assert a.shape == b.shape and a.dtype == b.dtype and a.tobytes() == b.tobytes()
    elif isinstance(a, dict):
        assert a.keys() == b.keys()
        for k in a:
            same(a[k], b[k])
    elif isinstance(a, (tuple, list)):
        assert len(a) == len(b)
        for x, y in zip(a, b):
            same(x, y)
    elif isinstance(a, float):
        assert struct.pack("!d", a) == struct.pack("!d", b)
    else:
        assert a == b



def same_training_state(a, b):
    for key in (
        "model", "optimizer", "scaler", "swa_params", "swa_count", "buf", "recent_games",
        "cum_evals", "train_rows", "train_root_rows", "train_intra_rows", "n_trajs", "latest_loss",
        "latest_policy_loss", "latest_value_loss", "gen_rng_state", "torch_rng_state",
        "np_global_rng_state", "diag_rng_state", "loop_depth_rng_state",
    ):
        same(a[key], b[key])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--legacy-engine", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    root = args.out.resolve()
    root.mkdir(parents=True, exist_ok=True)
    cpu = torch.device("cpu")
    run = dict(
        id="migration",
        game="othello8",
        arm="mini",
        seed=17,
        samples_per_round=1024,
        reuse=4,
        sample_credit=0,
        epoch=0,
        max_model_lag_rounds=32,
    )
    overrides = dict(n_parallel_sp=8, n_evals_full=8, root_buf_cap=8192, compile_eval="off")
    setup = resolve_run_setup(run, overrides, cpu)
    recipe = asdict(setup.cfg)
    (root / "recipe.json").write_text(json.dumps(recipe))
    subprocess.run([sys.executable, "-W", "error", "-c", LEGACY, str(root)], cwd=args.legacy_engine, check=True)
    source = root / "othello8_mini_cont_s17_resume.pt"
    ck = torch.load(source, map_location="cpu", weights_only=False)
    assert all(k not in ck for k in ("recent_games", "latest_value_loss", "latest_policy_loss"))
    assert ck["round"] == 3 and ck["train_root_rows"] > 0 and ck["sp_slots"]
    run.update(total_evals=ck["cum_evals"], total_rows=ck["buf"]["total_rows_added"], total_games=ck["n_trajs"])
    history = dict(
        round=ck["round"],
        total_flops=ck["history"][-1]["total_petaflops"] * 1e15,
        samples_trained=ck["train_root_rows"],
        **{key: run[key] for key in ("total_rows", "total_games", "total_evals")},
    )
    meta = dict(
        recipe,
        game=run["game"],
        arm_short=run["arm"],
        arm=setup.save_tag,
        seed=run["seed"],
        train_steps=2,
        continual=True,
        completed_rounds=2,
    )
    meta_file = root / "othello8_mini_cont_s17_meta.json"
    meta_file.write_text(json.dumps(meta))
    (root / "import-spec.json").write_text(json.dumps(history))
    (root / "overrides.json").write_text(json.dumps(overrides))
    task = dict(
        kind="prepare_import",
        run=run,
        round=3,
        config_overrides=overrides,
        source_resume=source,
        output_actor_model_path=root / "import_actor.pt",
        output_resume_path=root / "clean.pt",
    )
    Path(task["output_actor_model_path"]).unlink(missing_ok=True)
    Path(task["output_resume_path"]).unlink(missing_ok=True)
    for field, value in (("seed", 18), ("arm_short", "wrong"), ("n_evals_full", 4), ("train_steps", 1)):
        bad = root / "wrong_meta.json"
        bad.write_text(json.dumps(dict(meta, **{field: value})))
        try:
            prepare_import(dict(task, meta=bad), setup)
        except ValueError as e:
            assert field in str(e), e
        else:
            raise AssertionError("accepted wrong " + field)
        assert not Path(task["output_actor_model_path"]).exists()
    prepare_import(task, setup)
    shard = root / "input.npz"
    play = dict(
        kind="self_play_batch",
        run=run,
        config_overrides=overrides,
        node_id="test",
        lease_id="reference",
        model_round=3,
        target_evals=2400,
        model_path=task["output_actor_model_path"],
        output_shard_path=shard,
    )
    data = _handle_selfplay(play, cpu)
    spec = dict(
        shard_id="s3",
        path=shard,
        model_round=3,
        target_evals=2400,
        producer_epoch=0,
        **{k: data[k] for k in ("model_rounds", "rows_count", "evals_spent")},
    )
    states = []
    for name, checkpoint in (("direct", source), ("imported", root / "clean.pt")):
        d = root / name
        result = _handle_learn(
            dict(
                run=run,
                config_overrides=overrides,
                from_round=3,
                target_round=4,
                session_id=None,
                upload_resume=True,
                shards=[spec],
                verify_models=[dict(round=3, path=task["output_actor_model_path"])],
                resume_path=checkpoint,
                output_actor_model_path=d / "actor.pt",
                output_resume_path=d / "resume.pt",
            ),
            cpu,
        )
        assert result["samples_trained"] > 0 and result["shard_verdicts"][0]["outcome"] == "ingested"
        states.append(torch.load(d / "resume.pt", map_location="cpu", weights_only=False))
    same_training_state(*states)
    print("Legacy round 3 -> round 4: model, optimizer, replay, RNG, losses and counts match bit for bit.")


if __name__ == "__main__":
    main()
