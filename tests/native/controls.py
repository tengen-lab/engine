"""Exercise the acceptance tools with independent Python leases and six deliberate faults."""

import argparse
import json
import tempfile
from contextlib import nullcontext
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch

from compare_games import summarize as game_stats, test_metrics
from reference import report
from verify import audit_file, summarize as learner_stats
from minimax_flow import pb_bvw as pb
from minimax_flow.distributed import SelfPlayActorWorker
from minimax_flow.test_distributed_decoupled import _mini_cfg
from minimax_flow.xiangqi import XiangqiGame


def practice(model, game):
    book = json.loads(
        (
            Path(__file__).resolve().parents[2] / "data/xiangqi_balanced_train.json"
        ).read_text()
    )
    tok, mask, act, value = [], [], [], []
    for opening in book["openings"][:16]:
        state = game.initial_state()
        for ply, move in enumerate(opening["moves"]):
            tok.append(game.encode_tokens(state))
            mask.append(game.legal_mask(state))
            a = game.uci_to_action(state, move)
            act.append(a)
            value.append((-1) ** ply * np.tanh(opening["cp"] / 80))
            state = game.step(state, a)
    tok, mask = [torch.from_numpy(np.stack(x)) for x in (tok, mask)]
    optim = torch.optim.AdamW(model.parameters(), lr=0.003)
    model.train()
    for _ in range(8):
        out = model(tok, mask, tau=1.0)
        loss = -out["log_pi"][np.arange(len(act)), act].mean()
        loss = (
            loss
            + (out["v"].reshape(-1) - torch.tensor(value, dtype=torch.float32))
            .square()
            .mean()
        )
        optim.zero_grad()
        loss.backward()
        optim.step()
    model.eval()


def make_set(root, tag, n, game, cfg, model, seed):
    actor = SelfPlayActorWorker(
        game,
        replace(cfg),
        spool_dir=root / tag,
        device=torch.device("cpu"),
        evals_per_shard=64,
    )
    actor.model.load_state_dict(model.state_dict())
    actor.loaded_round, actor.loaded_tau_play = 1, cfg.tau_play_start
    if tag == "half_budget":
        actor.cfg.n_evals_full //= 2
    original = pb._sample_fast_moves_from_out

    def faulty(out, mask, slots, game, **kwargs):
        actions, value, draw = original(out, mask, slots, game, **kwargs)
        if tag == "move_bias":
            actions = mask.to(torch.int32).argmax(-1).tolist()
        else:
            # Incoming log_pi has already been divided by the recorded temperature.
            logp = out["log_pi"].float() * (cfg.tau_play_start / 20.0)
            probs = torch.softmax(logp.masked_fill(~mask, -torch.inf), dim=-1)
            actions = torch.multinomial(probs, 1).flatten().tolist()
        return actions, value, draw

    context = (
        patch.object(pb, "_sample_fast_moves_from_out", faulty)
        if tag in ("move_bias", "temperature")
        else nullcontext()
    )
    paths = []
    with context:
        for i in range(n):
            torch.manual_seed(seed + i)
            actor.rng = np.random.default_rng(seed + i)
            path, _ = actor.run_complete_shard(64)
            dst = root / tag / f"{i:03}.npz"
            path.rename(dst)
            paths.append(dst)
    return paths


def edit_file(path, out, fault):
    with np.load(path, allow_pickle=False) as data:
        w = {k: data[k] for k in data.files}
    steps = w["steps"]
    if fault == "value_sign":
        assert np.any(steps["value"] != 0)
        steps["value"] *= -1
    elif fault == "missing_intra":
        i = int(np.flatnonzero(steps["intra"])[0])
        offset = int(steps["pi_size"][: i + 1].sum() + steps["intra_size"][:i].sum())
        n = int(steps["intra_size"][i])
        w["policies"] = np.delete(w["policies"], np.s_[offset : offset + n])
        for k in ("intra", "intra_size", "weight"):
            steps[k][i] = 0
    elif fault == "early_end":
        # Remove a full wire step including its evidence, preserving all offsets and counts.
        e = int(steps["edges"][-1])
        edges = w["edges"][-e:] if e else w["edges"][:0]
        q = np.count_nonzero((edges["parent"] == 0) & (edges["visits"] > 0))
        p = int(steps["pi_size"][-1] + steps["intra_size"][-1])
        for k, n in (
            ("edges", e),
            ("root_q", q),
            ("policies", p),
            ("moves", 1),
            ("rounds", 1),
            ("steps", 1),
        ):
            if n:
                w[k] = w[k][:-n]
        w["games"]["length"][-1] -= 1
        meta = json.loads(w["meta_json"].tobytes())
        meta["rows"] -= int(steps["mode"][-1] != 0)
        w["meta_json"] = np.frombuffer(json.dumps(meta).encode(), dtype="u1")
    np.savez(out, **w)


def run(root, n):
    game = XiangqiGame(max_moves=32)
    cfg = _mini_cfg(n_parallel_sp=1)
    cfg.p_full_search, cfg.tau_play_start, cfg.use_proof_bounds = 0.3, 0.25, True
    recipe = SimpleNamespace(game=game, cfg=cfg)
    torch.manual_seed(117)
    model = pb._build_gumbel_model_and_eval(game, cfg, torch.device("cpu"))[0]
    practice(model, game)
    paths = {}
    metrics = {}
    audits = {}
    for index, tag in enumerate(
        ["python_a", "python_b", "move_bias", "half_budget", "temperature"]
    ):
        paths[tag] = make_set(root, tag, n, game, cfg, model, 12500 + index * 1000)
        metrics[tag] = [game_stats(p, recipe, 64, 1, "float32")[0] for p in paths[tag]]
        if tag in ("python_b", "temperature"):
            records = []
            for i, path in enumerate(paths[tag]):
                r = audit_file(path, recipe, model, 64, 1, 18000 + i, {})
                records.append(dict(r, repeat=0, shard=f"{tag}/{path.name}"))
            audits[tag] = learner_stats(records, 4183)
    tests = {
        tag: test_metrics(metrics["python_a"], metrics[tag], 9999, 0.025, 3327)
        for tag in metrics
        if tag != "python_a"
    }
    bad_files = {}
    for fault in ["value_sign", "missing_intra", "early_end"]:
        path = root / (fault + ".npz")
        edit_file(paths["python_b"][0], path, fault)
        r = audit_file(path, recipe, model, 64, 1, 783, {})
        bad_files[fault] = dict(
            outcome=r["outcome"], reason=r["reason"], numeric_ratio=r["numeric_ratio"]
        )
    # Each assertion checks the intended signal (a malformed ZIP would not count).
    verdict = dict(
        python_vs_python=(
            not tests["python_b"]["rejected"]
            and not audits["python_b"]["rejected_shards"]
            and not audits["python_b"]["rank_rejections"]
            and not audits["python_b"]["hub_alarm"]
        ),
        move_bias=tests["move_bias"]["metrics"]["move_distribution"]["reject"],
        half_budget=tests["half_budget"]["metrics"]["root_visits"]["reject"],
        temperature=("fast_p" in audits["temperature"]["rank_rejections"]),
        value_sign=bad_files["value_sign"]["outcome"] == "numeric",
        missing_intra="intra sample missing"
        in (bad_files["missing_intra"]["reason"] or ""),
        early_end="incomplete game" in (bad_files["early_end"]["reason"] or ""),
    )
    return dict(
        passed=verdict,
        comparisons=tests,
        corruptions=bad_files,
        audits={
            tag: {k: v for k, v in row.items() if k != "records"}
            for tag, row in audits.items()
        },
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--leases", type=int, default=16)
    p.add_argument(
        "--mutate-shard",
        type=Path,
        help="write three deliberately corrupt copies of an actual submission",
    )
    p.add_argument("--out", type=Path)
    p.add_argument("--report", type=Path)
    a = p.parse_args()
    if a.mutate_shard:
        if not a.out:
            p.error("--mutate-shard needs --out")
        a.out.mkdir(parents=True, exist_ok=False)
        for fault in ("value_sign", "missing_intra", "early_end"):
            edit_file(a.mutate_shard, a.out / (fault + ".npz"), fault)
        return 0
    if a.leases < 2:
        p.error("need at least two independent leases per arm")
    torch.set_num_threads(2)
    if a.out:
        a.out.mkdir(parents=True, exist_ok=False)
        result = run(a.out, a.leases)
    else:
        with tempfile.TemporaryDirectory() as temp:
            result = run(Path(temp), a.leases)
    report(result, a.report)
    return int(not all(result["passed"].values()))


if __name__ == "__main__":
    raise SystemExit(main())
