"""Hub tasks share the `--continual` recipe, keep unfinished games, and rate networks on the fixed external ladder."""
from __future__ import annotations

from contextlib import ExitStack, redirect_stdout
import dataclasses
import io
import math
import json
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest import mock
import weakref

import numpy as np
import torch

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

import scripts.hub_external_eval as ladder_mod
import scripts.run_gomoku15_multirule_scale as gm_scale
import scripts.run_hub_task as hub
import scripts.run_xiangqi_scale as xq_scale
from minimax_flow.games import GAMES
from minimax_flow.go9 import Go9Game
from minimax_flow.idea30_kit import compute_file_sha256, paired_stats_full
from minimax_flow.pb_bvw import CONTINUAL_DEFAULT_ROUNDS, _build_gumbel_model_and_eval
from minimax_flow.xiangqi import XiangqiGame
from minimax_flow.script_runner import run_script

CPU = torch.device("cpu")
SCALE_RUNS = (
    ("xiangqi", "XQ_b3c320", xq_scale, xq_scale.XQ_SPECS),
    ("gomoku15_multirule", "GM15_b3c320", gm_scale, gm_scale.SPECS),
)

# Fake engines speak the real protocol over stdio and answer with the last legal move, which the exact rules accept.
_FAKE_PRELUDE = f"#!{sys.executable}\nimport sys\nsys.path.insert(0, {str(REPO)!r})\n"
FAKE_RAPFI = _FAKE_PRELUDE + """
import pgrm_core
rule, moves = 0, []
def reply():
    act = pgrm_core.gomoku15_legal_actions(bytes(pgrm_core.gomoku15_from_moves(rule, moves)))[-1]
    moves.append(act)
    print(f"{act % 15},{act // 15}", flush=True)
board = None
for line in sys.stdin:
    toks = line.split()
    if board is not None:
        if toks[0] == "DONE":
            moves, board = board, None
            reply()
        else:
            x, y, _ = map(int, toks[0].split(","))
            board.append(y * 15 + x)
    elif toks[0] in ("START", "RESTART"):
        moves = []
        print("OK", flush=True)
    elif toks[:2] == ["INFO", "rule"]:
        rule = {0: 0, 1: 1, 4: 2}[int(toks[2])]
    elif toks[0] == "BOARD":
        board = []
    elif toks[0] == "TURN":
        x, y = map(int, toks[1].split(","))
        moves.append(y * 15 + x)
        reply()
    elif toks[0] == "END":
        break
"""
FAKE_PIKAFISH = _FAKE_PRELUDE + """
import pgrm_core
moves = []
for line in sys.stdin:
    toks = line.split()
    if toks[0] == "uci":
        print("uciok", flush=True)
    elif toks[0] == "isready":
        print("readyok", flush=True)
    elif toks[0] == "position":
        moves = toks[3:]
    elif toks[0] == "go":
        st = pgrm_core.xiangqi_initial_state()
        for mv in moves:
            st = pgrm_core.xiangqi_step(st, pgrm_core.xiangqi_uci_to_action(st, mv))
        act = pgrm_core.xiangqi_legal_actions(st, 0)[-1]
        print("info depth 1 score cp 0")
        print("bestmove " + pgrm_core.xiangqi_action_to_uci(st, act), flush=True)
    elif toks[0] == "quit":
        break
"""
FAKE_KATAGO = _FAKE_PRELUDE + """
import minimax_flow.games
from minimax_flow.go9 import Go9Game
assert sys.argv[1:3] == ["gtp", "-model"] and sys.argv[4] == "-config"
game = Go9Game(max_moves=200)
st = game.initial_state()
for line in sys.stdin:
    toks = line.split()
    out = ""
    if toks[0] == "clear_board":
        st = game.initial_state()
    elif toks[0] == "play":
        st = game.step(st, game.gtp_to_action(toks[2]))
    elif toks[0] == "genmove":
        out = "pass"
        st = game.step(st, game.gtp_to_action(out))
    elif toks[0] == "final_score":
        s = game.tromp_taylor_score(st)
        out = "0" if s == 0 else (f"B+{s}" if s > 0 else f"W+{-s}")
    print(f"= {out}\\n", flush=True)
    if toks[0] == "quit":
        break
"""


class _Captured(Exception):
    pass


def _capture(target, name: str):
    """Patch `target.name` to record its call and abort before any heavy work."""
    return mock.patch.object(target, name, side_effect=_Captured)


def _tiny_spec(spec: dict) -> dict:
    return {
        **spec,
        "d_model": 32,
        "n_heads": 2,
        "depth": 3,
        "n_outer_override": 1,
        "d_outer_override": 32,
        "d_inner_override": 16,
        "n_heads_override": 2,
        "ffn_hidden_override": 32,
    }


def _run_meta(game: str, arm: str, **kw) -> dict:
    return {
        "id": "run_x", "epoch":0, "title": "t", "game": game, "arm": arm, "seed": 17, "status": "active",
        "current_round": 0, "target_rounds": 0, "samples_per_round": 65536, "reuse": 4, "sample_credit": 0,
        "milestone_interval": 8, "max_model_lag_rounds": 32,
        "total_evals": 0, "total_games": 0, "total_rows": 0, **kw,
    }  # fmt: skip


def _learn_task(root: Path, run: dict, **kw) -> dict:
    return {
        "kind": "learn_round", "run": run, "node_id": "n", "device": "cpu", "from_round": 0, "target_round": 1,
        "shards": [], "verify_models": [], "resume_path": None,"upload_resume":True,"session_id":None,
        "output_actor_model_path": str(root / "actor.pt"), "output_resume_path": str(root / "resume.pt"),
        "config_overrides": {}, **kw,
    }  # fmt: skip


def _selfplay_task(root: Path, run: dict, model: Path, lease_id: str, **kw) -> dict:
    return {
        "kind": "self_play_batch", "lease_id": lease_id, "run": run, "node_id": "n", "device": "cpu", "model_round": 1,
        "target_evals": 16000, "model_path": str(model), "output_shard_path": str(root / lease_id / "shard.npz"),
        "config_overrides": {}, **kw,
    }  # fmt: skip


class HubContinualConfigTests(unittest.TestCase):
    def test_run_ladder_applies_the_runs_eval_budget_to_evaluation_and_verification(self):
        self.assertEqual(hub.run_ladder({}), ladder_mod.load_ladder())
        ladder = hub.run_ladder({"eval_mcts_evals": 129, "n_evals_full": 32})
        self.assertEqual({spec["our_evals"] for spec in ladder["games"].values()}, {129})
        self.assertEqual(ladder["games"]["xiangqi"]["our_evals_allowed"], [64, 129])
        self.assertEqual(ladder_mod.load_ladder()["games"]["xiangqi"]["our_evals"], 64)
        with self.assertRaises(ValueError):
            hub.run_ladder({"eval_mcts_evals": 0})

    def test_learner_and_actor_use_the_continual_script_setup(self) -> None:
        for game, arm, scale, _specs in SCALE_RUNS:
            with self.subTest(game=game), tempfile.TemporaryDirectory() as td, ExitStack() as st:
                root = Path(td)
                args = scale.build_arg_parser().parse_args(
                    ["--mode", "train", "--continual", "--arm", arm, "--save-dir", str(root / "s"), "--device", "cpu"]
                )
                m_script = st.enter_context(_capture(scale, "train_gumbel_az"))
                with self.assertRaises(_Captured):
                    scale.run_train(args, CPU)
                m_hub = st.enter_context(_capture(hub, "train_gumbel_rounds"))
                with self.assertRaises(_Captured):
                    hub._handle_learn(_learn_task(root, _run_meta(game, arm)), CPU)

                (g_s, cfg_s), kw_s = m_script.call_args
                (g_h, cfg_h), kw_h = m_hub.call_args
                self.assertIs(g_h, g_s)
                self.assertEqual(dataclasses.asdict(cfg_h), dataclasses.asdict(cfg_s))
                self.assertEqual(cfg_h.lr_schedule, "inv_sqrt")
                for key in ("seed", "rounds", "train_steps_per_round", "arm_name"):
                    self.assertEqual(kw_h[key], kw_s[key], key)
                self.assertIsNone(kw_h["evals_per_round"])
                # No static training openings on either side.
                self.assertFalse(kw_s["external_restart_states"])
                self.assertEqual(kw_s["external_restart_prob"], 0.0)
                self.assertNotIn("external_restart_states", kw_h)
                self.assertEqual(kw_h["max_model_lag_rounds"], 32)

                model = root / "m.pt"
                torch.save({}, model)
                m_actor = st.enter_context(_capture(hub, "SelfPlayActorWorker"))
                with self.assertRaises(_Captured):
                    hub._handle_selfplay(_selfplay_task(root, _run_meta(game, arm), model, "l1"), CPU)
                self.assertEqual(dataclasses.asdict(m_actor.call_args.args[1]), dataclasses.asdict(cfg_s))

    def test_target_rounds_is_only_a_stop_point(self) -> None:
        for game, arm in (("xiangqi", "XQ_b3c320"), ("gomoku15_multirule", "GM15_b3c320"), ("go9", "b3c128"), ("othello8", "mini")):
            setups = [hub.resolve_run_setup(_run_meta(game, arm, target_rounds=t), {}, CPU) for t in (0, 7, 5000)]
            self.assertEqual(setups[0], setups[1])
            self.assertEqual(setups[0], setups[2])
            self.assertEqual(setups[0].rounds, CONTINUAL_DEFAULT_ROUNDS)

    def test_small_arms_only_change_the_network(self) -> None:
        ref = hub.resolve_run_setup(_run_meta("xiangqi", "XQ_b3c320"), {}, CPU).cfg
        network = {
            "arch", "d_model", "n_heads", "depth", "n_outer_override", "d_inner_override", "ffn_hidden_override",
            "edge_dist_k", "cond_mode", "pass_token_mode", "lr",
        }  # fmt: skip
        for game in ("go9", "othello8"):
            for arm in hub._SMALL_ARMS:
                cfg = hub.resolve_run_setup(_run_meta(game, arm), {}, CPU).cfg
                diff = {f.name for f in dataclasses.fields(cfg) if getattr(cfg, f.name) != getattr(ref, f.name)}
                self.assertLessEqual(diff, network, f"{game}/{arm}")
                self.assertEqual(cfg.pass_token_mode, "cls")

    @mock.patch("torch.cuda.get_device_capability", return_value=(7, 5))
    def test_cuda_training_defaults_and_explicit_overrides(self, capability):
        run = _run_meta("xiangqi", "XQ_b4c384")
        cuda = torch.device("cuda:0")
        cfg = hub.resolve_run_setup(run, {}, cuda).cfg
        self.assertTrue(cfg.compile_train)
        self.assertEqual(cfg.compile_train_mode, "default")
        self.assertTrue(cfg.compile_eval)
        self.assertFalse(cfg.use_grad_checkpoint)
        self.assertEqual(cfg.node_batch_size + cfg.td_batch_size, 512)
        cfg = hub.resolve_run_setup(run, {"grad_checkpoint": "on", "compile_train": "off"}, cuda).cfg
        self.assertTrue(cfg.use_grad_checkpoint)
        self.assertFalse(cfg.compile_train)
        self.assertFalse(hub.resolve_run_setup(run, {}, CPU).cfg.compile_train)
        capability.assert_called_with(cuda)

    @mock.patch("torch.cuda.get_device_capability", return_value=(6, 1))
    def test_pascal_disables_compile_in_run_setup(self, capability):
        for name, arm in (("xiangqi", "XQ_b6c512"), ("gomoku15_multirule", "GM15_b3c320"), ("go9", "mini")):
            cuda = torch.device("cuda:2")
            cfg = hub.resolve_run_setup(
                _run_meta(name, arm), {"compile_eval": "reduce-overhead", "compile_train": "default"}, cuda,
            ).cfg
            self.assertFalse(cfg.compile_eval)
            self.assertFalse(cfg.compile_train)
            capability.assert_called_with(cuda)

    def test_train_steps_follow_samples_per_round_and_overrides_are_strict(self) -> None:
        self.assertEqual(hub.resolve_run_setup(_run_meta("xiangqi", "XQ_b3c320"), {}, CPU).train_steps, 128)
        half = _run_meta("xiangqi", "XQ_b3c320", samples_per_round=32768)
        self.assertEqual(hub.resolve_run_setup(half, {}, CPU).train_steps, 64)
        s = hub.resolve_run_setup(half, {"n_parallel_sp": 12, "compile_eval": "off"}, CPU)
        self.assertEqual((s.train_steps, s.cfg.n_parallel_sp, s.cfg.compile_eval), (64, 12, False))
        for bad in ("train_steps_per_round", "external_restart_prob", "train_openings_file", "use_scale_eval", "rapfi_bin", "tau_play", "n_paralel_sp"):
            with self.assertRaisesRegex(ValueError, bad):
                hub.resolve_run_setup(half, {bad: 1}, CPU)


class HubSelfPlayLearnTests(unittest.TestCase):
    def setUp(self) -> None:
        self._td = tempfile.TemporaryDirectory()
        self.addCleanup(self._td.cleanup)
        self.root = Path(self._td.name)

    def _shard(self, fp: str) -> dict:
        with np.load(fp, allow_pickle=False) as z:
            return {"moves": z["moves"].copy(), "meta": json.loads(bytes(z["meta_json"].tobytes()))}

    def test_complete_leases_use_one_model_even_with_regret_openings(self):
        run = _run_meta("othello8", "mini")
        opts = {"n_parallel_sp": 4, "n_evals_full": 8}
        setup = hub.resolve_run_setup(run, opts, CPU)
        model = self.root / "m.pt"
        torch.save(_build_gumbel_model_and_eval(setup.game, setup.cfg, CPU)[0].state_dict(), model)
        state = hub.HubExecutor()
        token = hub._active.set(state)
        self.addCleanup(hub._active.reset, token)
        for epoch, r in [(0, 1), (0, 30), (1, 1)]:
            run["epoch"] = epoch
            task = _selfplay_task(self.root, run, model, f"e{epoch}r{r}", target_evals=480,
                                  config_overrides=opts, model_round=r)
            result = hub._handle_selfplay(task, CPU)
            self.assertGreater(result["games_count"], 0)
            self.assertEqual(result["model_rounds"], [r])
            with np.load(task["output_shard_path"], allow_pickle=False) as z:
                self.assertEqual(set(z["rounds"]) - {-1}, {r})
                self.assertTrue(all(g["length"] > g["start"] for g in z["games"]))
            self.assertEqual(state.actor_history[run["id"]][0], epoch)
        self.assertEqual(len({hub._task_seed(_selfplay_task(self.root, run, model, f"l{i}")) for i in range(4)}), 4)

    def test_quota_counts_only_verified_unique_rows(self):
        run = _run_meta("othello4", "mini", samples_per_round=1024)
        opts = {"n_parallel_sp": 4, "n_evals_full": 4}
        first = self.root / "bootstrap"
        initial = hub._handle_learn(_learn_task(first,run,config_overrides=opts),CPU)
        self.assertEqual((initial["samples_trained"],initial["rows_added"]), (0,0))
        def play(tag, budget):
            task = _selfplay_task(self.root,run,first/"actor.pt",tag,target_evals=budget,config_overrides=opts)
            data = hub._handle_selfplay(task,CPU)
            return dict(shard_id=tag,path=task["output_shard_path"],target_evals=budget,producer_epoch=0,
                        model_round=1, **{k:data[k] for k in ("model_rounds","rows_count","evals_spent")})
        small, large = play("small",220), play("large",3800)
        def learn(tag, shards, credit):
            return hub._handle_learn(_learn_task(self.root/tag,dict(run,sample_credit=credit),
                from_round=1,target_round=2,shards=shards,config_overrides=opts,
                verify_models=[dict(round=1,path=str(first/"actor.pt"))],resume_path=str(first/"resume.pt")),CPU)
        bad = dict(large, rows_count=large["rows_count"]+1)
        rejected = learn("partial",[small,bad],0)
        self.assertEqual(rejected["samples_trained"],0)
        self.assertGreater(rejected["rows_added"],0)
        self.assertEqual(rejected["shard_verdicts"][1]["reason_code"],"violation")
        self.assertEqual(learn("carry",[small],512)["samples_trained"],512)
        abundant = learn("surplus",[large,small,dict(small,shard_id="repeat")],1024)
        self.assertEqual(abundant["samples_trained"],1024)
        self.assertTrue(all(v["outcome"]=="ingested" for v in abundant["shard_verdicts"]))
        self.assertGreater(abundant["rows_added"]*4,1024)
        self.assertLess(abundant["rows_added"],large["rows_count"]+2*small["rows_count"])
        ck = torch.load(self.root/"surplus"/"resume.pt",weights_only=False)
        self.assertEqual(ck["buf"]["total_rows_added"],abundant["rows_added"])
        self.assertNotIn("sample_credit",ck)

    def test_open_ended_learning_reports_real_per_round_numbers(self) -> None:
        run = _run_meta("othello4", "mini", samples_per_round=1024)
        ov = {"n_parallel_sp": 4, "n_evals_full": 8}
        resume = model = None
        shards: list[dict] = []
        total_rows = 0
        seen = set()
        timed_learn = timed_verify = 0.0
        # Each round is also a milestone: this must keep working for a run without an endpoint.
        for r in range(1, 7):
            d = self.root / f"r{r}"
            d.mkdir()
            out = hub._handle_learn(
                _learn_task(d, run, from_round=r - 1, target_round=r, shards=shards, verify_models=[{"round":n,"path":str(self.root/f"r{n}"/"actor.pt")} for n in range(1,r)], resume_path=resume, config_overrides=ov), CPU
            )
            if shards:
                timed_learn += out["wall_sec"]
                timed_verify += out["verification_sec"]
            self.assertEqual(out["new_round"], r)
            self.assertEqual(sorted(v["shard_id"] for v in out["shard_verdicts"] if v["outcome"]=="ingested"), sorted(s["shard_id"] for s in shards))
            self.assertTrue(all(v["outcome"] == "ingested" for v in out["shard_verdicts"]),out["shard_verdicts"])
            if shards:
                from minimax_flow.test_distributed_decoupled import completed_evals
                counts = []
                verified = sum(completed_evals(s["path"], GAMES["othello4"], seen=seen, row_counts=counts) for s in shards)
                self.assertEqual(out["rows_added"], sum(counts))
                self.assertEqual(sum(v["evals_verified"] for v in out["shard_verdicts"]),verified)
                last = torch.load(d/"resume.pt",weights_only=False)["history"][-1]
                self.assertEqual(out["evals_added"],verified + last["local_sp_evals"])
                self.assertEqual(last["ingested_evals"],verified)
                self.assertLessEqual(out["rows_added"], sum(s["rows_count"] for s in shards))
                self.assertEqual(last["local_sp_evals"], 0)
            earned = run["sample_credit"] + out["rows_added"] * run["reuse"]
            self.assertEqual(out["samples_trained"], min(run["samples_per_round"], earned) // 512 * 512)
            run["sample_credit"] = min(run["samples_per_round"], earned - out["samples_trained"])
            if r == 1:
                self.assertEqual((out["rows_added"], out["flops_added"], out["evals_added"]), (0, 0.0, 0))
            else:
                self.assertGreater(out["flops_added"], 0.0)
            self.assertLess(out["flops_added"], 1e12)  # one tiny round, not the running total
            if r == 6:
                self.assertGreater(out["loss_policy"], 0.0)
                self.assertGreater(out["loss_value"], 0.0)
                self.assertNotAlmostEqual(out["loss_policy"], 0.7 * out["loss_total"], places=6)
                # total = policy + 1.0 * value + within-tree policy term (>= 0)
                self.assertGreaterEqual(out["loss_total"], out["loss_policy"] + out["loss_value"] - 1e-4)
            from minimax_flow.actor_weights import load_actor_weights
            ms = load_actor_weights(d / "actor.pt")
            self.assertTrue(all(t.dtype == torch.bfloat16 for t in ms.values() if t.is_floating_point()))
            resume, model = str(d / "resume.pt"), d / "actor.pt"
            shards = []
            for i in range(2):
                t = _selfplay_task(d, run, model, f"s{i}", model_round=r, target_evals=850, config_overrides=ov,
                                   )  # fmt: skip
                sp = hub._handle_selfplay(t, CPU)
                shards.append({"shard_id": f"r{r}_{i}", "path": t["output_shard_path"], "model_round": r,
                               "rows_count": sp["rows_count"], "evals_spent": sp["evals_spent"], "model_rounds":sp["model_rounds"], "target_evals":850, "producer_epoch":0})  # fmt: skip
            total_rows += sum(s["rows_count"] for s in shards)
            first, second = (self._shard(s["path"])["moves"].tobytes() for s in shards)
            self.assertNotEqual(first, second)  # same weights, different leases -> different games
        self.assertGreater(total_rows, 0)
        print(f"[learn timing] verified_rounds=5 verification={timed_verify:.3f}s learn={timed_learn:.3f}s share={timed_verify/timed_learn:.1%}")

        with self.assertRaisesRegex(ValueError, "resume"):
            hub._handle_learn(_learn_task(self.root, run, from_round=3, target_round=4, config_overrides=ov), CPU)


class HubExternalEvalTests(unittest.TestCase):
    def setUp(self) -> None:
        self._td = tempfile.TemporaryDirectory()
        self.addCleanup(self._td.cleanup)
        self.root = Path(self._td.name)
        env = mock.patch.dict(os.environ)
        env.start()
        self.addCleanup(env.stop)
        for key in (*ladder_mod.ENGINE_ENV.values(), ladder_mod.KATAGO_NETS_ENV):
            os.environ.pop(key, None)

    def _fake_engine(self, name: str, source: str) -> None:
        fp = self.root / name
        fp.write_text(source, encoding="utf-8")
        fp.chmod(0o755)
        os.environ[ladder_mod.ENGINE_ENV[name]] = str(fp)

    def _eval_task(self, game: str, arm: str, ckpt: Path) -> dict:
        return {
            "kind": "eval_milestone", "run": _run_meta(game, arm), "node_id": "n", "device": "cpu", "milestone": 8,
            "checkpoint_path": str(ckpt), "meta_path": None, "output_report_path": str(self.root / "out" / "report.json"),
            "config_overrides": {},
        }  # fmt: skip

    def _checkpoint(self, game, arm, seed, filename):
        setup = hub.resolve_run_setup(_run_meta(game, arm), {}, CPU)
        torch.manual_seed(seed)
        ckpt = self.root / filename
        torch.save(_build_gumbel_model_and_eval(setup.game, setup.cfg, CPU)[0].state_dict(), ckpt)
        return ckpt

    def _evaluate(self, game: str, arm: str, ladder: dict, *, opponents=()) -> dict:
        setup = hub.resolve_run_setup(_run_meta(game, arm), {}, CPU)
        ckpt = self._checkpoint(game, arm, 3, "ms.pt")
        task = self._eval_task(game, arm, ckpt)
        if opponents:
            task["opponents"] = opponents
        with mock.patch.object(hub, "load_ladder", return_value=ladder):
            with mock.patch.object(hub, "check_device", wraps=hub.check_device) as checked:
                res = hub._handle_eval(task, CPU)
                self.assertEqual(checked.call_count, 1 + len(opponents))
                self.assertTrue(all(call.args[0] for call in checked.call_args_list))
        self.assertEqual(set(res), {"wall_sec", "self_check_sec"})
        from scripts.hub_verify_eval import verify_report
        path = self.root / "out" / "report.json"
        report = json.loads(path.read_text())
        model = hub._load_eval_model(setup, ckpt, CPU)
        def verify():
            return verify_report(
                path, game, _run_meta(game, arm)["id"], 8, ladder, model, CPU,
                opponents=opponents, load_opponent=lambda opp: hub._load_opponent_model(setup, opp, CPU),
            )
        with redirect_stdout(io.StringIO()) as log:
            verdict = verify()
        self.assertEqual(verdict["outcome"], "accepted", verdict)
        self.assertIsNone(verdict["log_e"])
        audit = json.loads(log.getvalue().split("[verified_eval_scores] ")[-1])
        self.assertEqual(len(audit["tiers"]), len(report[ladder["games"][game]["rows_key"]])
                         + len(report.get("internal_rows", [])))
        self.assertEqual(sum(t["k"] for t in audit["tiers"]), audit["k"])
        self.assertEqual(sum(t["N"] for t in audit["tiers"]), audit["N"])
        self.assertGreater(audit["N"], 0)
        self.assertLessEqual(audit["N"], 64 * (1 + 2 * len(opponents)))
        label = "checkpoint" if opponents else "Tengen"
        self.assertEqual(verdict["reason"], f"sampled {label} moves: N={audit['N']}, k={audit['k']}")
        if opponents:
            self.assertEqual(
                [(r["opponent_milestone"], r["side"]) for r in audit["move_groups"]],
                [(None, "current")] + [(opp["milestone"], side) for opp in opponents for side in ("current", "opponent")],
            )
            self.assertTrue(all(r["N"] > 0 for r in audit["move_groups"]))
        if game == "xiangqi" and not opponents:
            self.assertEqual(audit["N"], 64)
            torch.manual_seed(32)
            other = _build_gumbel_model_and_eval(setup.game, setup.cfg, CPU)[0].eval()
            def verify_other():
                return verify_report(path, game, _run_meta(game, arm)["id"], 8, ladder, other, CPU)
            observed = verify_other()
            self.assertEqual(observed["outcome"], "accepted")
            self.assertIsNone(observed["log_e"])
            self.assertNotIn("k=0", observed["reason"])
            ladder["eval_move_thresholds"][game] = dict(p0=0.05, p1=0.4)
            try:
                clean = verify()
                self.assertEqual(clean["outcome"], "accepted", clean)
                self.assertLess(clean["log_e"], math.log(50))
                flagged = verify_other()
                self.assertEqual(flagged["reason_code"], "numeric", flagged)
                self.assertGreaterEqual(flagged["log_e"], math.log(50))
            finally:
                del ladder["eval_move_thresholds"][game]
        for scope, key, value in [
            ("game","result","invalid"), ("game","moves",[]), ("game","opening_id",99),
            ("game","tengen_color","other"), ("top","wins",999), ("sample","moves",[]),
            ("row","score",99.0),
        ]:
            altered = json.loads(json.dumps(report))
            target = {"game": altered["games"][0], "top": altered, "sample": altered["sample_games"][0],
                      "row": altered[ladder["games"][game]["rows_key"]][0]}[scope]
            target[key] = value
            path.write_text(json.dumps(altered))
            self.assertEqual(verify()["reason_code"], "violation", (scope,key))
        path.write_text(json.dumps(report))
        return report

    def _check(self, res: dict, rows_key: str, n_tiers: int, pairs: int) -> list[dict]:
        rows = res[rows_key]
        self.assertEqual(len(rows), n_tiers)
        for row in rows:
            self.assertEqual(row["games"], 2 * pairs)
            self.assertEqual(row["wins"] + row["draws"] + row["losses"], row["games"])
            self.assertAlmostEqual(row["score"], (row["wins"] + 0.5 * row["draws"]) / row["games"])
            self.assertEqual(row["our_evals"], 4)
            self.assertNotIn("per_game", row)
        self.assertEqual(res["games_played"], 2 * pairs * n_tiers)
        self.assertIsNone(res["elo_estimate"])
        samples = res["sample_games"]
        self.assertEqual(len(samples), min(n_tiers, 6))
        self.assertEqual(len({s["game_id"] for s in samples}), len(samples))
        self.assertEqual({s["tengen_color"] for s in samples}, {"black", "white"})
        for s in samples:
            self.assertEqual(
                set(s), {"game_id", "opponent", "rule", "result", "tengen_color", "moves", "moves_uci"}
            )
            self.assertEqual(len(s["moves"]), len(s["moves_uci"]))
            self.assertTrue(all(type(m) is int and 0 <= m < 65536 for m in s["moves"]))
        return samples

    def _assert_replays(self, sample: dict, game, state) -> None:
        """Replaying `moves` from the opening position must end the game with the reported result."""
        for a in sample["moves"]:
            self.assertIsNone(game.terminal_value(state))
            self.assertIn(a, game.legal_actions(state))
            state = game.step(state, a)
        tv = game.terminal_value(state)
        self.assertIsNotNone(tv)
        to_move_is_black = len(sample["moves"]) % 2 == 0
        ours = tv if to_move_is_black == (sample["tengen_color"] == "black") else -tv
        self.assertEqual(sample["result"], "win" if ours > 0 else ("loss" if ours < 0 else "draw"))

    def test_move_calibration_requires_separated_controls(self):
        from scripts.calibrate_eval_moves import rates
        from scripts.hub_verify_eval import LOG_REJECT, move_log_e

        traces = {
            "cpu/full/1": {"moves": [0] * 128},
            "gpu/full/16": {"moves": [0] * 128},
            "cpu/previous/1": {"moves": [0] * 64 + [1] * 64},
            "cpu/half/1": {"moves": [0] * 128},
            "control/random/1": {"moves": [1] * 128},
        }
        result = rates(traces)
        self.assertEqual(result["conclusion"], "不可分")
        self.assertEqual(result["p1"], 0)
        self.assertAlmostEqual(result["worst_normal_upper95"], 1 - 0.05 ** (1 / 128))
        self.assertEqual(result["simulated_1000_reports"]["half"]["rejected"], 0)
        traces["cpu/half/1"] = {"moves": [1] * 64 + [0] * 64}
        separated = rates(traces)
        self.assertEqual(separated["conclusion"], "可分")
        self.assertEqual(separated["p0"], 0.05)
        self.assertEqual(separated["p1"], 0.5)
        self.assertEqual(separated["simulated_1000_reports"]["normal"]["rejected"], 0)
        self.assertEqual(separated["simulated_1000_reports"]["random"]["rejected"], 1000)
        evidence = [move_log_e(64, k, 0.05, 0.5) for k in range(65)]
        cutoff = next(k for k, log_e in enumerate(evidence) if log_e >= LOG_REJECT)
        self.assertEqual(cutoff, 16)
        self.assertLess(evidence[cutoff - 1], LOG_REJECT)
        with self.assertRaises(ValueError):
            move_log_e(64, 16, 0.1, 0.2)

    def test_gomoku_rapfi_rows_and_samples(self) -> None:
        self._fake_engine("rapfi", FAKE_RAPFI)
        ladder = ladder_mod.load_ladder()
        ladder["games"]["gomoku15_multirule"].update(pairs=1, our_evals=4)
        tiny = {"GM15_b3c320": _tiny_spec(gm_scale.SPECS["GM15_b3c320"])}
        with mock.patch.dict(gm_scale.SPECS, tiny):
            res = self._evaluate("gomoku15_multirule", "GM15_b3c320", ladder)
        samples = self._check(res, "rapfi_rows", 9, 1)
        self.assertEqual(
            {(r["rule_name"], r["rapfi_max_node"]) for r in res["rapfi_rows"]},
            {(r, n) for r in ("freestyle", "standard", "renju") for n in (64, 256, 1024)},
        )
        self.assertEqual({s["rule"] for s in samples}, {"freestyle", "standard", "renju"})
        game = GAMES["gomoku15_multirule"]
        for s in samples:
            self._assert_replays(s, game, game.initial_state(("freestyle", "standard", "renju").index(s["rule"])))

    def test_xiangqi_pikafish_rows_and_samples(self) -> None:
        self._fake_engine("pikafish", FAKE_PIKAFISH)
        ladder = ladder_mod.load_ladder()
        ladder["games"]["xiangqi"].update(pairs=1, our_evals=4, early_stop=False)
        with mock.patch.dict(xq_scale.XQ_SPECS, {"XQ_b3c320": _tiny_spec(xq_scale.XQ_SPECS["XQ_b3c320"])}):
            res = self._evaluate("xiangqi", "XQ_b3c320", ladder)
        samples = self._check(res, "pikafish_rows", 4, 1)
        self.assertEqual([r["pikafish_nodes"] for r in res["pikafish_rows"]], [10, 100, 500, 2000])
        game = XiangqiGame(max_moves=0)
        for s in samples:
            self._assert_replays(s, game, game.initial_state())
            st = game.initial_state()
            for a, uci in zip(s["moves"], s["moves_uci"]):
                self.assertEqual(game.action_to_uci(st, a), uci)
                st = game.step(st, a)

    def test_go9_katago_rows_and_samples(self) -> None:
        self._fake_engine("katago", FAKE_KATAGO)
        ladder = ladder_mod.load_ladder()
        ladder["games"]["go9"].update(pairs=1, our_evals=4)
        nets = self.root / "nets"
        nets.mkdir()
        os.environ[ladder_mod.KATAGO_NETS_ENV] = str(nets)
        with self.assertRaisesRegex(ladder_mod.ExternalEngineMissingError, "not found"):
            self._evaluate("go9", "mini", ladder)
        for name in ladder["katago_nets"]:
            (nets / name).write_text(name)
        with self.assertRaisesRegex(ladder_mod.ExternalEngineMissingError, "SHA-256"):
            self._evaluate("go9", "mini", ladder)
        ladder["katago_nets"] = {name: compute_file_sha256(nets / name) for name in ladder["katago_nets"]}
        opponent = self._checkpoint("go9", "mini", 10, "opp.pt")
        res = self._evaluate("go9", "mini", ladder, opponents=[
            dict(milestone=7, sha256=compute_file_sha256(opponent), checkpoint_path=str(opponent))
        ])
        samples = self._check(res, "katago_rows", 4, 1)
        for row in res["katago_rows"]:
            self.assertRegex(row["opponent_label"], "(?i)katago")  # the Hub classifies external anchors by this name
        self.assertEqual([r["opponent_visits"] for r in res["katago_rows"]], [1, 16, 1, 16])
        game = Go9Game(max_moves=200)
        for s in samples:
            self.assertEqual(s["rule"], "tromp_taylor")
            self._assert_replays(s, game, game.initial_state())
        self.assertEqual(res["internal_rows"][0]["opponent_milestone"], 7)
        self.assertEqual(res["internal_rows"][0]["opponent_evals"], 4)
        self.assertEqual([g["tier"] for g in res["games"][-2:]], [4, 4])

    def test_internal_xiangqi_replay(self):
        from scripts.calibrate_eval_moves import sample_positions

        name, arm = "xiangqi", "XQ_b3c320"
        self._fake_engine("pikafish", FAKE_PIKAFISH)
        ladder = ladder_mod.load_ladder()
        spec = ladder["games"][name]
        spec.update(pairs=1, our_evals=4, tiers=spec["tiers"][:1])
        with (
            mock.patch.dict(xq_scale.XQ_SPECS, {arm: _tiny_spec(xq_scale.XQ_SPECS[arm])}),
            mock.patch.object(hub, "load_ladder", return_value=ladder),
        ):
            weights = self._checkpoint(name, arm, 10, "opp.pt")
            opponents = [dict(milestone=7, sha256=compute_file_sha256(weights), checkpoint_path=str(weights))]
            report = self._evaluate(name, arm, ladder, opponents=opponents)
            task = self._eval_task(name, arm, self.root / "ms.pt")
            verdict = hub.execute({**task, "kind": "verify_eval", "report_path": task["output_report_path"],
                                   "opponents": opponents})
            self.assertEqual(verdict["outcome"], "accepted", verdict)
        self.assertEqual(report["games_played"], 2)
        self.assertEqual([g["tier"] for g in report["games"]], [0, 0, 1, 1])
        self.assertEqual({g["tengen_color"] for g in report["games"][2:]}, {"black", "white"})
        self.assertGreater(report["internal_rows"][0]["mean_plies"], 0)
        _, positions = sample_positions(report, spec, 64, 17)
        _, external_only = sample_positions({**report, "games": report["games"][:2]}, spec, 64, 17)
        self.assertEqual(positions, external_only)

    def test_verification_accepts_a_report_played_before_the_eval_budget_changed(self):
        name, arm = "xiangqi", "XQ_b3c320"
        ladder = ladder_mod.load_ladder()
        ladder["games"][name].update(pairs=1, our_evals=4)
        with (
            mock.patch.dict(xq_scale.XQ_SPECS, {arm: _tiny_spec(xq_scale.XQ_SPECS[arm])}),
            mock.patch.object(hub, "load_ladder", side_effect=lambda: json.loads(json.dumps(ladder))),
        ):
            weights = self._checkpoint(name, arm, 10, "opp.pt")
            task = self._eval_task(name, arm, self._checkpoint(name, arm, 3, "ms.pt"))
            task["opponents"] = [dict(milestone=7, sha256=compute_file_sha256(weights), checkpoint_path=str(weights), pairs=1)]
            hub.execute(task)
            path = Path(task["output_report_path"])
            report = json.loads(path.read_text())
            self.assertEqual(report["internal_rows"][0]["our_evals"], 4)
            # The run now evaluates at 3 per move; the report played at the old 4 still verifies.
            later = {**task, "kind": "verify_eval", "report_path": str(path), "config_overrides": {"eval_mcts_evals": 3}}
            self.assertEqual(hub.execute(later)["outcome"], "accepted")
            # A budget the run never used is a violation.
            report["internal_rows"][0]["our_evals"] = report["internal_rows"][0]["opponent_evals"] = 5
            path.write_text(json.dumps(report))
            self.assertEqual(hub.execute(later)["outcome"], "rejected")
            # Evaluating under the new budget plays at it.
            hub.execute({**task, "config_overrides": {"eval_mcts_evals": 3}})
            self.assertEqual(json.loads(path.read_text())["internal_rows"][0]["our_evals"], 3)
            self.assertEqual(hub.execute(later)["outcome"], "accepted")

    def test_internal_xiangqi_variable_pairs_without_external_engine(self):
        name, arm = "xiangqi", "XQ_b3c320"
        ladder = ladder_mod.load_ladder()
        ladder["games"][name].update(pairs=1, our_evals=4)
        with (
            mock.patch.dict(xq_scale.XQ_SPECS, {arm: _tiny_spec(xq_scale.XQ_SPECS[arm])}),
            mock.patch.object(hub, "load_ladder", return_value=ladder),
        ):
            opponents = []
            for i, pairs in enumerate((1, 2)):
                weights = self._checkpoint(name, arm, 10 + i, f"opp{i}.pt")
                opponents.append(dict(milestone=7 - i, sha256=compute_file_sha256(weights),
                                      checkpoint_path=str(weights), pairs=pairs))
            task = self._eval_task(name, arm, self._checkpoint(name, arm, 3, "ms.pt"))
            task["opponents"] = opponents
            path = Path(task["output_report_path"])
            with mock.patch.object(hub, "check_device", wraps=hub.check_device) as checked:
                hub.execute(task)
                self.assertEqual(checked.call_count, 3)
                self.assertTrue(all(call.args[0] for call in checked.call_args_list))
            report = json.loads(path.read_text())
            self.assertEqual(report["ladder_version"], ladder["version"])
            self.assertEqual(report["pikafish_rows"], [])
            self.assertIsNone(report["engine"])
            self.assertIsNone(report["win_rate"])
            self.assertEqual([report[k] for k in ("games_played", "wins", "draws", "losses")], [0] * 4)
            self.assertEqual([r["pairs"] for r in report["internal_rows"]], [1, 2])
            self.assertEqual([(g["tier"], g["opening_id"]) for g in report["games"]],
                             [(0, 0)] * 2 + [(1, 0)] * 2 + [(1, 1)] * 2)
            self.assertEqual([g["opponent"] for g in report["sample_games"]], ["Checkpoint r7", "Checkpoint r6"])
            verify = {**task, "kind": "verify_eval", "report_path": str(path)}
            models, batches = [], []
            load_opponent = hub._load_opponent_model
            select_batch = ladder_mod.GumbelSearchAgent.select_actions_batch

            def load(setup, opponent, device):
                self.assertTrue(all(ref() is None for ref in models))
                model = load_opponent(setup, opponent, device)
                models.append(weakref.ref(model))
                return model

            def search(agent, states, *, max_batch):
                batches.append((weakref.ref(agent.model), len(states), max_batch))
                return select_batch(agent, states, max_batch=max_batch)

            with (
                mock.patch.object(hub, "_load_opponent_model", new=load),
                mock.patch.object(ladder_mod.GumbelSearchAgent, "select_actions_batch", new=search),
                mock.patch.object(ladder_mod.GumbelSearchAgent, "select_action", side_effect=AssertionError("single search")),
                redirect_stdout(io.StringIO()) as log,
            ):
                self.assertEqual(hub.execute(verify)["outcome"], "accepted")
            audit = json.loads(log.getvalue().split("[verified_eval_scores] ")[-1])
            counts = [sum(g["N"] for g in audit["move_groups"] if g["side"] == "current")]
            counts.extend(g["N"] for g in audit["move_groups"] if g["side"] == "opponent")
            self.assertEqual([(n, size) for _, n, size in batches],
                             [(n, ladder_mod.INTERNAL_BATCH_SIZE) for n in counts])
            self.assertEqual([ref for ref, _, _ in batches[1:]], models)
            self.assertTrue(all(ref() is None for ref in models))

            for defect in ("pairs", "fingerprint", "missing opponent", "missing game"):
                with self.subTest(defect=defect):
                    changed = json.loads(json.dumps(report))
                    if defect == "pairs":
                        changed["internal_rows"][1]["pairs"] = 1
                    elif defect == "fingerprint":
                        changed["internal_rows"][1]["opponent_sha256"] = opponents[0]["sha256"]
                    elif defect == "missing opponent":
                        del changed["internal_rows"][1]
                        del changed["games"][2:]
                    else:
                        changed["games"].pop()
                    path.write_text(json.dumps(changed))
                    self.assertEqual(hub.execute(verify)["reason_code"], "violation")

    def test_internal_gomoku_replay_order_fingerprints_and_opponent_moves(self):
        from scripts.hub_verify_eval import verify_report

        name, arm = "gomoku15_multirule", "GM15_b3c320"
        self._fake_engine("rapfi", FAKE_RAPFI)
        ladder = ladder_mod.load_ladder()
        spec = ladder["games"][name]
        spec.update(pairs=2, our_evals=4, tiers=spec["tiers"][:1])
        tiny = {arm: _tiny_spec(gm_scale.SPECS[arm])}
        with mock.patch.dict(gm_scale.SPECS, tiny), mock.patch.object(hub, "load_ladder", return_value=ladder):
            opponents = []
            for i in range(2):
                weights = self._checkpoint(name, arm, 10 + i, f"opp{i}.pt")
                opponents.append(dict(milestone=7 - i, sha256=compute_file_sha256(weights),
                                      checkpoint_path=str(weights), pairs=2 + i))
            report = self._evaluate(name, arm, ladder, opponents=opponents)
            self.assertEqual(
                [(r["opponent_milestone"], r["rule_name"]) for r in report["internal_rows"]],
                [(i, rule) for i in (7, 6) for rule in ("freestyle", "standard", "renju")],
            )
            self.assertEqual(report["games_played"], 4)
            self.assertEqual([r["pairs"] for r in report["internal_rows"]], [2] * 3 + [3] * 3)
            self.assertEqual([g["tier"] for g in report["games"]], [i for i in range(7) for _ in range(4 if i < 4 else 6)])
            self.assertEqual([g["opponent"] for g in report["games"][4:]], ["Checkpoint r7"] * 12 + ["Checkpoint r6"] * 18)
            self.assertEqual([g["rule"] for g in report["sample_games"]], ["freestyle", "standard"])

            setup = hub.resolve_run_setup(_run_meta(name, arm), {}, CPU)
            ckpt = self.root / "ms.pt"
            model = hub._load_eval_model(setup, ckpt, CPU)
            models = [hub._load_opponent_model(setup, opp, CPU) for opp in opponents]
            task = self._eval_task(name, arm, ckpt)
            path = Path(task["output_report_path"])

            def verify():
                return verify_report(
                    path, name, task["run"]["id"], 8, ladder, model, CPU,
                    opponents=opponents, load_opponent=lambda opp: models[opponents.index(opp)],
                )

            for key, index, field, value in (
                ("internal_rows", 0, "opponent_sha256", "f" * 64),
                ("internal_rows", 0, "score", -1.0),
                ("games", 4, "result", "loss" if report["games"][4]["result"] == "win" else "win"),
                ("games", 5, "opponent", "Checkpoint r6"),
            ):
                with self.subTest(field=field):
                    changed = json.loads(json.dumps(report))
                    changed[key][index][field] = value
                    path.write_text(json.dumps(changed))
                    self.assertEqual(verify()["reason_code"], "violation")
            changed = json.loads(json.dumps(report))
            del changed["internal_rows"][-1]
            del changed["games"][-6:]
            path.write_text(json.dumps(changed))
            self.assertEqual(verify()["reason_code"], "violation")

            # Keep the leased fingerprint and play a different legal move for just one opponent.
            select_batch = ladder_mod.GumbelSearchAgent.select_actions_batch

            def choose(agent, states, *, max_batch):
                actions = select_batch(agent, states, max_batch=max_batch)
                if agent.model is models[0]:
                    return [
                        next((a for a in agent.game.legal_actions(state) if a != action), action)
                        for state, action in zip(states, actions)
                    ]
                return actions

            task["opponents"] = opponents
            with (
                mock.patch.object(hub, "_load_opponent_model", side_effect=[*models, *models]),
                mock.patch.object(ladder_mod.GumbelSearchAgent, "select_actions_batch", new=choose),
            ):
                hub._handle_eval(task, CPU)
            ladder["eval_move_thresholds"][name] = dict(p0=0.01, p1=0.25)
            with redirect_stdout(io.StringIO()) as log:
                verdict = verify()
            audit = json.loads(log.getvalue().split("[verified_eval_scores] ")[-1])
            values = {(r["opponent_milestone"], r["side"]): r["k"] for r in audit["move_groups"]}
            self.assertEqual(values[(7, "current")], 0, audit)
            self.assertEqual(values[(6, "opponent")], 0, audit)
            self.assertGreater(values[(7, "opponent")], 0, audit)
            self.assertEqual(verdict["reason_code"], "numeric", verdict)

    def test_gomoku_internal_samples_rotate_all_three_rules(self):
        games = [
            dict(game_id=f"{opponent}_{rule}_{i}", opponent=f"Checkpoint r{opponent}", rule=rule,
                 result="draw", tengen_color="black", moves=[], moves_uci=[])
            for opponent in range(10, 0, -1)
            for rule in ("freestyle", "standard", "renju")
            for i in range(2)
        ]
        samples = ladder_mod.sample_internal_games("gomoku15_multirule", games)
        self.assertEqual([s["opponent"] for s in samples], [f"Checkpoint r{i}" for i in range(10, 4, -1)])
        self.assertEqual([s["rule"] for s in samples], ["freestyle", "standard", "renju"] * 2)

    def test_early_stop_and_empty_opponents(self):
        import scripts.hub_verify_eval as verify_mod

        name, arm = "gomoku15_multirule", "GM15_b3c320"
        game = GAMES[name]
        initial = game.initial_state(0)
        ladder = ladder_mod.load_ladder()
        spec = ladder["games"][name]
        spec.update(pairs=1, our_evals=4, tiers=[spec["tiers"][0], spec["tiers"][3]])
        self._fake_engine("rapfi", FAKE_RAPFI)

        def play_losing_tier(_model, _device, _engine, tier, _spec):
            games = []
            for i in range(2):
                ours, theirs = [0, 2, 4, 6, 8], [15, 16, 17, 18, 19]
                black, white = (ours, theirs) if i == 0 else (theirs, ours)
                moves = [m for pair in zip(black, white) for m in pair][:10 - i]
                games.append(dict(
                    our_res=-1, our_is_black=i == 0, moves=moves, rule="freestyle",
                    moves_uci=[ladder_mod.move_coordinate(game, initial, m) for m in moves],
                    opponent=f"Rapfi (nodes={tier['rapfi_max_node']})",
                ))
            paired = paired_stats_full([0.0])
            row = dict(
                rule_name="freestyle", rapfi_max_node=tier["rapfi_max_node"], rule=0, pairs=1,
                games=2, wins=0, draws=0, losses=2, score=0.0, elo_diff=-400.0, avg_plies=9.5,
                distinct_games=2, opening_scores=[0.0], **{k: paired[k] for k in ladder_mod.PAIRED_FIELDS},
            )
            return row, games, 0

        with (
            mock.patch.dict(gm_scale.SPECS, {arm: _tiny_spec(gm_scale.SPECS[arm])}),
            mock.patch.object(hub, "load_ladder", return_value=ladder),
            mock.patch.dict(ladder_mod._PLAY_TIER, {"rapfi": play_losing_tier}),
            mock.patch.object(verify_mod, "opening_setup", return_value=(game, initial, [[]])),
        ):
            setup = hub.resolve_run_setup(_run_meta(name, arm), {}, CPU)
            ckpt = self._checkpoint(name, arm, 3, "ms.pt")
            model = hub._load_eval_model(setup, ckpt, CPU)
            task = self._eval_task(name, arm, ckpt)
            path = Path(task["output_report_path"])

            def play(stop):
                spec["early_stop"] = stop
                hub._handle_eval(task, CPU)
                return json.loads(path.read_text())

            def verify(report, stop, **kwargs):
                spec["early_stop"] = stop
                path.write_text(json.dumps(report))
                verdict = verify_mod.verify_report(path, name, task["run"]["id"], 8, ladder, model, CPU, **kwargs)
                return {k: v for k, v in verdict.items() if k != "wall_sec"}

            stopped = play(True)
            full = play(False)
            task["opponents"] = []
            self.assertEqual(play(False), full)
            self.assertNotIn("internal_rows", full)
            self.assertEqual(stopped["games_played"], 2)
            self.assertEqual(full["games_played"], 4)
            self.assertEqual(verify(stopped, True)["outcome"], "accepted")
            self.assertEqual(verify(full, False)["outcome"], "accepted")
            self.assertEqual(verify(full, False), verify(full, False, opponents=[]))
            self.assertIn("without early stop", verify(stopped, False)["reason"])
            self.assertIn("after early stop", verify(full, True)["reason"])
            self.assertTrue(ladder_mod.stops_ladder({"early_stop": True}, 0.05))
            self.assertFalse(ladder_mod.stops_ladder({"early_stop": True}, 0.05001))

    def test_missing_engine_fails_instead_of_playing_the_untrained_network(self) -> None:
        not_exec = self.root / "plain"
        not_exec.write_text("x")
        for game, arm, env in (
            ("gomoku15_multirule", "GM15_b3c320", "TENGEN_RAPFI_BIN"),
            ("xiangqi", "XQ_b3c320", "TENGEN_PIKAFISH_BIN"),
            ("go9", "mini", "TENGEN_KATAGO_BIN"),
        ):
            for value in ("", str(self.root / "absent"), str(not_exec)):
                with self.subTest(game=game, value=value), mock.patch.dict(os.environ, {env: value}):
                    with mock.patch.object(hub, "_eval_vs_untrained") as smoke:
                        with self.assertRaisesRegex(ladder_mod.ExternalEngineMissingError, env):
                            hub._handle_eval(self._eval_task(game, arm, self.root / "unused.pt"), CPU)
                    smoke.assert_not_called()
        self.assertFalse((self.root / "out" / "report.json").exists())

    def test_katago_gpu_follows_the_worker_visible_devices(self) -> None:
        cuda1 = torch.device("cuda:1")
        with mock.patch.dict(os.environ, {"CUDA_VISIBLE_DEVICES": "3,GPU-abc"}):
            self.assertEqual(ladder_mod._physical_gpu(cuda1), "GPU-abc")
            self.assertEqual(ladder_mod._physical_gpu(CPU), "3")
        with mock.patch.dict(os.environ):
            os.environ.pop("CUDA_VISIBLE_DEVICES", None)
            self.assertEqual(ladder_mod._physical_gpu(cuda1), 1)

    def test_published_ladder_table_is_rateable(self) -> None:
        ladder = ladder_mod.load_ladder()
        self.assertEqual(set(ladder["games"]), {"gomoku15_multirule", "xiangqi", "go9"})
        for name, spec in ladder["games"].items():
            self.assertGreaterEqual(2 * spec["pairs"], 30, name)
            self.assertLessEqual(spec["pairs"], 50, name)  # size of every frozen opening suite
            self.assertIn(spec["engine"], ladder_mod.ENGINE_ENV)
            self.assertLessEqual(sum(t["sample"] for t in spec["tiers"]), ladder_mod.MAX_SAMPLE_GAMES)
            self.assertEqual(len({json.dumps(t, sort_keys=True) for t in spec["tiers"]}), len(spec["tiers"]))
        self.assertEqual({t["net"] for t in ladder["games"]["go9"]["tiers"]}, set(ladder["katago_nets"]))
        game = Go9Game(max_moves=200)
        openings = json.loads((REPO / "data" / "go9_eval_50.json").read_text())["openings"]
        self.assertEqual(len({tuple(o["moves"]) for o in openings}), 50)
        for o in openings:
            st = game.initial_state()
            for m in o["moves"]:
                self.assertIn(m, game.legal_actions(st))
                st = game.step(st, m)

    def test_eval_and_verify_propagate_max_considered_actions(self) -> None:
        from scripts.hub_verify_eval import verify_report

        game, arm = "xiangqi", "XQ_b3c320"
        ckpt = self._checkpoint(game, arm, 3, "ms_k8.pt")
        opp_ckpt = self._checkpoint(game, arm, 4, "opp_k8.pt")
        opponents = [{"milestone": 4, "sha256": "a" * 64, "checkpoint_path": str(opp_ckpt), "pairs": 1}]
        base_ladder = ladder_mod.load_ladder()
        base_ladder["games"][game]["our_evals"] = 4
        base_ladder["games"][game]["pairs"] = 1
        base_ladder["games"][game]["skip_external_with_internal_pairs"] = True

        task = self._eval_task(game, arm, ckpt)
        task["config_overrides"] = {"eval_mcts_evals": 4, "max_considered_actions": 8}
        task["opponents"] = opponents

        seen_k: list[int] = []
        orig_agent = ladder_mod.GumbelSearchAgent

        def spy_agent(*args, **kwargs):
            seen_k.append(int(kwargs.get("max_considered_actions", 16)))
            return orig_agent(*args, **kwargs)

        with mock.patch.object(hub, "load_ladder", return_value=json.loads(json.dumps(base_ladder))):
            with mock.patch.object(ladder_mod, "GumbelSearchAgent", side_effect=spy_agent):
                hub._handle_eval(task, CPU)

        self.assertEqual(seen_k, [8, 8])
        path = self.root / "out" / "report.json"
        report = json.loads(path.read_text())
        self.assertEqual(report["max_considered_actions"], 8)

        setup = hub.resolve_run_setup(task["run"], task["config_overrides"], CPU)
        model = hub._load_eval_model(setup, ckpt, CPU)
        with mock.patch.object(hub, "load_ladder", side_effect=lambda: json.loads(json.dumps(base_ladder))):
            ladder_k8 = hub.run_ladder(task["config_overrides"])
            ladder_default = hub.run_ladder({"eval_mcts_evals": 4})

        verify_k: list[int] = []
        import scripts.hub_verify_eval as verify_mod

        def spy_verify_agent(*args, **kwargs):
            verify_k.append(int(kwargs.get("max_considered_actions", 16)))
            return orig_agent(*args, **kwargs)

        with mock.patch.object(verify_mod, "GumbelSearchAgent", side_effect=spy_verify_agent):
            verdict = verify_report(
                path, game, task["run"]["id"], 8, ladder_k8, model, CPU,
                opponents=opponents, load_opponent=lambda opp: hub._load_opponent_model(setup, opp, CPU),
            )
        self.assertEqual(verdict["outcome"], "accepted", verdict)
        self.assertTrue(verify_k and all(k == 8 for k in verify_k), verify_k)

        # Reject invalid or mismatched max_considered_actions (including redundant 16 or out-of-policy K=2).
        for bad_k in (2, 16, "8", True):
            altered = json.loads(json.dumps(report))
            altered["max_considered_actions"] = bad_k
            path.write_text(json.dumps(altered))
            bad_verdict = verify_report(
                path, game, task["run"]["id"], 8, ladder_k8, model, CPU,
                opponents=opponents, load_opponent=lambda opp: hub._load_opponent_model(setup, opp, CPU),
            )
            self.assertEqual(bad_verdict["reason_code"], "violation", bad_k)

        # Report with K=8 must be rejected when run's ladder only allows default 16.
        path.write_text(json.dumps(report))
        mismatch_verdict = verify_report(
            path, game, task["run"]["id"], 8, ladder_default, model, CPU,
            opponents=opponents, load_opponent=lambda opp: hub._load_opponent_model(setup, opp, CPU),
        )
        self.assertEqual(mismatch_verdict["reason_code"], "violation")

        # Legacy report omitting max_considered_actions is accepted under K=8 override and verified with K=16.
        legacy = json.loads(json.dumps(report))
        legacy.pop("max_considered_actions")
        path.write_text(json.dumps(legacy))
        legacy_k: list[int] = []
        with mock.patch.object(
            verify_mod, "GumbelSearchAgent",
            side_effect=lambda *a, **kw: (legacy_k.append(int(kw.get("max_considered_actions", 16))), orig_agent(*a, **kw))[1],
        ):
            legacy_verdict = verify_report(
                path, game, task["run"]["id"], 8, ladder_k8, model, CPU,
                opponents=opponents, load_opponent=lambda opp: hub._load_opponent_model(setup, opp, CPU),
            )
        self.assertEqual(legacy_verdict["outcome"], "accepted", legacy_verdict)
        self.assertTrue(legacy_k and all(k == 16 for k in legacy_k), legacy_k)


if __name__ == "__main__":
    unittest.main()
