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
from minimax_flow.idea30_kit import compute_file_sha256
from minimax_flow.pb_bvw import CONTINUAL_DEFAULT_ROUNDS, _build_gumbel_model_and_eval
from minimax_flow.xiangqi import XiangqiGame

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
        "current_round": 0, "target_rounds": 0, "evals_per_round": 32000, "evals_per_shard": 16000,
        "shards_per_round": 2, "milestone_interval": 8, "max_model_lag_rounds": 32, "max_pending_shards": 12,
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
        "actor_state_dir": None, "config_overrides": {}, **kw,
    }  # fmt: skip


class HubContinualConfigTests(unittest.TestCase):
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
                for key in ("seed", "rounds", "evals_per_round", "train_steps_per_round", "arm_name"):
                    self.assertEqual(kw_h[key], kw_s[key], key)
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

    def test_train_steps_keep_samples_per_evaluation_and_overrides_are_strict(self) -> None:
        self.assertEqual(hub.resolve_run_setup(_run_meta("xiangqi", "XQ_b3c320"), {}, CPU).train_steps, 128)
        half = _run_meta("xiangqi", "XQ_b3c320", evals_per_round=16000)
        self.assertEqual(hub.resolve_run_setup(half, {}, CPU).train_steps, 64)
        s = hub.resolve_run_setup(half, {"train_steps_per_round": 9, "n_parallel_sp": 12, "compile_eval": "off"}, CPU)
        self.assertEqual((s.train_steps, s.cfg.n_parallel_sp, s.cfg.compile_eval), (9, 12, False))
        for bad in ("external_restart_prob", "train_openings_file", "use_scale_eval", "rapfi_bin", "tau_play", "n_paralel_sp"):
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

    def test_unfinished_games_continue_across_leases_and_seeds_differ(self) -> None:
        run = _run_meta("othello8", "mini")
        ov = {"n_parallel_sp": 16, "n_evals_full": 8}
        setup = hub.resolve_run_setup(run, ov, CPU)
        torch.manual_seed(0)
        model = self.root / "m.pt"
        torch.save(_build_gumbel_model_and_eval(setup.game, setup.cfg, CPU)[0].state_dict(), model)

        def play(lease: str, state_dir: Path | None, **kw) -> tuple[dict, dict]:
            t = _selfplay_task(self.root, run, model, lease, target_evals=480, config_overrides=ov,
                               actor_state_dir=str(state_dir) if state_dir else None, **kw)  # fmt: skip
            return hub._handle_selfplay(t, CPU), self._shard(t["output_shard_path"])

        # 480 evaluations over 16 slots never reach the end of an Othello game, so a stateless actor produces nothing.
        for i in range(4):
            res, _ = play(f"stateless{i}", None)
            self.assertEqual((res["games_count"], res["rows_count"]), (0, 0))

        state = self.root / "games"
        results = [play(f"kept{i}", state) for i in range(8)]
        self.assertGreater(sum(r["games_count"] for r, _ in results), 0)
        self.assertGreater(sum(r["rows_count"] for r, _ in results), 0)
        for r, sh in results:
            self.assertTrue(sh["meta"]["continual"])
            self.assertEqual(sh["meta"]["tau_play"], 0.25)
            sig = json.loads(r["signature_json"])
            self.assertEqual((sig["continual"], sig["n_evals_full"]), (True, 8))

        # A second concurrent actor of the same run must not touch the first one's games.
        with hub._claim_unfinished_games(str(state)) as a, hub._claim_unfinished_games(str(state)) as b:
            self.assertNotEqual(a, b)

        # Games older than the shard freshness limit are dropped instead of being labelled with fresh weights.
        worker = hub.SelfPlayActorWorker(setup.game, setup.cfg, spool_dir=self.root / "sp", device=CPU)
        games_fp = state / "actor_0.games"
        self.assertTrue(worker.load_unfinished_games(games_fp, current_round=33, max_model_lag_rounds=32))
        self.assertFalse(worker.load_unfinished_games(games_fp, current_round=34, max_model_lag_rounds=32))
        replacement = hub.SelfPlayActorWorker(setup.game,setup.cfg,spool_dir=self.root/"new_epoch",device=CPU,epoch=1)
        self.assertFalse(replacement.load_unfinished_games(games_fp,current_round=1,max_model_lag_rounds=32))
        self.assertEqual(replacement.sp_slots,[])
        self.assertEqual(len(replacement.rgsc_pool),0)

        seeds = {hub._task_seed(_selfplay_task(self.root, run, model, f"l{i}")) for i in range(4)}
        self.assertEqual(len(seeds), 4)

    def test_open_ended_learning_reports_real_per_round_numbers(self) -> None:
        run = _run_meta("othello4", "mini", evals_per_round=320, evals_per_shard=170)
        ov = {"n_parallel_sp": 4, "n_evals_full": 8, "train_steps_per_round": 3}
        resume = model = None
        shards: list[dict] = []
        total_rows = 0
        timed_learn = timed_verify = 0.0
        # Every shard overshoots its target a little, so cumulative evaluations run ahead of round * evals_per_round.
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
                verified = sum(completed_evals(s["path"], GAMES["othello4"]) for s in shards)
                self.assertEqual(sum(v["evals_verified"] for v in out["shard_verdicts"]),verified)
                last = torch.load(d/"resume.pt",weights_only=False)["history"][-1]
                self.assertEqual(out["evals_added"],verified + last["local_sp_evals"])
                self.assertEqual(last["ingested_evals"],verified)
                self.assertGreaterEqual(out["rows_added"], sum(s["rows"] for s in shards))
            self.assertGreater(out["flops_added"], 0.0)
            self.assertLess(out["flops_added"], 1e12)  # one tiny round, not the running total
            if r == 6:
                self.assertGreater(out["loss_policy"], 0.0)
                self.assertGreater(out["loss_value"], 0.0)
                self.assertNotAlmostEqual(out["loss_policy"], 0.7 * out["loss_total"], places=6)
                # total = policy + 0.35 * value + within-tree policy term (>= 0)
                self.assertGreaterEqual(out["loss_total"], out["loss_policy"] + 0.35 * out["loss_value"] - 1e-4)
            ms = torch.load(d / "actor.pt", weights_only=True)
            self.assertTrue(all(t.dtype == torch.bfloat16 for t in ms.values() if t.is_floating_point()))
            resume, model = str(d / "resume.pt"), d / "actor.pt"
            shards = []
            for i in range(2):
                t = _selfplay_task(d, run, model, f"s{i}", model_round=r, target_evals=170, config_overrides=ov,
                                   actor_state_dir=str(self.root / "games"))  # fmt: skip
                sp = hub._handle_selfplay(t, CPU)
                shards.append({"shard_id": f"r{r}_{i}", "path": t["output_shard_path"], "model_round": r,
                               "rows": sp["rows_count"], "evals_spent": sp["evals_spent"], "model_rounds":sp["model_rounds"], "target_evals":170, "producer_epoch":0})  # fmt: skip
            total_rows += sum(s["rows"] for s in shards)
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

    def _evaluate(self, game: str, arm: str, ladder: dict) -> dict:
        setup = hub.resolve_run_setup(_run_meta(game, arm), {}, CPU)
        torch.manual_seed(3)
        ckpt = self.root / "ms.pt"
        torch.save(_build_gumbel_model_and_eval(setup.game, setup.cfg, CPU)[0].state_dict(), ckpt)
        with mock.patch.object(hub, "load_ladder", return_value=ladder):
            res = hub._handle_eval(self._eval_task(game, arm, ckpt), CPU)
        self.assertEqual(set(res), {"wall_sec", "self_check_sec"})
        from scripts.hub_verify_eval import verify_report
        path = self.root / "out" / "report.json"
        report = json.loads(path.read_text())
        model = hub._load_eval_model(setup, ckpt, CPU)
        def verify():
            return verify_report(path, game, _run_meta(game, arm)["id"], 8, ladder, model, CPU)
        with redirect_stdout(io.StringIO()) as log:
            verdict = verify()
        self.assertEqual(verdict["outcome"], "accepted", verdict)
        self.assertIsNone(verdict["log_e"])
        audit = json.loads(log.getvalue().split("[verified_eval_scores] ")[-1])
        self.assertEqual(len(audit["tiers"]), len(ladder["games"][game]["tiers"]))
        self.assertEqual(sum(t["k"] for t in audit["tiers"]), audit["k"])
        self.assertEqual(sum(t["N"] for t in audit["tiers"]), audit["N"])
        self.assertGreater(audit["N"], 0)
        self.assertLessEqual(audit["N"], 64)
        self.assertEqual(verdict["reason"], f"sampled Tengen moves: N={audit['N']}, k={audit['k']}")
        if game == "xiangqi":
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
        ladder["games"]["xiangqi"].update(pairs=1, our_evals=4)
        with mock.patch.dict(xq_scale.XQ_SPECS, {"XQ_b3c320": _tiny_spec(xq_scale.XQ_SPECS["XQ_b3c320"])}):
            res = self._evaluate("xiangqi", "XQ_b3c320", ladder)
        samples = self._check(res, "pikafish_rows", 3, 1)
        self.assertEqual([r["pikafish_nodes"] for r in res["pikafish_rows"]], [100, 500, 2000])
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
        res = self._evaluate("go9", "mini", ladder)
        samples = self._check(res, "katago_rows", 4, 1)
        for row in res["katago_rows"]:
            self.assertRegex(row["opponent_label"], "(?i)katago")  # the Hub classifies external anchors by this name
        self.assertEqual([r["opponent_visits"] for r in res["katago_rows"]], [1, 16, 1, 16])
        game = Go9Game(max_moves=200)
        for s in samples:
            self.assertEqual(s["rule"], "tromp_taylor")
            self._assert_replays(s, game, game.initial_state())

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


if __name__ == "__main__":
    unittest.main()
