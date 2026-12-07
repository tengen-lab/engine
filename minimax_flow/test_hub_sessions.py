from dataclasses import asdict
import json
import math
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
import torch

from minimax_flow.test_hub_continual_eval import _learn_task, _run_meta, _selfplay_task
from minimax_flow.games import GAMES
from minimax_flow.model import BoardTransformer
from minimax_flow.pb_bvw import (
    PBBVWConfig,
    RootReplayBuffer,
    _PackedBoolMatrix,
    _SparsePolicyMatrix,
    _measure_replay_sample,
)
from scripts import run_hub_task as hub
from minimax_flow.script_runner import run_script


class HubSessions(unittest.TestCase):
    def test_replay_metrics_use_search_and_terminal_targets(self):
        device = torch.device("cpu")
        cfg = PBBVWConfig(value_bins=3, value_loss_weight=2.5)
        for name in ("gomoku15_multirule", "xiangqi"):
            with self.subTest(game=name):
                game = GAMES[name]
                model = BoardTransformer(game, d_model=32, n_heads=4, depth=2, value_bins=3)
                with torch.no_grad():
                    for param in model.parameters():
                        param.zero_()
                    model.v_head.bias[2] = 2.0
                buf = RootReplayBuffer(16, game.n_cells, game.n_actions)
                tokens = np.zeros((3, game.n_cells), dtype=np.uint8)
                masks = np.zeros((3, game.n_actions), dtype=bool)
                masks[:, :2] = True
                policy = np.zeros_like(masks, dtype=np.float32)
                policy[[0, 1], [0, 1]] = 1.0
                buf.add_batch(
                    tokens, masks, policy, np.full(3, -1., dtype=np.float32), tokens,
                    has_pi=np.array([True, True, False]), scores=np.array([-1., 0., 1.]),
                )
                indices = np.arange(3)
                result = _measure_replay_sample(model, cfg, buf, indices, device, None, 1., fresh=True)
                self.assertEqual(result["fresh_positions"], 3)
                self.assertEqual(result["fresh_policy_top1"], 0.5)
                self.assertAlmostEqual(result["fresh_loss_policy"], math.log(2), places=6)
                self.assertAlmostEqual(result["fresh_loss_value"], math.log(2 + math.exp(2)), places=6)
                self.assertAlmostEqual(result["fresh_value_accuracy"], 1 / 3, places=6)
                self.assertTrue(model.training)
                self.assertEqual(
                    _measure_replay_sample(model, cfg, buf, indices, device, None, 1., fresh=False),
                    {"policy_top1": 0.5},
                )
                with torch.no_grad():
                    model.v_head.bias.fill_(float("nan"))
                result = _measure_replay_sample(model, cfg, buf, indices[2:], device, None, 1., fresh=True)
                self.assertEqual(result, {"fresh_positions": 1})

    def test_resident_and_checkpoint_resume_match_bit_for_bit(self):
        run = _run_meta("othello4", "mini", samples_per_round=512)
        run["milestone_interval"] = 2
        opts = {"n_parallel_sp": 2, "n_evals_full": 4, "root_buf_cap": 320}
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)

            fixtures = {}
            def train(resident, report=False):
                executor = hub.HubExecutor()
                token = hub._active.set(executor if resident else None)
                run["sample_credit"] = 0
                ckpt = None
                live = None
                try:
                    for r in range(1, 5):
                        directory = root / f"{resident}-{report}" / str(r)
                        if not resident and r > 1:
                            play = _selfplay_task(root, run, ckpt.parent / "actor.pt", f"sample{r}", model_round=r-1,
                                                  target_evals=1300, config_overrides=opts)
                            res = hub._handle_selfplay(play, torch.device("cpu"))
                            fixtures[r] = dict(shard_id=f"s{r}", path=play["output_shard_path"], model_round=r-1,
                                               producer_epoch=0, target_evals=1300,
                                               **{k:res[k] for k in ("rows_count","model_rounds","evals_spent")})
                        task = _learn_task(
                            directory,
                            run,
                            shards=[fixtures[r]] if r>1 else [],
                            verify_models=[dict(round=r-1,path=str(ckpt.parent/"actor.pt"))] if r>1 else [],
                            from_round=r - 1,
                            target_round=r,
                            resume_path=ckpt if not resident else None,
                            session_id=live if resident else None,
                            upload_resume=not resident or r == 4,
                            config_overrides=opts,
                        )
                        metrics = {}
                        measurement_token = hub._measurements.set(metrics if report else None)
                        try:
                            result = hub._handle_learn(task, torch.device("cpu"))
                        finally:
                            hub._measurements.reset(measurement_token)
                        if report:
                            # Every learner step has its own timer, and no two of them count the same seconds.
                            steps = ("setup", "metrics", "diag", "cleanup")
                            for k in steps:
                                self.assertGreaterEqual(metrics[k], 0., k)
                            accounted = sum(metrics.get(k) or 0. for k in (*steps, "train", "publish", "self_check"))
                            self.assertLessEqual(accounted + sum(metrics["verify"].values()), result["wall_sec"])
                            if r > 1:
                                self.assertGreater(metrics["metrics"], 0.)
                        if report and r == 1:
                            self.assertNotIn("first_wins", metrics)
                            self.assertNotIn("fresh_positions", metrics)
                            self.assertNotIn("policy_top1", metrics)
                        if report and r > 1:
                            self.assertGreater(metrics["games"], 0)
                            self.assertEqual(sum(metrics[k] for k in ("first_wins", "draws", "first_losses")), metrics["games"])
                            self.assertLessEqual(metrics["game_length_p10"], metrics["game_length_p50"])
                            self.assertLessEqual(metrics["game_length_p50"], metrics["game_length_p90"])
                            self.assertEqual(metrics["fresh_positions"], min(result["rows_added"], 512))
                            self.assertGreater(metrics["fresh_loss_policy"], 0.)
                            self.assertGreater(metrics["fresh_loss_value"], 0.)
                            self.assertLessEqual(metrics["fresh_policy_top1"], 1.)
                            if r == 2:
                                self.assertNotIn("policy_top1", metrics)
                            else:
                                self.assertLessEqual(metrics["policy_top1"], 1.)
                        earned = run["sample_credit"] + result["rows_added"] * run["reuse"]
                        run["sample_credit"] = min(run["samples_per_round"], earned - result["samples_trained"])
                        live = result["session_id"]
                        ckpt = directory / "resume.pt"
                        self.assertEqual(ckpt.exists(), task["upload_resume"])
                        torch.rand(16)
                        np.random.uniform(size=16)
                    return torch.load(ckpt, weights_only=False)
                finally:
                    hub._active.reset(token)

            resolve_setup = hub.resolve_run_setup

            def early_swa(*args, **kwargs):
                setup = resolve_setup(*args, **kwargs)
                setup.cfg.swa_start_round = 2
                return setup

            with mock.patch.object(hub, "resolve_run_setup", side_effect=early_swa):
                cold, live, measured = train(False), train(True), train(True, report=True)
            self.assertGreater(live["train_root_rows"],0)
            self.assertGreater(live["swa_count"], 0)
            self.assertGreater(live["history"][-1]["buf_rows_added"], opts["root_buf_cap"])
            self.assertEqual(live["sp_slots"], [])
            self.assertNotIn("rgsc_pool", live)

            def same(a, b):
                if torch.is_tensor(a):
                    self.assertEqual((a.dtype, a.shape), (b.dtype, b.shape))
                    self.assertTrue(torch.equal(a.reshape(-1).contiguous().view(torch.uint8),
                                                b.reshape(-1).contiguous().view(torch.uint8)))
                elif isinstance(a, np.ndarray):
                    np.testing.assert_array_equal(a, b)
                elif isinstance(a, dict):
                    self.assertEqual(a.keys(), b.keys())
                    for k in a:
                        same(a[k], b[k])
                elif isinstance(a, (list, tuple)):
                    self.assertEqual(len(a), len(b))
                    for x, y in zip(a, b):
                        same(x, y)
                else:
                    self.assertEqual(a, b)

            for field in (
                "model",
                "optimizer",
                "scaler",
                "swa_count",
                "swa_params",
                "buf",
                "sp_slots",
                "torch_rng_state",
                "np_global_rng_state",
                "gen_rng_state",
                "diag_rng_state",
                "loop_depth_rng_state",
                "n_trajs",
                "cum_evals",
                "train_rows",
                "latest_loss",
            ):
                same(cold[field], live[field])
                same(live[field], measured[field])
            self.assertEqual(live.keys(), measured.keys())
            for field in ("first_wins", "fresh_positions", "policy_top1"):
                self.assertNotIn(field, measured["history"][-1])

    def test_lookahead_round_takes_sample_credit_from_the_resident_session(self):
        import io

        run = _run_meta("othello4", "mini", samples_per_round=512)
        opts = {"n_parallel_sp": 2, "n_evals_full": 4, "root_buf_cap": 320}
        fixtures = {}
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)

            def train(from_session):
                executor = hub.HubExecutor()
                token = hub._active.set(executor)
                wire = io.StringIO()
                protocol = hub._protocol.set(wire)
                credit, live, rounds = 0, None, []
                try:
                    for r in range(1, 5):
                        directory = root / f"{from_session}" / str(r)
                        if r > 1 and r not in fixtures:
                            play = _selfplay_task(root, run, root / "False" / str(r - 1) / "actor.pt", f"sample{r}",
                                                  model_round=r - 1, target_evals=1300, config_overrides=opts)
                            res = hub._handle_selfplay(play, torch.device("cpu"))
                            fixtures[r] = dict(shard_id=f"s{r}", path=play["output_shard_path"], model_round=r - 1,
                                               producer_epoch=0, target_evals=1300,
                                               **{k: res[k] for k in ("rows_count", "model_rounds", "evals_spent")})
                        lookahead = from_session and r > 1
                        task = _learn_task(
                            directory,
                            # A lookahead lease carries the run summary from before its parent round committed.
                            {**run, "sample_credit": 999_999 if lookahead else credit},
                            shards=[fixtures[r]] if r > 1 else [],
                            verify_models=[dict(round=r - 1, path=str(root / "False" / str(r - 1) / "actor.pt"))] if r > 1 else [],
                            from_round=r - 1, target_round=r, session_id=live, upload_resume=r == 4,
                            config_overrides=opts, sample_credit_from_session=lookahead,
                        )
                        result = hub._handle_learn(task, torch.device("cpu"))
                        earned = credit + result["rows_added"] * run["reuse"]
                        credit = min(run["samples_per_round"], earned - result["samples_trained"])
                        self.assertEqual(executor.sessions[run["id"]]["sample_credit_after"], credit)
                        live = result["session_id"]
                        rounds.append((result["rows_added"], result["samples_trained"]))
                    events = [json.loads(line) for line in wire.getvalue().splitlines()]
                    return torch.load(directory / "resume.pt", weights_only=False), rounds, events, executor, live
                finally:
                    hub._protocol.reset(protocol)
                    hub._active.reset(token)

            explicit, explicit_rounds, _, _, _ = train(False)
            chained, chained_rounds, events, executor, live = train(True)
            self.assertEqual(explicit_rounds, chained_rounds)
            self.assertTrue(any(samples for _, samples in chained_rounds))
            def same(a, b):
                if torch.is_tensor(a):
                    self.assertTrue(torch.equal(a, b))
                elif isinstance(a, np.ndarray):
                    np.testing.assert_array_equal(a, b)
                elif isinstance(a, dict):
                    self.assertEqual(a.keys(), b.keys())
                    for k in a:
                        same(a[k], b[k])
                elif isinstance(a, (list, tuple)):
                    self.assertEqual(len(a), len(b))
                    for x, y in zip(a, b):
                        same(x, y)
                else:
                    self.assertEqual(a, b)

            for field in ("model", "optimizer", "buf", "n_trajs", "cum_evals", "train_rows"):
                same(explicit[field], chained[field])
            started = [e["data"] for e in events if e["event"] == "train_started"]
            trained = [(rows, samples) for rows, samples in chained_rounds if samples]
            self.assertEqual([(e["accepted_rows"], e["planned_samples"]) for e in started], trained)
            for e in started:
                self.assertTrue({"parallel", "plies", "search", "n_actions"} <= e.keys())

            # The session must be exactly at the lease's start round, and a cold lease cannot borrow credit.
            for from_round, session_id in ((3, live), (4, None)):
                with self.subTest(from_round=from_round, session_id=session_id), self.assertRaises(ValueError):
                    hub._round_sample_credit(
                        {"run": run, "session_id": session_id, "sample_credit_from_session": True},
                        executor.sessions.get(run["id"]) if session_id else None,
                        from_round,
                    )
            self.assertEqual(
                hub._round_sample_credit({"run": {**run, "sample_credit": 7}, "session_id": None}, None, 0), 7
            )

    def test_train_start_hook_accepts_old_and_new_callbacks(self):
        from minimax_flow.pb_bvw import _notify_train_start, _sample_credit_after

        seen = []
        _notify_train_start(lambda: seen.append("legacy"), 10, 512)
        _notify_train_start(lambda rows, planned: seen.append((rows, planned)), 10, 512)
        _notify_train_start(lambda *counts: seen.append(counts), 3, 4)

        def broken(rows, planned):
            raise TypeError("raised inside the hook")

        with self.assertRaisesRegex(TypeError, "inside the hook"):
            _notify_train_start(broken, 1, 2)
        self.assertEqual(seen, ["legacy", (10, 512), (3, 4)])
        # Same formula as the Hub's commit: earned credit minus what was trained, capped at one round.
        self.assertEqual(_sample_credit_after(65536, 0 + 8192 * 4, 32768), 0)
        self.assertEqual(_sample_credit_after(65536, 30000 + 32768 * 4, 65536), 65536)
        self.assertEqual(_sample_credit_after(65536, 1000 + 100 * 4, 1024), 376)

    def test_verify_shards_task_audits_what_a_deferred_learner_ingested(self):
        run = _run_meta("othello4", "mini", samples_per_round=512)
        opts = {"n_parallel_sp": 2, "n_evals_full": 4, "root_buf_cap": 320}
        cpu = torch.device("cpu")
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            executor = hub.HubExecutor()
            token = hub._active.set(executor)
            try:
                first = hub._handle_learn(_learn_task(root / "1", run, config_overrides=opts, upload_resume=False), cpu)
                actor = root / "1" / "actor.pt"
                play = _selfplay_task(root, run, actor, "sample", model_round=1, target_evals=1300, config_overrides=opts)
                res = hub._handle_selfplay(play, cpu)
                shard = dict(shard_id="s1", path=play["output_shard_path"], model_round=1, producer_epoch=0,
                             target_evals=1300, check_level="normal", config_overrides=opts,
                             **{k: res[k] for k in ("rows_count", "model_rounds", "evals_spent")})
                verify_models = [dict(round=1, path=str(actor), sha256="ab" * 32)]
                metrics = {}
                measured = hub._measurements.set(metrics)
                try:
                    learned = hub._handle_learn(
                        _learn_task(root / "2", run, shards=[{**shard, "audit": "deferred"}], verify_models=verify_models,
                                    from_round=1, target_round=2, session_id=first["session_id"],
                                    upload_resume=False, config_overrides=opts),
                        cpu,
                    )
                finally:
                    hub._measurements.reset(measured)
                (ingested,) = learned["shard_verdicts"]
                self.assertEqual((ingested["outcome"], ingested["log_e"]), ("ingested", None), ingested)
                self.assertEqual(set(metrics["verify"]), {"replay", "forward", "recompute", "research"})
                self.assertGreater(metrics["verify"]["forward"], 0.0)
                self.assertEqual((metrics["verify"]["recompute"], metrics["verify"]["research"]), (0.0, 0.0))
                self.assertEqual(metrics["spotcheck_moves"], 0)

                tampered = root / "tampered.npz"
                with np.load(shard["path"], allow_pickle=False) as z:
                    payload = dict(z)
                payload["games"]["result"][0] = 5
                np.savez(tampered, **payload)
                task = {"kind": "verify_shards", "run": run, "device": "cpu", "config_overrides": opts,
                        "verify_models": verify_models,
                        "shards": [{**shard, "audit": "deferred"}, {**shard, "shard_id": "s2", "path": str(tampered)}]}
                audit_metrics = {}
                measured = hub._measurements.set(audit_metrics)
                try:
                    with mock.patch.object(hub, "verifier_self_test", wraps=hub.verifier_self_test) as self_test:
                        audited = hub.execute(task)
                finally:
                    hub._measurements.reset(measured)
                self.assertEqual(self_test.call_count, 2)
                passed, rejected = audited["shard_verdicts"]
                self.assertEqual((passed["shard_id"], passed["outcome"], passed["reason_code"]), ("s1", "ingested", None))
                self.assertIsNotNone(passed["log_e"])
                for key in ("evals_verified", "games_verified", "outcomes"):
                    self.assertEqual(passed[key], ingested[key], key)
                self.assertEqual((rejected["shard_id"], rejected["outcome"], rejected["reason_code"]),
                                 ("s2", "rejected", "violation"))
                self.assertGreaterEqual(audited["self_check_sec"], 0.0)
                self.assertGreaterEqual(audited["wall_sec"], audited["self_check_sec"])
                self.assertGreater(audit_metrics["verify"]["recompute"], 0.0)
                self.assertEqual((audit_metrics["shards_accepted"], audit_metrics["shards_rejected"]), (1, 1))
                json.dumps(audited, allow_nan=False)
            finally:
                hub._active.reset(token)

    def test_import_dense_and_packed_resume_have_identical_next_update(self):
        from minimax_flow.pb_bvw import train_gumbel_az
        from scripts.check_hub_import import same_training_state

        cpu = torch.device("cpu")
        run = _run_meta("othello4", "mini", samples_per_round=512)
        opts = dict(n_parallel_sp=4, n_evals_full=4, root_buf_cap=2048, compile_eval="off")
        setup = hub.resolve_run_setup(run, opts, cpu)
        source_round = setup.cfg.swa_start_round
        dense_arrays = {}

        def capture(round_done, model, swa, buf, entry):
            if round_done == source_round and entry.get("post_checkpoint"):
                for name, array in vars(buf).items():
                    if isinstance(array, (np.ndarray, _PackedBoolMatrix, _SparsePolicyMatrix)):
                        dense_arrays[name] = array[:buf.size].copy()

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            single = dict(seed=run["seed"], rounds=source_round + 1, evals_per_round=128, train_steps_per_round=1,
                          device=cpu, arm_name=setup.save_tag, eval_every=1, checkpoint_every=source_round)
            train_gumbel_az(setup.game, setup.cfg, **single, save_dir=root, stop_after_round=source_round, round_callback=capture)
            compact = root / f"{setup.game.name}_{setup.save_tag}_resume.pt"
            ck = torch.load(compact, weights_only=False)
            self.assertGreater(ck["train_root_rows"], 0)
            self.assertGreater(ck["swa_count"], 0)
            self.assertEqual(ck["buf"]["masks"]["__enc__"], "packbits_zlib_v1")
            self.assertEqual(dense_arrays["tokens"].shape[0], ck["buf"]["size"])
            dense = root / "dense.pt"
            torch.save({**ck, "buf": {**ck["buf"], **dense_arrays}}, dense)
            meta = root / "meta.json"
            meta.write_text(json.dumps({
                **asdict(setup.cfg), "game": run["game"], "arm": setup.save_tag, "arm_short": run["arm"],
                "seed": run["seed"], "continual": True, "train_steps": 1, "completed_rounds": source_round,
            }))
            run.update(total_evals=ck["cum_evals"], total_rows=ck["buf"]["total_rows_added"], total_games=ck["n_trajs"])
            imports = []
            for name, source in (("dense", dense), ("packed", compact)):
                request = dict(kind="prepare_import", run=run, round=source_round, config_overrides=opts, meta=meta,
                               source_resume=source, output_actor_model_path=root/f"{name}_actor.pt",
                               output_resume_path=root/f"{name}_import.pt")
                hub.execute(request)
                imports.append(request)
            mask = ck["buf"]["masks"]
            damaged = {**ck, "buf": {**ck["buf"], "masks": {**mask, "data": mask["data"] + b"trailing data"}}}
            bad = root / "damaged.pt"
            torch.save(damaged, bad)
            bad_actor, bad_resume = root / "bad_actor.pt", root / "bad_resume.pt"
            with self.assertRaisesRegex(ValueError, r"resume\.buf\.masks"):
                hub.execute(dict(imports[0], source_resume=bad, output_actor_model_path=bad_actor, output_resume_path=bad_resume))
            self.assertFalse(bad_actor.exists() or bad_resume.exists())
            play = _selfplay_task(root, run, imports[0]["output_actor_model_path"], "fixed-shard",
                                  model_round=source_round, target_evals=1800, config_overrides=opts)
            data = hub._handle_selfplay(play, cpu)
            shard = dict(shard_id="s", path=play["output_shard_path"], model_round=source_round, target_evals=1800,
                         producer_epoch=0, **{k: data[k] for k in ("rows_count", "model_rounds", "evals_spent")})
            restored = []
            for i, request in enumerate(imports):
                target = root / f"learn-{i}"
                task = _learn_task(target, run, from_round=source_round, target_round=source_round + 1,
                                   resume_path=request["output_resume_path"], config_overrides=opts,
                                   verify_models=[dict(round=source_round, path=request["output_actor_model_path"])], shards=[shard])
                report = hub._handle_learn(task, cpu)
                self.assertEqual(report["shard_verdicts"][0]["outcome"], "ingested")
                self.assertEqual(report["samples_trained"], 512)
                restored.append(torch.load(target/"resume.pt", weights_only=False))
            same_training_state(*restored)

            single_states = []
            for label, source in (("dense", dense), ("packed", compact)):
                directory = root / f"single-{label}"
                directory.mkdir()
                resume = directory / compact.name
                shutil.copyfile(source, resume)
                train_gumbel_az(setup.game, setup.cfg, **single, save_dir=directory, resume=True)
                after = torch.load(resume, weights_only=False)
                self.assertGreater(after["train_root_rows"], ck["train_root_rows"])
                single_states.append(after)
            same_training_state(*single_states)

    def test_fifty_actor_tasks_one_process(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            run = _run_meta("othello4", "mini", samples_per_round=512)
            opts = {"n_parallel_sp": 2, "n_evals_full": 4}
            hub._handle_learn(_learn_task(root, run, config_overrides=opts), torch.device("cpu"))
            process = subprocess.Popen(
                [sys.executable, "-u", hub.__file__],
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.DEVNULL,
                text=True,
            )
            try:
                ready = json.loads(process.stdout.readline())
                times, loads, rss = [], [], []
                for i in range(50):
                    t = _selfplay_task(
                        root,
                        run,
                        root / "actor.pt",
                        str(i),
                        target_evals=48,
                        model_digest="unchanged",
                        config_overrides=opts,
                    )
                    process.stdin.write(json.dumps({"id": i, "task": t}) + "\n")
                    process.stdin.flush()
                    while True:
                        result = json.loads(process.stdout.readline())
                        if result["event"] != "progress":
                            break
                    self.assertEqual(result["event"], "result", result)
                    self.assertEqual(i, result["id"])
                    times.append(result["execution_sec"] - result["load_sec"])
                    loads.append(result["load_sec"])
                    rss.append(int(subprocess.check_output(["ps", "-o", "rss=", "-p", str(process.pid)])) / 1024)
                self.assertLess(max(rss[10:]) - min(rss[10:]), max(16, rss[10] * 0.05))
                print(
                    f"[resident x50] import={ready['import_sec']:.4f}s first load/execute={loads[0]:.4f}/{times[0]:.4f}s "
                    f"warm median={np.median(loads[1:]):.6f}/{np.median(times[1:]):.4f}s compile=0s (CPU) "
                    f"RSS(MiB) first={rss[0]:.1f} warm_min={min(rss[10:]):.1f} warm_max={max(rss[10:]):.1f} last={rss[-1]:.1f}"
                )
            finally:
                process.stdin.close()
                process.wait(timeout=10)
                process.stdout.close()

    def test_discard_one_session_then_recover_from_process_loss(self):
        run = _run_meta("othello4", "mini", samples_per_round=512)
        opts = {"n_parallel_sp": 1, "n_evals_full": 4}

        def start():
            proc = subprocess.Popen(
                [sys.executable, "-u", hub.__file__],
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.DEVNULL,
                text=True,
            )
            self.assertEqual(json.loads(proc.stdout.readline())["event"], "ready")
            return proc

        def request(p, t):
            p.stdin.write(json.dumps({"id": 1, "task": t}) + "\n")
            p.stdin.flush()
            while True:
                res = json.loads(p.stdout.readline())
                if res["event"] != "progress":
                    return res

        def stop(p):
            p.kill()
            p.wait(timeout=5)
            p.stdin.close()
            p.stdout.close()

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            p = start()
            try:
                first = request(p, _learn_task(root / "r1", run, config_overrides=opts))
                self.assertEqual(first["event"], "result", first)
                sid = first["data"]["session_id"]
                other_run = dict(run, id="other")
                other = request(p, _learn_task(root / "other", other_run, config_overrides=opts))
                self.assertEqual(len(other["live_sessions"]), 2)
                dropped = request(p, dict(kind="discard_learning_session", run=other_run, device="cpu"))
                self.assertEqual(dropped["live_sessions"], first["live_sessions"])
                path = root / "r1" / "actor.pt"

                def play(r, n, tag):
                    return _selfplay_task(
                        root,
                        run,
                        path,
                        tag,
                        target_evals=n,
                        model_round=r,
                        config_overrides=opts,
                    )

                self.assertEqual(request(p, play(1, 2, "a"))["data"]["games_count"], 1)
            finally:
                stop(p)
            p = start()
            try:
                bad = request(
                    p,
                    _learn_task(
                        root / "lost", run, from_round=1, target_round=2, session_id=sid, config_overrides=opts
                    ),
                )
                self.assertEqual((bad["event"], bad["live_sessions"]), ("error", []))
                restored = request(
                    p,
                    _learn_task(
                        root / "r2",
                        run,
                        from_round=1,
                        target_round=2,
                        resume_path=str(root / "r1" / "resume.pt"),
                        config_overrides=opts,
                    ),
                )
                self.assertEqual(restored["event"], "result", restored)
                self.assertNotEqual(restored["data"]["session_id"], sid)
                path = root / "r2" / "actor.pt"
                result = request(p, play(2, 80, "b"))
                self.assertEqual(result["data"]["model_rounds"], [2])
            finally:
                stop(p)

    def test_hot_patch_warm_session_and_structural_flush_preserves_session_id(self):
        run = _run_meta("othello4", "mini", samples_per_round=512)
        run["milestone_interval"] = 0
        opts1 = {"n_parallel_sp": 1, "n_evals_full": 4}
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            executor = hub.HubExecutor()
            token = hub._active.set(executor)
            try:
                r1 = hub._handle_learn(
                    _learn_task(root / "r1", run, from_round=0, target_round=1, config_overrides=opts1),
                    torch.device("cpu"),
                )
                sid = r1["data"]["session_id"] if "data" in r1 else r1["session_id"]
                actor1 = root / "r1" / "actor.pt"

                sp1_task = _selfplay_task(root, run, actor1, "sp1", target_evals=1300, model_round=1, config_overrides=opts1)
                sp1 = hub._handle_selfplay(sp1_task, torch.device("cpu"))
                shard1 = dict(
                    shard_id="s1",
                    path=sp1_task["output_shard_path"],
                    model_round=1,
                    producer_epoch=0,
                    target_evals=1300,
                    config_overrides=opts1,
                    **{k: sp1[k] for k in ("rows_count", "model_rounds", "evals_spent")},
                )

                # In-place non-structural hot-patch: change n_evals_full, root_buf_cap, lr_decay_rounds, reuse, and samples_per_round
                opts2 = {"n_parallel_sp": 1, "n_evals_full": 8, "root_buf_cap": 1024, "lr_decay_rounds": 128}
                run2 = {**run, "samples_per_round": 1024, "reuse": 10, "max_model_lag_rounds": 4}
                r2 = hub._handle_learn(
                    _learn_task(
                        root / "r2",
                        run2,
                        shards=[shard1],
                        verify_models=[dict(round=1, path=str(actor1))],
                        from_round=1,
                        target_round=2,
                        session_id=sid,
                        config_overrides=opts2,
                    ),
                    torch.device("cpu"),
                )
                self.assertEqual(r2["session_id"], sid)
                self.assertEqual(r2["shard_verdicts"][0]["outcome"], "ingested")
                self.assertEqual(r2["samples_trained"], 1024)
                actor2 = root / "r2" / "actor.pt"
                from minimax_flow.actor_weights import read_actor_config

                self.assertEqual(read_actor_config(actor2)["n_evals_full"], 8)

                # Self-play without n_evals_full override inherits n_evals_full=8 from published actor weights
                sp2_task = _selfplay_task(
                    root,
                    run2,
                    actor2,
                    "sp2",
                    target_evals=1600,
                    model_round=2,
                    config_overrides={"n_parallel_sp": 1},
                )
                sp2 = hub._handle_selfplay(sp2_task, torch.device("cpu"))
                self.assertEqual(json.loads(sp2["signature_json"])["n_evals_full"], 8)
                shard2 = dict(
                    shard_id="s2",
                    path=sp2_task["output_shard_path"],
                    model_round=2,
                    producer_epoch=0,
                    target_evals=1600,
                    config_overrides={"n_parallel_sp": 1},
                    **{k: sp2[k] for k in ("rows_count", "model_rounds", "evals_spent")},
                )

                # Structural hot-patch (`grad_checkpoint` auto -> on): flush via flush_resume_only & reopen with SAME session_id
                opts3 = {**opts2, "grad_checkpoint": "on"}
                r3 = hub._handle_learn(
                    _learn_task(
                        root / "r3",
                        run2,
                        shards=[shard2],
                        verify_models=[dict(round=2, path=str(actor2))],
                        from_round=2,
                        target_round=3,
                        session_id=sid,
                        config_overrides=opts3,
                    ),
                    torch.device("cpu"),
                )
                self.assertEqual(r3["session_id"], sid)
                self.assertEqual(r3["new_round"], 3)
                self.assertEqual(r3["shard_verdicts"][0]["outcome"], "ingested")
                self.assertEqual(r3["samples_trained"], 1024)
            finally:
                for sess in list(executor.sessions.values()):
                    sess["rounds"].close()
                hub._active.reset(token)

    def test_shard_limits_honors_verify_models_explicit_high_budget_and_legacy_weights(self):
        from dataclasses import replace
        from minimax_flow.actor_weights import save_actor_weights
        from minimax_flow.pb_bvw import _build_gumbel_model_and_eval
        from minimax_flow.shard_records import DTYPES, OPTIONAL_DTYPES, limits

        run = _run_meta("othello4", "mini", samples_per_round=512)
        dev = torch.device("cpu")
        setup = hub.resolve_run_setup(run, {}, dev)
        model, _, _ = _build_gumbel_model_and_eval(setup.game, setup.cfg, dev)
        model.eval()
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            m_high = root / "m1.safetensors"
            m_low = root / "m2.safetensors"
            m_legacy = root / "m0_legacy.pt"
            save_actor_weights(m_high, model, setup.game.name, "mini", replace(setup.cfg, n_evals_full=129))
            save_actor_weights(m_low, model, setup.game.name, "mini", replace(setup.cfg, n_evals_full=32))
            torch.save(model.state_dict(), m_legacy)

            res = hub.execute(
                {
                    "kind": "shard_limits",
                    "run": run,
                    "config_overrides": {},
                    "device": "cpu",
                    "verify_models": [
                        {"round": 1, "path": str(m_high)},
                        {"round": 2, "path": str(m_low)},
                        {"round": 0, "path": str(m_legacy)},
                    ],
                    "shard_rounds": [1, 2, 0, None, None],
                    "shard_overrides": [{}, {}, {}, {}, {"n_evals_full": 512}],
                    "targets": [100, 100, 100, 100, 100],
                }
            )
            expected = [
                sum(limits(setup.game, replace(setup.cfg, n_evals_full=ev), 100, complete=True)[1].values())
                + 256 * (len(DTYPES) + len(OPTIONAL_DTYPES))
                + 22
                for ev in (129, 32, 32, 129, 512)
            ]
            self.assertEqual(res["limits"], expected)
