"""Exempt shards: the learner checks a producer's own root outputs instead of repeating the root forward."""

import json
import math
import tempfile
import threading
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
import torch

import minimax_flow.shard_verification as shard_verification
from minimax_flow.distributed import ActorSpool, SelfPlayActorWorker, background_check, ingest_shards_for_round, publish_actor_model
from minimax_flow.games import GAMES
from minimax_flow.go9 import Go9Game
from minimax_flow.pb_bvw import RootReplayBuffer, _build_gumbel_model_and_eval
from minimax_flow.shard_records import ROOT_OUTPUTS, read_shard, root_outputs_by_step
from minimax_flow.shard_verification import PrefetchCancelled, forward, prepare_shard, unpack_games, verify_games
from minimax_flow.test_distributed_decoupled import _mini_cfg
from minimax_flow.xiangqi import XiangqiGame

DIGEST = "ab" * 32
SHA = "cd" * 32
PASS_LOG_E = math.log(0.5 / 0.99)
FAIL_LOG_E = math.log(50.0)


def producer_outputs(arrays, game, cfg, model):
    """What an honest producer ships: the same root outputs, batched as the learner's own root forward batches them."""
    steps = [s for game_steps, *_ in unpack_games(arrays, game, cfg) for s in game_steps]
    full = [(i, s) for i, s in enumerate(steps) if s[4] != 0]
    outputs = {}
    for start in range(0, len(full), 256):
        chunk = full[start : start + 256]
        for key in dict.fromkeys((s[0], s[5]) for _, s in chunk):
            group = [(i, s) for i, s in chunk if (s[0], s[5]) == key]
            for (i, _), (lp, raw, draw, _) in zip(
                group, forward(game, cfg, model, [s[1] for _, s in group], key[1], fixed_batch=True, measure_delta=False)
            ):
                outputs[i] = (lp, raw, draw)
    flat = []
    for i, _ in full:
        lp, raw, draw = outputs[i]
        flat.extend([raw, draw, *lp.tolist()])
    return np.asarray(flat, dtype=np.float32)


def with_root_outputs(payload, outputs):
    """A schema-4 shard: the schema-3 members plus `root_outputs`, as an actor writes it when its lease asks."""
    meta = {**json.loads(payload["meta_json"].tobytes()), "schema_version": 4}
    return {**payload, "meta_json": np.frombuffer(json.dumps(meta).encode(), np.uint8), ROOT_OUTPUTS: outputs}


def counting_forward():
    calls = []
    real = shard_verification.forward

    def counting(*args, **kw):
        calls.append((kw.get("leaf", False), kw.get("measure_delta", True), args[4], len(args[3])))
        return real(*args, **kw)

    return calls, mock.patch.object(shard_verification, "forward", counting)


class ExemptShards(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(641)
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.spool = ActorSpool(Path(self.tmp.name))
        self.game = GAMES["othello4"]
        self.cfg = _mini_cfg(n_parallel_sp=1)
        self.device = torch.device("cpu")

    def worker(self, game, cfg, budget):
        model = _build_gumbel_model_and_eval(game, cfg, self.device)[0].eval()
        publish_actor_model(
            self.spool.root, model=model, round_idx=1, cum_evals=0, game_name=game.name, arm_name="test", cfg=cfg
        )
        return SelfPlayActorWorker(
            game, cfg, spool_dir=self.spool.root, device=self.device, seed=334, evals_per_shard=budget,
            max_pending_shards=32,
        )

    def shard(self, game=None, cfg=None, budget=400):
        """A real bfloat16 shard (CPU autocast) and the same file with its producer's root outputs."""
        game, cfg = game or self.game, cfg or self.cfg
        actor = self.worker(game, cfg, budget)
        actor.amp_dtype = torch.bfloat16
        path = actor.run_one_shard()
        with np.load(path, allow_pickle=False) as z:
            payload = dict(z)
        path.unlink()
        _, arrays = read_shard(self.write(payload, "plain.npz"), game, cfg, budget)
        self.assertIn(1, arrays["steps"]["precision"])
        with_outputs = with_root_outputs(payload, producer_outputs(arrays, game, cfg, actor.model))
        return actor, payload, with_outputs

    def models(self):
        return {int(p.stem.split("_")[1]): p for p in self.spool.models_dir.glob("round_*.*") if p.suffix != ".json"}

    def write(self, payload, name):
        path = Path(self.tmp.name) / name
        np.savez(path, **payload)
        return path

    def lease(self, payload, budget, **extra):
        meta = json.loads(payload["meta_json"].tobytes())
        return {
            **dict(
                shard_id="s1", sha256=SHA, model_round=1, model_rounds=[1], producer_epoch=meta["epoch"],
                target_evals=budget, rows_count=meta["rows"], evals_spent=meta["evals"], check_level="normal",
                config_overrides={}, shard_format=meta["schema_version"],
            ),
            **extra,
        }

    def ingest(self, payload, lease, model, *, game=None, cfg=None, recent=None, prepared=None, digests=None):
        game, cfg = game or self.game, cfg or self.cfg
        name = "shard_r00001_hub_0000.npz"
        np.savez(self.spool.incoming_dir / name, **payload)
        buf = RootReplayBuffer(4096, game.n_cells, game.n_actions, store_intra=cfg.intra_tree_policy)
        calls, patch = counting_forward()
        with patch:
            out = ingest_shards_for_round(
                self.spool.root, buf=buf, game_name=game.name, game=game, cfg=cfg, current_round=2,
                target_evals=lease["target_evals"], max_model_lag_rounds=4, traj_counter_start=0,
                verify_models=self.models(), shard_inputs={name: lease}, verification_model=lambda _: model,
                recent=recent, prepared_shards=(lambda *_: prepared) if prepared is not None else None,
                verify_model_digests=digests,
            )
        (verdict,) = out["shard_verdicts"]
        return verdict, out, buf, calls

    def assert_same_buffer(self, a, b):
        self.assertEqual(a.total_rows_added, b.total_rows_added)
        for field in ("tokens", "pis", "v_tgt", "draw_prob", "log_work_tgt", "surprise_w", "masks"):
            if hasattr(a, field):
                np.testing.assert_array_equal(getattr(a, field)[: a.size], getattr(b, field)[: b.size], err_msg=field)

    def test_reader_accepts_and_validates_root_outputs(self):
        _, payload, with_outputs = self.shard()
        _, plain = read_shard(self.write(payload, "a.npz"), self.game, self.cfg, 400)
        self.assertNotIn(ROOT_OUTPUTS, plain)
        _, arrays = read_shard(self.write(with_outputs, "b.npz"), self.game, self.cfg, 400)
        per_step = root_outputs_by_step(arrays)
        full = np.flatnonzero(arrays["steps"]["mode"] != 0)
        self.assertEqual([i for i, x in enumerate(per_step) if x is not None], full.tolist())
        for i in full:
            self.assertEqual(len(per_step[i][0]), arrays["steps"]["pi_size"][i])
        out = with_outputs[ROOT_OUTPUTS]
        bad = {
            "short": out[:-1],
            "nan": np.where(np.arange(len(out)) == 3, np.float32("nan"), out),
            "value": np.concatenate([[np.float32(1.5)], out[1:]]),
            "draw": np.concatenate([out[:1], [np.float32(-0.1)], out[2:]]),
            "log_pi": np.concatenate([out[:2], [np.float32(0.5)], out[3:]]),
        }
        for name, values in bad.items():
            with self.subTest(name=name), self.assertRaises(ValueError):
                read_shard(self.write({**with_outputs, ROOT_OUTPUTS: values.astype(np.float32)}, f"{name}.npz"),
                           self.game, self.cfg, 400)
        with self.assertRaisesRegex(ValueError, "member list"):
            read_shard(self.write({**payload, "extra": out}, "extra.npz"), self.game, self.cfg, 400)
        # The declared format and the members must agree both ways.
        for name, data in (
            ("schema 3 with root_outputs", {**payload, ROOT_OUTPUTS: out}),
            ("schema 4 without root_outputs", {k: v for k, v in with_outputs.items() if k != ROOT_OUTPUTS}),
        ):
            with self.subTest(name=name), self.assertRaisesRegex(ValueError, "declared schema_version"):
                read_shard(self.write(data, "mismatch.npz"), self.game, self.cfg, 400)

    def test_producer_outputs_replace_the_root_forward_with_bitwise_rows(self):
        for game in (self.game, XiangqiGame(max_moves=20), Go9Game(max_moves=16)):
            with self.subTest(game=game.name):
                cfg = _mini_cfg(n_parallel_sp=1)
                cfg.use_proof_bounds = game.name != "go9"
                actor, _, with_outputs = self.shard(game, cfg, 512)
                _, arrays = read_shard(self.write(with_outputs, f"{game.name}.npz"), game, cfg, 512)
                tau = actor.resolve_tau_play()
                runs = {}
                for shipped in (None, root_outputs_by_step(arrays)):
                    calls, patch = counting_forward()
                    with patch:
                        runs[shipped is None] = (*verify_games(
                            arrays, game, cfg, lambda _: actor.model, {}, check_level="normal", tau_play=tau,
                            rng=np.random.default_rng(7), audit=False, root_outputs=shipped,
                        ), calls)
                b_full, d_full, v_full, s_full, _ = runs[True]
                b_own, d_own, v_own, s_own, calls = runs[False]
                self.assertIsNone(s_own["numeric_error"], s_own)
                self.assertEqual(d_full, d_own)
                self.assertEqual(v_full["evals_verified"], v_own["evals_verified"])
                self.assertEqual(v_full["outcomes"], v_own["outcomes"])
                self.assertEqual(len(b_full), len(b_own))
                for a, b in zip(b_full, b_own):
                    for field in a:
                        if isinstance(a[field], np.ndarray):
                            np.testing.assert_array_equal(a[field], b[field], err_msg=field)
                # Only the spot roots reach the network.
                self.assertEqual(sum(n for leaf, *_, n in calls if leaf), 0)
                spot = sum(n for leaf, *_, n in calls if not leaf)
                full_roots = int((arrays["steps"]["mode"] != 0).sum())
                self.assertEqual(spot, min(shard_verification.SPOT_ROOTS, full_roots))
                self.assertGreater(full_roots, spot)
                self.assertEqual(s_own["verify_root_positions"], spot)

    def test_wrong_producer_outputs_are_numeric_rejections(self):
        actor, _, with_outputs = self.shard()
        _, arrays = read_shard(self.write(with_outputs, "x.npz"), self.game, self.cfg, 400)
        full = arrays["steps"]["mode"] != 0
        sizes = arrays["steps"]["pi_size"][full].astype(int) + 2
        starts = np.cumsum(sizes) - sizes

        def verify(values):
            tampered = {**arrays, ROOT_OUTPUTS: values}
            return verify_games(
                tampered, self.game, self.cfg, lambda _: actor.model, {}, check_level="normal",
                tau_play=actor.resolve_tau_play(), rng=np.random.default_rng(3), audit=False,
                root_outputs=root_outputs_by_step(tampered),
            )[3]

        # The draw head is not part of the root formula: only the independent spot forward can catch it.
        draws = arrays[ROOT_OUTPUTS].copy()
        draws[starts + 1] += np.where(draws[starts + 1] > 0.5, -0.3, 0.3)
        stats = verify(draws)
        self.assertTrue(str(stats["numeric_error"]).startswith("spot root draw"), stats["numeric_error"])
        self.assertGreater(stats["max_numeric_ratio"], 1)
        self.assertIn("changed best=0", stats["numeric_error"])
        self.assertAlmostEqual(float(stats["numeric_error"].split("max draw gap=")[1]), 0.3, places=5)
        self.assertLessEqual(len(stats["numeric_error"]), 500)

        gaps = []

        def disagree(*args, **kwargs):
            results = forward(*args, **kwargs)
            for i, (lp, raw, draw, delta) in enumerate(results):
                if len(lp) > 1:
                    other = np.full_like(lp, -30.0)
                    other[(lp.argmax() + 1) % len(lp)] = 0.0
                    results[i] = other, raw, draw, delta
                    gaps.append(float(np.max(np.abs(np.exp(other) - np.exp(lp)))))
            return results

        with mock.patch.object(shard_verification, "forward", disagree):
            error = verify(arrays[ROOT_OUTPUTS])["numeric_error"]
        self.assertGreaterEqual(len(gaps), 2)
        self.assertIn(f"changed best={len(gaps)}", error)
        self.assertAlmostEqual(float(error.split("max probability gap=")[1].split(",")[0]), max(gaps), places=5)
        # With every root a spot root: one root beyond tolerance is rounding noise, as in the producer's device
        # self-check; outliers_to_fail of them reject.
        with mock.patch.object(shard_verification, "SPOT_ROOTS", 10**6):
            for bad_roots, rejected in ((1, False), (shard_verification.DEVICE_CHECK_RULE["outliers_to_fail"], True)):
                some = arrays[ROOT_OUTPUTS].copy()
                some[starts[-bad_roots:] + 1] = np.where(some[starts[-bad_roots:] + 1] > 0.5, 0.0, 1.0)
                error = verify(some)["numeric_error"]
                self.assertEqual(error is not None, rejected, (bad_roots, error))
                if rejected:
                    steps = ",".join(map(str, np.flatnonzero(full)[-bad_roots:]))
                    self.assertIn(f"outlier steps=[{steps}]", error)
        # Cross-device rounding (here up to 1e-3 on every output of every root) stays inside the tolerance.
        noise = np.random.default_rng(11).uniform(-1e-3, 1e-3, len(arrays[ROOT_OUTPUTS])).astype(np.float32)
        noisy = arrays[ROOT_OUTPUTS] + noise
        noisy[starts] = np.clip(noisy[starts], -1, 1)
        noisy[starts + 1] = np.clip(noisy[starts + 1], 0, 1)
        lp_mask = np.ones(len(noisy), dtype=bool)
        lp_mask[starts] = lp_mask[starts + 1] = False
        noisy[lp_mask] = np.minimum(noisy[lp_mask], 0)
        with mock.patch.object(shard_verification, "SPOT_ROOTS", 10**6):
            self.assertIsNone(verify(noisy)["numeric_error"])
        # Values feed the root formula as well, so they cannot drift unnoticed either.
        values = arrays[ROOT_OUTPUTS].copy()
        values[starts] = np.clip(values[starts] + 0.5, -1, 1)
        self.assertIsNotNone(verify(values)["numeric_error"])

    def test_lease_policy_decides_which_shards_skip_the_root_forward(self):
        actor, payload, with_outputs = self.shard()
        full_roots = int((payload["steps"]["mode"] != 0).sum())
        results = {}
        for name, data, extra in (
            ("old hub", with_outputs, {}),
            ("full", with_outputs, {"verification": "full"}),
            ("deferred full", with_outputs, {"verification": "full", "audit": "deferred"}),
            ("exempt inline", with_outputs, {"verification": "exempt"}),
            ("exempt", with_outputs, {"verification": "exempt", "audit": "deferred"}),
            ("exempt without outputs", payload, {"verification": "exempt", "audit": "deferred"}),
        ):
            verdict, out, buf, calls = self.ingest(data, self.lease(data, 400, **extra), actor.model)
            self.assertEqual(verdict["outcome"], "ingested", (name, verdict))
            roots = sum(n for leaf, measure, _, n in calls if not leaf and not measure)
            results[name] = (buf, roots, calls, verdict)
        # The lease says which format the file must declare; a schema-4 file under a format-3 lease (or one
        # without the field, an older Hub) is a violation, and so is the reverse.
        for data, leased in ((with_outputs, 3), (with_outputs, None), (payload, 4)):
            lease = {k: v for k, v in self.lease(data, 400, verification="exempt").items() if k != "shard_format"}
            if leased is not None:
                lease["shard_format"] = leased
            verdict, *_ = self.ingest(data, lease, actor.model)
            self.assertEqual((verdict["outcome"], verdict["reason_code"]), ("rejected", "violation"), verdict)
            self.assertIn("schema_version", verdict["reason"])
        self.assertGreater(full_roots, shard_verification.SPOT_ROOTS)
        # Every full-search root (inline audits also forward a fast-move sample).
        self.assertGreaterEqual(results["full"][1], full_roots)
        self.assertEqual(results["deferred full"][1], full_roots)
        self.assertEqual(results["exempt without outputs"][1], full_roots)
        exempt_calls = results["exempt"][2]
        self.assertEqual(results["exempt"][1], 0)
        self.assertLessEqual(sum(n for *_, n in exempt_calls), shard_verification.SPOT_ROOTS)
        # Exempt deferred shards have no later evaluator audit, so their Bernoulli numeric pass evidence stands;
        # non-exempt deferred shards still defer log_e to the evaluator's sidecar audit, and inline audits combine
        # re-search and numeric evidence.
        self.assertAlmostEqual(results["exempt"][3]["log_e"], PASS_LOG_E)
        self.assertLess(results["exempt"][3]["log_e"], 0.0)
        self.assertAlmostEqual(results["exempt without outputs"][3]["log_e"], PASS_LOG_E)
        self.assertIsNotNone(results["exempt inline"][3]["log_e"])
        self.assertIsNone(results["deferred full"][3]["log_e"])
        self.assertIsNotNone(results["full"][3]["log_e"])
        for name in ("full", "deferred full", "exempt inline", "exempt", "exempt without outputs"):
            self.assert_same_buffer(results["old hub"][0], results[name][0])

    def test_background_check_stands_in_for_the_foreground_and_keeps_rejections(self):
        actor, _, with_outputs = self.shard()
        exempt = dict(verification="exempt", audit="deferred")
        path = self.write(with_outputs, "bg.npz")

        def prepared_with(data):
            p = self.write(data, "prep.npz")
            prepared = prepare_shard(p, self.game, self.cfg, 400, complete=True)
            check = background_check(
                prepared, game=self.game, cfg=self.cfg, sha256=SHA, model_digest=DIGEST,
                load_model=lambda _: actor.model, audit=False, check_level="normal",
            )
            self.assertIsNotNone(check)
            from dataclasses import replace

            return replace(prepared, background=check)

        prepared = prepared_with(with_outputs)
        lease = self.lease(with_outputs, 400, **exempt)
        reference, ref_out, ref_buf, _ = self.ingest(with_outputs, lease, actor.model)
        verdict, out, buf, calls = self.ingest(with_outputs, lease, actor.model, prepared=prepared,
                                               digests={1: DIGEST})
        self.assertEqual(verdict, reference)
        self.assertAlmostEqual(reference["log_e"], PASS_LOG_E)
        self.assertAlmostEqual(verdict["log_e"], PASS_LOG_E)
        self.assertEqual(calls, [], "a shard checked in the background needs no forward in its round")
        self.assert_same_buffer(ref_buf, buf)
        self.assertGreater(out["verify_background_sec"], 0)
        self.assertEqual((out["verify_forward_sec"], ref_out["verify_background_sec"]), (0.0, 0.0))
        self.assertGreater(ref_out["verify_forward_sec"], 0)

        # Other weights, another policy or check level: the verdict's inputs differ, so the foreground checks again.
        for name, kwargs, lease_extra in (
            ("weights", dict(digests={1: "ef" * 32}), exempt),
            ("policy", dict(digests={1: DIGEST}), {"audit": "deferred"}),
            ("check level", dict(digests={1: DIGEST}), {**exempt, "check_level": "high"}),
        ):
            with self.subTest(name=name):
                v, o, _, calls = self.ingest(with_outputs, self.lease(with_outputs, 400, **lease_extra), actor.model,
                                             prepared=prepared, **kwargs)
                self.assertEqual(v["outcome"], "ingested", v)
                self.assertGreater(len(calls), 0)
                self.assertEqual(o["verify_background_sec"], 0.0)
                if name == "policy":
                    self.assertIsNone(v["log_e"])
                else:
                    self.assertAlmostEqual(v["log_e"], PASS_LOG_E)
        # A game already in the history changes only what is admitted: the background verdict stands.
        duplicate = {prepared.background.check.games[0].digest: None}
        v, o, b, calls = self.ingest(with_outputs, lease, actor.model, prepared=prepared, digests={1: DIGEST},
                                     recent=dict(duplicate))
        self.assertEqual((v["outcome"], v["games_skipped"]), ("ingested", 1), v)
        self.assertAlmostEqual(v["log_e"], PASS_LOG_E)
        self.assertEqual(calls, [])
        self.assertGreater(o["verify_background_sec"], 0)
        self.assertLess(b.total_rows_added, ref_buf.total_rows_added)
        self.assertEqual(v["games_verified"], reference["games_verified"] - 1)
        # When 100% of games in a passing exempt shard are duplicates, log_e stays None so duplicates cannot farm
        # negative CUSUM drift.
        all_duplicates = {g.digest: None for g in prepared.background.check.games}
        v_dup, _, b_dup, calls = self.ingest(with_outputs, lease, actor.model, prepared=prepared, digests={1: DIGEST},
                                             recent=dict(all_duplicates))
        self.assertEqual((v_dup["outcome"], v_dup["games_verified"], v_dup["log_e"]), ("ingested", 0, None), v_dup)
        self.assertEqual((b_dup.total_rows_added, calls), (0, []))

        # A shard that fails its background check is rejected with the same verdict and quarantine as in the
        # foreground, although its round never forwarded it.
        _, arrays = read_shard(path, self.game, self.cfg, 400)
        full = arrays["steps"]["mode"] != 0
        sizes = arrays["steps"]["pi_size"][full].astype(int) + 2
        starts = np.cumsum(sizes) - sizes
        bad_outputs = arrays[ROOT_OUTPUTS].copy()
        bad_outputs[starts + 1] = np.clip(bad_outputs[starts + 1] + 0.3, 0, 1)
        bad = {**with_outputs, ROOT_OUTPUTS: bad_outputs}
        bad_prepared = prepared_with(bad)
        expected, *_ = self.ingest(bad, self.lease(bad, 400, **exempt), actor.model)
        rejected_before = len(list(self.spool.rejected_dir.glob("*.npz")))
        got, got_out, got_buf, calls = self.ingest(bad, self.lease(bad, 400, **exempt), actor.model,
                                                   prepared=bad_prepared, digests={1: DIGEST})
        self.assertEqual((got["outcome"], got["reason_code"]), ("rejected", "numeric"), got)
        self.assertAlmostEqual(got["log_e"], FAIL_LOG_E)
        self.assertEqual(got, expected)
        self.assertEqual(calls, [])
        self.assertEqual((got_out["shards_consumed"], got_buf.total_rows_added), (0, 0))
        self.assertEqual(list(self.spool.incoming_dir.glob("*.npz")), [])
        self.assertEqual(len(list(self.spool.rejected_dir.glob("*.npz"))), rejected_before + 1)
        # Duplicates arriving after the background check cannot turn its numeric rejection into an ingest.
        dups = {g.digest: None for g in bad_prepared.background.check.games[:4]}
        again, again_out, again_buf, calls = self.ingest(bad, self.lease(bad, 400, **exempt), actor.model,
                                                         prepared=bad_prepared, digests={1: DIGEST}, recent=dups)
        self.assertEqual((again["outcome"], again["reason_code"], again["reason"]),
                         (got["outcome"], got["reason_code"], got["reason"]))
        self.assertAlmostEqual(again["log_e"], FAIL_LOG_E)
        self.assertEqual((again_out["shards_consumed"], again_buf.total_rows_added, calls), (0, 0, []))

    def test_exempt_cusum_heals_isolated_outliers_and_flags_persistent_faults(self):
        actor, _, with_outputs = self.shard()
        exempt = dict(verification="exempt", audit="deferred")
        _, arrays = read_shard(self.write(with_outputs, "cusum.npz"), self.game, self.cfg, 400)
        full = arrays["steps"]["mode"] != 0
        sizes = arrays["steps"]["pi_size"][full].astype(int) + 2
        starts = np.cumsum(sizes) - sizes
        bad_outputs = arrays[ROOT_OUTPUTS].copy()
        bad_outputs[starts + 1] = np.clip(bad_outputs[starts + 1] + 0.3, 0, 1)
        bad = {**with_outputs, ROOT_OUTPUTS: bad_outputs}

        threshold = math.log(1_000_000.0)

        def step_cusum(evidence, data):
            verdict, *_ = self.ingest(data, self.lease(data, 400, **exempt), actor.model)
            if verdict["log_e"] is not None:
                evidence = verdict["log_e"] + max(0.0, evidence)
            return evidence, verdict

        # One isolated numeric outlier (+ln(50)) followed by 6 passing exempt shards heals evidence back to <= 0.
        evidence = 0.0
        for _ in range(3):
            evidence, v_bad = step_cusum(evidence, bad)
            self.assertEqual((v_bad["outcome"], v_bad["reason_code"]), ("rejected", "numeric"))
            self.assertAlmostEqual(v_bad["log_e"], FAIL_LOG_E)
            self.assertLess(evidence, threshold)
            for _ in range(6):
                evidence, v_ok = step_cusum(evidence, with_outputs)
                self.assertEqual(v_ok["outcome"], "ingested")
                self.assertAlmostEqual(v_ok["log_e"], PASS_LOG_E)
            self.assertLessEqual(evidence, 0.0)

        # Persistent numeric failures still cross the quarantine threshold in 4 consecutive shards.
        evidence = 0.0
        for _ in range(4):
            evidence, _ = step_cusum(evidence, bad)
        self.assertGreater(evidence, threshold)

    def test_stage_batch_sees_only_the_rows_that_are_admitted(self):
        actor, payload, _ = self.shard()
        _, arrays = read_shard(self.write(payload, "plain.npz"), self.game, self.cfg, 400)
        staged = []

        def run(recent):
            staged.clear()
            batches, digests, verified, _ = verify_games(
                arrays, self.game, self.cfg, lambda _: actor.model, recent, check_level="normal",
                tau_play=actor.resolve_tau_play(), rng=np.random.default_rng(3),
                stage_batch=lambda batch: staged.append(batch) or batch,
            )
            return batches, digests, verified

        batches, digests, verified = run({})
        self.assertEqual(len(staged), len(batches))
        self.assertEqual(verified["games_verified"], len(digests))
        _, kept, _ = run(dict.fromkeys(digests[:3]))
        self.assertEqual((len(kept), len(staged)), (len(digests) - 3, len(digests) - 3))
        _, kept, verified = run(dict.fromkeys(digests))
        self.assertEqual((kept, staged, verified["games_verified"]), ([], [], 0))

    def test_dedup_never_changes_the_sample_or_the_verdict(self):
        actor, _, with_outputs = self.shard()
        _, arrays = read_shard(self.write(with_outputs, "s.npz"), self.game, self.cfg, 400)
        full = arrays["steps"]["mode"] != 0
        sizes = arrays["steps"]["pi_size"][full].astype(int) + 2
        starts = np.cumsum(sizes) - sizes
        # Some roots wrong: whether the spot sample hits two of them decides the verdict.
        partly = arrays[ROOT_OUTPUTS].copy()
        wrong = starts[::5] + 1
        partly[wrong] = np.where(partly[wrong] > 0.5, 0.0, 1.0)
        tampered = {**arrays, ROOT_OUTPUTS: partly}
        digests = [g.digest for g in shard_verification.check_games(
            tampered, self.game, self.cfg, lambda _: actor.model, check_level="normal", tau_play=actor.resolve_tau_play(),
            rng=shard_verification.shard_rng(SHA), audit=False, root_outputs=root_outputs_by_step(tampered),
        ).games]
        runs = []
        for recent in ({}, dict.fromkeys(digests[:4])):
            calls, patch = counting_forward()
            states = []
            real = shard_verification.forward

            def recording(*args, **kw):
                states.append([s for s in args[3]])
                return real(*args, **kw)

            with mock.patch.object(shard_verification, "forward", recording):
                batches, kept, verified, stats = verify_games(
                    tampered, self.game, self.cfg, lambda _: actor.model, recent, check_level="normal",
                    tau_play=actor.resolve_tau_play(), rng=shard_verification.shard_rng(SHA), audit=False,
                    root_outputs=root_outputs_by_step(tampered),
                )
            runs.append((states, stats["numeric_error"], stats["max_numeric_ratio"], kept))
        (states_all, error_all, ratio_all, kept_all), (states_dup, error_dup, ratio_dup, kept_dup) = runs
        self.assertEqual(states_all, states_dup, "the spot roots are drawn from the shard, not from its new games")
        self.assertEqual((error_all, ratio_all), (error_dup, ratio_dup))
        self.assertEqual(kept_dup, [d for d in kept_all if d not in digests[:4]])

    def test_background_check_is_cancellable_and_skips_shards_without_outputs(self):
        actor, payload, with_outputs = self.shard()
        stop = threading.Event()
        stop.set()
        prepared = prepare_shard(self.write(with_outputs, "c.npz"), self.game, self.cfg, 400, complete=True)
        with self.assertRaises(PrefetchCancelled):
            background_check(prepared, game=self.game, cfg=self.cfg, sha256=SHA, model_digest=DIGEST,
                             load_model=lambda _: actor.model, audit=False, check_level="normal", cancel_event=stop)
        plain = prepare_shard(self.write(payload, "d.npz"), self.game, self.cfg, 400, complete=True)
        self.assertIsNone(background_check(plain, game=self.game, cfg=self.cfg, sha256=SHA, model_digest=DIGEST,
                                           load_model=lambda _: actor.model, audit=False, check_level="normal"))


class BackgroundNetProbe:
    """Counts weight loads of a lent process-isolated network."""

    def __init__(self, net):
        self.net = net
        self.start_loads = net.load_count

    def loaded(self):
        return self.net.load_count > self.start_loads


class ExemptLearnRound(unittest.TestCase):
    OPTS = {"n_parallel_sp": 2, "n_evals_full": 4, "root_buf_cap": 320}

    def round_one(self, hub, run, root):
        """Learn round 1, play a shard with its weights and add the producer's root outputs (format 4)."""
        from minimax_flow.actor_weights import load_actor_weights
        from minimax_flow.test_hub_continual_eval import _learn_task, _selfplay_task

        cpu, opts = torch.device("cpu"), self.OPTS
        first = hub._handle_learn(_learn_task(root / "1", run, config_overrides=opts, upload_resume=False), cpu)
        actor = root / "1" / "actor.pt"
        play = _selfplay_task(root, run, actor, "sample", model_round=1, target_evals=1300, config_overrides=opts)
        res = hub._handle_selfplay(play, cpu)
        setup = hub.resolve_run_setup(run, opts, cpu)
        vcfg = hub._resolve_shard_cfg(run, setup.cfg, opts, opts, model_path=actor, device=cpu)
        producer = _build_gumbel_model_and_eval(setup.game, vcfg, cpu)[0].eval()
        producer.load_state_dict(load_actor_weights(actor))
        with np.load(play["output_shard_path"], allow_pickle=False) as z:
            payload = dict(z)
        _, arrays = read_shard(play["output_shard_path"], setup.game, vcfg, 1300, complete=True)
        payload = with_root_outputs(payload, producer_outputs(arrays, setup.game, vcfg, producer))
        path = root / "exempt.npz"
        np.savez(path, **payload)
        return first, actor, res, setup, vcfg, path

    def test_a_late_thread_never_writes_into_the_next_rounds_network(self):
        """Codex's race: an earlier round's prefetch thread, slow to read its weights, outlives the 5 s join."""
        from minimax_flow.test_hub_continual_eval import _run_meta
        from scripts import run_hub_task as hub

        run = _run_meta("othello4", "mini", samples_per_round=512)
        cpu = torch.device("cpu")
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            executor = hub.HubExecutor()
            token = hub._active.set(executor)
            try:
                _, actor, _, setup, vcfg, path = self.round_one(hub, run, root)
                # Other weights for the late thread: had it shared the network, the shard would fail its spot check.
                other = root / "other.pt"
                weights = {k: v + 0.05 * torch.randn_like(v) if v.is_floating_point() else v
                           for k, v in hub.load_actor_weights(actor).items()}
                torch.save(weights, other)
                info = dict(verification="exempt", audit="deferred", check_level="normal", model_round=1,
                            model_path=str(actor), model_sha256=DIGEST, config_overrides=self.OPTS, shard_format=4)
                release, reading = threading.Event(), threading.Event()
                real_rpc = hub.BackgroundNet._rpc

                def slow_for_other(net_self, request, cancel_event=None):
                    if request[0] == "load" and Path(request[3]) == other:
                        reading.set()
                        release.wait(30)
                    return real_rpc(net_self, request, cancel_event=cancel_event)

                def check(net, extra):
                    prepared = prepare_shard(path, setup.game, vcfg, 1300, complete=True)
                    return hub._background_check_prefetched(
                        net, prepared, {**info, **extra}, SHA, run=run, cfg=setup.cfg, overrides=self.OPTS,
                        game=setup.game, device=cpu, unpack_cfg=vcfg, cancel_event=None,
                    ).background

                with mock.patch.object(hub.BackgroundNet, "_rpc", slow_for_other):
                    late_net = executor.lend_background_net(setup.game, setup.cfg)
                    late = threading.Thread(target=lambda: check(late_net, dict(model_path=str(other), model_sha256="ef" * 32)))
                    late.start()
                    self.assertTrue(reading.wait(30))
                    # The next round starts while the late thread is still reading.
                    net = executor.lend_background_net(setup.game, setup.cfg)
                    self.assertIsNot(net, late_net)
                    self.assertIsNone(check(net, {}).error)
                    release.set()
                    late.join(30)
                    self.assertFalse(late.is_alive())
                    executor.return_background_net(late_net)
                    # The late read has completed: this round's network still holds this round's weights.
                    again = check(net, {})
                self.assertIsNone(again.error)
                self.assertIsNone(again.check.numeric_error)
                executor.return_background_net(net)
                self.assertIs(executor.idle_background_net, net)
            finally:
                executor.close()
                hub._active.reset(token)

    def test_learn_round_uses_the_background_check_and_reports_its_time_apart(self):
        from minimax_flow.test_hub_continual_eval import _learn_task, _run_meta
        from scripts import run_hub_task as hub

        run = _run_meta("othello4", "mini", samples_per_round=512)
        opts = self.OPTS
        cpu = torch.device("cpu")
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            executor = hub.HubExecutor()
            token = hub._active.set(executor)
            try:
                first, actor, res, setup, vcfg, path = self.round_one(hub, run, root)

                # A lease of a later round carries newer run counters; the verification config must not change with
                # them, or no background result could ever be reused.
                later = {**run, "current_round": run.get("current_round", 0) + 7, "total_rows": run.get("total_rows", 0) + 50_000,
                         "total_evals": run.get("total_evals", 0) + 10**7, "total_games": run.get("total_games", 0) + 900,
                         "sample_credit": 4321}
                later_setup = hub.resolve_run_setup(later, opts, cpu)
                self.assertEqual(later_setup.cfg, setup.cfg)
                self.assertEqual(hub._resolve_shard_cfg(later, later_setup.cfg, opts, opts, model_path=actor, device=cpu), vcfg)

                # What the prefetch thread does while the previous round trains: it owns a network lent on the
                # training thread, built without moving the process RNG.
                info = dict(verification="exempt", audit="deferred", check_level="normal", model_round=1,
                            model_path=str(actor), model_sha256=DIGEST, config_overrides=opts, shard_format=4)
                rng_state = torch.random.get_rng_state()
                net = executor.lend_background_net(setup.game, setup.cfg)
                self.assertTrue(torch.equal(rng_state, torch.random.get_rng_state()))
                prepared = prepare_shard(path, setup.game, vcfg, 1300, complete=True)
                prepared = hub._background_check_prefetched(
                    net, prepared, info, SHA, run=run, cfg=setup.cfg, overrides=opts, game=setup.game,
                    device=cpu, unpack_cfg=vcfg, cancel_event=None,
                )
                self.assertIsNotNone(prepared.background)
                self.assertIsNone(prepared.background.error)
                fresh = BackgroundNetProbe(net)
                for skipped in ({**info, "verification": "full"}, {**info, "model_path": str(root / "missing.pt")},
                                {**info, "shard_format": 3}):
                    untouched = prepare_shard(path, setup.game, vcfg, 1300, complete=True)
                    self.assertIs(hub._background_check_prefetched(
                        fresh.net, untouched, skipped, SHA, run=run, cfg=setup.cfg, overrides=opts, game=setup.game,
                        device=cpu, unpack_cfg=vcfg, cancel_event=None,
                    ), untouched)
                self.assertFalse(fresh.loaded(), "no weights are loaded for a shard the background will not check")
                executor.return_background_net(net)
                executor.store_prefetched_shard((run["id"], int(run["epoch"]), SHA, 1300, setup.game.name), prepared)

                shard = dict(shard_id="s1", path=str(path), sha256=SHA, model_round=1, producer_epoch=0,
                             target_evals=1300, check_level="normal", config_overrides=opts, audit="deferred",
                             verification="exempt", shard_format=4,
                             **{k: res[k] for k in ("rows_count", "model_rounds", "evals_spent")})
                metrics = {}
                measured = hub._measurements.set(metrics)
                calls, patch = counting_forward()
                try:
                    with patch:
                        learned = hub._handle_learn(
                            _learn_task(root / "2", run, shards=[shard],
                                        verify_models=[dict(round=1, path=str(actor), sha256=DIGEST)],
                                        from_round=1, target_round=2, session_id=first["session_id"],
                                        upload_resume=False, config_overrides=opts),
                            cpu,
                        )
                finally:
                    hub._measurements.reset(measured)
                (verdict,) = learned["shard_verdicts"]
                self.assertEqual(verdict["outcome"], "ingested", verdict)
                self.assertAlmostEqual(verdict["log_e"], PASS_LOG_E)
                self.assertGreater(learned["rows_added"], 0)
                self.assertEqual(calls, [], "the round itself never forwards the prechecked shard")
                self.assertGreater(metrics["verify_background"], 0.0)
                self.assertEqual(metrics["verify"]["forward"], 0.0)
            finally:
                executor.close()
                hub._active.reset(token)

    def test_background_check_concurrent_with_dynamo_autocast_does_not_deadlock(self):
        """Process-isolated bfloat16 spot checks never contend with main-thread torch._dynamo + autocast."""
        from minimax_flow.test_hub_continual_eval import _run_meta
        from scripts import run_hub_task as hub

        run = _run_meta("othello4", "mini", samples_per_round=512)
        cpu = torch.device("cpu")
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            executor = hub.HubExecutor()
            token = hub._active.set(executor)
            try:
                _, actor, _, setup, vcfg, path = self.round_one(hub, run, root)
                # Build a bfloat16 exempt shard so the background worker actually enters torch.autocast("cpu", bfloat16).
                with np.load(path, allow_pickle=False) as z:
                    payload = dict(z)
                steps = payload["steps"].copy()
                steps["precision"][:] = 1  # bfloat16
                payload["steps"] = steps
                producer = _build_gumbel_model_and_eval(setup.game, vcfg, cpu)[0].eval()
                producer.load_state_dict(hub.load_actor_weights(actor))
                bf16_path = root / "exempt_bf16.npz"
                np.savez(bf16_path, **payload)
                _, arrays = read_shard(bf16_path, setup.game, vcfg, 1300, complete=True)
                self.assertIn(1, arrays["steps"]["precision"])
                np.savez(bf16_path, **with_root_outputs(payload, producer_outputs(arrays, setup.game, vcfg, producer)))

                info = dict(verification="exempt", audit="deferred", check_level="normal", model_round=1,
                            model_path=str(actor), model_sha256=DIGEST, config_overrides=self.OPTS, shard_format=4)
                net = executor.lend_background_net(setup.game, setup.cfg)
                errors = []
                started = threading.Event()
                stop = threading.Event()
                checks_done = 0

                def bg_loop():
                    nonlocal checks_done
                    try:
                        while not stop.is_set() or checks_done < 2:
                            prepared = prepare_shard(bf16_path, setup.game, vcfg, 1300, complete=True)
                            res = hub._background_check_prefetched(
                                net, prepared, info, SHA, run=run, cfg=setup.cfg, overrides=self.OPTS,
                                game=setup.game, device=cpu, unpack_cfg=vcfg, cancel_event=None,
                            )
                            self.assertIsNotNone(res.background)
                            self.assertIsNone(res.background.error)
                            checks_done += 1
                            started.set()
                            if checks_done >= 8:
                                break
                    except BaseException as exc:
                        errors.append(exc)
                        started.set()

                bg = threading.Thread(target=bg_loop, daemon=True)
                bg.start()
                self.assertTrue(started.wait(30), "background worker failed to start within 30s")

                # Exercise torch._dynamo FakeTensor tracing + autocast concurrently while bg_loop runs bfloat16 checks.
                mod = torch.nn.Sequential(torch.nn.Linear(32, 32), torch.nn.ReLU(), torch.nn.Linear(32, 16))
                compiled = torch.compile(mod, backend="eager")
                for _ in range(4):
                    torch._dynamo.reset()
                    x = torch.randn(8, 32)
                    with torch.autocast("cpu", dtype=torch.bfloat16):
                        y = compiled(x)
                    self.assertEqual(tuple(y.shape), (8, 16))

                stop.set()
                bg.join(timeout=30)
                self.assertFalse(bg.is_alive(), "background check deadlocked during concurrent dynamo + autocast")
                self.assertEqual(errors, [])
                self.assertGreaterEqual(checks_done, 2)

                # Verify crash recovery: killing the worker process causes holding() to transparently reload weights.
                self.assertIsNotNone(net._proc)
                net._proc.kill()
                net._proc.wait(timeout=5)
                prepared = prepare_shard(bf16_path, setup.game, vcfg, 1300, complete=True)
                recovered = hub._background_check_prefetched(
                    net, prepared, info, SHA, run=run, cfg=setup.cfg, overrides=self.OPTS,
                    game=setup.game, device=cpu, unpack_cfg=vcfg, cancel_event=None,
                )
                self.assertIsNotNone(recovered.background)
                self.assertIsNone(recovered.background.error)
                executor.return_background_net(net)
            finally:
                executor.close()
                hub._active.reset(token)


if __name__ == "__main__":
    unittest.main()
