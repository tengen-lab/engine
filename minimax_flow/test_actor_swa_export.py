"""Unit tests for short-window SWA/EMA actor export, shrink reset, hot-patch overrides, and shard verification."""
from __future__ import annotations

from dataclasses import asdict
import json
from pathlib import Path
import tempfile
import unittest

import torch

from minimax_flow.actor_weights import (
    load_actor_weights,
    read_actor_config,
    read_actor_metadata,
    save_actor_weights,
)
from minimax_flow.distributed import ActorSpool, publish_actor_model, publish_actor_model_file
from minimax_flow.games import GAMES
from minimax_flow.idea30_kit import compute_file_sha256
from minimax_flow.pb_bvw import (
    PBBVWConfig,
    _build_gumbel_model_and_eval,
    apply_continual_selfplay_preset,
    should_reset_swa_on_scale_change,
    train_gumbel_az,
)
import scripts.hub_import as hub_import
import scripts.run_hub_task as hub
from minimax_flow.test_hub_sessions import _learn_task, _run_meta, _selfplay_task


class TestActorSwaExport(unittest.TestCase):
    def test_should_reset_swa_on_scale_change_boundary_rules(self) -> None:
        self.assertTrue(should_reset_swa_on_scale_change(128, 24, 3260))
        self.assertTrue(should_reset_swa_on_scale_change(128, 24, 25))
        # When accumulated count <= new_scale, buffer is already an exact equal-weight average since warmup.
        self.assertFalse(should_reset_swa_on_scale_change(128, 24, 24))
        self.assertFalse(should_reset_swa_on_scale_change(128, 24, 10))
        self.assertFalse(should_reset_swa_on_scale_change(24, 24, 200))
        self.assertFalse(should_reset_swa_on_scale_change(24, 48, 200))
        self.assertTrue(should_reset_swa_on_scale_change(24, 0, 10))
        self.assertFalse(should_reset_swa_on_scale_change(0, 24, 0))

    def test_save_actor_weights_swa_readonly_non_mutating_and_sidecar_header(self) -> None:
        game = GAMES["othello4"]
        cfg = PBBVWConfig(
            arch="transformer",
            d_model=32,
            n_heads=4,
            depth=2,
            compile_eval=False,
            compile_train=False,
            swa_scale=24,
            publish_swa_actor=True,
        )
        model, _, _ = _build_gumbel_model_and_eval(game, cfg, torch.device("cpu"))
        orig_ptrs = [p.data_ptr() for p in model.parameters()]
        orig_vals = [p.detach().clone() for p in model.parameters()]
        swa_params = [p.detach().float().clone() * 0.5 + 0.125 for p in model.parameters()]

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            raw_fp = root / "raw.safetensors"
            swa_fp_1 = root / "swa1.safetensors"
            swa_fp_2 = root / "swa2.safetensors"

            save_actor_weights(raw_fp, model, game.name, "mini", cfg)
            save_actor_weights(swa_fp_1, model, game.name, "mini", cfg, swa_params=swa_params, swa_count=7)
            save_actor_weights(swa_fp_2, model, game.name, "mini", cfg, swa_params=swa_params, swa_count=7)

            # Model parameters and addresses must remain completely untouched.
            for p, ptr, ref in zip(model.parameters(), orig_ptrs, orig_vals, strict=True):
                self.assertEqual(p.data_ptr(), ptr)
                self.assertTrue(torch.equal(p, ref))

            self.assertEqual(compute_file_sha256(swa_fp_1), compute_file_sha256(swa_fp_2))
            self.assertNotEqual(compute_file_sha256(raw_fp), compute_file_sha256(swa_fp_1))

            meta_raw = read_actor_metadata(raw_fp)
            meta_swa = read_actor_metadata(swa_fp_1)
            self.assertEqual(meta_raw["weights_source"], "raw")
            self.assertEqual(meta_raw["swa_count"], "0")
            self.assertEqual(meta_swa["weights_source"], "swa")
            self.assertEqual(meta_swa["swa_count"], "7")

            loaded_swa = load_actor_weights(swa_fp_1)
            for (name, _), sp in zip(model.named_parameters(), swa_params, strict=True):
                self.assertTrue(torch.equal(loaded_swa[name], sp.to(dtype=torch.bfloat16)))

            # Actor-side publish_actor_model_file must read real source from artifact header, not lease cfg.
            wrong_lease_cfg = PBBVWConfig(
                arch="transformer",
                d_model=32,
                n_heads=4,
                depth=2,
                swa_scale=128,
                publish_swa_actor=False,
            )
            spool_meta = publish_actor_model_file(
                root / "actor_spool",
                model_path=swa_fp_1,
                round_idx=5,
                cum_evals=1000,
                game=game,
                arm_name="mini",
                cfg=wrong_lease_cfg,
                tau_play=0.25,
            )
            self.assertEqual(spool_meta["weights_source"], "swa")
            self.assertEqual(spool_meta["swa_count"], 7)
            self.assertEqual(spool_meta["swa_scale"], 24)

    def test_resolve_run_setup_swa_overrides_and_recipe_defaults(self) -> None:
        dev = torch.device("cpu")
        xq_run = _run_meta("xiangqi", "XQ_b3c320", samples_per_round=1024)
        gm_run = _run_meta("gomoku15_multirule", "GM15_b3c320", samples_per_round=1024)

        # Continual preset defaults remain conservative (128 / publish off).
        s_xq = hub.resolve_run_setup(xq_run, {}, dev)
        self.assertEqual(s_xq.cfg.swa_scale, 128)
        self.assertFalse(s_xq.cfg.publish_swa_actor)
        s_gm = hub.resolve_run_setup(gm_run, {}, dev)
        self.assertEqual(s_gm.cfg.swa_scale, 128)
        self.assertFalse(s_gm.cfg.publish_swa_actor)

        # Explicit short-window overrides pass through without being clobbered by continual preset.
        s_xq_ov = hub.resolve_run_setup(xq_run, {"swa_scale": 24, "publish_swa_actor": "on"}, dev)
        self.assertEqual(s_xq_ov.cfg.swa_scale, 24)
        self.assertTrue(s_xq_ov.cfg.publish_swa_actor)
        s_gm_ov = hub.resolve_run_setup(gm_run, {"swa_scale": 24, "publish_swa_actor": "off"}, dev)
        self.assertEqual(s_gm_ov.cfg.swa_scale, 24)
        self.assertFalse(s_gm_ov.cfg.publish_swa_actor)

        # Guardrails: reject bools, invalid words, and implicit 128-round publishing.
        for bad_ov in (
            {"swa_scale": True},
            {"swa_scale": -1},
            {"swa_scale": "24"},
            {"publish_swa_actor": True},
            {"publish_swa_actor": "auto"},
            {"publish_swa_actor": "on"},
            {"swa_scale": 0, "publish_swa_actor": "on"},
        ):
            with self.subTest(bad_ov=bad_ov), self.assertRaises(ValueError):
                hub.resolve_run_setup(xq_run, bad_ov, dev)

    def test_local_spool_swa_fallback_and_restart_preserves_existing_round_file(self) -> None:
        game = GAMES["othello4"]
        dev = torch.device("cpu")
        cfg = PBBVWConfig(
            arch="transformer",
            d_model=32,
            n_heads=4,
            depth=2,
            lr=1.0e-3,
            node_batch_size=8,
            td_batch_size=8,
            n_parallel_sp=2,
            n_evals_full=4,
            p_full_search=0.5,
            field_weight=0.0,
            field_balance_mode="fixed",
            use_proof_bounds=False,
            value_bins=3,
            train_fast_value_field=False,
            value_loss_weight=0.35,
            root_buf_cap=128,
            compile_eval=False,
            compile_train=False,
            swa_scale=4,
            swa_every=1,
            swa_start_round=2,
            publish_swa_actor=True,
        )
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            save_dir = root / "save"
            spool_dir = root / "spool"
            spool = ActorSpool(spool_dir)
            train_gumbel_az(
                game,
                cfg,
                seed=7,
                rounds=3,
                evals_per_round=160,
                train_steps_per_round=1,
                device=dev,
                save_dir=save_dir,
                arm_name="swa_local",
                eval_every=1,
                checkpoint_every=1,
                resume=False,
                actor_spool_dir=spool_dir,
            )
            # Round 1 is before swa_start_round=2 -> falls back to raw.
            r1_meta = read_actor_metadata(spool.models_dir / "round_1.safetensors")
            r2_meta = read_actor_metadata(spool.models_dir / "round_2.safetensors")
            r3_meta = read_actor_metadata(spool.models_dir / "round_3.safetensors")
            self.assertEqual(r1_meta["weights_source"], "raw")
            self.assertEqual(r1_meta["swa_count"], "0")
            self.assertEqual(r2_meta["weights_source"], "swa")
            self.assertEqual(r2_meta["swa_count"], "1")
            self.assertEqual(r3_meta["weights_source"], "swa")
            self.assertEqual(r3_meta["swa_count"], "2")

            r3_sha_before = compute_file_sha256(spool.models_dir / "round_3.safetensors")

            # Simulate a torn publish crash: latest weight was atomically replaced by an abandoned round while
            # latest_actor_model.json still says round=3 (stale/corrupt latest weight vs round=3 json).
            # Unlink first so the hard-linked round_3 archive remains intact, matching atomic os.replace().
            spool.model_path.unlink()
            spool.model_path.write_bytes(b"torn_abandoned_round4_weights")
            self.assertEqual(json.loads(spool.model_json_path.read_text(encoding="utf-8"))["round"], 3)

            observed_before_r4: list[tuple[int, str]] = []
            orig_publish = __import__("minimax_flow.distributed", fromlist=["publish_actor_model"]).publish_actor_model

            def _spy_publish(*args, **kwargs):
                if kwargs.get("round_idx") == 4:
                    cur_meta = json.loads(spool.model_json_path.read_text(encoding="utf-8"))
                    observed_before_r4.append((int(cur_meta["round"]), compute_file_sha256(spool.model_path)))
                return orig_publish(*args, **kwargs)

            # Resume in local spool mode with shrunk window (4 -> 1): existing round_3 artifact must NOT be overwritten.
            shrunk_cfg = PBBVWConfig(**{**asdict(cfg), "swa_scale": 1})
            from unittest import mock

            with mock.patch("minimax_flow.distributed.publish_actor_model", side_effect=_spy_publish):
                train_gumbel_az(
                    game,
                    shrunk_cfg,
                    seed=7,
                    rounds=4,
                    evals_per_round=160,
                    train_steps_per_round=1,
                    device=dev,
                    save_dir=save_dir,
                    arm_name="swa_local",
                    eval_every=1,
                    checkpoint_every=1,
                    resume=True,
                    actor_spool_dir=spool_dir,
                )
            self.assertEqual(observed_before_r4, [(3, r3_sha_before)])
            self.assertEqual(compute_file_sha256(spool.models_dir / "round_3.safetensors"), r3_sha_before)
            r4_meta = read_actor_metadata(spool.models_dir / "round_4.safetensors")
            self.assertEqual(r4_meta["weights_source"], "swa")
            self.assertEqual(r4_meta["swa_count"], "1")
            self.assertEqual(json.loads(spool.model_json_path.read_text(encoding="utf-8"))["round"], 4)

    def test_eval_resume_kl_exact_formula_includes_negative_terms(self) -> None:
        import math
        from scripts.eval_resume_swa_vs_raw import measure_root_distribution_shift

        class _FixedModel(torch.nn.Module):
            def __init__(self, logits_vec: list[float]) -> None:
                super().__init__()
                self.register_buffer("logits_vec", torch.tensor(logits_vec, dtype=torch.float32))

            def forward(self, tokens: torch.Tensor, legal_mask: torch.Tensor, *, tau: float = 1.0):
                bsz = tokens.shape[0]
                u = self.logits_vec.unsqueeze(0).expand(bsz, -1).masked_fill(~legal_mask, -1e9)
                v = torch.zeros(bsz, dtype=torch.float32)
                return {"u": u, "v": v}

        class _DummyGame:
            def encode_tokens(self, _st):
                return [0, 0]

            def legal_mask(self, _st):
                return [True, True, False]

        # A = (0.5, 0.5), B = (0.75, 0.25) => KL(B||A) = 0.75*ln(1.5) + 0.25*ln(0.5) ≈ 0.1308120359
        m_a = _FixedModel([0.0, 0.0, 10.0])
        m_b = _FixedModel([math.log(3.0), 0.0, 10.0])
        res = measure_root_distribution_shift(_DummyGame(), [None], m_a, m_b, torch.device("cpu"))
        expected_kl_ba = 0.75 * math.log(1.5) + 0.25 * math.log(0.5)
        expected_kl_ab = 0.5 * math.log(0.5 / 0.75) + 0.5 * math.log(0.5 / 0.25)
        self.assertAlmostEqual(res["kl_b_to_a"], expected_kl_ba, places=6)
        self.assertAlmostEqual(res["kl_a_to_b"], expected_kl_ab, places=6)

    def test_hot_patch_vs_cold_resume_swa_shrink_identical_and_cross_transition_verification(self) -> None:
        run = _run_meta("othello4", "mini", samples_per_round=512)
        run["milestone_interval"] = 0
        dev = torch.device("cpu")
        base_ov = {"n_parallel_sp": 1, "n_evals_full": 4, "swa_scale": 4, "publish_swa_actor": "off"}
        short_ov = {"n_parallel_sp": 1, "n_evals_full": 4, "swa_scale": 2, "publish_swa_actor": "on"}
        off_ov = {"n_parallel_sp": 1, "n_evals_full": 4, "swa_scale": 0, "publish_swa_actor": "off"}

        # Use swa_start_round=1 so SWA activates immediately on mini test runs.
        orig_resolve = hub.resolve_run_setup

        def _resolve_start1(run_arg, ov_arg, dev_arg):
            setup = orig_resolve(run_arg, ov_arg, dev_arg)
            setup.cfg.swa_start_round = 1
            return setup

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            executor_warm = hub.HubExecutor()
            token = hub._active.set(executor_warm)
            hub.resolve_run_setup = _resolve_start1
            try:
                # Rounds 1..4 with swa_scale=4, publish_swa_actor=off (builds swa_count=4).
                sid = None
                prev_actor = None
                prev_round = 0
                shards_by_round: dict[int, dict] = {}
                actors_by_round: dict[int, Path] = {}
                resume_r4: Path | None = None

                for target_r in (1, 2, 3, 4):
                    r_dir = root / "warm" / f"r{target_r}"
                    shards = [shards_by_round[prev_round]] if prev_round > 0 else []
                    verify_models = [dict(round=prev_round, path=str(prev_actor))] if prev_round > 0 else []
                    res = hub._handle_learn(
                        _learn_task(
                            r_dir,
                            run,
                            shards=shards,
                            verify_models=verify_models,
                            from_round=prev_round,
                            target_round=target_r,
                            session_id=sid,
                            upload_resume=(target_r == 4),
                            config_overrides=base_ov,
                        ),
                        dev,
                    )
                    sid = res["session_id"]
                    actor_fp = r_dir / "actor.pt"
                    actors_by_round[target_r] = actor_fp
                    self.assertEqual(read_actor_metadata(actor_fp)["weights_source"], "raw")
                    if target_r == 4:
                        resume_r4 = r_dir / "resume.pt"
                    sp_task = _selfplay_task(
                        root / "sp", run, actor_fp, f"sp_r{target_r}", target_evals=1300, model_round=target_r, config_overrides=base_ov,
                    )
                    sp = hub._handle_selfplay(sp_task, dev)
                    shards_by_round[target_r] = dict(
                        shard_id=f"s_r{target_r}",
                        path=sp_task["output_shard_path"],
                        model_round=target_r,
                        producer_epoch=0,
                        target_evals=1300,
                        config_overrides=base_ov,
                        **{k: sp[k] for k in ("rows_count", "model_rounds", "evals_spent")},
                    )
                    prev_actor = actor_fp
                    prev_round = target_r

                assert resume_r4 is not None
                ck4 = torch.load(resume_r4, map_location="cpu", weights_only=False)
                self.assertEqual(ck4["swa_scale"], 4)
                # Round 1 had 0 shards -> 0 train steps; rounds 2..4 applied 3 SWA updates (min(3, 4) > 2 triggers reset).
                self.assertEqual(ck4["swa_count"], 3)
                self.assertIsNotNone(ck4["swa_params"])

                # Warm path Round 5: in-place hot-patch shrink 4 -> 2 + publish_swa_actor=on, ingesting raw r4 shard.
                warm_r5_dir = root / "warm" / "r5"
                res_w5 = hub._handle_learn(
                    _learn_task(
                        warm_r5_dir,
                        run,
                        shards=[shards_by_round[4]],
                        verify_models=[dict(round=4, path=str(actors_by_round[4]))],
                        from_round=4,
                        target_round=5,
                        session_id=sid,
                        upload_resume=True,
                        config_overrides=short_ov,
                    ),
                    dev,
                )
                self.assertEqual(res_w5["session_id"], sid)
                self.assertEqual(res_w5["shard_verdicts"][0]["outcome"], "ingested")
                warm_actor5 = warm_r5_dir / "actor.pt"
                self.assertEqual(read_actor_metadata(warm_actor5)["weights_source"], "swa")
                self.assertEqual(read_actor_metadata(warm_actor5)["swa_count"], "1")
                self.assertEqual(read_actor_config(warm_actor5)["swa_scale"], 2)

                # Produce a shard from the newly published SWA r5 weights.
                sp5_task = _selfplay_task(
                    root / "sp", run, warm_actor5, "sp_r5_swa", target_evals=1300, model_round=5, config_overrides=short_ov,
                )
                sp5 = hub._handle_selfplay(sp5_task, dev)
                shard_r5_swa = dict(
                    shard_id="s_r5_swa",
                    path=sp5_task["output_shard_path"],
                    model_round=5,
                    producer_epoch=0,
                    target_evals=1300,
                    config_overrides=short_ov,
                    **{k: sp5[k] for k in ("rows_count", "model_rounds", "evals_spent")},
                )

                # Also generate a lagging r4 raw shard to verify both raw (r4) and SWA (r5) shards in the same round.
                sp4_lag_task = _selfplay_task(
                    root / "sp", run, actors_by_round[4], "sp_r4_lag", target_evals=1300, model_round=4, config_overrides=base_ov,
                )
                sp4_lag = hub._handle_selfplay(sp4_lag_task, dev)
                shard_r4_lag = dict(
                    shard_id="s_r4_lag",
                    path=sp4_lag_task["output_shard_path"],
                    model_round=4,
                    producer_epoch=0,
                    target_evals=1300,
                    config_overrides=base_ov,
                    **{k: sp4_lag[k] for k in ("rows_count", "model_rounds", "evals_spent")},
                )

                # Warm path Round 6: ingests BOTH lagging r4 raw shard and new r5 SWA shard.
                warm_r6_dir = root / "warm" / "r6"
                res_w6 = hub._handle_learn(
                    _learn_task(
                        warm_r6_dir,
                        run,
                        shards=[shard_r4_lag, shard_r5_swa],
                        verify_models=[
                            dict(round=4, path=str(actors_by_round[4])),
                            dict(round=5, path=str(warm_actor5)),
                        ],
                        from_round=5,
                        target_round=6,
                        session_id=sid,
                        upload_resume=True,
                        config_overrides=short_ov,
                    ),
                    dev,
                )
                self.assertEqual([v["outcome"] for v in res_w6["shard_verdicts"]], ["ingested", "ingested"])
                warm_actor6 = warm_r6_dir / "actor.pt"
                self.assertEqual(read_actor_metadata(warm_actor6)["weights_source"], "swa")
                self.assertEqual(read_actor_metadata(warm_actor6)["swa_count"], "2")

                # Hot-disable SWA (swa_scale=0) on Round 7: clears buffer & falls back to raw.
                sp6_task = _selfplay_task(
                    root / "sp", run, warm_actor6, "sp_r6_swa", target_evals=1300, model_round=6, config_overrides=short_ov,
                )
                sp6 = hub._handle_selfplay(sp6_task, dev)
                shard_r6_swa = dict(
                    shard_id="s_r6_swa",
                    path=sp6_task["output_shard_path"],
                    model_round=6,
                    producer_epoch=0,
                    target_evals=1300,
                    config_overrides=short_ov,
                    **{k: sp6[k] for k in ("rows_count", "model_rounds", "evals_spent")},
                )
                warm_r7_dir = root / "warm" / "r7"
                res_w7 = hub._handle_learn(
                    _learn_task(
                        warm_r7_dir,
                        run,
                        shards=[shard_r6_swa],
                        verify_models=[dict(round=6, path=str(warm_actor6))],
                        from_round=6,
                        target_round=7,
                        session_id=sid,
                        upload_resume=True,
                        config_overrides=off_ov,
                    ),
                    dev,
                )
                self.assertEqual(res_w7["shard_verdicts"][0]["outcome"], "ingested")
                self.assertEqual(read_actor_metadata(warm_r7_dir / "actor.pt")["weights_source"], "raw")
                self.assertEqual(read_actor_metadata(warm_r7_dir / "actor.pt")["swa_count"], "0")
                ck7 = torch.load(warm_r7_dir / "resume.pt", map_location="cpu", weights_only=False)
                self.assertIsNone(ck7["swa_params"])
                self.assertEqual(ck7["swa_count"], 0)

                # Cold path Rounds 5..6 from the exact same r4 resume.pt: must be bitwise identical to warm path!
                executor_cold = hub.HubExecutor()
                token_cold = hub._active.set(executor_cold)
                try:
                    cold_r5_dir = root / "cold" / "r5"
                    res_c5 = hub._handle_learn(
                        _learn_task(
                            cold_r5_dir,
                            run,
                            shards=[shards_by_round[4]],
                            verify_models=[dict(round=4, path=str(actors_by_round[4]))],
                            from_round=4,
                            target_round=5,
                            resume_path=str(resume_r4),
                            session_id=None,
                            upload_resume=True,
                            config_overrides=short_ov,
                        ),
                        dev,
                    )
                    cold_actor5 = cold_r5_dir / "actor.pt"
                    self.assertEqual(compute_file_sha256(cold_actor5), compute_file_sha256(warm_actor5))

                    cold_r6_dir = root / "cold" / "r6"
                    res_c6 = hub._handle_learn(
                        _learn_task(
                            cold_r6_dir,
                            run,
                            shards=[shard_r4_lag, shard_r5_swa],
                            verify_models=[
                                dict(round=4, path=str(actors_by_round[4])),
                                dict(round=5, path=str(cold_actor5)),
                            ],
                            from_round=5,
                            target_round=6,
                            session_id=res_c5["session_id"],
                            upload_resume=True,
                            config_overrides=short_ov,
                        ),
                        dev,
                    )
                    self.assertEqual([v["outcome"] for v in res_c6["shard_verdicts"]], ["ingested", "ingested"])
                    cold_actor6 = cold_r6_dir / "actor.pt"
                    self.assertEqual(compute_file_sha256(cold_actor6), compute_file_sha256(warm_actor6))

                    ck_w6 = torch.load(warm_r6_dir / "resume.pt", map_location="cpu", weights_only=False)
                    ck_c6 = torch.load(cold_r6_dir / "resume.pt", map_location="cpu", weights_only=False)
                    self.assertEqual(ck_w6["swa_count"], 2)
                    self.assertEqual(ck_c6["swa_count"], 2)
                    for tw, tc in zip(ck_w6["swa_params"], ck_c6["swa_params"], strict=True):
                        self.assertTrue(torch.equal(tw, tc))

                    # Negative verification check: verifying SWA r6 shard against mismatched raw r4 weights must reject.
                    audit_res = hub._handle_verify_shards(
                        {
                            "run": run,
                            "shards": [shard_r6_swa],
                            "verify_models": [dict(round=6, path=str(actors_by_round[4]), sha256="wrong_raw_for_r6")],
                            "config_overrides": short_ov,
                        },
                        dev,
                    )
                    self.assertEqual(audit_res["shard_verdicts"][0]["outcome"], "rejected")
                finally:
                    for sess in list(executor_cold.sessions.values()):
                        sess["rounds"].close()
                    hub._active.reset(token_cold)
            finally:
                hub.resolve_run_setup = orig_resolve
                for sess in list(executor_warm.sessions.values()):
                    sess["rounds"].close()
                hub._active.reset(token)

    def test_hub_import_swa_shrink_resets_and_exports_raw_while_same_window_exports_swa(self) -> None:
        run = _run_meta("othello4", "mini", samples_per_round=512)
        dev = torch.device("cpu")
        base_ov = {"n_parallel_sp": 1, "n_evals_full": 4, "swa_scale": 4, "publish_swa_actor": "off"}

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            setup_src = hub.resolve_run_setup(run, base_ov, dev)
            setup_src.cfg.swa_start_round = 1
            save_dir = root / "src"
            res = train_gumbel_az(
                setup_src.game,
                setup_src.cfg,
                seed=run["seed"],
                rounds=3,
                evals_per_round=160,
                train_steps_per_round=setup_src.train_steps,
                device=dev,
                save_dir=save_dir,
                arm_name=setup_src.save_tag,
                eval_every=1,
                checkpoint_every=1,
                resume=False,
            )
            resume_fp = save_dir / f"{setup_src.game.name}_{setup_src.save_tag}_resume.pt"
            meta_fp = save_dir / f"{setup_src.game.name}_{setup_src.save_tag}_meta.json"
            ck = torch.load(resume_fp, map_location="cpu", weights_only=False)
            self.assertEqual(ck["swa_count"], 3)
            meta = {
                **asdict(setup_src.cfg),
                "game": run["game"],
                "arm_short": run["arm"],
                "arm": setup_src.save_tag,
                "seed": run["seed"],
                "continual": True,
                "completed_rounds": 3,
                "train_steps": setup_src.train_steps,
            }
            meta_fp.write_text(json.dumps(meta), encoding="utf-8")
            run_import = {
                **run,
                "total_evals": int(ck["cum_evals"]),
                "total_games": int(ck["n_trajs"]),
                "total_rows": int(ck["buf"]["total_rows_added"]),
            }

            # Case 1: import while shrinking swa_scale (4 -> 2) with publish_swa_actor=on -> resets buffer & exports raw.
            ov_shrink = {"n_parallel_sp": 1, "n_evals_full": 4, "swa_scale": 2, "publish_swa_actor": "on"}
            setup_shrink = hub.resolve_run_setup(run_import, ov_shrink, dev)
            setup_shrink.cfg.swa_start_round = 1
            out_actor_1 = root / "imp_shrink_actor.safetensors"
            out_resume_1 = root / "imp_shrink_resume.pt"
            hub_import.prepare_import(
                {
                    "run": run_import,
                    "round": 3,
                    "source_resume": str(resume_fp),
                    "meta": str(meta_fp),
                    "config_overrides": ov_shrink,
                    "output_actor_model_path": str(out_actor_1),
                    "output_resume_path": str(out_resume_1),
                },
                setup_shrink,
            )
            self.assertEqual(read_actor_metadata(out_actor_1)["weights_source"], "raw")
            self.assertEqual(read_actor_metadata(out_actor_1)["swa_count"], "0")
            ck_imp_1 = torch.load(out_resume_1, map_location="cpu", weights_only=False)
            self.assertEqual(ck_imp_1["swa_scale"], 2)
            self.assertEqual(ck_imp_1["swa_count"], 0)
            self.assertIsNone(ck_imp_1["swa_params"])

            # Case 2: import keeping swa_scale=4 with publish_swa_actor=on -> preserves buffer & exports SWA.
            ov_keep = {"n_parallel_sp": 1, "n_evals_full": 4, "swa_scale": 4, "publish_swa_actor": "on"}
            setup_keep = hub.resolve_run_setup(run_import, ov_keep, dev)
            setup_keep.cfg.swa_start_round = 1
            out_actor_2 = root / "imp_keep_actor.safetensors"
            out_resume_2 = root / "imp_keep_resume.pt"
            hub_import.prepare_import(
                {
                    "run": run_import,
                    "round": 3,
                    "source_resume": str(resume_fp),
                    "meta": str(meta_fp),
                    "config_overrides": ov_keep,
                    "output_actor_model_path": str(out_actor_2),
                    "output_resume_path": str(out_resume_2),
                },
                setup_keep,
            )
            self.assertEqual(read_actor_metadata(out_actor_2)["weights_source"], "swa")
            self.assertEqual(read_actor_metadata(out_actor_2)["swa_count"], "3")
            ck_imp_2 = torch.load(out_resume_2, map_location="cpu", weights_only=False)
            self.assertEqual(ck_imp_2["swa_scale"], 4)
            self.assertEqual(ck_imp_2["swa_count"], 3)
            self.assertIsNotNone(ck_imp_2["swa_params"])


if __name__ == "__main__":
    unittest.main()
