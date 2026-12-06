import unittest
from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import patch

import torch

from minimax_flow.pb_bvw import _build_gumbel_model_and_eval, select_amp_dtype
from scripts import hub_eval_inference
from scripts.hub_eval_inference import LadderInference
from scripts.run_hub_task import resolve_run_setup


class LadderInferenceTest(unittest.TestCase):
    def test_pascal_enables_graphs_and_maxwell_keeps_original_search(self):
        agent = SimpleNamespace(model=object(), select_actions_batch=lambda states, *, max_batch: states)
        with patch.object(torch.cuda, "get_device_capability", return_value=(6, 1)):
            pascal_inf = LadderInference("xiangqi", torch.device("cuda"))
        self.assertTrue(pascal_inf.enabled)

        with patch.object(torch.cuda, "get_device_capability", return_value=(5, 2)):
            maxwell_inf = LadderInference("xiangqi", torch.device("cuda"))
        self.assertFalse(maxwell_inf.enabled)
        self.assertEqual(maxwell_inf.select_actions(agent, [3], max_batch=16), [3])

    def test_capture_oom_retries_with_original_model_and_disables_graphs(self):
        model = torch.nn.Linear(2, 1)
        model.arch = "u_dw_ray"
        inputs = torch.ones((1, 2))
        agent = SimpleNamespace(model=model)
        calls = []

        def search(states, *, max_batch, synchronize=True):
            calls.append((max_batch, synchronize))
            if agent.model is model:
                return model(states)
            return agent.model(states, states, tau=1.0)

        agent.select_actions_batch = search
        with (
            patch.object(hub_eval_inference, "BoardTransformer", torch.nn.Linear),
            patch.object(torch.cuda, "get_device_capability", return_value=(7, 5)),
            patch.object(torch.cuda, "device", return_value=nullcontext()),
            patch.object(torch.cuda, "empty_cache") as empty_cache,
            patch.object(LadderInference, "_capture", side_effect=torch.cuda.OutOfMemoryError("capture")) as capture,
            self.assertLogs(hub_eval_inference.__name__, level="WARNING"),
        ):
            inference = LadderInference("xiangqi", torch.device("cuda"))
            model_forward = model.forward

            def forward(states, legal=None, **kwargs):
                self.assertFalse(model.training)
                return model_forward(states)

            with patch.object(model, "forward", forward):
                result = inference.select_actions(agent, inputs, max_batch=16)
            torch.testing.assert_close(result, model(inputs))
            self.assertIs(agent.model, model)
            self.assertTrue(model.training)
            self.assertFalse(inference.enabled)
            self.assertIsNone(inference._model)
            self.assertIsNone(inference._graph_pool)
            torch.testing.assert_close(inference.select_actions(agent, inputs, max_batch=16), result)
            capture.assert_called_once()
            empty_cache.assert_called_once()
        self.assertEqual(calls, [(16, False), (16, True)])

    def test_warmup_error_still_synchronizes_caller_stream(self):
        class FakeStream:
            def __init__(self):
                self.waited = []

            def wait_stream(self, other):
                self.waited.append(other)

        side_stream = FakeStream()
        caller_stream = FakeStream()

        def failing_model(*args, **kwargs):
            raise torch.cuda.OutOfMemoryError("warmup")

        with (
            patch.object(torch.cuda, "get_device_capability", return_value=(7, 5)),
            patch.object(torch.cuda, "Stream", return_value=side_stream),
            patch.object(torch.cuda, "current_stream", return_value=caller_stream),
            patch.object(torch.cuda, "stream", return_value=nullcontext()),
            patch.object(torch.cuda, "graph_pool_handle", return_value="pool"),
            patch.object(torch.cuda, "CUDAGraph") as cuda_graph,
            patch.object(torch.amp, "autocast", return_value=nullcontext()),
        ):
            inference = LadderInference("xiangqi", torch.device("cuda"))
            inference._model = failing_model
            tokens = torch.zeros((2, 90), dtype=torch.int64)
            legal = torch.ones((2, 2086), dtype=torch.bool)
            with self.assertRaises(torch.cuda.OutOfMemoryError):
                inference._capture(tokens, legal, bucket=4, kwargs={"tau": 1.0})
        self.assertEqual(side_stream.waited, [caller_stream])
        self.assertEqual(caller_stream.waited, [side_stream])
        cuda_graph.return_value.assert_not_called()

    def test_waves_larger_than_the_biggest_graph_are_split(self):
        sizes = []

        def replay(inference, tokens, legal, kwargs):
            sizes.append(len(tokens))
            return {"log_pi": tokens * 2, "v": tokens[:, 0]}

        with (
            patch.object(torch.cuda, "get_device_capability", return_value=(7, 5)),
            patch.object(torch.cuda, "device", return_value=nullcontext()),
            patch.object(LadderInference, "_replay", replay),
        ):
            inference = LadderInference("xiangqi", torch.device("cuda"))
            tokens = torch.arange(326).unsqueeze(1)
            out = inference(tokens, tokens, tau=1.0)
        self.assertTrue(inference.enabled)
        self.assertEqual(sizes, [128, 128, 70])
        self.assertTrue(torch.equal(out["log_pi"], tokens * 2))
        self.assertTrue(torch.equal(out["v"], tokens[:, 0]))

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA unavailable")
    @torch.no_grad()
    def test_full_size_graph_replays_current_weights_after_switching(self):
        device = torch.device("cuda:0")
        if torch.cuda.get_device_capability(device) < (6, 0):
            self.skipTest("CUDA graph ladder requires SM 6.0 or later")
        run = dict(game="xiangqi", arm="XQ_b6c512", seed=17, samples_per_round=2048)
        setup = resolve_run_setup(run, {}, device)
        models = [_build_gumbel_model_and_eval(setup.game, setup.cfg, device)[0].eval() for _ in range(2)]
        models[1].v_head.bias[2] = 1.0
        inference = LadderInference("xiangqi", device)
        state = setup.game.initial_state()
        tokens = torch.as_tensor(setup.game.encode_tokens(state), device=device).unsqueeze(0)
        legal = torch.as_tensor(setup.game.legal_mask(state), device=device).unsqueeze(0)
        dtype, _ = select_amp_dtype(device)
        for rows in (1, 5, 16, 79, 128):
            bucket = next(b for b in inference.buckets if b >= rows)
            previous = None
            for model in (*models, models[0]):
                with self.subTest(rows=rows, model=models.index(model)):
                    inference._source = model
                    amp_ctx = torch.amp.autocast("cuda", dtype=dtype) if dtype is not None else nullcontext()
                    with amp_ctx:
                        actual = inference(tokens.repeat(rows, 1), legal.repeat(rows, 1), tau=1.0)
                        expected = model(tokens.repeat(bucket, 1), legal.repeat(bucket, 1), tau=1.0)
                    self.assertTrue(inference.enabled)
                    for key in ("log_pi", "v"):
                        torch.testing.assert_close(actual[key], expected[key][:rows].cpu())
                    if previous is not None:
                        self.assertFalse(torch.equal(actual["v"], previous))
                    previous = actual["v"]
        self.assertIsNotNone(inference._graph_pool)
        self.assertEqual(len(inference._graphs), 5)
