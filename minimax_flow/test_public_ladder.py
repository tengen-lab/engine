import gc
import hashlib
import json
import math
import sys
import tempfile
import threading
import time
import unittest
import weakref
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
from pathlib import Path
from unittest import mock

import numpy as np
import torch

from minimax_flow import ladder_network
from minimax_flow.ladder_network import (
    GpuBatchExecutor,
    NetworkPool,
    NetworkServer,
    SparseEvalCache,
    _CaptureGate,
    _CudaGraphRunner,
    _eval_model_lean,
    _precast_trunk_weights,
    canonicalize_symmetry_batch,
    default_nn_threads,
    resolve_inference_dtype,
    uncanonicalize_log_pi,
)
from minimax_flow.model import BoardTransformer
from minimax_flow.pb_bvw import GumbelSearchAgent
from minimax_flow.symmetry import maybe_game_symmetry
from minimax_flow.xiangqi import XiangqiGame
from minimax_flow.xiangqi_engines import EnginePlayer, EnginePool, EngineSpec, board_fen, play_game, shift_ranks
from scripts.public_ladder import (
    ELO,
    Hub,
    HubHTTPError,
    PendingUploadQueue,
    checkpoint_evals,
    checkpoint_key,
    checkpoint_players,
    choose,
    fit,
    group_leases,
    load_engines,
    next_opening,
    next_scheduled_pair,
    offer_evals,
    play_leased_group,
    play_pair,
    read_records,
    retired,
    run_distributed,
    sync_distributed_checkpoints,
    tally,
    unique,
)
from minimax_flow.script_runner import run_script

REPO = Path(__file__).resolve().parents[1]

# Plays the first legal reply from a script, in either rank numbering, and records the commands it received.
FAKE = '''
import sys
protocol, shift, replies = sys.argv[1], int(sys.argv[2]), sys.argv[3].split(",")
for line in sys.stdin:
    words = line.split()
    if words == [protocol]: print(protocol + "ok", flush=True)
    elif words == ["isready"]: print("readyok", flush=True)
    elif words[0] == "position":
        if "moves" in words: played, last = len(words) - words.index("moves") - 1, words[-1]
        elif words[2:3] and " w " not in line: last = ""
        else: played, last = 0, ""
    elif words[0] == "go":
        reply = replies[played // 2] if played // 2 < len(replies) else ""
        if played and shift and "0" in (last[1], last[3:4]) and "10" not in last: reply = "a0a0"
        print("bestmove " + reply if reply else ("nobestmove" if protocol == "ucci" else "bestmove (none)"), flush=True)
    elif words == ["quit"]: break
'''


def spec(replies, protocol="uci", first_rank=0):
    return EngineSpec([sys.executable, "-u", "-c", FAKE, protocol, str(first_rank), ",".join(replies)], "nodes 1", protocol, first_rank=first_rank)


class PublicLadderTests(unittest.TestCase):
    def test_ranks_translate_both_ways(self):
        assert shift_ranks("h2e2", 1) == "h3e3"
        assert shift_ranks("a9a0", 1) == "a10a1"
        assert shift_ranks("a10a1", -1) == "a9a0"
        with self.assertRaises(ValueError):
            shift_ranks("O-O", 1)

    def test_players_speak_both_protocols_and_a_missing_move_resigns(self):
        game = XiangqiGame(max_moves=0)
        with EnginePlayer(spec(["h2e2", "h0g2"], "ucci")) as red, EnginePlayer(spec(["h10g8"], first_rank=1)) as black:
            result = play_game(game, red, black, [])
        assert result["moves"] == ["h2e2", "h9g7", "h0g2"]
        assert (result["red_score"], result["end"]) == (1.0, "resign")
        state = game.initial_state()
        for move, action in zip(result["moves"], result["actions"], strict=True):
            assert game.uci_to_action(state, move) == action
            state = game.step(state, action)

    def test_the_board_after_a_game_prefix_matches_the_referee(self):
        game, state = XiangqiGame(max_moves=0), None
        opening = ["h2e2", "h9g7", "h0g2", "i9h9", "e2e6", "g7e6"]
        for n in range(len(opening) + 1):
            state = game.initial_state()
            for move in opening[:n]:
                state = game.step(state, game.uci_to_action(state, move))
            rebuilt = game.from_fen(board_fen(opening[:n]))
            assert np.array_equal(game.encode_tokens(state), game.encode_tokens(rebuilt))
            assert set(game.legal_actions(state)) == set(game.legal_actions(rebuilt))

    def test_a_ucci_engine_that_calls_its_own_draw_is_asked_again(self):
        class Player(EnginePlayer):
            def __init__(self):
                self.spec, self.asked = EngineSpec(["x"], "nodes 1", "ucci"), []

            def _search(self, position):
                self.asked.append(position)
                return None if "moves" in position else "a3a4"

        player = Player()
        assert player.best_move(["h2e2", "h9g7"]) == "a3a4"
        assert player.asked[1] == f"position fen {board_fen(['h2e2', 'h9g7'])}"

    def test_an_illegal_move_forfeits(self):
        with EnginePlayer(spec(["a0a9"])) as red, EnginePlayer(spec(["h9g7"])) as black:
            result = play_game(XiangqiGame(max_moves=0), red, black, [])
        assert (result["red_score"], result["end"], result["moves"]) == (0.0, "illegal_move", [])

    def test_fit_recovers_ratings_and_stays_finite_on_sweeps(self):
        true = dict(a=0.0, b=150.0, c=400.0)
        win = lambda x, y: 1 / (1 + 10 ** ((true[y] - true[x]) / 400))
        ids = list(true)
        theta, cov = fit(ids, {(x, y): (4000 * win(x, y), 4000) for x, y in (("a", "b"), ("b", "c"))})
        assert np.allclose(ELO * (theta - theta[0]), [0, 150, 400], atol=3)
        assert np.allclose(cov.sum(0), 0, atol=1e-6)
        theta, cov = fit(["a", "b"], {("a", "b"): (40.0, 40)})
        assert 0 < ELO * (theta[0] - theta[1]) < 1000 and math.isfinite(cov[0, 0])

    def test_pairing_introduces_everyone_then_prefers_informative_games(self):
        ids = ["a", "b", "c"]
        assert choose(ids, {}, {}, 100) == ("a", "b")
        assert choose(ids, {("a", "b"): (1, 2)}, {("a", "c"): 2}, 100) == ("b", "c")
        assert choose(ids, {p: (50.0, 100) for p in (("a", "b"), ("a", "c"), ("b", "c"))}, {}, 100) is None
        # a, b and c are well measured 300 Elo apart; a newcomer that drew with b should meet b again.
        played = {("a", "b"): (15.0, 100), ("b", "c"): (15.0, 100), ("a", "c"): (3.0, 100), ("a", "d"): (0.0, 2), ("b", "d"): (1.0, 2), ("c", "d"): (2.0, 2)}
        assert choose(["a", "b", "c", "d"], played, {}, 200) == ("b", "d")
        assert choose(["a", "b", "c", "d"], played, {("b", "d"): 198}, 200) != ("b", "d")

    def test_tally_counts_both_colours(self):
        games = [dict(red="b", black="a", red_score=1.0), dict(red="a", black="b", red_score=0.5)]
        assert tally(games) == {("a", "b"): (0.5, 2)}

    def test_a_restart_fills_the_gap_left_by_games_that_finished_out_of_order(self):
        game = lambda red, black, opening, score=1.0: dict(red=red, black=black, opening=opening, red_score=score)
        records = [game("a", "b", 1), game("b", "a", 1), game("a", "b", 0)]
        assert next_opening(records, ("a", "b"), set(), 50) == 0
        assert next_opening(records, ("a", "b"), {0}, 50) == 2
        assert unique([*records, game("a", "b", 1, 0.0)]) == records

    def test_a_cut_off_last_line_is_dropped(self):
        tmp_path = Path(self.enterContext(tempfile.TemporaryDirectory()))
        log, record = tmp_path / "games.jsonl", dict(red="a", black="b", opening=0)
        log.write_text(json.dumps(record) + "\n" + '{"red":"b","bl')
        assert read_records(log) == [record]
        assert log.read_text() == json.dumps(record) + "\n"
        assert read_records(tmp_path / "missing") == []

    def test_a_crashing_engine_keeps_the_finished_game(self):
        played = []

        def open_player(name):
            if name == "b" and played:
                raise RuntimeError("exited")
            return EnginePlayer(spec(["h2e2", "h0g2"] if name == "a" else ["h9g7"]))

        records, error = play_pair(open_player, ("a", "b"), 3, [])
        assert error is None and [(r["red"], r["opening"]) for r in records] == [("a", 3), ("b", 3)]
        played.append(1)
        assert isinstance(play_pair(open_player, ("a", "b"), 3, [])[1], RuntimeError)
        assert choose(["a", "b"], {}, {}, 100, {("a", "b")}) is None

    def test_the_network_pool_evicts_only_idle_checkpoints(self):
        closed = []

        class Server:
            def __init__(self, name):
                self.name = name

            def close(self):
                closed.append(self.name)

        pool = NetworkPool(Server, limit=2)
        with pool.player("a"), pool.player("b"):
            with pool.player("c"):
                assert closed == []
        with pool.player("d"):
            assert len(closed) == 2
        with pool.player("d") as player:
            assert player.server.name == "d"

    def test_engine_list_is_complete_and_ids_are_unique(self):
        specs, players = load_engines(REPO / "data" / "public_ladder_xiangqi.json", Path("/engines"))
        assert len(specs) == len(players) == len({p["id"] for p in players})
        assert all(s.command[0].startswith(("/engines", sys.executable)) and s.limit.split()[1].isdigit() for s in specs.values())
        assert all(p["details"]["license"] and p["details"]["source"].startswith("https://") for p in players)

    def test_upload_resumes_after_a_failure(self):
        tmp_path = Path(self.enterContext(tempfile.TemporaryDirectory()))
        config = tmp_path / "worker.json"
        config.write_text(json.dumps({"hub_url": "http://hub/", "api_token": "secret"}))
        hub, sent = Hub(config), []
        record = dict(red="a", black="b", red_score=1.0, end="rules", actions=[1], red_ms=1.0, black_ms=2.0, at="2026-12-04T00:00:00+00:00")
        records = [{**record, "opening": i} for i in range(50)]

        def call(path, body):
            if len(sent) == 1:
                sent.append(None)
                raise ConnectionError
            sent.append([g["opening"] for g in body["games"]])

        self.enterContext(mock.patch.object(hub, "call", call))
        players = [dict(id="a"), dict(id="b"), dict(id="unused")]
        with self.assertRaises(ConnectionError):
            hub.upload(tmp_path, records, players, {})
        hub.upload(tmp_path, records, players, {})
        assert sent == [list(range(40)), None, list(range(40, 50))]

    def test_a_generation_plays_the_search_budgets_the_hub_fixed_for_it(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            blob = b"weights"
            src = root / "w.pt.zst"
            src.write_bytes(blob)
            sha = hashlib.sha256(blob).hexdigest()
            base = {"run_id": "run_a", "title": "t", "arm": "XQ_b6c512", "seed": 1, "sha256": sha, "download": src.as_uri()}
            offers = [{**base, "milestone": 2080, "evals": [64, 800]}, {**base, "milestone": 2112, "evals": [129, 1025, 129]}, {**base, "milestone": 7}]
            active: dict = {}
            sync_distributed_checkpoints(root / "cache", offers, [32], lambda entry: None, active, set())
            self.assertEqual({k: v["evals"] for k, v in active.items()},
                             {"run_a:r2080": [64, 800], "run_a:r2112": [129, 1025], "run_a:r7": [32]})
            self.assertEqual([p["id"] for p in checkpoint_players([active["run_a:r2112"]])],
                             ["run_a:r2112@e129", "run_a:r2112@e1025"])
        for bad in ([], [0], ["129"], 129):
            with self.assertRaises(ValueError):
                offer_evals({"run_id": "run_a", "milestone": 1, "evals": bad}, [64])

    def test_each_search_budget_of_a_checkpoint_is_a_player(self):
        entry = dict(run_id="run_x", title="X", arm="XQ_b6c512", milestone=752, evals=[64, 800])
        assert [p["id"] for p in checkpoint_players([entry])] == ["run_x:r752@e64", "run_x:r752@e800"]

    def test_only_the_newest_checkpoints_of_a_run_keep_playing(self):
        entry = lambda run, milestone: dict(run_id=run, title="X", arm="XQ_b6c512", milestone=milestone, evals=[64])
        resting = retired([entry("a", 64), entry("a", 192), entry("b", 64), entry("a", 128)])
        assert resting == {"a:r64@e64"}
        assert retired([entry("a", 64), entry("b", 64)], {"a"}) == {"a:r64@e64"}
        assert choose(["a:r64@e64", "x", "y"], {}, {}, 100, resting=resting) == ("x", "y")
        assert choose(["a:r64@e64", "x"], {}, {}, 100, resting=resting) is None

    def test_a_checkpoint_enters_once_it_is_far_enough_ahead(self):
        tmp_path = Path(self.enterContext(tempfile.TemporaryDirectory()))
        config = tmp_path / "worker.json"
        config.write_text(json.dumps({"hub_url": "http://hub/", "api_token": "secret"}))
        (tmp_path / "blob").write_bytes(b"weights")
        offer = dict(run_id="a", title="X", arm="XQ_b6c512", seed=1, sha256=hashlib.sha256(b"weights").hexdigest(), download=(tmp_path / "blob").as_uri())
        hub, entered = Hub(config), []
        for milestone in (800, 848, 864, 912, 928):
            self.enterContext(mock.patch.object(hub, "call", lambda path, m=milestone: {"archived": ["b"], "checkpoints": [offer | {"milestone": m}]}))
            hub.admit_checkpoints(tmp_path, entered, [64], lambda entry: None)
        assert [c["milestone"] for c in entered] == [800, 864, 928]
        assert hub.archived == {"b"}

    def test_sparse_eval_cache_roundtrip_lru_and_mask_guard(self):
        cache = SparseEvalCache(max_entries=2)
        toks = np.array([[1, 2, 3], [4, 5, 6], [7, 8, 9]], dtype=np.uint8)
        masks = np.array(
            [
                [True, False, True, False],
                [False, True, False, True],
                [True, True, False, False],
            ],
            dtype=bool,
        )
        lps = np.array(
            [
                [-0.5, -1e9, -0.9, -1e9],
                [-1e9, -0.2, -1e9, -1.7],
                [-0.3, -1.4, -1e9, -1e9],
            ],
            dtype=np.float32,
        )
        vs = np.array([0.25, -0.5, 0.75], dtype=np.float32)

        _, _, misses, keys = cache.lookup_batch(toks[:2], masks[:2], tau=1.0, n_iters=None)
        assert misses == [0, 1]
        cache.store_batch(keys, masks[:2], lps[:2], vs[:2])
        assert len(cache) == 2

        # Hit row 0 to refresh its LRU position, then insert row 2 which must evict row 1.
        got_lp, got_v, misses, _ = cache.lookup_batch(toks[:1], masks[:1], tau=1.0, n_iters=None)
        assert misses == []
        assert np.array_equal(got_lp[0], lps[0])
        assert float(got_v[0]) == 0.25

        _, _, misses, keys2 = cache.lookup_batch(toks[2:], masks[2:], tau=1.0, n_iters=None)
        cache.store_batch(keys2, masks[2:], lps[2:], vs[2:])
        assert len(cache) == 2

        _, _, misses_evicted, _ = cache.lookup_batch(toks[1:2], masks[1:2], tau=1.0, n_iters=None)
        assert misses_evicted == [0]

        # Mismatched legal mask for an identical token key must not reuse stale sparse logits.
        wrong_mask = np.array([[True, True, False, False]], dtype=bool)
        _, _, misses_mask, _ = cache.lookup_batch(toks[:1], wrong_mask, tau=1.0, n_iters=None)
        assert misses_mask == [0]
        assert cache.hits == 1 and cache.misses == 5

    def test_gpu_batch_executor_merges_concurrent_waves_and_deduplicates(self):
        class CountingModel(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.w = torch.nn.Parameter(torch.zeros(1))
                self.calls = []

            def forward(self, tokens, legal, tau=1.0, **kwargs):
                self.calls.append(len(tokens))
                scores = tokens[:, :4].float() * 0.1
                masked = scores.masked_fill(~legal, -1e9)
                log_pi = (masked - torch.logsumexp(masked, dim=-1, keepdim=True)).masked_fill(~legal, -1e9)
                v = tokens[:, 0].float() * 0.01
                return {"log_pi": log_pi, "v": v}

        model = CountingModel().eval()
        cache = SparseEvalCache(max_entries=1024)
        executor = GpuBatchExecutor(torch.device("cpu"), max_batch=32, batch_wait_s=0.05, use_cuda_graphs=False)
        try:
            tok_a = np.array([[1, 2, 3, 4], [5, 6, 7, 8]], dtype=np.uint8)
            tok_b = np.array([[1, 2, 3, 4], [9, 1, 2, 3]], dtype=np.uint8)  # row 0 duplicates tok_a[0]
            mask = np.array([[True, True, False, True], [True, False, True, True]], dtype=bool)
            barrier = threading.Barrier(2)

            def run_one(toks):
                with executor.active_search("ckpt-1"):
                    barrier.wait()
                    return executor.submit_wave("ckpt-1", model, cache, toks, mask, tau=1.0, n_iters=None)

            with ThreadPoolExecutor(2) as pool:
                fa = pool.submit(run_one, tok_a)
                fb = pool.submit(run_one, tok_b)
                lp_a, v_a = fa.result()
                lp_b, v_b = fb.result()

            # Both waves merged into one batch and deduplicated 4 rows down to 3 unique positions.
            assert model.calls == [3]
            assert np.allclose(lp_a[0], lp_b[0]) and float(v_a[0]) == float(v_b[0])

            # Repeated query hits cache completely without invoking the model again.
            _, _, miss_idx, _ = cache.lookup_batch(tok_a, mask, tau=1.0, n_iters=None)
            assert miss_idx == []
        finally:
            executor.close()

    @staticmethod
    def _tiny_xq_model(game: XiangqiGame, seed: int) -> BoardTransformer:
        torch.manual_seed(seed)
        model = BoardTransformer(
            game,
            arch="u_dw_ray",
            d_outer_override=64,
            d_inner_override=64,
            ffn_hidden_override=64,
            n_outer_override=1,
            n_heads_override=2,
            n_registers=2,
            value_bins=3,
            pos_mode="edge_dist",
            cond_mode="sc_ada",
            cond_norm=False,
            agg_mode="softmax",
            geom_mode="rope_2d",
            use_cls_pool=True,
        ).eval()
        # Break zero-init ties across outer blocks and heads so logits are distinct (like a trained checkpoint).
        with torch.no_grad():
            for name, p in model.named_parameters():
                if p.ndim >= 2 and (float(p.abs().max()) == 0.0 or name.startswith(("move_q", "move_k", "v_head"))):
                    p.normal_(0.0, 0.15)
        return model

    def test_lean_eval_matches_full_board_transformer_forward(self):
        game = XiangqiGame(max_moves=0)
        model = self._tiny_xq_model(game, seed=7)
        states = [game.initial_state(), game.step(game.initial_state(), game.uci_to_action(game.initial_state(), "h2e2"))]
        toks = torch.from_numpy(np.stack([game.encode_tokens(s) for s in states], axis=0))
        msks = torch.from_numpy(np.stack([game.legal_mask(s) for s in states], axis=0))
        with torch.no_grad():
            full = model(toks, msks, tau=1.0)
            lean = _eval_model_lean(model, toks, msks, tau=1.0)
        torch.testing.assert_close(lean["log_pi"], full["log_pi"], atol=1e-6, rtol=1e-6)
        torch.testing.assert_close(lean["v"], full["v"], atol=1e-6, rtol=1e-6)

    def test_network_server_matches_baseline_gumbel_search_across_budgets(self):
        game = XiangqiGame(max_moves=0)
        model = self._tiny_xq_model(game, seed=11)
        state0 = game.initial_state()
        state1 = game.step(state0, game.uci_to_action(state0, "h2e2"))
        baseline_8 = GumbelSearchAgent(game, model, torch.device("cpu"), budget_evals=8, max_considered_actions=16, use_proof_bounds=True)
        baseline_24 = GumbelSearchAgent(game, model, torch.device("cpu"), budget_evals=24, max_considered_actions=16, use_proof_bounds=True)
        expected = {
            (8, state0): baseline_8.select_action(state0),
            (24, state0): baseline_24.select_action(state0),
            (24, state1): baseline_24.select_action(state1),
        }

        server = NetworkServer(
            Path("unused"),
            arm="XQ_b6c512",
            seed=11,
            evals=8,
            device=torch.device("cpu"),
            max_batch=32,
            use_cuda_graphs=False,
            model=model,
        )
        assert server.symmetry is None  # default keeps strict equivalence without mirror canonicalization
        try:
            with ThreadPoolExecutor(3) as pool:
                f0 = pool.submit(server.select, state0, evals=8)
                f1 = pool.submit(server.select, state0, evals=24)
                f2 = pool.submit(server.select, state1, evals=24)
                assert f0.result() == expected[(8, state0)]
                assert f1.result() == expected[(24, state0)]
                assert f2.result() == expected[(24, state1)]
            # Concurrent calls either deduplicated in-wave or hit cache directly; a new budget on state0 must hit cache.
            assert server.eval_cache.hits > 0 or server._executor.dedup_saved > 0
            hits_before = server.eval_cache.hits
            baseline_12 = GumbelSearchAgent(game, model, torch.device("cpu"), budget_evals=12, max_considered_actions=16, use_proof_bounds=True)
            assert server.select(state0, evals=12) == baseline_12.select_action(state0)
            assert server.eval_cache.hits > hits_before
        finally:
            server.close()

    def test_cuda_graph_runner_supports_pascal_splits_waves_and_falls_back_on_oom(self):
        model = torch.nn.Linear(4, 2).eval()
        model.arch = "u_dw_ray"
        toks = np.ones((300, 4), dtype=np.uint8)
        masks = np.ones((300, 2), dtype=bool)
        sizes = []

        def fake_replay(self_runner, source, t, m, *, tau, n_iters):
            sizes.append(len(t))
            return np.zeros((len(t), m.shape[1]), dtype=np.float32), np.ones(len(t), dtype=np.float32)

        with (
            mock.patch.object(torch.cuda, "is_available", return_value=True),
            mock.patch.object(torch.cuda, "get_device_capability", return_value=(6, 1)),
            mock.patch.object(torch.cuda, "device", return_value=nullcontext()),
            mock.patch.object(ladder_network, "BoardTransformer", torch.nn.Linear),
            mock.patch.object(_CudaGraphRunner, "_replay", fake_replay),
        ):
            runner = _CudaGraphRunner(torch.device("cuda"), enabled=True)
            assert runner.enabled is True
            lp, v = runner.forward_numpy(model, toks, masks, tau=1.0)
            assert sizes == [128, 128, 44]
            assert lp.shape == (300, 2) and v.shape == (300,)

        # OOM during capture must disable graphs cleanly and retry via eager.
        with (
            mock.patch.object(torch.cuda, "is_available", return_value=True),
            mock.patch.object(torch.cuda, "get_device_capability", return_value=(6, 1)),
            mock.patch.object(torch.cuda, "device", return_value=nullcontext()),
            mock.patch.object(torch.cuda, "empty_cache") as empty_cache,
            mock.patch.object(ladder_network, "BoardTransformer", torch.nn.Linear),
            mock.patch.object(_CudaGraphRunner, "_replay", side_effect=torch.cuda.OutOfMemoryError("oom")),
            mock.patch.object(
                _CudaGraphRunner,
                "_eager",
                return_value=(np.zeros((2, 2), dtype=np.float32), np.zeros(2, dtype=np.float32)),
            ) as eager,
            self.assertLogs(ladder_network.__name__, level="WARNING"),
        ):
            runner = _CudaGraphRunner(torch.device("cuda"), enabled=True)
            lp, v = runner.forward_numpy(model, toks[:2], masks[:2], tau=1.0)
            assert runner.enabled is False
            assert lp.shape == (2, 2) and v.shape == (2,)
            eager.assert_called_once()
            empty_cache.assert_called_once()

    def test_network_pool_shares_one_checkpoint_across_eval_budgets(self):
        loaded, closed = [], []

        class FakeServer:
            def __init__(self, key):
                self.key = key
                loaded.append(key)

            def close(self):
                closed.append(self.key)

        pool = NetworkPool(FakeServer, limit=1, key_of=checkpoint_key, evals_of=checkpoint_evals)
        with pool.player("run_a:r64@e64") as p64, pool.player("run_a:r64@e800") as p800:
            assert p64.server is p800.server
            assert (p64.evals, p800.evals) == (64, 800)
            assert loaded == ["run_a:r64"]
            with pool.player("run_a:r128@e64") as p128:
                assert closed == []
                assert p128.server.key == "run_a:r128"
        # After both r64 budgets exit, loading a third checkpoint evicts idle r64 and r128.
        with pool.player("run_a:r192@e64"):
            assert set(closed) == {"run_a:r64", "run_a:r128"}
        pool.close()

    def test_next_scheduled_pair_decouples_gpu_and_cpu_workers(self):
        ids = ["cpu_a", "cpu_b", "net:r64@e64", "net:r64@e800"]
        engines = {"cpu_a", "cpu_b"}
        # Unmet pairs (including unmet CPU-only pair) run before rematches when both pools have capacity.
        played = {
            ("cpu_a", "net:r64@e64"): (1.0, 2),
            ("cpu_a", "net:r64@e800"): (1.0, 2),
            ("cpu_b", "net:r64@e64"): (1.0, 2),
            ("cpu_b", "net:r64@e800"): (1.0, 2),
            ("net:r64@e64", "net:r64@e800"): (1.0, 2),
        }
        pair = next_scheduled_pair(
            ids, played, {}, 100,
            blocked=frozenset(), resting=frozenset(), engine_ids=engines,
            active_pairs=[], cpu_workers=2, gpu_workers=4,
        )
        assert pair == ("cpu_a", "cpu_b")
        # With cpu_workers=0, only pure-network pairs are eligible (never launch an external CPU engine).
        pair_no_cpu = next_scheduled_pair(
            ids, {}, {}, 100,
            blocked=frozenset(), resting=frozenset(), engine_ids=engines,
            active_pairs=[], cpu_workers=0, gpu_workers=2,
        )
        assert pair_no_cpu == ("net:r64@e64", "net:r64@e800")
        # Once cpu_budget is saturated, additional network pairs still schedule up to gpu_workers.
        net_pair = next_scheduled_pair(
            ids, {}, {("cpu_a", "cpu_b"): 2}, 100,
            blocked=frozenset(), resting=frozenset(), engine_ids=engines,
            active_pairs=[("cpu_a", "cpu_b")], cpu_workers=1, gpu_workers=3,
        )
        assert net_pair is not None and (net_pair[0] not in engines or net_pair[1] not in engines)
        # When gpu_workers=0, behaves as pure CPU-only scheduler.
        assert next_scheduled_pair(
            ["cpu_a", "cpu_b"], {}, {}, 100,
            blocked=frozenset(), resting=frozenset(), engine_ids=engines,
            active_pairs=[("cpu_a", "cpu_b")], cpu_workers=1, gpu_workers=0,
        ) is None

    def test_double_buffered_executor_runs_two_workers_and_releases_evicted_refs(self):
        class DummyModel(torch.nn.Module):
            def __init__(self, bias: float):
                super().__init__()
                self.b = torch.nn.Parameter(torch.tensor([bias], dtype=torch.float32))

            def forward(self, tokens, legal, tau=1.0, **kwargs):
                scores = tokens[:, :4].float() * 0.1 + self.b
                masked = scores.masked_fill(~legal, -1e9)
                log_pi = (masked - torch.logsumexp(masked, dim=-1, keepdim=True)).masked_fill(~legal, -1e9)
                return {"log_pi": log_pi, "v": torch.full((len(tokens),), float(self.b.item()), dtype=torch.float32)}

        executor = GpuBatchExecutor(
            torch.device("cpu"), max_batch=16, batch_wait_s=0.002, use_cuda_graphs=False, num_workers=2,
        )
        try:
            assert executor.num_workers == 2
            model_a = DummyModel(0.25).eval()
            cache_a = SparseEvalCache(max_entries=64)
            model_ref = weakref.ref(model_a)
            cache_ref = weakref.ref(cache_a)
            toks = np.array([[1, 2, 3, 4], [5, 6, 7, 8]], dtype=np.uint8)
            mask = np.array([[True, True, False, True], [True, False, True, True]], dtype=bool)
            lp, v = executor.submit_wave("ckpt-a", model_a, cache_a, toks, mask, tau=1.0, n_iters=None)
            assert lp.shape == (2, 4) and np.allclose(v, 0.25)
            # Submit 20 waves across concurrent callers to trigger queue contention between both NN workers;
            # neither worker may exit prematurely when the other drains the queue.
            with ThreadPoolExecutor(4) as pool:
                futs = [
                    pool.submit(
                        executor.submit_wave,
                        "ckpt-a",
                        model_a,
                        cache_a,
                        np.array([[i % 15, (i + 1) % 15, 3, 4]], dtype=np.uint8),
                        mask[:1],
                        tau=1.0,
                        n_iters=None,
                    )
                    for i in range(20)
                ]
                for fut in futs:
                    lp_i, v_i = fut.result()
                    assert lp_i.shape == (1, 4) and np.allclose(v_i, 0.25)
            assert all(t.is_alive() for t in executor._threads)

            # Evict model_a and cache_a; idle worker threads must not retain strong references.
            del model_a, cache_a
            deadline = threading.Event()
            for _ in range(20):
                gc.collect()
                if model_ref() is None and cache_ref() is None:
                    break
                deadline.wait(0.01)
            assert model_ref() is None and cache_ref() is None
        finally:
            executor.close()

    def test_capture_gate_allows_concurrent_readers_and_serializes_exclusive(self):
        gate = _CaptureGate()
        both_in = threading.Barrier(2)
        exclusive_entered = threading.Event()
        reader_can_exit = threading.Event()

        def reader():
            with gate.shared():
                both_in.wait(timeout=2.0)
                reader_can_exit.wait(timeout=2.0)

        def writer():
            with gate.exclusive():
                exclusive_entered.set()

        t1 = threading.Thread(target=reader)
        t2 = threading.Thread(target=reader)
        t1.start()
        t2.start()
        # Start writer after readers are in; writer must wait until readers finish.
        t3 = threading.Thread(target=writer)
        t3.start()
        threading.Event().wait(0.03)
        assert not exclusive_entered.is_set()
        reader_can_exit.set()
        t1.join(timeout=2.0)
        t2.join(timeout=2.0)
        t3.join(timeout=2.0)
        assert exclusive_entered.is_set()

    def test_default_nn_threads_and_strict_fp32_tf32_policy(self):
        with (
            mock.patch.object(torch.cuda, "is_available", return_value=True),
            mock.patch.object(torch.cuda, "get_device_capability", return_value=(6, 1)),
        ):
            assert default_nn_threads(torch.device("cuda")) == 1
        with (
            mock.patch.object(torch.cuda, "is_available", return_value=True),
            mock.patch.object(torch.cuda, "get_device_capability", return_value=(7, 5)),
        ):
            assert default_nn_threads(torch.device("cuda")) == 2
        with (
            mock.patch.object(torch.cuda, "is_available", return_value=True),
            mock.patch.object(torch.cuda, "get_device_capability", return_value=(8, 6)),
            mock.patch.object(torch.cuda, "is_bf16_supported", return_value=True),
        ):
            assert default_nn_threads(torch.device("cuda")) == 2
            runner_fp32 = _CudaGraphRunner(torch.device("cuda"), enabled=False, precision="fp32")
            runner_auto = _CudaGraphRunner(torch.device("cuda"), enabled=False, precision="auto")
            assert runner_fp32._allow_tf32 is False
            assert runner_auto._allow_tf32 is True

            # Concurrent _scoped_tf32 calls must keep strict FP32 active and restore cleanly on exit.
            prev_mm = torch.backends.cuda.matmul.allow_tf32
            prev_cd = torch.backends.cudnn.allow_tf32
            with ladder_network._scoped_tf32(torch.device("cuda"), allow_tf32=False):
                assert torch.backends.cuda.matmul.allow_tf32 is False
                assert torch.backends.cudnn.allow_tf32 is False
                with ladder_network._scoped_tf32(torch.device("cuda"), allow_tf32=True):
                    assert torch.backends.cuda.matmul.allow_tf32 is False
                    assert torch.backends.cudnn.allow_tf32 is False
                assert torch.backends.cuda.matmul.allow_tf32 is False
                assert torch.backends.cudnn.allow_tf32 is False
            assert torch.backends.cuda.matmul.allow_tf32 is prev_mm
            assert torch.backends.cudnn.allow_tf32 is prev_cd

    def test_symmetry_canonical_cache_shares_mirror_positions_and_mirrors_moves(self):
        game = XiangqiGame(max_moves=0)
        sym = maybe_game_symmetry(game)
        assert sym is not None and sym.group == "z2_h"
        start = game.initial_state()
        right_cannon = game.step(start, game.uci_to_action(start, "h2e2"))
        left_cannon = game.step(start, game.uci_to_action(start, "b2e2"))
        toks = np.stack([game.encode_tokens(right_cannon), game.encode_tokens(left_cannon)], axis=0).astype(np.uint8)
        masks = np.stack([game.legal_mask(right_cannon), game.legal_mask(left_cannon)], axis=0)

        canon_tok, canon_leg, gids = canonicalize_symmetry_batch(toks, masks, sym)
        assert gids is not None and set(gids.tolist()) == {0, 1}
        assert np.array_equal(canon_tok[0], canon_tok[1])
        assert np.array_equal(canon_leg[0], canon_leg[1])

        model = self._tiny_xq_model(game, seed=19)
        server = NetworkServer(
            Path("unused"),
            arm="XQ_b6c512",
            seed=19,
            evals=12,
            device=torch.device("cpu"),
            max_batch=32,
            use_cuda_graphs=False,
            symmetry_cache=True,
            model=model,
        )
        try:
            act_right = server.select(right_cannon, evals=12)
            rows_after_right = server._executor.gpu_rows_executed
            act_left = server.select(left_cannon, evals=12)
            # The mirrored position must reuse the canonical evaluations with zero new GPU rows
            # and select the exact horizontally mirrored action.
            assert server._executor.gpu_rows_executed == rows_after_right
            assert act_left == int(sym.act_forward[1, act_right])

            # Direct proxy check: mirrored inputs yield exact mirrored log_pi and identical value.
            out = server._proxy(torch.from_numpy(toks.astype(np.int64)), torch.from_numpy(masks), tau=1.0)
            lp = out["log_pi"].numpy()
            v = out["v"].numpy()
            assert np.allclose(v[0], v[1], atol=0.0)
            assert np.array_equal(lp[1], lp[0][sym.act_forward[1]])
            # Round-trip uncanonicalize on synthetic D4/Z2 identity sanity.
            assert np.array_equal(uncanonicalize_log_pi(lp[:1], np.array([0]), sym), lp[:1])
        finally:
            server.close()

    def test_precision_resolution_and_precast_trunk_weights_preserve_sensitive_layers(self):
        with mock.patch.object(torch.cuda, "get_device_capability", return_value=(6, 1)):
            assert resolve_inference_dtype(torch.device("cuda"), "auto") is None
        with mock.patch.object(torch.cuda, "get_device_capability", return_value=(7, 5)):
            assert resolve_inference_dtype(torch.device("cuda"), "auto") is torch.float16
        with (
            mock.patch.object(torch.cuda, "get_device_capability", return_value=(8, 6)),
            mock.patch.object(torch.cuda, "is_bf16_supported", return_value=True),
        ):
            assert resolve_inference_dtype(torch.device("cuda"), "auto") is torch.bfloat16
            assert resolve_inference_dtype(torch.device("cuda"), "fp32") is None
            assert resolve_inference_dtype(torch.device("cuda"), "fp16") is torch.float16
            assert resolve_inference_dtype(torch.device("cuda"), "bf16") is torch.bfloat16
        with mock.patch.object(torch.cuda, "get_device_capability", return_value=(7, 5)):
            with self.assertRaises(ValueError):
                resolve_inference_dtype(torch.device("cuda"), "bf16")
        with self.assertRaises(ValueError):
            resolve_inference_dtype(torch.device("cpu"), "fp16")
        with self.assertRaises(ValueError):
            resolve_inference_dtype(torch.device("cpu"), "fp8")

        game = XiangqiGame(max_moves=0)
        model_a = self._tiny_xq_model(game, seed=23)
        model_b = self._tiny_xq_model(game, seed=29)
        runner = _CudaGraphRunner(torch.device("cpu"), enabled=False, precision="bf16")
        assert runner.amp_dtype is torch.bfloat16
        runner._load(model_a)
        assert runner._model is not None
        assert _precast_trunk_weights(self._tiny_xq_model(game, seed=23), torch.bfloat16) > 0
        # Heavy trunk linears are precast to bf16; norms, gates, embeddings, and heads stay fp32.
        trunk_bf16 = [
            n for n, p in runner._model.named_parameters()
            if n.startswith("outer_blocks.") and p.dtype is torch.bfloat16
        ]
        assert len(trunk_bf16) > 0
        assert runner._model.token_emb.weight.dtype is torch.float32
        assert runner._model.v_head.weight.dtype is torch.float32
        assert runner._model.move_q.weight.dtype is torch.float32
        assert runner._model.move_k.weight.dtype is torch.float32
        for n, p in runner._model.named_parameters():
            if any(k in n for k in ("norm", "w_a", "w_gates", "v_head", "move_q", "move_k")):
                assert p.dtype is torch.float32, f"sensitive param {n} unexpectedly cast to {p.dtype}"

        # Hot-swapping a second fp32 checkpoint into the precast graph model updates weights cleanly.
        target_name = trunk_bf16[0]
        before = dict(runner._model.named_parameters())[target_name].detach().clone()
        runner._load(model_b)
        after = dict(runner._model.named_parameters())[target_name].detach()
        assert after.dtype is torch.bfloat16
        assert not torch.equal(before, after)
        torch.testing.assert_close(after, dict(model_b.named_parameters())[target_name].to(torch.bfloat16))

    def test_load_engines_supports_explicit_homes_and_node_placeholder(self):
        with tempfile.TemporaryDirectory() as td:
            home = Path(td) / "wk"
            home.mkdir()
            (home / "uci.js").write_text("// uci\n")
            with mock.patch("shutil.which", return_value="/usr/local/bin/node"):
                specs, players = load_engines(REPO / "data" / "public_ladder_xiangqi.json", homes={"wukong-1.0": home})
            roster = json.loads((REPO / "data" / "public_ladder_xiangqi.json").read_text())
            wukong = next(e for e in roster["engines"] if e["id"] == "wukong-1.0")
            assert [p["id"] for p in players] == [f"wukong-1.0@d{limit.split()[1]}" for limit in wukong["limits"]]
            assert specs["wukong-1.0@d2"].command == ["/usr/local/bin/node", str(home.resolve() / "uci.js")]

            bundled = home / "node"
            bundled.write_bytes(b"#!/bin/sh\n")
            bundled.chmod(0o755)
            specs2, _ = load_engines(REPO / "data" / "public_ladder_xiangqi.json", homes={"wukong-1.0": home})
            assert specs2["wukong-1.0@d2"].command[0] == str(bundled.resolve())

    def test_pending_upload_queue_flushes_and_clears_after_retry(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            cfg = root / "worker.json"
            cfg.write_text(json.dumps({"hub_url": "http://hub", "api_token": "tok", "node_id": "n1"}))
            hub = Hub(cfg)
            q = PendingUploadQueue(root / "pending_upload.jsonl")
            rec = {
                "red": "a@n10", "black": "b@n10", "opening": 0, "red_score": 1.0, "end": "resign",
                "moves": ["h2e2"], "actions": [1], "red_ms": 1.0, "black_ms": 2.0, "at": "2026-12-05T00:00:00Z",
            }
            q.append([rec, rec])
            assert len(q.records) == 1

            calls = []

            def fake_call(path, body=None):
                calls.append((path, body))
                if len(calls) == 1:
                    raise ConnectionError("offline")
                return {"ok": True, "added": 1}

            with mock.patch.object(hub, "call", fake_call):
                with self.assertRaises(ConnectionError):
                    q.flush(hub, [], {})
                assert len(q.records) == 1
                # Reload from disk simulates crash recovery.
                q2 = PendingUploadQueue(root / "pending_upload.jsonl")
                assert len(q2.records) == 1
                sent = q2.flush(hub, [], {})
                assert sent == 1
                assert q2.records == []
                assert (root / "pending_upload.jsonl").read_text() == ""
                assert calls[-1][1]["ignore_conflicts"] is True

    def test_distributed_runner_registers_and_leases_the_budgets_the_hub_fixed(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            cfg = root / "worker.json"
            cfg.write_text(json.dumps({"hub_url": "http://hub", "api_token": "tok", "node_id": "node-test"}))
            hub = Hub(cfg)
            blob = b"weights"
            src = root / "w.pt.zst"
            src.write_bytes(blob)
            offer = {"run_id": "run_a", "title": "A", "arm": "XQ_b6c512", "seed": 1, "milestone": 2112,
                     "sha256": hashlib.sha256(blob).hexdigest(), "download": src.as_uri(), "evals": [129, 1025]}
            stop = threading.Event()
            leases: list[dict] = []

            def fake_call(path, body=None):
                if path.startswith("checkpoints/"):
                    return {"checkpoints": [offer], "archived": []}
                if path == "lease":
                    leases.append(body)
                    stop.set()
                    return {"game": "xiangqi", "leases": [], "checkpoints": [offer], "archived": []}
                raise AssertionError(f"unexpected path {path}")

            active: dict = {}
            with mock.patch.object(hub, "call", fake_call):
                run_distributed(
                    hub,
                    root / "cache",
                    specs={},
                    engine_players=[],
                    openings=[[]],
                    conditions={"cpu": "test", "gpu": None, "threads": 1, "hash_mb": 64, "openings": 1},
                    evals=[64, 800],
                    cpu_workers=0,
                    gpu_workers=1,
                    max_games=4,
                    open_player=lambda name: None,
                    check_checkpoint=lambda _: None,
                    active_ckpts=active,
                    stop_event=stop,
                    idle_poll_seconds=0,
                    exit_on_watchdog=False,
                )
            assert leases and leases[0]["allow_networks"] is True
            assert leases[0]["evals"] == [129, 1025]
            assert {p["id"] for p in leases[0]["players"]} == {"run_a:r2112@e129", "run_a:r2112@e1025"}

    def test_distributed_runner_leases_plays_renews_and_uploads_statelessly(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            cfg = root / "worker.json"
            cfg.write_text(json.dumps({"hub_url": "http://hub", "api_token": "tok", "node_id": "node-test"}))
            hub = Hub(cfg)
            specs = {
                "a@n1": spec(["h2e2"]),
                "b@n1": spec([]),
            }
            engine_players = [
                {"id": "a@n1", "engine": "a", "name": "A", "version": "1", "search_limit": "nodes 1", "run_id": None, "milestone": None, "details": {}},
                {"id": "b@n1", "engine": "b", "name": "B", "version": "1", "search_limit": "nodes 1", "run_id": None, "milestone": None, "details": {}},
            ]
            leased_once = False
            uploaded: list[dict] = []

            def fake_call(path, body=None):
                nonlocal leased_once
                if path == "lease":
                    if leased_once:
                        return {"game": "xiangqi", "leases": [], "checkpoints": [], "archived": []}
                    leased_once = True
                    assert body["node_id"] == "node-test"
                    assert body["allow_networks"] is False
                    return {
                        "game": "xiangqi",
                        "leases": [
                            {"lease_id": "ll_1", "first": "a@n1", "second": "b@n1", "opening": 0, "expires_at": "2099-01-01T00:00:00Z"},
                            {"lease_id": "ll_2", "first": "b@n1", "second": "a@n1", "opening": 0, "expires_at": "2099-01-01T00:00:00Z"},
                        ],
                        "checkpoints": [],
                        "archived": [],
                    }
                if path == "results":
                    assert body["ignore_conflicts"] is True
                    uploaded.extend(body["games"])
                    return {"ok": True, "added": len(body["games"])}
                if path == "lease/renew":
                    return {"ok": True, "renewed": len(body["lease_ids"])}
                raise AssertionError(f"unexpected path {path}")

            with mock.patch.object(hub, "call", fake_call):
                finished = run_distributed(
                    hub,
                    root / "cache",
                    specs=specs,
                    engine_players=engine_players,
                    openings=[[]],
                    conditions={"cpu": "test", "gpu": None, "threads": 1, "hash_mb": 64, "openings": 1},
                    evals=[64],
                    cpu_workers=1,
                    gpu_workers=0,
                    max_games=2,
                    open_player=lambda name: EnginePlayer(specs[name]),
                    check_checkpoint=lambda _: None,
                    active_ckpts={},
                    idle_poll_seconds=0,
                    exit_on_watchdog=False,
                )
            assert finished == 2
            assert len(uploaded) == 2
            assert {(g["first"], g["second"], g["opening"]) for g in uploaded} == {("a@n1", "b@n1", 0), ("b@n1", "a@n1", 0)}
            # Stateless: no games.jsonl created, and per-node pending_upload queue is empty after confirmation.
            assert not (root / "cache" / "games.jsonl").exists()
            assert (root / "cache" / "pending_upload_node-test.jsonl").read_text() == ""

    def test_pending_upload_queue_quarantines_permanent_4xx_and_raises_403(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            cfg = root / "worker.json"
            cfg.write_text(json.dumps({"hub_url": "http://hub", "api_token": "tok", "node_id": "n2"}))
            hub = Hub(cfg)
            q = PendingUploadQueue(root / "pending.jsonl", dead_letter_path=root / "dead.jsonl")
            good = {
                "red": "a@n1", "black": "b@n1", "opening": 0, "red_score": 1.0, "end": "resign",
                "moves": ["h2e2"], "actions": [1], "red_ms": 1.0, "black_ms": 2.0, "at": "2026-12-05T00:00:00Z",
            }
            bad = {**good, "opening": 999}
            q.append([good, bad])

            accepted = []

            def fake_call(path, body=None):
                if any(g["opening"] == 999 for g in body["games"]):
                    raise HubHTTPError(400, "invalid_game")
                accepted.extend(body["games"])
                return {"ok": True, "added": len(body["games"])}

            with mock.patch.object(hub, "call", fake_call):
                sent = q.flush(hub, [], {})
            assert sent == 1
            assert len(accepted) == 1 and accepted[0]["opening"] == 0
            assert q.records == []
            dead_lines = [json.loads(line) for line in (root / "dead.jsonl").read_text().splitlines() if line.strip()]
            assert len(dead_lines) == 1 and dead_lines[0]["record"]["opening"] == 999

            # Auth 403 and 426 must abort instead of quarantining; systemic 404 preserves the queue.
            q.append([good])
            for code in (403, 426, 404):
                with mock.patch.object(hub, "call", side_effect=HubHTTPError(code, f"http_{code}")):
                    with self.assertRaises(HubHTTPError):
                        q.flush(hub, [], {})
                assert len(q.records) == 1

            # Torn trailing line is healed on load so subsequent appends are not concatenated onto garbage.
            torn_path = root / "torn.jsonl"
            torn_path.write_text(json.dumps(good) + "\n{\"red\":\"cut", encoding="utf-8")
            q_torn = PendingUploadQueue(torn_path)
            assert len(q_torn.records) == 1
            other = {**good, "opening": 1}
            q_torn.append([other])
            assert len(PendingUploadQueue(torn_path).records) == 2

            # Two concurrent instances sharing the same pending file do not clobber each other's records.
            shared = root / "shared.jsonl"
            qa = PendingUploadQueue(shared)
            qb = PendingUploadQueue(shared)
            qa.append([good])
            qb.append([other])
            qa._drop_records([good])
            remaining = PendingUploadQueue(shared).records
            assert [r["opening"] for r in remaining] == [1]

    def test_distributed_idle_fill_sets_flag_caps_batch_and_releases_unplayed_leases(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            cfg = root / "worker.json"
            cfg.write_text(json.dumps({"hub_url": "http://hub", "api_token": "tok", "node_id": "node-idle"}))
            hub = Hub(cfg)
            specs = {
                "a@n1": spec(["h2e2"]),
                "b@n1": spec([]),
                "c@n1": spec([]),
            }
            engine_players = [
                {"id": "a@n1", "engine": "a", "name": "A", "version": "1", "search_limit": "nodes 1", "run_id": None, "milestone": None, "details": {}},
                {"id": "b@n1", "engine": "b", "name": "B", "version": "1", "search_limit": "nodes 1", "run_id": None, "milestone": None, "details": {}},
                {"id": "c@n1", "engine": "c", "name": "C", "version": "1", "search_limit": "nodes 1", "run_id": None, "milestone": None, "details": {}},
            ]

            # 1. Empty leases with idle_fill=True sends idle_fill=True, custom TTL/count, and exits cleanly.
            lease_calls: list[dict] = []

            def empty_call(path, body=None):
                if path == "lease":
                    lease_calls.append(body)
                    return {"game": "xiangqi", "leases": [], "checkpoints": [], "archived": []}
                raise AssertionError(f"unexpected path {path}")

            with mock.patch.object(hub, "call", empty_call):
                finished = run_distributed(
                    hub,
                    root / "cache1",
                    specs=specs,
                    engine_players=engine_players,
                    openings=[[]],
                    conditions={"cpu": "test", "gpu": None, "threads": 1, "hash_mb": 64, "openings": 1},
                    evals=[129, 1025],
                    cpu_workers=2,
                    gpu_workers=0,
                    max_games=4,
                    open_player=lambda name: EnginePlayer(specs[name]),
                    check_checkpoint=lambda _: None,
                    active_ckpts={},
                    idle_poll_seconds=0.0,
                    exit_on_watchdog=False,
                    max_lease_batch=1,
                    lease_ttl_sec=600,
                    idle_fill=True,
                )
            assert finished == 0
            assert len(lease_calls) == 1
            assert lease_calls[0]["count"] == 1
            assert lease_calls[0]["lease_ttl_sec"] == 600
            assert lease_calls[0]["idle_fill"] is True

            # 2. On stop_event after first game, queued/truncated unplayed leases are released via lease/release.
            stop = threading.Event()
            released_ids: list[str] = []
            uploaded: list[dict] = []

            class StoppingPlayer:
                def __init__(self, inner):
                    self.inner = inner

                def __enter__(self):
                    self.inner.__enter__()
                    return self

                def __exit__(self, exc_type, exc, tb):
                    return self.inner.__exit__(exc_type, exc, tb)

                def __getattr__(self, name):
                    return getattr(self.inner, name)

                def best_move(self, moves):
                    res = self.inner.best_move(moves)
                    stop.set()
                    return res

            def lease_then_stop_call(path, body=None):
                if path == "lease":
                    return {
                        "game": "xiangqi",
                        "leases": [
                            {"lease_id": "ll_play1", "first": "a@n1", "second": "b@n1", "opening": 0, "expires_at": "2099-01-01T00:00:00Z"},
                            {"lease_id": "ll_queue2", "first": "a@n1", "second": "c@n1", "opening": 0, "expires_at": "2099-01-01T00:00:00Z"},
                        ],
                        "checkpoints": [],
                        "archived": [],
                    }
                if path == "results":
                    uploaded.extend(body["games"])
                    return {"ok": True, "added": len(body["games"])}
                if path == "lease/release":
                    released_ids.extend(body.get("lease_ids", []))
                    return {"ok": True, "released": len(body.get("lease_ids", []))}
                raise AssertionError(f"unexpected path {path}")

            with mock.patch.object(hub, "call", lease_then_stop_call):
                finished2 = run_distributed(
                    hub,
                    root / "cache2",
                    specs=specs,
                    engine_players=engine_players,
                    openings=[[]],
                    conditions={"cpu": "test", "gpu": None, "threads": 1, "hash_mb": 64, "openings": 1},
                    evals=[129],
                    cpu_workers=1,
                    gpu_workers=0,
                    max_games=4,
                    open_player=lambda name: StoppingPlayer(EnginePlayer(specs[name])),
                    check_checkpoint=lambda _: None,
                    active_ckpts={},
                    stop_event=stop,
                    idle_poll_seconds=0.0,
                    exit_on_watchdog=False,
                    max_lease_batch=2,
                    lease_ttl_sec=600,
                    idle_fill=True,
                )
            assert finished2 == 1
            assert len(uploaded) == 1
            assert released_ids == ["ll_queue2"]

    def test_distributed_sync_offers_retains_in_flight_checkpoint_without_unpack_error(self):
        from scripts import public_ladder

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            cfg = root / "worker.json"
            cfg.write_text(json.dumps({"hub_url": "http://hub", "api_token": "tok", "node_id": "node-sync"}))
            hub = Hub(cfg)
            specs = {"a@n1": spec(["h2e2"])}
            engine_players = [
                {"id": "a@n1", "engine": "a", "name": "A", "version": "1", "search_limit": "nodes 1", "run_id": None, "milestone": None, "details": {}},
            ]
            ckpt_file = root / "cache" / "checkpoints" / "run_a_r64.pt.zst"
            ckpt_file.parent.mkdir(parents=True, exist_ok=True)
            ckpt_file.write_bytes(b"ckpt")
            active_ckpts = {
                "run_a:r64": {
                    "run_id": "run_a",
                    "title": "Run A",
                    "arm": "XQ_b6c512",
                    "seed": 17,
                    "milestone": 64,
                    "sha256": "deadbeef" * 8,
                    "file": "checkpoints/run_a_r64.pt.zst",
                    "evals": [129],
                }
            }
            entered_net_game = threading.Event()
            seen_second_lease = threading.Event()
            sync_offers_checked_while_active = False

            class HeldNetPlayer:
                def __init__(self, inner):
                    self.inner = inner

                def __enter__(self):
                    self.inner.__enter__()
                    entered_net_game.set()
                    assert seen_second_lease.wait(timeout=2.0)
                    return self

                def __exit__(self, exc_type, exc, tb):
                    return self.inner.__exit__(exc_type, exc, tb)

                def __getattr__(self, name):
                    return getattr(self.inner, name)

            net_leased = False

            def sync_check_call(path, body=None):
                nonlocal net_leased
                if path == "checkpoints/xiangqi":
                    return {"checkpoints": [], "archived": []}
                if path == "lease":
                    if body.get("allow_networks"):
                        if net_leased:
                            return {"game": "xiangqi", "leases": [], "checkpoints": [], "archived": []}
                        net_leased = True
                        return {
                            "game": "xiangqi",
                            "leases": [
                                {"lease_id": "ll_net1", "first": "run_a:r64@e129", "second": "a@n1", "opening": 0, "expires_at": "2099-01-01T00:00:00Z"},
                            ],
                            "checkpoints": [],
                            "archived": [],
                        }
                    # Second call in the same loop iteration (allow_networks=False) triggers sync_offers while ll_net1 is in jobs.
                    if not seen_second_lease.is_set():
                        assert entered_net_game.wait(timeout=2.0)
                        seen_second_lease.set()
                        return {
                            "game": "xiangqi",
                            "leases": [],
                            "checkpoints": [{"run_id": "run_b", "title": "Run B", "arm": "XQ_b6c512", "seed": 17, "milestone": 32, "sha256": "0" * 64, "download": "http://invalid"}],
                            "archived": [],
                        }
                    return {"game": "xiangqi", "leases": [], "checkpoints": [], "archived": []}
                if path == "results":
                    return {"ok": True, "added": len(body["games"])}
                raise AssertionError(f"unexpected path {path}")

            def open_player(pid):
                if pid == "a@n1":
                    return EnginePlayer(specs["a@n1"])
                return HeldNetPlayer(EnginePlayer(spec([])))

            orig_sync = public_ladder.sync_distributed_checkpoints

            def spy_sync(*args, **kwargs):
                nonlocal sync_offers_checked_while_active
                if kwargs.get("in_use_keys"):
                    sync_offers_checked_while_active = "run_a:r64" in kwargs["in_use_keys"]
                return orig_sync(*args, **kwargs)

            with (
                mock.patch.object(hub, "call", sync_check_call),
                mock.patch.object(public_ladder, "sync_distributed_checkpoints", spy_sync),
                mock.patch("urllib.request.urlopen", side_effect=OSError("offline")),
            ):
                finished = run_distributed(
                    hub,
                    root / "cache",
                    specs=specs,
                    engine_players=engine_players,
                    openings=[[]],
                    conditions={"cpu": "test", "gpu": None, "threads": 1, "hash_mb": 64, "openings": 1},
                    evals=[129],
                    cpu_workers=1,
                    gpu_workers=1,
                    max_games=2,
                    open_player=open_player,
                    check_checkpoint=lambda _: None,
                    active_ckpts=active_ckpts,
                    idle_poll_seconds=0.0,
                    exit_on_watchdog=False,
                    max_lease_batch=1,
                )
            assert finished == 1
            assert sync_offers_checked_while_active is True
            # Failed replacement offer must not evict run_a:r64 while its job is in `jobs`.
            assert "run_a:r64" in active_ckpts

    def test_engine_pool_reuses_warm_process_evicts_crashed_and_avoids_deadlock(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            log_path = root / "pids_and_limits.log"
            fake_engine = (
                "import os, sys\n"
                "log_path = sys.argv[1]\n"
                "pid = os.getpid()\n"
                "with open(log_path, 'a') as f: f.write(f'INIT:{pid}\\n')\n"
                "crash_next = False\n"
                "for line in sys.stdin:\n"
                "    words = line.split()\n"
                "    if words == ['uci']: print('uciok', flush=True)\n"
                "    elif words == ['isready']: print('readyok', flush=True)\n"
                "    elif words[:1] == ['go']:\n"
                "        with open(log_path, 'a') as f: f.write(f'GO:{pid}:{line.strip()}\\n')\n"
                "        if crash_next: sys.exit(1)\n"
                "        if 'nodes 2' in line: crash_next = True\n"
                "        print('bestmove h2e2', flush=True)\n"
                "    elif words == ['quit']: break\n"
            )
            make_spec = lambda lim: EngineSpec(
                command=[sys.executable, "-u", "-c", fake_engine, str(log_path)],
                limit=lim,
                device="gpu",
                max_instances=2,
            )
            specs = {
                "eng@n1": make_spec("nodes 1"),
                "eng@n32": make_spec("nodes 32"),
                "eng@n2": make_spec("nodes 2"),
            }
            pool = EnginePool(specs)
            try:
                with pool.player("eng@n1") as p1:
                    p1.new_game()
                    assert p1.best_move([]) == "h2e2"
                with pool.player("eng@n32") as p32:
                    p32.new_game()
                    assert p32.best_move([]) == "h2e2"
                lines = log_path.read_text().splitlines()
                assert len([l for l in lines if l.startswith("INIT:")]) == 1
                assert any("go nodes 1" in l for l in lines)
                assert any("go nodes 32" in l for l in lines)

                def run_pair(_):
                    for _ in range(5):
                        with pool.pair("eng@n1", "eng@n32") as (a, b):
                            a.new_game()
                            b.new_game()
                            assert a.best_move([]) == "h2e2"
                            assert b.best_move([]) == "h2e2"

                with ThreadPoolExecutor(max_workers=4) as ex:
                    for fut in [ex.submit(run_pair, i) for i in range(4)]:
                        fut.result()
                init_after = [l for l in log_path.read_text().splitlines() if l.startswith("INIT:")]
                assert len(init_after) <= 2

                with pool.player("eng@n2") as crash_p:
                    crash_p.new_game()
                    assert crash_p.best_move([]) == "h2e2"
                    with self.assertRaises(RuntimeError):
                        crash_p.best_move([])
                with pool.player("eng@n1") as ok_p:
                    ok_p.new_game()
                    assert ok_p.best_move([]) == "h2e2"
            finally:
                pool.close()

    def test_distributed_caps_concurrent_gpu_external_engine_jobs(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            cfg = root / "worker.json"
            cfg.write_text(json.dumps({"hub_url": "http://hub", "api_token": "tok", "node_id": "node-gpu-eng"}))
            hub = Hub(cfg)

            def gpu_spec(replies):
                return EngineSpec(
                    [sys.executable, "-u", "-c", FAKE, "uci", "0", ",".join(replies)],
                    "nodes 1",
                    "uci",
                    device="gpu",
                    max_instances=2,
                )

            specs = {
                "px0@n1": gpu_spec(["h2e2"]),
                "px0@n32": gpu_spec([]),
                "cpu@n1": spec(["h2e2"]),
            }
            engine_players = [
                {"id": "px0@n1", "engine": "px0", "name": "Px0", "version": "1", "search_limit": "nodes 1", "run_id": None, "milestone": None, "details": {}},
                {"id": "px0@n32", "engine": "px0", "name": "Px0", "version": "1", "search_limit": "nodes 32", "run_id": None, "milestone": None, "details": {}},
                {"id": "cpu@n1", "engine": "cpu", "name": "CPU", "version": "1", "search_limit": "nodes 1", "run_id": None, "milestone": None, "details": {}},
            ]
            ll_1 = {"lease_id": "ll_1", "first": "px0@n1", "second": "px0@n32", "opening": 0, "expires_at": "2099-01-01T00:00:00Z"}
            ll_2 = {"lease_id": "ll_2", "first": "px0@n1", "second": "cpu@n1", "opening": 0, "expires_at": "2099-01-01T00:00:00Z"}
            by_lease_id = {"ll_1": ll_1, "ll_2": ll_2}
            pending_leases = deque([ll_1, ll_2])
            released_ids: list[str] = []
            uploaded: list[dict] = []

            def fake_call(path, body=None):
                if path == "lease":
                    assert set(body["available_engines"]) == {"cpu", "px0"}
                    batch = list(pending_leases)
                    pending_leases.clear()
                    return {
                        "game": "xiangqi",
                        "leases": batch,
                        "checkpoints": [],
                        "archived": [],
                    }
                if path == "lease/release":
                    ids = list(body.get("lease_ids", []))
                    released_ids.extend(ids)
                    for lid in ids:
                        if lid in by_lease_id:
                            pending_leases.append(by_lease_id[lid])
                    return {"ok": True, "released": len(ids)}
                if path == "results":
                    uploaded.extend(body["games"])
                    return {"ok": True, "added": len(body["games"])}
                raise AssertionError(f"unexpected path {path}")

            pool = EnginePool(specs)
            active_gpu_games = 0
            max_concurrent_gpu_games = 0
            conc_lock = threading.Lock()

            try:
                from scripts import public_ladder

                def wrapped_play(open_player, pair, opening_id, opening, sides, *, engine_pool=None):
                    nonlocal active_gpu_games, max_concurrent_gpu_games
                    is_gpu = any(specs[p].device == "gpu" for p in pair)
                    if is_gpu:
                        with conc_lock:
                            active_gpu_games += 1
                            max_concurrent_gpu_games = max(max_concurrent_gpu_games, active_gpu_games)
                    try:
                        return play_leased_group(open_player, pair, opening_id, opening, sides, engine_pool=engine_pool)
                    finally:
                        if is_gpu:
                            with conc_lock:
                                active_gpu_games -= 1

                with (
                    mock.patch.object(hub, "call", fake_call),
                    mock.patch.object(public_ladder, "play_leased_group", wrapped_play),
                ):
                    finished = run_distributed(
                        hub,
                        root / "cache",
                        specs=specs,
                        engine_players=engine_players,
                        openings=[[]],
                        conditions={"cpu": "test", "gpu": "GPU", "threads": 1, "hash_mb": 64, "openings": 1},
                        evals=[129],
                        cpu_workers=1,
                        gpu_workers=0,
                        gpu_engine_workers=1,
                        engine_pool=pool,
                        max_games=2,
                        open_player=lambda name: pool.player(name),
                        check_checkpoint=lambda _: None,
                        active_ckpts={},
                        idle_poll_seconds=0,
                        exit_on_watchdog=False,
                    )
                assert finished == 2
                assert len(uploaded) == 2
                assert max_concurrent_gpu_games == 1
                assert "ll_2" in released_ids, f"expected ll_2 to be rejected and re-leased sequentially, got {released_ids}"
            finally:
                pool.close()

    def test_next_scheduled_pair_respects_zero_gpu_workers_with_gpu_engine_workers(self):
        from scripts.public_ladder import next_scheduled_pair

        specs = {
            "px0@n1": EngineSpec(["px0"], "nodes 1", "uci", device="gpu", max_instances=2),
            "cpu@n1": EngineSpec(["cpu"], "nodes 1", "uci", device="cpu"),
        }
        ids = ["px0@n1", "cpu@n1", "run_a:r10@e129", "run_b:r10@e129"]
        picked = next_scheduled_pair(
            ids,
            {},
            {},
            124,
            blocked=set(),
            resting=set(),
            active_pairs=[],
            engine_ids=specs,
            cpu_workers=4,
            gpu_workers=0,
            gpu_engine_workers=1,
        )
        assert picked is not None
        assert all(p in specs for p in picked), f"gpu_workers=0 scheduled checkpoint pair: {picked}"

    def test_distributed_excludes_saturated_gpu_engine_from_subsequent_leases_and_rejects_excess(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            cfg = root / "worker.json"
            cfg.write_text(json.dumps({"hub_url": "http://hub", "api_token": "tok", "node_id": "node-gpu-sat"}))
            hub = Hub(cfg)

            specs = {
                "px0@n1": EngineSpec([sys.executable, "-u", "-c", FAKE, "uci", "0", "h2e2"], "nodes 1", "uci", device="gpu", max_instances=2),
                "cpu@n1": EngineSpec([sys.executable, "-u", "-c", FAKE, "uci", "0", "h2e2"], "nodes 1", "uci", device="cpu"),
            }
            engine_players = [
                {"id": "px0@n1", "engine": "px0", "name": "Px0", "version": "1", "search_limit": "nodes 1", "run_id": None, "milestone": None, "details": {}},
                {"id": "cpu@n1", "engine": "cpu", "name": "CPU", "version": "1", "search_limit": "nodes 1", "run_id": None, "milestone": None, "details": {}},
            ]
            lease_calls: list[list[str]] = []
            released: list[str] = []
            uploaded: list[dict] = []
            gate = threading.Event()

            def fake_call(path, body=None):
                if path == "lease":
                    avail = list(body["available_engines"])
                    lease_calls.append(avail)
                    if len(lease_calls) == 1:
                        return {
                            "game": "xiangqi",
                            "leases": [
                                {"lease_id": "ll_gpu_1", "first": "px0@n1", "second": "cpu@n1", "opening": 0, "expires_at": "2099-01-01T00:00:00Z"},
                                {"lease_id": "ll_gpu_2", "first": "px0@n1", "second": "cpu@n1", "opening": 1, "expires_at": "2099-01-01T00:00:00Z"},
                            ],
                            "checkpoints": [],
                            "archived": [],
                        }
                    gate.set()
                    return {"game": "xiangqi", "leases": [], "checkpoints": [], "archived": []}
                if path == "lease/release":
                    released.extend(body["lease_ids"])
                    return {"ok": True}
                if path == "lease/renew":
                    return {"ok": True, "renewed": list(body.get("lease_ids", []))}
                if path == "results":
                    uploaded.extend(body["games"])
                    return {"ok": True, "added": len(body["games"])}
                raise AssertionError(f"unexpected path {path}")

            pool = EnginePool(specs)
            try:
                from scripts import public_ladder

                orig_play = play_leased_group

                def delayed_play(open_player, pair, opening_id, opening, sides, *, engine_pool=None):
                    gate.wait(timeout=5.0)
                    return orig_play(open_player, pair, opening_id, opening, sides, engine_pool=engine_pool)

                with (
                    mock.patch.object(hub, "call", fake_call),
                    mock.patch.object(public_ladder, "play_leased_group", delayed_play),
                ):
                    finished = run_distributed(
                        hub,
                        root / "cache",
                        specs=specs,
                        engine_players=engine_players,
                        openings=[[], []],
                        conditions={"cpu": "test", "gpu": "GPU", "threads": 1, "hash_mb": 64, "openings": 2},
                        evals=[129],
                        cpu_workers=4,
                        gpu_workers=0,
                        gpu_engine_workers=1,
                        engine_pool=pool,
                        max_games=4,
                        open_player=lambda name: pool.player(name),
                        check_checkpoint=lambda _: None,
                        active_ckpts={},
                        idle_poll_seconds=0,
                        renew_seconds=0.1,
                        exit_on_watchdog=False,
                    )
                assert finished == 1
                assert "ll_gpu_2" in released, f"excess GPU lease was not rejected: {released}"
                assert len(lease_calls) >= 2
                assert lease_calls[1] == ["cpu"], f"saturated GPU engine leaked into second lease: {lease_calls[1]}"
            finally:
                pool.close()

    def test_engine_pool_drops_tainted_player_before_releasing_slot(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            live_dir = root / "live"
            live_dir.mkdir()
            peak_log = root / "peaks.txt"
            slow_exit_script = (
                "import os, pathlib, sys, time\n"
                "live = pathlib.Path(sys.argv[1]); pf = pathlib.Path(sys.argv[2])\n"
                "me = live / str(os.getpid()); me.touch()\n"
                "with pf.open('a') as f: f.write(f'{len(list(live.iterdir()))}\\n')\n"
                "try:\n"
                "  for raw in sys.stdin:\n"
                "    cmd = raw.strip()\n"
                "    if cmd == 'uci': print('uciok', flush=True)\n"
                "    elif cmd == 'isready': print('readyok', flush=True)\n"
                "    elif cmd.startswith('go'): print('bestmove h2e2', flush=True)\n"
                "    elif cmd == 'quit': time.sleep(0.15); break\n"
                "finally:\n"
                "  me.unlink(missing_ok=True)\n"
            )
            specs = {
                "px@n1": EngineSpec(
                    [sys.executable, "-u", "-c", slow_exit_script, str(live_dir), str(peak_log)],
                    "nodes 1",
                    "uci",
                    device="gpu",
                    max_instances=1,
                )
            }
            pool = EnginePool(specs)
            try:
                with pool.player("px@n1") as p1:
                    waiter_err = []

                    def wait_checkout():
                        try:
                            with pool.player("px@n1") as p2:
                                p2.new_game()
                        except BaseException as exc:
                            waiter_err.append(exc)

                    t = threading.Thread(target=wait_checkout)
                    t.start()
                    time.sleep(0.05)
                    p1.tainted = True
                t.join(timeout=5.0)
                assert not t.is_alive() and not waiter_err
                peaks = [int(x) for x in peak_log.read_text().splitlines() if x.strip()]
                assert all(c <= 1 for c in peaks), f"live count exceeded max_instances=1: {peaks}"
            finally:
                pool.close()


class LadderOpeningsTests(unittest.TestCase):
    def test_openings_extend_the_evaluation_set_without_touching_training_positions(self):
        from scripts.gen_xiangqi_balanced_openings import _canon_2ply_key, _canon_state_z2
        from scripts.public_ladder import LADDER_OPENINGS
        from minimax_flow.xiangqi_recipe import load_xq_eval_openings

        data = Path(__file__).resolve().parents[1] / "data"
        ladder = json.loads(LADDER_OPENINGS.read_text(encoding="utf-8"))["openings"]
        held_out = json.loads((data / "xiangqi_balanced_eval_50.json").read_text(encoding="utf-8"))["openings"]
        train = json.loads((data / "xiangqi_balanced_train.json").read_text(encoding="utf-8"))["openings"]
        # Games already played on openings 0..49 keep their meaning, and the Hub's mask holds 124 openings.
        self.assertEqual(len(ladder), 124)
        self.assertEqual(ladder[: len(held_out)], held_out)
        states, _ = load_xq_eval_openings(LADDER_OPENINGS)  # replays every line and rejects finished games
        game = XiangqiGame()
        keys = [_canon_state_z2(game, s) for s in states]
        self.assertEqual(len(set(keys)), len(keys))
        self.assertFalse(set(keys) & {_canon_state_z2(game, bytes.fromhex(r["state_hex"])) for r in train})
        train_starts = {_canon_2ply_key(*r["moves"][:2]) for r in train}
        starts = [_canon_2ply_key(*r["moves"][:2]) for r in ladder[len(held_out):]]
        self.assertFalse(set(starts) & train_starts)
        self.assertLessEqual(max(starts.count(s) for s in starts), 2)
        self.assertTrue(all(abs(r["cp"]) <= 80 for r in ladder))

if __name__ == "__main__":
    unittest.main()
