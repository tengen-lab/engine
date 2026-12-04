import hashlib
import json
import math
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

from minimax_flow.xiangqi import XiangqiGame
from minimax_flow.ladder_network import NetworkPool
from minimax_flow.xiangqi_engines import EnginePlayer, EngineSpec, board_fen, play_game, shift_ranks
from scripts.public_ladder import (
    ELO, Hub, checkpoint_players, choose, fit, load_engines, next_opening, play_pair, read_records, retired, tally, unique,
)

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


if __name__ == "__main__":
    unittest.main()
