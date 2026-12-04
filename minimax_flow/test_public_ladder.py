import json
import math
import sys
from pathlib import Path

import numpy as np
import pytest

from minimax_flow.xiangqi import XiangqiGame
from minimax_flow.xiangqi_engines import EnginePlayer, EngineSpec, play_game, shift_ranks
from scripts.public_ladder import ELO, Hub, checkpoint_players, choose, fit, load_engines, tally

REPO = Path(__file__).resolve().parents[1]

# Plays the first legal reply from a script, in either rank numbering, and records the commands it received.
FAKE = '''
import sys
protocol, shift, replies = sys.argv[1], int(sys.argv[2]), sys.argv[3].split(",")
for line in sys.stdin:
    words = line.split()
    if words == [protocol]: print(protocol + "ok", flush=True)
    elif words == ["isready"]: print("readyok", flush=True)
    elif words[0] == "position": played = len(words) - words.index("moves") - 1 if "moves" in words else 0; last = words[-1]
    elif words[0] == "go":
        reply = replies[played // 2] if played // 2 < len(replies) else ""
        if played and shift and "0" in (last[1], last[3:4]) and "10" not in last: reply = "a0a0"
        print("bestmove " + reply if reply else ("nobestmove" if protocol == "ucci" else "bestmove (none)"), flush=True)
    elif words == ["quit"]: break
'''


def spec(replies, protocol="uci", first_rank=0):
    return EngineSpec([sys.executable, "-u", "-c", FAKE, protocol, str(first_rank), ",".join(replies)], "nodes 1", protocol, first_rank=first_rank)


def test_ranks_translate_both_ways():
    assert shift_ranks("h2e2", 1) == "h3e3"
    assert shift_ranks("a9a0", 1) == "a10a1"
    assert shift_ranks("a10a1", -1) == "a9a0"
    with pytest.raises(ValueError):
        shift_ranks("O-O", 1)


def test_players_speak_both_protocols_and_a_missing_move_resigns():
    game = XiangqiGame(max_moves=0)
    with EnginePlayer(spec(["h2e2", "h0g2"], "ucci")) as red, EnginePlayer(spec(["h10g8"], first_rank=1)) as black:
        result = play_game(game, red, black, [])
    assert result["moves"] == ["h2e2", "h9g7", "h0g2"]
    assert (result["red_score"], result["end"]) == (1.0, "resign")
    state = game.initial_state()
    for move, action in zip(result["moves"], result["actions"], strict=True):
        assert game.uci_to_action(state, move) == action
        state = game.step(state, action)


def test_an_illegal_move_forfeits():
    with EnginePlayer(spec(["a0a9"])) as red, EnginePlayer(spec(["h9g7"])) as black:
        result = play_game(XiangqiGame(max_moves=0), red, black, [])
    assert (result["red_score"], result["end"], result["moves"]) == (0.0, "illegal_move", [])


def test_fit_recovers_ratings_and_stays_finite_on_sweeps():
    true = dict(a=0.0, b=150.0, c=400.0)
    win = lambda x, y: 1 / (1 + 10 ** ((true[y] - true[x]) / 400))
    ids = list(true)
    theta, cov = fit(ids, {(x, y): (4000 * win(x, y), 4000) for x, y in (("a", "b"), ("b", "c"))})
    assert np.allclose(ELO * (theta - theta[0]), [0, 150, 400], atol=3)
    assert np.allclose(cov.sum(0), 0, atol=1e-6)
    theta, cov = fit(["a", "b"], {("a", "b"): (40.0, 40)})
    assert 0 < ELO * (theta[0] - theta[1]) < 1000 and math.isfinite(cov[0, 0])


def test_pairing_introduces_everyone_then_prefers_informative_games():
    ids = ["a", "b", "c"]
    assert choose(ids, {}, {}, 100) == ("a", "b")
    assert choose(ids, {("a", "b"): (1, 2)}, {("a", "c"): 2}, 100) == ("b", "c")
    assert choose(ids, {p: (50.0, 100) for p in (("a", "b"), ("a", "c"), ("b", "c"))}, {}, 100) is None
    # a, b and c are well measured 300 Elo apart; a newcomer that drew with b should meet b again.
    played = {("a", "b"): (15.0, 100), ("b", "c"): (15.0, 100), ("a", "c"): (3.0, 100), ("a", "d"): (0.0, 2), ("b", "d"): (1.0, 2), ("c", "d"): (2.0, 2)}
    assert choose(["a", "b", "c", "d"], played, {}, 200) == ("b", "d")
    assert choose(["a", "b", "c", "d"], played, {("b", "d"): 198}, 200) != ("b", "d")


def test_tally_counts_both_colours():
    games = [dict(red="b", black="a", red_score=1.0), dict(red="a", black="b", red_score=0.5)]
    assert tally(games) == {("a", "b"): (0.5, 2)}


def test_engine_list_is_complete_and_ids_are_unique():
    specs, players = load_engines(REPO / "data" / "public_ladder_xiangqi.json", Path("/engines"))
    assert len(specs) == len(players) == len({p["id"] for p in players})
    assert all(s.command[0].startswith(("/engines", sys.executable)) and s.limit.split()[1].isdigit() for s in specs.values())
    assert all(p["details"]["license"] and p["details"]["source"].startswith("https://") for p in players)


def test_upload_resumes_after_a_failure(tmp_path, monkeypatch):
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

    monkeypatch.setattr(hub, "call", call)
    players = [dict(id="a"), dict(id="b"), dict(id="unused")]
    with pytest.raises(ConnectionError):
        hub.upload(tmp_path, records, players, {})
    hub.upload(tmp_path, records, players, {})
    assert sent == [list(range(40)), None, list(range(40, 50))]


def test_each_search_budget_of_a_checkpoint_is_a_player():
    entry = dict(run_id="run_x", title="X", arm="XQ_b6c512", milestone=752, evals=[64, 800])
    assert [p["id"] for p in checkpoint_players([entry])] == ["run_x:r752@e64", "run_x:r752@e800"]
