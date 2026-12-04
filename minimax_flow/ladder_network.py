"""Play ladder games with a Hub checkpoint. Games running in parallel share one GPU batch."""
from __future__ import annotations

import queue
import subprocess
import threading
from collections import Counter, OrderedDict
from collections.abc import Callable, Iterator
from concurrent.futures import Future
from contextlib import contextmanager
from pathlib import Path

import numpy as np
import torch

from minimax_flow.actor_weights import load_actor_weights
from minimax_flow.pb_bvw import GumbelSearchAgent, _build_gumbel_model_and_eval
from minimax_flow.xiangqi import XiangqiGame

_SHUFFLE_BLOCK = 65536  # crates/tengen-worker/src/artifacts.rs
_MAX_CACHED_MOVES = 100_000
_MOVE_TIMEOUT = 300.0


def read_hub_weights(path: Path) -> bytes:
    """Undo the Hub's zstd and byte-shuffle encoding of an actor network."""
    raw = np.frombuffer(subprocess.run(["zstd", "-dqc", str(path)], capture_output=True, check=True).stdout, np.uint8)
    out = []
    for start in range(0, len(raw), _SHUFFLE_BLOCK):
        block = raw[start : start + _SHUFFLE_BLOCK]
        index = np.arange(len(block))
        out.append(block[index // 2 + (index % 2) * ((len(block) + 1) // 2)])
    return np.concatenate(out).tobytes()


class NetworkServer:
    """One checkpoint with a fixed search budget, answering move requests from any thread."""

    def __init__(self, path: Path, *, arm: str, seed: int, evals: int, device: torch.device, max_batch: int = 16) -> None:
        from scripts.run_hub_task import resolve_run_setup

        run = {"game": "xiangqi", "arm": arm, "seed": seed, "samples_per_round": 65536, "reuse": 4}
        setup = resolve_run_setup(run, {}, device)
        setup.cfg.compile_eval = setup.cfg.compile_train = False
        model = _build_gumbel_model_and_eval(setup.game, setup.cfg, device)[0]
        weights = load_actor_weights(read_hub_weights(path))
        model.load_state_dict({k: v.float() if v.is_floating_point() else v for k, v in weights.items()}, strict=True)
        self.game = XiangqiGame(max_moves=0)
        self.agent = GumbelSearchAgent(
            self.game, model.to(device).eval(), device, budget_evals=evals, max_considered_actions=16, use_proof_bounds=True,
        )
        self.max_batch = max_batch
        self._requests: queue.Queue[tuple[bytes, Future] | None] = queue.Queue()
        threading.Thread(target=self._serve, daemon=True).start()

    def _serve(self) -> None:
        while (request := self._requests.get()) is not None:
            batch = [request]
            try:
                while len(batch) < self.max_batch and (request := self._requests.get(timeout=0.003)) is not None:
                    batch.append(request)
            except queue.Empty:
                pass
            try:
                if len(self.agent._cache) > _MAX_CACHED_MOVES:
                    self.agent._cache.clear()
                actions = self.agent.select_actions_batch([state for state, _ in batch], max_batch=self.max_batch)
            except Exception as error:
                for _, future in batch:
                    future.set_exception(error)
                continue
            for (_, future), action in zip(batch, actions):
                future.set_result(int(action))

    def select(self, state: bytes) -> int:
        future: Future = Future()
        self._requests.put((state, future))
        return future.result(timeout=_MOVE_TIMEOUT)

    def close(self) -> None:
        self._requests.put(None)


class NetworkPool:
    """Loads checkpoints when a game needs them and keeps the most recently used ones on the GPU."""

    def __init__(self, load: Callable[[str], NetworkServer], limit: int = 4) -> None:
        self._load, self._limit, self._lock = load, limit, threading.Lock()
        self._servers: OrderedDict[str, NetworkServer] = OrderedDict()
        self._users: Counter[str] = Counter()

    @contextmanager
    def player(self, name: str) -> Iterator[NetworkPlayer]:
        with self._lock:
            if name not in self._servers:
                for old in [n for n in self._servers if not self._users[n]][: max(0, len(self._servers) - self._limit + 1)]:
                    self._servers.pop(old).close()
                self._servers[name] = self._load(name)
            self._servers.move_to_end(name)
            self._users[name] += 1
        try:
            yield NetworkPlayer(self._servers[name])
        finally:
            with self._lock:
                self._users[name] -= 1


class NetworkPlayer:
    """Same interface as `EnginePlayer`, backed by a shared `NetworkServer`."""

    def __init__(self, server: NetworkServer) -> None:
        self.server = server

    def new_game(self) -> None:
        self.state, self.played = self.server.game.initial_state(), 0

    def best_move(self, moves: list[str]) -> str:
        game = self.server.game
        for move in moves[self.played :]:
            self.state = game.step(self.state, game.uci_to_action(self.state, move))
        self.played = len(moves)
        return game.action_to_uci(self.state, self.server.select(self.state))
