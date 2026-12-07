#!/usr/bin/env python3
"""Unified PyTorch/Triton execution entrypoint invoked by `tengen-worker` (`--driver pytorch`).

Every Hub run trains with Continual Self-Play v2.1: the config comes from the `--continual` path of the scale
scripts. `run.target_rounds` never reaches this file's hyperparameters; it only tells the Hub when to stop
dispatching (0 = never).
"""

from __future__ import annotations

from time import perf_counter

_IMPORTED_AT = perf_counter()

import contextlib
import hashlib
import inspect
import json
import math
import os
import shutil
import sys
import uuid
import gc
import queue
import signal
import threading
import traceback
from collections import OrderedDict
from contextvars import ContextVar
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

import numpy as np
import torch

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

import minimax_flow.gomoku_recipe as gm_scale
import minimax_flow.xiangqi_recipe as xq_scale
from minimax_flow.actor_weights import load_actor_weights, read_actor_config
from minimax_flow.distributed import (
    VERIFICATION_EXEMPT,
    ActorSpool,
    SelfPlayActorWorker,
    audit_shards_for_task,
    background_check,
    publish_actor_model_file,
)
from minimax_flow.shard_records import ROOT_OUTPUTS, max_game_plies
from minimax_flow.shard_verification import PrefetchCancelled, PreparedShard, prepare_shard, verifier_self_test
from minimax_flow.device_check import DeviceCheckFailed, check_device, sample_roots
from minimax_flow.games import GAMES, Game
from minimax_flow.idea30_kit import read_ckpt_state_dict_with_sha, save_json_atomic
from minimax_flow.pb_bvw import (
    GumbelSearchAgent,
    PBBVWConfig,
    _build_gumbel_model_and_eval,
    compute_continual_evals_full,
    train_gumbel_rounds,
)
from minimax_flow.auto_budget import run_budget_probe
from scripts.hub_eval_inference import LadderInference
from scripts.hub_external_eval import (
    INTERNAL_BATCH_SIZE, load_ladder, opening_setup, plays_external, resolve_engine,
    run_external_ladder, run_internal_ladder, sample_internal_games,
)

INTERNAL_EVAL = True
EVAL_OPPONENT_PAIRS = True
BUDGET_PROBE = True


# Matches MAX_PREFETCH_SHARDS_PER_ROUND in crates/tengen-worker/src/driver.rs.
MAX_PREFETCHED_SHARDS = 24
MAX_PREFETCHED_BYTES = 1536 * 1024 * 1024


class BackgroundNet:
    """A CPU network used by exactly one background check thread at a time (see ``HubExecutor.lend_background_net``)."""

    def __init__(self, key, model: torch.nn.Module):
        self.key = key
        self.model = model
        self.digest: str | None = None

    @staticmethod
    def key_of(game, cfg):
        return (game.name, cfg.arch, cfg.d_model, cfg.depth, cfg.value_bins)

    def holding(self, path: Path, digest: str) -> torch.nn.Module:
        """The network with these weights loaded; only the owning thread calls this."""
        if self.digest != digest:
            self.digest = None
            self.model.load_state_dict(load_actor_weights(path), strict=True, assign=False)
            self.digest = digest
        return self.model


def _extract_cached_wrapper(entry: Any) -> Any:
    """Return the underlying compiled wrapper from a `HubExecutor.models` or `actors` entry."""
    if isinstance(entry, tuple) and len(entry) >= 3:
        return entry[2]
    eval_wrapper = getattr(entry, "eval_model", None)
    if eval_wrapper is not None:
        return eval_wrapper
    return getattr(entry, "model", entry)


def _collect_compiled_codes(fn: Any) -> list[Any]:
    """Collect distinct underlying Python code objects for a compiled callable."""
    seen_objs: set[int] = set()
    seen_codes: set[int] = set()
    codes: list[Any] = []
    stack = [fn]

    def _record_code(obj: Any) -> None:
        code = getattr(obj, "__code__", None)
        if code is not None and id(code) not in seen_codes:
            seen_codes.add(id(code))
            codes.append(code)

    while stack:
        cur = stack.pop()
        if cur is None or id(cur) in seen_objs:
            continue
        seen_objs.add(id(cur))
        _record_code(cur)
        stack.append(getattr(cur, "__wrapped__", None))
        stack.append(getattr(cur, "_orig_mod", None))
    with contextlib.suppress(Exception):
        _record_code(inspect.unwrap(fn))
    return codes


def _release_inductor_cudagraphs(wrappers: list[Any], *, full_dynamo_reset: bool) -> None:
    """Tear down PyTorch Inductor CUDAGraphTreeManager pools held by dropped eval/actor wrappers."""
    had_cudagraph_wrapper = False
    codes_to_reset: list[Any] = []
    seen_codes: set[int] = set()

    def _collect_fn(fn: Any) -> None:
        for code in _collect_compiled_codes(fn):
            if id(code) not in seen_codes:
                seen_codes.add(id(code))
                codes_to_reset.append(code)

    for w in wrappers:
        is_cg = bool(getattr(w, "_use_buckets", False))
        compiled_map = getattr(w, "_compiled_map", None)
        if isinstance(compiled_map, dict) and is_cg:
            had_cudagraph_wrapper = True
            for fn in compiled_map.values():
                _collect_fn(fn)
        compiled_single = getattr(w, "_compiled", None)
        if compiled_single is not None and is_cg:
            had_cudagraph_wrapper = True
            _collect_fn(compiled_single)

    # Shut down active CUDAGraphTreeManagers BEFORE dropping wrapper/Dynamo refs; otherwise
    # finalizing the last cudagraphify_fn sets `container.tree_manager = None` first and
    # `reset_cudagraph_trees()` skips `shutdown()`.
    if had_cudagraph_wrapper or (full_dynamo_reset and hasattr(torch, "_dynamo")):
        with contextlib.suppress(ImportError, AttributeError):
            from torch._inductor import cudagraph_trees

            cudagraph_trees.reset_cudagraph_trees()

    for w in wrappers:
        compiled_map = getattr(w, "_compiled_map", None)
        if isinstance(compiled_map, dict):
            compiled_map.clear()
        if hasattr(w, "_compiled"):
            w._compiled = None

    if full_dynamo_reset and hasattr(torch, "_dynamo"):
        torch._dynamo.reset()
    elif had_cudagraph_wrapper:
        reset_code = getattr(getattr(torch, "_dynamo", None), "reset_code", None)
        if reset_code is not None:
            for code in codes_to_reset:
                reset_code(code)


class HubExecutor:
    def __init__(self):
        self.sessions = {}
        self.actors = {}
        self.actor_history = {}
        self.models = {}
        self.load_sec = 0.0
        self.peak_working_bytes = {}
        self.prefetched_shards: OrderedDict[tuple[Any, ...], PreparedShard] = OrderedDict()
        self.prefetched_bytes = 0
        self.prefetch_lock = threading.Lock()
        # The CPU network of background shard checks while no prefetch thread owns it.
        self.idle_background_net: BackgroundNet | None = None
        self.background_lock = threading.Lock()

    def lend_background_net(self, game, cfg) -> "BackgroundNet":
        """Hand a CPU network to one prefetch thread, which owns it until ``return_background_net``.

        Called on the training thread: building draws initial weights from the process-wide RNG, which ``fork_rng``
        in another thread would rewind under the trainer. A thread still running from an earlier round keeps its own
        network, so this one never shares weights with it.
        """
        key = BackgroundNet.key_of(game, cfg)
        with self.background_lock:
            net, self.idle_background_net = self.idle_background_net, None
        if net is not None and net.key == key:
            return net
        with torch.random.fork_rng(devices=[]):
            model = _build_gumbel_model_and_eval(game, cfg, torch.device("cpu"))[0].eval()
        return BackgroundNet(key, model)

    def return_background_net(self, net: "BackgroundNet") -> None:
        """Take back a network whose thread has exited; only the latest one is kept."""
        with self.background_lock:
            self.idle_background_net = net

    def store_prefetched_shard(
        self,
        key: tuple[Any, ...],
        prepared: PreparedShard,
        *,
        cancel_event: threading.Event | None = None,
    ) -> None:
        if prepared.est_bytes > MAX_PREFETCHED_BYTES:
            return
        with self.prefetch_lock:
            if cancel_event is not None and cancel_event.is_set():
                return
            old = self.prefetched_shards.pop(key, None)
            if old is not None:
                self.prefetched_bytes -= old.est_bytes
            self.prefetched_shards[key] = prepared
            self.prefetched_bytes += prepared.est_bytes
            while (
                len(self.prefetched_shards) > MAX_PREFETCHED_SHARDS
                or self.prefetched_bytes > MAX_PREFETCHED_BYTES
            ) and len(self.prefetched_shards) > 0:
                _, evicted = self.prefetched_shards.popitem(last=False)
                self.prefetched_bytes -= evicted.est_bytes

    def take_prefetched_shard(self, key: tuple[Any, ...]) -> PreparedShard | None:
        with self.prefetch_lock:
            item = self.prefetched_shards.pop(key, None)
            if item is not None:
                self.prefetched_bytes -= item.est_bytes
            return item

    def clear_prefetched_run(self, run_id: str) -> None:
        with self.prefetch_lock:
            for k in [k for k in self.prefetched_shards if k[0] == run_id]:
                evicted = self.prefetched_shards.pop(k)
                self.prefetched_bytes -= evicted.est_bytes

    def inventory(self):
        return [s["descriptor"] for s in self.sessions.values()]

    def _drop_cached_entries(
        self,
        *,
        actors: bool = False,
        models: bool = False,
        full_dynamo_reset: bool = False,
        empty_cuda_cache: bool = True,
    ) -> None:
        dropped: list[Any] = []
        if actors and self.actors:
            dropped.extend(_extract_cached_wrapper(actor) for actor in self.actors.values())
            self.actors.clear()
        if models and self.models:
            dropped.extend(_extract_cached_wrapper(entry) for entry in self.models.values())
            self.models.clear()
        if dropped or full_dynamo_reset:
            _release_inductor_cudagraphs(dropped, full_dynamo_reset=full_dynamo_reset)
            dropped.clear()
        gc.collect()
        if empty_cuda_cache:
            torch.cuda.empty_cache()

    def release_models(self):
        with self.background_lock:
            self.idle_background_net = None
        with self.prefetch_lock:
            self.prefetched_shards.clear()
            self.prefetched_bytes = 0
        self._drop_cached_entries(
            actors=True,
            models=True,
            full_dynamo_reset=not self.sessions,
            empty_cuda_cache=torch.cuda.is_available(),
        )

    def model(self, setup, path, device, digest):
        start = perf_counter()
        key = (setup.game.name, repr(setup.cfg), str(device))
        previous, model, compiled = self.models.get(key, (None, None, None))
        if model is not None and digest and digest == previous:
            return compiled
        if model is None:
            # Keep at most one reconstructible model of each device type.
            evicted = []
            for old in [k for k in self.models if k[-1] == str(device)]:
                evicted.append(_extract_cached_wrapper(self.models.pop(old)))
            if evicted:
                _release_inductor_cudagraphs(evicted, full_dynamo_reset=False)
                evicted.clear()
                gc.collect()
            with torch.random.fork_rng(devices=[device] if device.type == "cuda" else []):
                model, compiled, _ = _build_gumbel_model_and_eval(setup.game, setup.cfg, device)
                model.eval()
        if not digest or previous != digest:
            sd = load_actor_weights(path)
            model.load_state_dict(sd, strict=True, assign=False)
        self.models[key] = (digest, model, compiled)
        self.load_sec += perf_counter() - start
        return compiled


_active = ContextVar("hub_executor", default=None)
_active_digest = ContextVar("leased_model_digest", default=None)
_protocol = ContextVar("hub_protocol", default=None)
_measurements = ContextVar("hub_task_measurements", default=None)


def measure(**values):
    record = _measurements.get()
    if record is not None:
        record.update(values)



def _small_arm(d_model: int, n_outer: int, *, lr: float) -> dict[str, Any]:
    """Scale the `u_dw_ray` layout of `XQ_SPECS` down: 64 channels per head, half-width inner blocks."""
    return {
        "arch": "u_dw_ray",
        "d_model": d_model,
        "n_heads": d_model // 64,
        "depth": 3 * n_outer,
        "n_outer_override": n_outer,
        "d_inner_override": d_model // 2,
        "ffn_hidden_override": d_model,
        "pos_mode": "edge_dist",
        "edge_dist_k": 5,
        "loop_mid_iters": 1,
        "loop_train_iters": (),
        "cond_mode": "sc_ada",
        "cond_start_layer": 1,
        "cond_norm": False,
        "lr": lr,
        "lr_warmup_rounds": 8,
    }


# Networks for games without a scale script (go9, othello). An arm only defines the network; the training recipe
# is the one of the scale scripts.
_SMALL_ARMS: dict[str, dict[str, Any]] = {
    "mini": {
        **_small_arm(64, 2, lr=1.0e-3),
        "arch": "transformer",
        "d_model": 32,
        "n_heads": 4,
        "depth": 2,
        "cond_mode": "none",
    },
    "b2c64": _small_arm(64, 2, lr=8.0e-4),
    "b3c128": _small_arm(128, 3, lr=6.0e-4),
}

# `config_overrides` keys -> scale-script flags. Anything else is rejected, so that a typo or a retired key
# (static openings, fixed LR horizons) cannot silently train a different recipe.
_TRAIN_OVERRIDE_FLAGS: dict[str, str] = {
    "n_parallel_sp": "--n-parallel-sp",
    "n_evals_full": "--n-evals-full",
    "root_buf_cap": "--root-buf-cap",
    "lr_decay_rounds": "--lr-decay-rounds",
    "swa_scale": "--swa-scale",
    "publish_swa_actor": "--publish-swa-actor",
    "compile_eval": "--compile-eval",
    "compile_train": "--compile-train",
    "grad_checkpoint": "--grad-checkpoint",
}
_SMOKE_EVAL_OVERRIDES = frozenset({"eval_mcts_evals", "eval_pairs"})


@dataclass(frozen=True)
class RunSetup:
    game: Game
    cfg: PBBVWConfig
    save_tag: str
    rounds: int
    train_steps: int


def _resolve_device(raw: str) -> torch.device:
    if raw == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(raw)


def resolve_run_setup(run: dict[str, Any], overrides: dict[str, Any], device: torch.device) -> RunSetup:
    """Derive the `--continual` training setup shared by this run's self-play, learning and evaluation tasks."""
    game_name, arm, seed = str(run["game"]), str(run["arm"]), int(run["seed"])
    unknown = sorted(set(overrides) - set(_TRAIN_OVERRIDE_FLAGS) - _SMOKE_EVAL_OVERRIDES)
    if unknown:
        raise ValueError(
            f"Unsupported config_overrides {unknown}; valid: {sorted({*_TRAIN_OVERRIDE_FLAGS, *_SMOKE_EVAL_OVERRIDES})}"
        )
    if "swa_scale" in overrides:
        raw_swa = overrides["swa_scale"]
        if type(raw_swa) is not int or raw_swa < 0:
            raise ValueError(f"config_overrides.swa_scale must be a non-negative integer, got {raw_swa!r}")
    if "publish_swa_actor" in overrides:
        raw_pub = overrides["publish_swa_actor"]
        if not isinstance(raw_pub, str) or raw_pub not in ("on", "off"):
            raise ValueError(f"config_overrides.publish_swa_actor must be 'on' or 'off', got {raw_pub!r}")
        if raw_pub == "on":
            if "swa_scale" not in overrides:
                raise ValueError(
                    "config_overrides.publish_swa_actor='on' requires an explicit swa_scale override "
                    "(refusing implicit 128-round continual preset window)"
                )
            if overrides["swa_scale"] <= 0:
                raise ValueError("config_overrides.publish_swa_actor='on' requires swa_scale >= 1")
    argv = ["--mode", "train", "--continual", "--seed", str(seed)]
    if device.type == "cuda":
        argv += ["--compile-train", "default"]
    for key, flag in _TRAIN_OVERRIDE_FLAGS.items():
        if key in overrides:
            argv += [flag, str(overrides[key])]

    if game_name in ("gomoku15_multirule", "xiangqi"):
        scale, arms = (
            (gm_scale, gm_scale.SPECS) if game_name == "gomoku15_multirule" else (xq_scale, xq_scale.XQ_SPECS)
        )
        if arm not in arms:
            raise ValueError(f"Unknown {game_name} arm {arm!r}; valid: {sorted(arms)}")
        args = scale.build_arg_parser().parse_args([*argv, "--arm", arm])
        cfg = scale.train_cfg_from_args(args, device)
        save_tag = scale.save_tag_for(arm, seed=seed, continual=True)
    elif game_name in GAMES:
        scale = xq_scale
        if arm not in _SMALL_ARMS:
            raise ValueError(f"Unknown {game_name} arm {arm!r}; valid: {sorted(_SMALL_ARMS)}")
        args = scale.build_arg_parser().parse_args(argv)
        cfg = scale.train_cfg_from_args(args, device, spec=_SMALL_ARMS[arm], game_name=game_name)
        if GAMES[game_name].action_mode == "place_pass":
            cfg.pass_token_mode = "cls"  # PASS has no board cell to read its logit from
        save_tag = f"{arm}_cont_s{seed}"
    else:
        raise ValueError(f"Unsupported game {game_name!r}; known: {sorted(GAMES)}")

    if device.type == "cuda":
        if args.grad_checkpoint == "auto":
            cfg.use_grad_checkpoint = False
        if torch.cuda.get_device_capability(device) < (7, 0):
            cfg.compile_train = cfg.compile_eval = False
    rounds, _ = scale.resolve_round_horizon(args)
    train_steps = run["samples_per_round"] // (cfg.node_batch_size + cfg.td_batch_size)
    if train_steps < 1:
        raise ValueError(
            f"samples_per_round ({run['samples_per_round']}) must be >= {cfg.node_batch_size + cfg.td_batch_size}"
        )
    return RunSetup(game=GAMES[game_name], cfg=cfg, save_tag=save_tag, rounds=rounds, train_steps=train_steps)


def _verify_model_max_evals_full(models_by_round: dict[int, Path]) -> int:
    """Return max `n_evals_full` recorded across verification weights (0 when legacy/unset)."""
    max_ev = 0
    for mp in models_by_round.values():
        mcfg = read_actor_config(mp)
        if mcfg is not None and "n_evals_full" in mcfg:
            max_ev = max(max_ev, int(mcfg["n_evals_full"]))
    return max_ev


def _resolve_shard_cfg(
    run: dict[str, Any],
    default_cfg: PBBVWConfig,
    default_overrides: dict[str, Any],
    shard_overrides: Any,
    *,
    model_path: Path | None = None,
    unpack_search_floor: int = 0,
    device: torch.device,
) -> PBBVWConfig:
    ov = dict(shard_overrides) if isinstance(shard_overrides, dict) else default_overrides
    scfg = default_cfg if ov == default_overrides else resolve_run_setup(run, ov, device).cfg
    if "n_evals_full" not in ov:
        if model_path is not None:
            mcfg = read_actor_config(model_path)
            if mcfg is not None and "n_evals_full" in mcfg:
                return replace(scfg, n_evals_full=int(mcfg["n_evals_full"]), auto_scale_evals_full=False)
        scaled = compute_continual_evals_full(scfg, int(run.get("total_rows", 0)))
        if model_path is None:
            if scfg.auto_scale_evals_full:
                scaled = max(scaled, int(scfg.evals_scale_max))
            scaled = max(scaled, int(unpack_search_floor))
        scfg = replace(scfg, n_evals_full=max(int(scfg.n_evals_full), scaled))
    return scfg


def _task_seed(task: dict[str, Any]) -> int:
    """Give every lease its own self-play stream; shards of one round share weights and would otherwise repeat games."""
    run = task["run"]
    key = f"{run['id']}|{int(run['seed'])}|{int(task['model_round'])}|{task['lease_id']}"
    return int.from_bytes(hashlib.sha256(key.encode("utf-8")).digest()[:8], "big")


def _handle_selfplay(task: dict[str, Any], device: torch.device) -> dict[str, Any]:
    t0 = perf_counter()
    run = task["run"]
    overrides = dict(task.get("config_overrides") or {})
    setup = resolve_run_setup(run, overrides, device)
    game, cfg = setup.game, setup.cfg
    if "n_evals_full" not in overrides:
        mcfg = read_actor_config(Path(task["model_path"]))
        if mcfg is not None and "n_evals_full" in mcfg:
            cfg = replace(cfg, n_evals_full=int(mcfg["n_evals_full"]), auto_scale_evals_full=False)
    model_round = int(task["model_round"])
    out_shard = Path(task["output_shard_path"])
    out_shard.parent.mkdir(parents=True, exist_ok=True)
    spool_dir = out_shard.parent / "_sp_spool"
    state = _active.get()
    key = (run["id"], run["epoch"], repr(cfg), str(device))
    worker = state.actors.get(key) if state else None
    if worker is None:
        if state and state.actors:
            state._drop_cached_entries(
                actors=True,
                full_dynamo_reset=False,
                empty_cuda_cache=(device.type == "cuda" and torch.cuda.is_available()),
            )
        worker = SelfPlayActorWorker(
            game,
            cfg,
            spool_dir=spool_dir,
            device=device,
            actor_id=str(task.get("node_id", "hub_actor")),
            epoch=run["epoch"],
            evals_per_shard=int(task["target_evals"]),
            seed=_task_seed(task),
        )
        if state:
            state.actors[key] = worker
    worker.spool = ActorSpool(spool_dir)
    worker.evals_per_shard = int(task["target_evals"])
    worker.rng = np.random.default_rng(_task_seed(task))
    history = state.actor_history.get(run["id"]) if state else None
    if history and history[0] == run["epoch"]:
        _, worker.rgsc_pool, estimated_cost = history
    else:
        games = run["total_games"]
        estimated_cost = run["total_evals"] / games if games else None
    digest = _active_digest.get()
    if not digest or getattr(worker, "wire_digest", None) != digest:
        began = perf_counter()
        publish_actor_model_file(
            spool_dir,
            model_path=Path(task["model_path"]),
            round_idx=model_round,
            cum_evals=int(run.get("total_evals", 0)),
            game=game,
            arm_name=setup.save_tag,
            cfg=cfg,
            tau_play=float(cfg.tau_play_start),
        )
        worker.maybe_reload_model()
        worker.wire_digest = digest
        if state:
            state.load_sec += perf_counter() - began
    worker.loaded_round = model_round
    play_started = perf_counter()
    inference_counts = [0, 0]
    try:
        with sample_roots(inference_counts=inference_counts) as samples:
            shard_fp, cost = worker.run_complete_shard(estimated_cost)
    finally:
        rows, calls = inference_counts
        measure(run=perf_counter()-play_started, avg_inference_batch=rows/calls if calls else None)
    measure(run=perf_counter()-play_started-worker.last_stats["publish"], **worker.last_stats)
    reference = _load_eval_model(setup, Path(task["model_path"]), torch.device("cpu"))
    check_started = perf_counter()
    check_device(samples, reference, cfg, measure=measure)
    self_check_sec = perf_counter() - check_started
    if state:
        state.actor_history[run["id"]] = (run["epoch"], worker.rgsc_pool, cost)
    shutil.move(str(shard_fp), str(out_shard))

    with np.load(out_shard, allow_pickle=False) as z:
        meta = json.loads(bytes(z["meta_json"].tobytes()).decode("utf-8"))
        rows_count = int(meta["rows"])

    wall_sec = perf_counter() - t0
    evals_spent = int(meta["evals"])
    games_count = int(meta["n_trajs_added"])
    measure(evals=evals_spent, games=games_count, rows=rows_count, self_check=self_check_sec)
    _print_progress(evals_spent, games_count, wall_sec)
    sig = {k: meta[k] for k in ("game_name", "arch", "d_model", "depth", "continual", "tau_play", "model_round")}
    return {
        "self_check_sec": self_check_sec,
        "model_rounds": meta["model_rounds"],
        "evals_spent": evals_spent,
        "games_count": games_count,
        "rows_count": rows_count,
        "wall_sec": wall_sec,
        "signature_json": json.dumps({**sig, "n_evals_full": int(cfg.n_evals_full)}, ensure_ascii=False),
    }


def _print_progress(evals_done: int, games_done: int, wall_sec: float) -> None:
    measure(evals=evals_done, games=games_done)
    payload = {
        "evals_done": int(evals_done),
        "games_done": int(games_done),
        "sps": evals_done / max(wall_sec, 1e-4),
    }
    if _protocol.get() is not None:
        print(json.dumps({"event": "progress", "data": payload}), file=_protocol.get(), flush=True)
    else:
        print(f"[progress] {json.dumps(payload)}", flush=True)


def _round_sample_credit(task: dict[str, Any], previous: dict[str, Any] | None, from_round: int) -> int:
    """Sample credit this round starts from.

    A lookahead lease is granted before its parent round is committed, so ``run.sample_credit`` is one round stale;
    the resident session that trained the parent carries the credit the Hub will commit with it.
    """
    if not task.get("sample_credit_from_session"):
        return int(task["run"]["sample_credit"])
    if task.get("session_id") is None or previous is None:
        raise ValueError("sample_credit_from_session needs the resident learning session")
    if previous["descriptor"]["round"] != from_round:
        raise ValueError(
            f"sample_credit_from_session: session is at round {previous['descriptor']['round']}, lease starts at {from_round}"
        )
    credit = previous.get("sample_credit_after")
    if credit is None:
        raise ValueError("sample_credit_from_session: the previous round recorded no sample credit")
    return int(credit)


def _verify_timings(stats: dict[str, Any], load_sec: float) -> dict[str, float]:
    """Split verification time: CPU replay, root forward (training targets), audited trees, re-searches."""
    forward = float(stats["verify_forward_sec"])
    recompute = float(stats["verify_tree_sec"])
    research = float(stats["verify_research_sec"])
    replay = max(0.0, float(stats["verification_sec"]) - forward - recompute - research - load_sec)
    return dict(replay=replay, forward=forward, recompute=recompute, research=research)


def _handle_verify_shards(task: dict[str, Any], device: torch.device) -> dict[str, Any]:
    """Evaluator audit of shards a learner ingested with ``audit: "deferred"``; nothing is uploaded."""
    t0 = perf_counter()
    run = task["run"]
    overrides = dict(task.get("config_overrides") or {})
    setup = resolve_run_setup(run, overrides, device)
    executor = _active.get() or HubExecutor()
    weights = {int(m["round"]): m for m in task["verify_models"]}
    models_by_round = {r: Path(m["path"]) for r, m in weights.items()}

    def verification_model(r):
        item = weights[r]
        return executor.model(setup, Path(item["path"]), device, item.get("sha256") or item["path"])

    def cfg_for_shard(_path, lease: dict[str, Any], model_round: int | None) -> PBBVWConfig:
        model_path = models_by_round.get(model_round) if model_round is not None else None
        return _resolve_shard_cfg(
            run, setup.cfg, overrides, lease.get("config_overrides"), model_path=model_path, device=device,
        )

    checking = perf_counter()
    for sh in task["shards"]:
        r = int(sh["model_round"])
        if r in weights:
            # Cached per verification config, so each distinct recipe is tested once.
            verifier_self_test(setup.game, cfg_for_shard(None, sh, r), verification_model(r), device)
    self_check_sec = perf_counter() - checking
    loaded = executor.load_sec
    audited = audit_shards_for_task(
        task["shards"],
        game=setup.game,
        game_name=setup.game.name,
        cfg_for_shard=cfg_for_shard,
        verify_models=models_by_round,
        load_model=verification_model,
    )
    verdicts = audited["shard_verdicts"]
    measure(
        self_check=self_check_sec,
        verify=_verify_timings(audited, executor.load_sec - loaded),
        shards_accepted=sum(v["outcome"] == "ingested" for v in verdicts),
        shards_rejected=sum(v["outcome"] == "rejected" for v in verdicts),
        max_deviation_ratio=max(
            (v["max_numeric_ratio"] for v in verdicts if v.get("max_numeric_ratio") is not None), default=None
        ),
        spotcheck_moves=audited["spotcheck_moves"],
    )
    for verdict in verdicts:
        print(f"[shard_audit] {json.dumps(verdict)}", flush=True)
    return {"self_check_sec": self_check_sec, "wall_sec": perf_counter() - t0, "shard_verdicts": verdicts}


def _background_check_prefetched(
    net: BackgroundNet,
    prepared: PreparedShard,
    info: dict[str, Any],
    sha: str,
    *,
    run: dict[str, Any],
    cfg: PBBVWConfig,
    overrides: dict[str, Any],
    game: Game,
    device: torch.device,
    unpack_cfg: PBBVWConfig,
    cancel_event: threading.Event | None,
) -> PreparedShard:
    """Check a prefetched exempt shard against its producer's root outputs while the GPU trains.

    ``info`` is the prefetch record the client wrote next to the shard: the Hub's per-shard policy (same fields as a
    lease) and the weights it was played with. The check runs without the sampled tree audit (the learner part of a
    deferred or exempt shard); the learner reuses the result only if its lease agrees (see
    ``distributed.background_check``); shards of other policies, or whose weights are missing, are verified in the
    foreground as before.
    """
    model_path, digest, model_round = info.get("model_path"), info.get("model_sha256"), info.get("model_round")
    if (
        info.get("verification") != VERIFICATION_EXEMPT
        # Only a format-4 shard carries the producer outputs a background check uses; others need no weights here.
        or info.get("shard_format") != 4
        or ROOT_OUTPUTS not in prepared.arrays
        or not model_path
        or not Path(model_path).is_file()
        or not digest
        or not isinstance(model_round, int)
    ):
        return prepared
    vcfg = _resolve_shard_cfg(run, cfg, overrides, info.get("config_overrides"), model_path=Path(model_path), device=device)
    if vcfg.n_evals_full > unpack_cfg.n_evals_full:
        # The trees were unpacked under a smaller search bound than these weights played with.
        return prepared
    if BackgroundNet.key_of(game, vcfg) != net.key:
        return prepared
    # Loaded before the check: a weights problem skips the background check, it never rejects the shard.
    model = net.holding(Path(model_path), str(digest).lower())

    def load_model(r):
        if r != model_round:
            raise ValueError(f"weights outside accepted rounds: produced={model_round}, used={r}")
        return model

    check = background_check(
        prepared, game=game, cfg=vcfg, sha256=sha, model_digest=str(digest).lower(), load_model=load_model,
        audit=False, check_level=str(info.get("check_level") or "normal"), cancel_event=cancel_event,
    )
    if check is None:
        return prepared
    rows = sum(
        v.nbytes
        for game_rows in (check.check.games if check.check else ())
        if game_rows.batch
        for v in game_rows.batch.values()
        if isinstance(v, np.ndarray)
    )
    return replace(prepared, background=check, est_bytes=prepared.est_bytes + rows)


def _handle_learn(task: dict[str, Any], device: torch.device) -> dict[str, Any]:
    t0 = perf_counter()
    run = task["run"]
    overrides = dict(task.get("config_overrides") or {})
    setup = resolve_run_setup(run, overrides, device)
    game, cfg, save_tag = setup.game, setup.cfg, setup.save_tag
    out_actor = Path(task["output_actor_model_path"])
    out_resume = Path(task["output_resume_path"]) if task["upload_resume"] else None
    out_actor.parent.mkdir(parents=True, exist_ok=True)
    work_root = out_actor.parent / "_learn_work"
    save_dir = work_root / "save"
    spool_dir = work_root / "spool"
    spool = ActorSpool(spool_dir)
    save_dir.mkdir(parents=True, exist_ok=True)

    from_round = int(task["from_round"])
    target_round = int(task["target_round"])
    prefix = f"{game.name}_{save_tag}"
    resume_fp = save_dir / f"{prefix}_resume.pt"
    executor = _active.get() or HubExecutor()
    previous = executor.sessions.get(run["id"])
    session_id = task["session_id"]
    sample_credit = _round_sample_credit(task, previous, from_round)
    structural_key = (
        run["game"],
        run["arm"],
        cfg.arch,
        cfg.d_model,
        cfg.depth,
        cfg.compile_eval,
        cfg.compile_eval_mode,
        cfg.compile_train,
        cfg.compile_train_mode,
        cfg.use_grad_checkpoint,
        int(run["seed"]),
        str(device),
    )
    reopened_session = False
    if session_id is not None:
        expected = dict(run_id=run["id"], epoch=run["epoch"], round=from_round, session_id=session_id)
        if not previous or previous["descriptor"] != expected:
            raise ValueError("learning session does not match the leased state")
        if previous["structural_key"] != structural_key:
            executor.clear_prefetched_run(run["id"])
            try:
                previous["rounds"].send({"flush_resume_only": True, "save_dir": save_dir})
            finally:
                previous["rounds"].close()
                executor.sessions.pop(run["id"], None)
            reopened_session = True
    elif previous:
        executor.clear_prefetched_run(run["id"])
        previous["rounds"].close()
        del executor.sessions[run["id"]]
    if target_round != from_round + 1:
        raise ValueError("a learning lease must advance exactly one round")
    if task.get("resume_path"):
        shutil.copyfile(task["resume_path"], resume_fp)
    elif from_round > 0 and session_id is None:
        raise ValueError(
            f"learn_round from_round={from_round} needs a resume checkpoint; refusing to restart training from scratch"
        )

    shard_inputs = {}
    for idx, sh in enumerate(task.get("shards") or []):
        src = Path(sh["path"])
        dst_name = f"shard_r{int(sh.get('model_round', 0)):05d}_hub_{idx:04d}.npz"
        dst = spool.incoming_dir / dst_name
        dst.unlink(missing_ok=True)
        try:
            os.link(src, dst)
        except OSError:
            shutil.copy2(src, dst)
        shard_inputs[dst_name] = sh

    def _take_prepared(_path: Path, lease: dict[str, Any]) -> PreparedShard | None:
        sha = lease.get("sha256")
        if not sha or "target_evals" not in lease:
            return None
        key = (
            run["id"],
            int(run["epoch"]),
            str(sha).lower(),
            int(lease["target_evals"]),
            game.name,
        )
        return executor.take_prefetched_shard(key)

    verification_weights = {int(m["round"]): m for m in task["verify_models"]}
    verify_model_digests = {r: str(m["sha256"]).lower() for r, m in verification_weights.items() if m.get("sha256")}
    models_by_round = {int(m["round"]): Path(m["path"]) for m in task["verify_models"]}
    verify_model_max = _verify_model_max_evals_full(models_by_round)

    prefetch_ready_raw = task.get("prefetch_ready_dir")
    prefetch_ready_dir = Path(prefetch_ready_raw) if prefetch_ready_raw else None
    stop_prefetch = threading.Event()
    prefetch_thread: threading.Thread | None = None

    def _pre_unpack_worker(net: BackgroundNet) -> None:
        try:
            _pre_unpack(net)
        finally:
            executor.return_background_net(net)

    def _pre_unpack(net: BackgroundNet) -> None:
        assert prefetch_ready_dir is not None
        seen_bad: set[str] = set()
        while not stop_prefetch.is_set():
            found_work = False
            try:
                entries = sorted(prefetch_ready_dir.glob("*.json")) if prefetch_ready_dir.is_dir() else []
            except OSError:
                entries = []
            for meta_fp in entries:
                if stop_prefetch.is_set():
                    return
                if meta_fp.name in seen_bad:
                    continue
                stem = meta_fp.stem.lower()
                if len(stem) != 64 or not all(c in "0123456789abcdef" for c in stem):
                    seen_bad.add(meta_fp.name)
                    continue
                npz_fp = prefetch_ready_dir / f"{stem}.npz"
                remove_staged = True
                try:
                    info = json.loads(meta_fp.read_text(encoding="utf-8"))
                    if str(info.get("sha256", "")).lower() != stem:
                        seen_bad.add(meta_fp.name)
                        continue
                    target_ev = int(info["target_evals"])
                    if not npz_fp.is_file():
                        seen_bad.add(meta_fp.name)
                        continue
                    key = (run["id"], int(run["epoch"]), stem, target_ev, game.name)
                    with executor.prefetch_lock:
                        already = key in executor.prefetched_shards
                    if not already:
                        scfg = _resolve_shard_cfg(
                            run, cfg, overrides, info.get("config_overrides"),
                            unpack_search_floor=verify_model_max, device=device,
                        )
                        prepared = prepare_shard(
                            npz_fp,
                            game,
                            scfg,
                            target_ev,
                            complete=True,
                            cancel_event=stop_prefetch,
                        )
                        prepared = _background_check_prefetched(
                            net, prepared, info, stem, run=run, cfg=cfg, overrides=overrides, game=game,
                            device=device, unpack_cfg=scfg, cancel_event=stop_prefetch,
                        )
                        executor.store_prefetched_shard(key, prepared, cancel_event=stop_prefetch)
                    found_work = True
                except PrefetchCancelled:
                    remove_staged = False
                    return
                except Exception:
                    seen_bad.add(meta_fp.name)
                finally:
                    if remove_staged:
                        try:
                            meta_fp.unlink(missing_ok=True)
                            npz_fp.unlink(missing_ok=True)
                        except OSError:
                            pass
                if stop_prefetch.wait(0.005):
                    return
            if not found_work:
                stop_prefetch.wait(0.25)

    def _on_train_start(accepted_rows: int, planned_samples: int) -> None:
        nonlocal prefetch_thread
        search_cap = max(
            int(cfg.n_evals_full),
            int(cfg.n_evals_fast),
            compute_continual_evals_full(cfg, int(run.get("total_rows", 0))),
            int(verify_model_max),
        )
        if cfg.auto_scale_evals_full:
            search_cap = max(search_cap, int(cfg.evals_scale_max))
        payload = {
            "parallel": int(cfg.n_parallel_sp),
            "plies": int(max_game_plies(game)),
            "search": int(search_cap),
            "n_actions": int(game.n_actions),
            "accepted_rows": int(accepted_rows),
            "planned_samples": int(planned_samples),
        }
        if _protocol.get() is not None:
            print(json.dumps({"event": "train_started", "data": payload}), file=_protocol.get(), flush=True)
        if device.type == "cuda" and (executor.models or executor.actors):
            # Release cached GPU wrappers and tear down any Inductor CUDA Graph tree pools before training.
            executor._drop_cached_entries(
                actors=True,
                models=True,
                full_dynamo_reset=False,
                empty_cuda_cache=True,
            )
        if prefetch_ready_dir is not None and prefetch_thread is None:
            prefetch_thread = threading.Thread(
                target=_pre_unpack_worker,
                args=(executor.lend_background_net(game, cfg),),
                name="shard-preunpack",
                daemon=True,
            )
            prefetch_thread.start()

    def _on_round(_r_done: int, _m, _swa, _b, entry: dict[str, Any]) -> None:
        _print_progress(entry["ingested_evals"] + entry["local_sp_evals"], entry["sp_trajs"], perf_counter() - t0)

    verify_setup = (
        replace(setup, cfg=replace(setup.cfg, compile_eval_mode="default"))
        if getattr(setup.cfg, "compile_eval_mode", "default") in ("reduce-overhead", "max-autotune")
        else setup
    )

    def verification_model(r):
        item = verification_weights[r]
        return executor.model(verify_setup, Path(item["path"]), device, item.get("sha256") or item["path"])

    def shard_cfg_resolver(lease: dict[str, Any], model_round: int | None) -> PBBVWConfig:
        sh_ov = lease.get("config_overrides") if isinstance(lease, dict) else None
        model_path = models_by_round.get(model_round) if model_round is not None else None
        return _resolve_shard_cfg(run, cfg, overrides, sh_ov, model_path=model_path, device=device)

    inputs = dict(
        verification_model=verification_model,
        prepared_shards=_take_prepared,
        shard_cfg_resolver=shard_cfg_resolver,
        verify_model_digests=verify_model_digests,
        on_train_start=_on_train_start,
        report_training_metrics=_measurements.get() is not None,
        auto_grad_checkpoint=device.type == "cuda" and overrides.get("grad_checkpoint", "auto") == "auto",
        cfg=cfg,
        train_steps=setup.train_steps,
        max_model_lag_rounds=int(run["max_model_lag_rounds"]),
        from_round=from_round,
        save_dir=save_dir,
        spool=spool_dir,
        shards=shard_inputs,
        models=models_by_round,
        callback=_on_round,
        upload_resume=task["upload_resume"],
        replay_chunks_dir=task.get("replay_chunks_dir"),
        resume_replay_chunks=task.get("resume_replay_chunks") or [],
        sample_credit=sample_credit, reuse=run["reuse"], samples_per_round=run["samples_per_round"],
    )
    if session_id is None or reopened_session:
        if session_id is None:
            session_id = uuid.uuid4().hex
        rounds = train_gumbel_rounds(
            game,
            cfg,
            seed=int(run["seed"]),
            rounds=setup.rounds,
            evals_per_round=None,
            train_steps_per_round=setup.train_steps,
            device=device,
            save_dir=save_dir,
            arm_name=save_tag,
            actor_arm=run["arm"],
            eval_every=1,
            resume=from_round > 0,
            actor_spool_dir=spool_dir,
            max_model_lag_rounds=int(run["max_model_lag_rounds"]),
            live_round=inputs,
        )
        request = None
    else:
        rounds = previous["rounds"]
        request = inputs
    def _stop_prefetch_worker() -> None:
        stop_prefetch.set()
        if prefetch_thread is not None:
            prefetch_thread.join(timeout=5.0)

    try:
        res = rounds.send(request)
    except BaseException:
        _stop_prefetch_worker()
        executor.clear_prefetched_run(run["id"])
        executor.sessions.pop(run["id"], None)
        rounds.close()
        raise
    else:
        returned = perf_counter()
        _stop_prefetch_worker()
    executor.sessions[run["id"]] = dict(
        rounds=rounds,
        recipe=(repr(cfg), run["samples_per_round"], run["reuse"], run["seed"], str(device)),
        structural_key=structural_key,
        descriptor=dict(run_id=run["id"], epoch=run["epoch"], round=target_round, session_id=session_id),
    )
    if device.type == "cuda":
        # A native actor lease can run next while this learner session stays alive.
        torch.cuda.empty_cache()

    if not spool.model_path.is_file():
        raise FileNotFoundError(f"Missing published actor weights at {spool.model_path}")
    copying = perf_counter()
    shutil.copy2(spool.model_path, out_actor)
    if out_resume is not None:
        shutil.copyfile(resume_fp, out_resume)

    history = res["history"]
    last = history[-1]
    prev = history[-2] if len(history) > 1 else {}
    executor.sessions[run["id"]]["sample_credit_after"] = last.get("sample_credit_after")

    def _added(key: str) -> float:
        return last[key] - prev.get(key, 0)

    verify_load = executor.load_sec
    executor.load_sec += inputs.get("load_session_sec", 0.0)
    # Before the round's ingest: session lookup or reopen, resume copy, shard links (session load and self-check are
    # reported separately). After the round: stopping the shard pre-unpack thread and releasing cached CUDA memory.
    setup = inputs["ingest_started_at"] - t0 - inputs.get("load_session_sec", 0.0) - (inputs.get("self_check_sec") or 0.0)
    games_added = int(_added("n_trajs"))
    training_metrics = {"games": games_added, **res["training_metrics"]}
    measure(
        self_check=inputs.get("self_check_sec"),
        avg_game_length=last["sp_len_mean"] if games_added else None,
        avg_batch_size=cfg.node_batch_size + cfg.td_batch_size if last["samples_trained"] else None,
        verify=_verify_timings(last, verify_load),
        # Checks of prefetched shards that ran during the previous round's training: not part of this round's time.
        verify_background=last.get("verify_background_sec"),
        train=last["train_seconds"],publish=last["publish_seconds"]+perf_counter()-copying,
        setup=setup, metrics=inputs["metrics_sec"], diag=inputs["diag_sec"], cleanup=copying - returned,
        steps=last["samples_trained"]//(cfg.node_batch_size+cfg.td_batch_size), lr=last["lr"],
        loss_total=last["train_loss"],loss_policy=last["train_policy_loss"],loss_value=last["train_value_loss"],
        grad_norm=last["grad_norm"],weight_norm=last["wnorm"],replay_window=last["replay_window"],buffer_rows=last["root_buf_size"],
        shards_accepted=sum(v["outcome"]=="ingested" for v in res["shard_verdicts"]),
        shards_rejected=sum(v["outcome"]=="rejected" for v in res["shard_verdicts"]),
        max_deviation_ratio=max((v["max_numeric_ratio"] for v in res["shard_verdicts"] if v.get("max_numeric_ratio") is not None),default=None),
        spotcheck_moves=last["spotcheck_moves"],evals=last["ingested_evals"], rows=last["rows_added"],
        **training_metrics,
    )
    for verdict in res["shard_verdicts"]:
        print(f"[shard_verdict] {json.dumps(verdict)}", flush=True)
    return {
        "session_id": session_id,
        "new_round": int(res["completed_rounds"]),
        "evals_added": int(last["ingested_evals"]) + int(last["local_sp_evals"]),
        "games_added": games_added,
        "rows_added": last["rows_added"],
        "samples_trained": last["samples_trained"],
        "flops_added": float(_added("total_petaflops")) * 1e15,
        "loss_total": float(last["train_loss"]),
        "loss_policy": float(last["train_policy_loss"]),
        "loss_value": float(last["train_value_loss"]),
        "wall_sec": perf_counter() - t0,
        "shard_verdicts": res["shard_verdicts"],
        "verification_sec": last["verification_sec"],
        "resume_replay_chunk_ids": list(inputs.get("resume_replay_chunk_ids") or []),
        "loaded_replay_chunks": list(inputs.get("loaded_replay_chunks") or []),
    }


def _load_eval_model(setup: RunSetup, ckpt_path: Path, device: torch.device) -> torch.nn.Module:
    if _active.get() is not None:
        return _active.get().model(setup, ckpt_path, device, _active_digest.get())
    model, _, _ = _build_gumbel_model_and_eval(setup.game, setup.cfg, device)
    sd, _sha = read_ckpt_state_dict_with_sha(ckpt_path, device)
    model.load_state_dict(sd, strict=True)
    return model.eval()


def _load_opponent_model(setup, opponent, device):
    # Keep one set of weights per opponent without compiling and capturing graphs for each.
    cfg = replace(setup.cfg, compile_train=False, compile_eval=setup.cfg.compile_eval and "pairs" not in opponent)
    with torch.random.fork_rng(devices=[device] if device.type == "cuda" else []):
        model, eval_model, _ = _build_gumbel_model_and_eval(setup.game, cfg, device)
    model.load_state_dict(load_actor_weights(opponent["checkpoint_path"]), strict=True)
    return eval_model.eval()


def run_ladder(overrides: dict[str, Any]) -> dict[str, Any]:
    """The evaluation ladder with this run's `eval_mcts_evals` as our per-move budget, so evaluation and verification agree."""
    ladder = load_ladder()
    if "eval_mcts_evals" in overrides:
        evals = int(overrides["eval_mcts_evals"])
        if evals < 1:
            raise ValueError(f"eval_mcts_evals must be positive, got {evals}")
        for spec in ladder["games"].values():
            # A milestone evaluated just before the budget changed may be verified just after: accept either budget.
            spec["our_evals_allowed"] = sorted({int(spec["our_evals"]), evals})
            spec["our_evals"] = evals
    return ladder


def _handle_eval(task: dict[str, Any], device: torch.device) -> dict[str, Any]:
    t0 = perf_counter()
    run = task["run"]
    overrides = dict(task.get("config_overrides") or {})
    milestone = int(task["milestone"])
    out_report = Path(task["output_report_path"])
    out_report.parent.mkdir(parents=True, exist_ok=True)
    setup = resolve_run_setup(run, overrides, device)
    ckpt_path = Path(task["checkpoint_path"])
    game_id_prefix = f"{run['id']}_m{milestone}"
    opponents = task.get("opponents", [])
    opponent_samples = []

    ladder = run_ladder(overrides)
    if setup.game.name in ladder["games"]:
        spec = ladder["games"][setup.game.name]
        engine = resolve_engine(setup.game.name, ladder) if plays_external(spec, opponents) else None
        inference_counts = [0, 0]
        with sample_roots(inference_counts=inference_counts if opponents else None) as samples:
            model = _load_eval_model(setup, ckpt_path, device)
            report, sample_games = run_external_ladder(
                setup.game.name,
                model,
                device,
                engine=engine,
                ladder=ladder,
                game_id_prefix=game_id_prefix,
                opponents=opponents,
                on_tier_done=lambda games, evals: _print_progress(evals, games, perf_counter() - t0),
            )
            if opponents:
                external_evals = inference_counts[0]
                rows, games, opponent_samples = run_internal_ladder(
                    setup.game.name, model, device, spec=spec, opponents=opponents,
                    opponent_models=[_load_opponent_model(setup, opp, device) for opp in opponents],
                    game_id_prefix=game_id_prefix, first_tier=len(report[spec["rows_key"]]),
                    inference_counts=inference_counts,
                    on_batch_done=lambda games, evals: _print_progress(
                        external_evals + evals, report["games_played"] + games, perf_counter() - t0,
                    ),
                )
                report["internal_rows"] = rows
                report["games"].extend(games)
                if any("pairs" in o for o in opponents):
                    sample_games = sample_internal_games(setup.game.name, games)
        # Ratings are computed by the Hub from the per-tier rows; a single Elo over mixed opponents means nothing.
        elo = None
    elif setup.game.name.startswith("othello") and not opponents:
        report, sample_games, samples = _eval_vs_untrained(setup, ckpt_path, device, overrides, game_id_prefix)
        elo = report["elo_estimate"]
    else:
        raise ValueError(f"No evaluation ladder is defined for {setup.game.name!r}")

    play_seconds=perf_counter()-t0-(_active.get().load_sec if _active.get() else 0)
    reference=_load_eval_model(setup, ckpt_path, torch.device("cpu"))
    check_started = perf_counter()
    check_device(samples, reference, setup.cfg, measure=measure)
    for opp, roots in zip(opponents, opponent_samples):
        reference = _load_opponent_model(setup, opp, torch.device("cpu"))
        try:
            check_device(roots, reference, setup.cfg)
        except DeviceCheckFailed as exc:
            exc.opponent = opp
            raise
    self_check_sec = perf_counter() - check_started
    report.update(milestone=milestone, elo_estimate=elo, sample_games=sample_games)
    publishing=perf_counter()
    save_json_atomic(out_report, report)
    measure(run=play_seconds,self_check=self_check_sec,publish=perf_counter()-publishing,games=len(report["games"]),
            avg_game_length=sum(len(g["moves"]) for g in report["games"])/len(report["games"]))
    return {"wall_sec": perf_counter() - t0, "self_check_sec": self_check_sec}


def _handle_budget_probe(task: dict[str, Any], device: torch.device) -> dict[str, Any]:
    t0 = perf_counter()
    run = task["run"]
    overrides = dict(task.get("config_overrides") or {})
    from_evals = int(task["from_evals"])
    to_evals = int(task["to_evals"])
    pairs = int(task["pairs"])
    if pairs < 1:
        raise ValueError(f"eval_budget_probe pairs must be >= 1, got {pairs}")
    setup = resolve_run_setup(run, overrides, device)
    ckpt_path = Path(task["checkpoint_path"])
    model = _load_eval_model(setup, ckpt_path, device)

    game_name = setup.game.name
    if game_name == "gomoku15_multirule":
        rules = ("freestyle", "standard", "renju")
        base, rem = divmod(pairs, len(rules))
        openings_by_rule = []
        game = setup.game
        total_avail = 0
        for idx, rule in enumerate(rules):
            game, initial, ops = opening_setup(game_name, rule)
            total_avail += len(ops)
            take = base + (1 if idx < rem else 0)
            if take == 0:
                continue
            if take > len(ops):
                raise ValueError(f"Requested {take} openings for {game_name}/{rule}, only {len(ops)} available")
            openings_by_rule.append((rule, initial, ops[:take]))
        if pairs > total_avail:
            raise ValueError(f"Requested {pairs} pairs for {game_name}, only {total_avail} available")
    elif game_name == "xiangqi":
        from minimax_flow.xiangqi import XiangqiGame
        from minimax_flow.xiangqi_recipe import load_xq_eval_openings

        game = XiangqiGame(max_moves=0)
        fp = REPO / "data" / ("xiangqi_ladder_openings_124.json" if pairs > 50 else "xiangqi_balanced_eval_50.json")
        _, texts = load_xq_eval_openings(fp)
        if pairs > len(texts):
            raise ValueError(f"Requested {pairs} pairs for {game_name}, only {len(texts)} available in {fp.name}")
        ops = []
        for moves in texts[:pairs]:
            st, acts = game.initial_state(), []
            for m in moves:
                acts.append(game.uci_to_action(st, m))
                st = game.step(st, acts[-1])
            ops.append(acts)
        openings_by_rule = [("standard", game.initial_state(), ops)]
    elif game_name == "go9":
        game, initial, ops = opening_setup(game_name, "tromp_taylor")
        if pairs > len(ops):
            raise ValueError(f"Requested {pairs} pairs for {game_name}, only {len(ops)} available")
        openings_by_rule = [("tromp_taylor", initial, ops[:pairs])]
    else:
        raise ValueError(f"Unsupported game for eval_budget_probe: {game_name!r}")

    inference = LadderInference(game_name, device, enabled=(device.type == "cuda"))
    res = run_budget_probe(
        game,
        model,
        device,
        from_evals=from_evals,
        to_evals=to_evals,
        openings_by_rule=openings_by_rule,
        min_pairs=16,
        max_batch=INTERNAL_BATCH_SIZE,
        select_actions_fn=lambda agent, states, max_batch: inference.select_actions(agent, states, max_batch=max_batch),
        on_batch_done=lambda done, _total, nn_evals: _print_progress(nn_evals, done, perf_counter() - t0),
    )
    return {
        "games": int(res["games"]),
        "pairs": int(res["pairs"]),
        "wins": int(res["wins"]),
        "draws": int(res["draws"]),
        "losses": int(res["losses"]),
        "score": float(res["score"]),
        "paired_se": res["paired_se"],
        "paired_lcb95": res["paired_lcb95"],
        "wilson_lcb95": float(res["wilson_lcb95"]),
        "wall_sec": perf_counter() - t0,
    }


def _eval_vs_untrained(
    setup: RunSetup,
    ckpt_path: Path,
    device: torch.device,
    overrides: dict[str, Any],
    game_id_prefix: str,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Othello has no external engine: only verify the pipeline against an untrained network."""
    game = setup.game
    model = _load_eval_model(setup, ckpt_path, device)
    rand_model, _, _ = _build_gumbel_model_and_eval(game, setup.cfg, device)
    rand_model.eval()

    evals_per_move = int(overrides.get("eval_mcts_evals", 8))
    n_pairs = int(overrides.get("eval_pairs", 2))
    agent_cand = GumbelSearchAgent(game, model, device, budget_evals=evals_per_move)
    agent_base = GumbelSearchAgent(game, rand_model, device, budget_evals=evals_per_move)

    wins = 0
    draws = 0
    total_games = 0
    games: list[dict[str, Any]] = []

    samples = []
    for opening_id in range(n_pairs):
        for swap in (False, True):
            st = game.initial_state()
            moves: list[int] = []
            cand_is_p0 = not swap
            while (tv := game.terminal_value(st)) is None:
                cur_agent = agent_cand if ((len(moves) % 2 == 0) == cand_is_p0) else agent_base
                if cur_agent is agent_cand and len(samples) < 4:
                    with sample_roots() as picked:
                        act = int(cur_agent.select_action(st))
                    samples.extend(picked)
                else:
                    act = int(cur_agent.select_action(st))
                moves.append(act)
                st = game.step(st, act)
            res_p0 = float(tv) if len(moves) % 2 == 0 else -float(tv)
            cand_score = res_p0 if cand_is_p0 else -res_p0
            total_games += 1
            if cand_score > 0.0:
                wins += 1
            elif cand_score == 0.0:
                draws += 1
            games.append(
                {
                    "game_id": f"{game_id_prefix}_g{total_games}",
                    "tier": 0,
                    "opening_id": opening_id,
                    "opponent": "untrained_init",
                    "rule": "standard",
                    "result": "win" if cand_score > 0 else ("loss" if cand_score < 0 else "draw"),
                    "tengen_color": "black" if cand_is_p0 else "white",
                    "moves": moves,
                    "moves_uci": [str(m) for m in moves],
                }
            )

    measure(evals=agent_cand.stats_nn_rows + agent_base.stats_nn_rows)
    win_rate = (wins + 0.5 * draws) / max(1, total_games)
    clamped = min(0.95, max(0.05, win_rate))
    elo_est = 400.0 * math.log10(clamped / (1.0 - clamped))
    report = {
        "game": game.name,
        "opponent": "untrained_init",
        "our_evals": evals_per_move,
        "wins": wins,
        "draws": draws,
        "losses": total_games - wins - draws,
        "games_played": total_games,
        "win_rate": win_rate,
        "elo_estimate": elo_est,
    }
    report["games"] = games
    return report, [{k: v for k, v in g.items() if k not in ("tier", "opening_id")} for g in games[:2]], samples


def execute(task):
    device = _resolve_device(str(task.get("device", "auto")))
    kind = str(task["kind"])

    if kind == "prepare_import":
        from scripts.hub_import import prepare_import
        return prepare_import(task,resolve_run_setup(task["run"],task["config_overrides"],torch.device("cpu")))
    if kind == "discard_learning_session":
        active = _active.get()
        if active is not None:
            active.clear_prefetched_run(task["run"]["id"])
            session = active.sessions.pop(task["run"]["id"], None)
        else:
            session = None
        restart_recommended = False
        if session:
            session["rounds"].close()
            del session
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
                # CUDAGraph / Dynamo pools may keep multi-GiB CUDA memory reserved after closing the last session.
                if active is not None and not active.sessions and any(
                    torch.cuda.memory_reserved(i) > 2 * 1024**3 for i in range(torch.cuda.device_count())
                ):
                    restart_recommended = True
        return {"restart_recommended": restart_recommended}
    if kind == "shard_limits":
        from minimax_flow.shard_records import limits, DTYPES, OPTIONAL_DTYPES

        run = task["run"]
        default_ov = dict(task.get("config_overrides") or {})
        setup = resolve_run_setup(run, default_ov, device)
        shard_ovs = task.get("shard_overrides") or []
        shard_rounds = task.get("shard_rounds") or []
        models_by_round = {int(m["round"]): Path(m["path"]) for m in (task.get("verify_models") or [])}
        verify_model_max = _verify_model_max_evals_full(models_by_round)
        computed = []
        for idx, n in enumerate(task["targets"]):
            sh_ov = shard_ovs[idx] if idx < len(shard_ovs) else None
            raw_round = shard_rounds[idx] if idx < len(shard_rounds) else None
            mp = models_by_round.get(int(raw_round)) if raw_round is not None else None
            scfg = _resolve_shard_cfg(
                run,
                setup.cfg,
                default_ov,
                sh_ov,
                model_path=mp,
                unpack_search_floor=verify_model_max,
                device=device,
            )
            computed.append(
                sum(limits(setup.game, scfg, n, complete=True)[1].values()) + 256 * (len(DTYPES) + len(OPTIONAL_DTYPES)) + 22
            )
        res = {"limits": computed}
    elif kind == "self_play_batch":
        res = _handle_selfplay(task, device)
    elif kind == "learn_round":
        res = _handle_learn(task, device)
    elif kind == "verify_shards":
        res = _handle_verify_shards(task, device)
    elif kind == "verify_eval":
        from scripts.hub_verify_eval import verify_report

        setup = resolve_run_setup(task["run"], task["config_overrides"], device)
        model = _load_eval_model(setup, Path(task["checkpoint_path"]), device)
        started=perf_counter()
        verifier_self_test(setup.game, setup.cfg, model, device)
        measure(self_check=perf_counter()-started)
        opponents = task.get("opponents", [])
        res = verify_report(
            Path(task["report_path"]),
            setup.game.name,
            task["run"]["id"],
            task["milestone"],
            run_ladder(task["config_overrides"]),
            model,
            device, opponents=opponents,
            load_opponent=lambda opp: _load_opponent_model(setup, opp, device),
            timings=_measurements.get(),
        )
    elif kind == "eval_milestone":
        res = _handle_eval(task, device)
    elif kind == "eval_budget_probe":
        res = _handle_budget_probe(task, device)
    else:
        raise ValueError(f"Unsupported task kind {kind!r}")

    return res


def main():
    version = int((REPO / "hub_client_version").read_text())
    if int(os.environ.get("TENGEN_BINARY_VERSION", version)) != version:
        raise RuntimeError("Rebuild tengen to match this checkout before running tasks")
    state = HubExecutor()
    _active.set(state)
    wire = sys.stdout
    _protocol.set(wire)
    imported = perf_counter() - _IMPORTED_AT
    print(json.dumps(dict(event="ready", version=version, import_sec=imported)), file=wire, flush=True)
    inbox = queue.SimpleQueue()

    def read_requests():
        for line in sys.stdin:
            inbox.put(line)
        # A crashed Rust owner closes its pipe even while this thread's peer is running an opponent.
        if os.name == "posix" and os.getpgrp() == os.getpid():
            os.killpg(os.getpid(), signal.SIGTERM)
        inbox.put(None)

    threading.Thread(target=read_requests, daemon=True).start()
    with contextlib.redirect_stdout(sys.stderr):
        for line in iter(inbox.get, None):
            request = json.loads(line)
            task = request["task"]
            _active_digest.set(task.get("model_digest"))
            device = None
            stats={}
            _measurements.set(stats)
            state.load_sec = 0.0
            start = perf_counter()
            try:
                if task["kind"] == "discard_learning_session":
                    result = execute(task)
                    response = dict(event="result", data=result)
                else:
                    # Free disposable GPU models before retrying work that cannot mutate a live learner.
                    device = _resolve_device(task.get("device", "auto"))
                    recipe = (task["kind"], task["run"]["game"], task["run"]["arm"])
                    if device.type == "cuda":
                        free, _ = torch.cuda.mem_get_info(device)
                        available = free + torch.cuda.memory_reserved(device) - torch.cuda.memory_allocated(device)
                        required = state.peak_working_bytes.get(recipe)
                        if (required is None and task["kind"] == "learn_round") or (
                            required is not None and available < required
                        ):
                            state.release_models()
                        before = torch.cuda.memory_allocated(device)
                        torch.cuda.reset_peak_memory_stats(device)
                    retry = False
                    try:
                        result = execute(task)
                    except torch.OutOfMemoryError:
                        if task["kind"] == "learn_round":
                            state.release_models()
                            raise
                        retry = True
                    if retry:
                        # The failed search's traceback can retain its model and tensors.
                        state.release_models()
                        result = execute(task)
                    if device.type == "cuda":
                        state.peak_working_bytes[recipe] = max(
                            state.peak_working_bytes.get(recipe, 0), torch.cuda.max_memory_allocated(device) - before
                        )
                    response = dict(event="result", data=result)
            except Exception as exc:
                if isinstance(exc, DeviceCheckFailed) and task.get("diagnostics_dir"):
                    try:
                        opponent = getattr(exc, "opponent", None)
                        evidence_task = task
                        weights = task.get("model_path") or task["checkpoint_path"]
                        if opponent is not None:
                            evidence_task = {
                                **task, "milestone": opponent["milestone"], "model_digest": opponent["sha256"],
                            }
                            weights = opponent["checkpoint_path"]
                        saved = exc.save(task["diagnostics_dir"], evidence_task, weights)
                        print(f"[device_check] evidence saved to {saved}",file=sys.stderr,flush=True)
                    except (OSError,ValueError) as record_error:
                        print(f"[device_check] could not save evidence: {record_error}",file=sys.stderr,flush=True)
                traceback.print_exc(file=sys.stderr)
                response = dict(event="error", error=str(exc))
            try:
                import resource
                unit = 1 if sys.platform == "darwin" else 1024
                stats["rss_peak_bytes"] = int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * unit)
                if device is not None and device.type == "cuda":
                    stats["gpu_peak_bytes"] = torch.cuda.max_memory_allocated(device)
            except (ImportError, OSError, RuntimeError):
                pass
            stats["load_model"] = state.load_sec
            response.update(
                timings={k:v for k,v in stats.items() if not isinstance(v,float) or math.isfinite(v)},
                id=request["id"],
                live_sessions=state.inventory(),
                load_sec=state.load_sec,
                execution_sec=perf_counter() - start,
            )
            print(json.dumps(response, allow_nan=False), file=wire, flush=True)


if __name__ == "__main__":
    main()
