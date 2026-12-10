"""Decoupled Actor-Learner-Evaluator orchestration for scaling multi-game self-play and evaluation."""
from __future__ import annotations

from contextlib import nullcontext
from dataclasses import replace
from datetime import datetime, timezone
import fcntl
import gzip
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import time
import tempfile
from typing import Any
import uuid
import zipfile
import zlib
from functools import lru_cache
from time import perf_counter

import numpy as np
import torch

from minimax_flow.actor_weights import (
    actor_file_format,
    load_actor_weights,
    read_actor_config,
    read_actor_metadata,
    save_actor_weights,
)
from minimax_flow.games import Game, GAMES
from minimax_flow.shard_records import (
    MAX_HUB_ROOTS,
    ROOT_OUTPUTS,
    encode,
    limits,
    max_game_plies,
    read_shard,
    root_outputs_by_step,
    trim_recent_games,
)
from minimax_flow.shard_verification import (
    BackgroundCheck,
    PreparedShard,
    _needs_fast_predictions,
    admit,
    check_games,
    shard_rng,
)
from minimax_flow.idea30_kit import (
    compute_file_sha256,
    is_recorded_milestone,
    resolve_milestone_swa_count,
    save_json_atomic,
)
from minimax_flow.pb_bvw import (
    PBBVWConfig,
    RegretStatePool,
    RootReplayBuffer,
    _build_gumbel_model_and_eval,
    _spawn_gumbel_sp_slot,
    collect_gumbel_selfplay_batch,
    select_amp_dtype,
)

REPO = Path(__file__).resolve().parents[1]

def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds").replace("+00:00", "Z")


def _append_jsonl(path: Path, row: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(row, ensure_ascii=False) + "\n")
        fh.flush()


class ActorSpool:
    """Filesystem-backed atomic spool for actor model snapshots and compressed self-play shards."""

    def __init__(self, spool_dir: Path) -> None:
        self.root = Path(spool_dir)
        self.models_dir = self.root / "models"
        self.incoming_dir = self.root / "incoming"
        self.rejected_dir = self.root / "rejected"
        self.consumed_log = self.root / "consumed_shards.jsonl"
        self.rejected_log = self.rejected_dir / "rejected.jsonl"
        self.ensure_layout()

    def ensure_layout(self) -> None:
        self.models_dir.mkdir(parents=True, exist_ok=True)
        self.incoming_dir.mkdir(parents=True, exist_ok=True)
        self.rejected_dir.mkdir(parents=True, exist_ok=True)

    @property
    def model_path(self) -> Path:
        return self.models_dir / "latest_actor_model.safetensors"

    @property
    def model_json_path(self) -> Path:
        return self.models_dir / "latest_actor_model.json"


def _actor_model_meta(
    *,
    sha256: str,
    round_idx: int,
    cum_evals: int,
    game_name: str,
    arm_name: str,
    cfg: PBBVWConfig,
    rule_cond_modes: int,
    save_dtype: str,
    tau_play: float | None,
    weights_source: str = "raw",
    swa_count: int = 0,
    swa_scale: int | None = None,
) -> dict[str, Any]:
    meta: dict[str, Any] = {
        "schema_version": 1,
        "round": int(round_idx),
        "cum_evals": int(cum_evals),
        "sha256": sha256,
        "save_dtype": save_dtype,
        "weights_source": str(weights_source),
        "swa_count": int(swa_count),
        "swa_scale": int(cfg.swa_scale if swa_scale is None else swa_scale),
        "n_evals_fast": int(cfg.n_evals_fast),
        "max_considered_actions": int(cfg.max_considered_actions),
        "game_name": str(game_name),
        "arm_name": str(arm_name),
        "arch": str(cfg.arch),
        "d_model": int(cfg.d_model),
        "n_heads": int(cfg.n_heads),
        "depth": int(cfg.depth),
        "rule_cond_modes": int(rule_cond_modes),
        "continual": bool(cfg.replay_window_enabled),
        "published_at": _utc_now_iso(),
    }
    if tau_play is not None:
        meta["tau_play"] = float(tau_play)
    return meta


def publish_actor_model_file(
    spool_dir: Path,
    *,
    model_path: Path,
    round_idx: int,
    cum_evals: int,
    game: Game,
    arm_name: str,
    cfg: PBBVWConfig,
    tau_play: float | None = None,
) -> dict[str, Any]:
    """Publish an already serialized Learner snapshot (as downloaded from the Hub) to a local Actor spool."""
    spool = ActorSpool(spool_dir)
    digest = hashlib.sha256()
    with tempfile.NamedTemporaryFile(dir=spool.models_dir, delete=False) as temp:
        try:
            with model_path.open("rb") as source:
                while block := source.read(1024 * 1024):
                    digest.update(block)
                    temp.write(block)
            temp.flush()
            fmt = actor_file_format(temp.name)
            destination = spool.model_path.with_suffix("." + fmt)
            os.replace(temp.name, destination)
        finally:
            Path(temp.name).unlink(missing_ok=True)
    header_meta = read_actor_metadata(destination) if fmt == "safetensors" else None
    header_cfg = read_actor_config(destination) if fmt == "safetensors" else None
    weights_source = str(header_meta.get("weights_source", "raw")) if isinstance(header_meta, dict) else "raw"
    try:
        swa_count = int(header_meta.get("swa_count", 0)) if isinstance(header_meta, dict) else 0
    except (TypeError, ValueError):
        swa_count = 0
    swa_scale = (
        int(header_cfg["swa_scale"])
        if isinstance(header_cfg, dict) and "swa_scale" in header_cfg
        else int(cfg.swa_scale)
    )
    meta = _actor_model_meta(
        sha256=digest.hexdigest(),
        round_idx=round_idx,
        cum_evals=cum_evals,
        game_name=game.name,
        arm_name=arm_name,
        cfg=cfg,
        rule_cond_modes=int(getattr(game, "rule_cond_modes", 0)),
        save_dtype="preserve",
        tau_play=tau_play,
        weights_source=weights_source,
        swa_count=swa_count,
        swa_scale=swa_scale,
    )
    meta["weights_format"] = fmt
    save_json_atomic(spool.model_json_path, meta)
    return meta


def publish_actor_model(
    spool_dir: Path,
    *,
    model: torch.nn.Module,
    round_idx: int,
    cum_evals: int,
    game_name: str,
    arm_name: str,
    cfg: PBBVWConfig,
    tau_play: float | None = None,
    swa_params: list[torch.Tensor] | None = None,
    swa_count: int = 0,
) -> dict[str, Any]:
    """Atomically publish Learner's current weights (safetensors first, then JSON with SHA-256) for Actors."""
    spool = ActorSpool(spool_dir)
    save_actor_weights(
        spool.model_path,
        model,
        game_name,
        arm_name,
        cfg,
        swa_params=swa_params,
        swa_count=swa_count,
    )
    raw = getattr(model, "_orig_mod", model)
    use_swa = swa_params is not None
    meta = _actor_model_meta(
        sha256=compute_file_sha256(spool.model_path),
        round_idx=round_idx,
        cum_evals=cum_evals,
        game_name=game_name,
        arm_name=arm_name,
        cfg=cfg,
        rule_cond_modes=int(getattr(raw, "rule_cond_modes", 0)),
        save_dtype="bfloat16",
        tau_play=tau_play,
        weights_source="swa" if use_swa else "raw",
        swa_count=int(swa_count) if use_swa else 0,
        swa_scale=int(cfg.swa_scale),
    )
    meta["weights_format"] = "safetensors"
    archive = spool.models_dir / f"round_{round_idx}.safetensors"
    link = archive.with_suffix(".tmp")
    link.unlink(missing_ok=True)
    os.link(spool.model_path, link)
    os.replace(link, archive)
    save_json_atomic(spool.model_json_path, meta)
    return meta


def write_selfplay_shard(
    spool_dir: Path,
    *,
    meta: dict[str, Any],
    records: list[dict],
) -> Path:
    """Publish the completed game records by atomic rename."""
    spool = ActorSpool(spool_dir)
    npz_payload = encode(meta, records)
    safe_actor = re.sub(r"[^A-Za-z0-9_.-]+", "_", str(meta.get("actor_id", "actor")))
    seq = int(meta.get("seq", 0))
    model_round = int(meta.get("model_round", 0))
    fname = f"shard_r{model_round:05d}_{safe_actor}_{seq:06d}_{uuid.uuid4().hex[:8]}.npz"
    final_fp = spool.incoming_dir / fname
    tmp_fp = spool.incoming_dir / f".tmp_{fname}"
    try:
        with tmp_fp.open("wb") as fh:
            np.savez(fh, **npz_payload)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp_fp, final_fp)
    except BaseException:
        tmp_fp.unlink(missing_ok=True)
        raise
    return final_fp


def _quarantine_shard(spool: ActorSpool, path: Path, reason: str, detail: dict[str, Any] | None = None) -> None:
    dst = spool.rejected_dir / path.name
    if dst.exists():
        dst = spool.rejected_dir / f"{path.stem}_{uuid.uuid4().hex[:6]}{path.suffix}"
    try:
        os.replace(path, dst)
    except FileNotFoundError:
        return
    _append_jsonl(
        spool.rejected_log,
        {
            "file": path.name,
            "quarantined_as": dst.name,
            "reason": reason,
            "rejected_at": _utc_now_iso(),
            **(detail or {}),
        },
    )


def _zero_ingest_stats(traj_counter: int) -> dict[str, Any]:
    return {
        "shards_consumed": 0,
        "ingested_evals": 0,
        "root_evals": 0,
        "leaf_evals": 0,
        "sp_steps": 0,
        "sp_fast_steps": 0,
        "n_trajs_added": 0,
        "verify_forward_sec": 0.0, "verify_tree_sec": 0.0, "verify_research_sec": 0.0, "verify_background_sec": 0.0,
        "spotcheck_moves": 0, "trees_recomputed": 0, "verify_root_positions": 0, "verify_leaf_positions": 0,
        "new_traj_counter": int(traj_counter),
        "sp_vol_term": 0,
        "sp_lt60": 0,
        "sp_end_pieces": [],
        "sp_lengths": [],
        "replay_games": [],
        "sp_vol_promos": 0,
        "sp_vol_promo_pass_kept": 0,
        "sp_vol_promo_evals": 0,
        "sp_vol_promo_sec": 0.0,
        "unc_slots": 0.0,
        "unc_p_sum": 0.0,
        "unc_h_sum": 0.0,
        "unc_var_sum": 0.0,
        "unc_td_sum": 0.0,
        "dag_hits": 0,
        "rgsc_restarts": 0,
        "ext_restarts": 0,
        "intra_trees_seen": 0,
        "intra_valid_trees": 0,
        "intra_n1_trees": 0,
        "intra_w_sum": 0.0,
        "intra_elig_sum": 0,
    }


AUDIT_DEFERRED = "deferred"
# Lease `verification`: the Hub exempts this shard's producer from re-verification (site verification_mode), so the
# learner may build its training targets from the producer's own root outputs. Absent (old Hub) means "full".
VERIFICATION_EXEMPT = "exempt"
# The work `verify_games` did on a shard. It is spent whatever the verdict, so it is counted for every shard that
# reached it (rejected, deferred or ingested); otherwise the replay share absorbs it.
VERIFY_COST_KEYS = (
    "verify_forward_sec", "verify_tree_sec", "verify_research_sec",
    "spotcheck_moves", "trees_recomputed", "verify_root_positions", "verify_leaf_positions",
)
VERIFY_TIME_KEYS = ("verify_forward_sec", "verify_tree_sec", "verify_research_sec")
_CHECK_ERRORS = (ValueError, KeyError, TypeError, IndexError, OverflowError)


def _uses_producer_outputs(arrays, cfg, exempt: bool) -> bool:
    """The lease exempts the shard, it carries its producer's root outputs and they cover every root the recipe needs."""
    return exempt and ROOT_OUTPUTS in arrays and not _needs_fast_predictions(cfg)


def background_check(
    prepared: PreparedShard,
    *,
    game,
    cfg,
    sha256: str,
    model_digest: str,
    load_model,
    audit: bool,
    check_level: str,
    cancel_event=None,
) -> BackgroundCheck | None:
    """Check a prefetched exempt shard during the previous round's training.

    Returns None when the shard carries no producer outputs (it needs the learner's full root forward, which stays
    in the foreground). Raises ``PrefetchCancelled`` when ``cancel_event`` is set. The check uses the shard's own
    random stream, so the foreground draws the same sample when it has to check the shard itself.
    """
    if not _uses_producer_outputs(prepared.arrays, cfg, True):
        return None
    started = perf_counter()
    check = error = None
    try:
        check = check_games(
            prepared.arrays,
            game,
            cfg,
            load_model,
            check_level=check_level,
            tau_play=cfg.tau_play_start,
            rng=shard_rng(sha256),
            pre_unpacked=(prepared.unpacked, prepared.token_cache, prepared.mask_cache),
            audit=audit,
            collect_outputs=True,
            root_outputs=root_outputs_by_step(prepared.arrays),
            cancel_event=cancel_event,
        )
    except _CHECK_ERRORS as exc:
        error = str(exc)
    return BackgroundCheck(
        cfg=cfg, model_digest=model_digest, audit=audit, check_level=check_level, check=check, error=error,
        seconds=perf_counter() - started,
    )


def _stale_reason(background: BackgroundCheck, *, cfg, model_digest, audit, check_level) -> str | None:
    """Why a background check cannot stand in for this lease's check, or None when it can.

    Only the inputs of the verdict matter; the duplicate history only decides which checked games are admitted.
    """
    for name, theirs, ours in (
        ("weights", background.model_digest, model_digest),
        ("audit", background.audit, audit),
        ("check level", background.check_level, check_level),
        ("verification config", background.cfg, cfg),
    ):
        if theirs != ours:
            return f"{name} differ"
    return None


def _new_verdict(shard_id: str) -> dict[str, Any]:
    return dict(
        shard_id=shard_id,
        outcome="rejected",
        reason_code="violation",
        reason=None,
        games_skipped=0,
        log_e=None,
        evals_verified=0,
        games_verified=0,
        outcomes=[],
    )


def _verify_leased_shard(
    path: Path,
    lease: dict[str, Any],
    verdict: dict[str, Any],
    *,
    game,
    game_name: str,
    cfg_for_shard,
    target_evals: int,
    current_round: int | None,
    max_model_lag_rounds: int,
    verify_models,
    load_model,
    recent,
    rng,
    prepared: PreparedShard | None,
    audit: bool,
    collect_outputs: bool,
    costs: dict[str, Any],
    exempt: bool = False,
    model_digests: dict[int, str] | None = None,
):
    """Check one shard file against its Hub lease and verify its games.

    Returns ``(meta, batches, digests, verified, stats, skips)``, or None after recording the rejection in
    ``verdict``. ``current_round=None`` is a later audit: the learner's lag window no longer applies, but a round
    missing from ``verify_models`` is still stale. Once ``verify_games`` ran, its ``VERIFY_COST_KEYS`` are moved
    from ``stats`` into ``costs``, whatever the verdict. Nothing outside ``verdict``, ``costs`` and ``rng`` is
    changed.

    An ``exempt`` shard carrying its producer's root outputs is checked against them with its own random stream
    (``shard_rng``); a matching ``prepared.background`` run replaces that check, its time going to
    ``verify_background_sec`` instead of the foreground keys. ``model_digests`` maps rounds to weight SHA-256.
    """
    try:
        pre_cfg = cfg_for_shard(path, lease, int(lease["model_round"]) if "model_round" in lease else None)
        shard_target = lease.get("target_evals", max(1, target_evals))
        if prepared is not None:
            meta, arrays = prepared.meta, prepared.arrays
            pre_unpacked = (prepared.unpacked, prepared.token_cache, prepared.mask_cache)
            _, lim = limits(game, pre_cfg, shard_target, complete=bool(lease))
            for k, max_b in lim.items():
                if k in arrays and arrays[k].nbytes > max_b:
                    raise ValueError(f"{k} exceeds shard limit")
        else:
            meta, arrays = read_shard(path, game, pre_cfg, shard_target, complete=bool(lease))
            pre_unpacked = None
        if lease and meta["epoch"] != lease["producer_epoch"]:
            raise ValueError("record epoch differs from original actor lease")
        leased_format = lease.get("shard_format") or 3
        if lease and meta["schema_version"] != leased_format:
            raise ValueError(f"shard declares schema_version {meta['schema_version']}, its lease shard_format {leased_format}")
        for k, expected in (
            ("game_name", game_name),
            ("arch", pre_cfg.arch),
            ("d_model", pre_cfg.d_model),
            ("depth", pre_cfg.depth),
            ("continual", bool(pre_cfg.replay_window_enabled)),
        ):
            if meta.get(k) != expected:
                raise ValueError(f"{k} differs from training recipe")
        rounds = sorted(set(arrays["rounds"].tolist()) - {-1})
        if rounds != meta["model_rounds"] or ("model_rounds" in lease and rounds != lease["model_rounds"]):
            raise ValueError("model round inventory differs from records or lease")
        r = meta["model_round"]
        if (
            "model_round" in lease
            and r != lease["model_round"]
            or current_round is not None
            and r > current_round
            or any(t > r for t in rounds)
        ):
            raise ValueError("invalid producing round")
        if lease and rounds != [r]:
            raise ValueError("Hub games must use only the leased model round")
        if lease and meta["rows"] != lease["rows_count"]:
            raise ValueError("leased rows_count differs from shard")
        if lease and meta["evals"] != lease["evals_spent"]:
            raise ValueError("reported evaluations differ from leased shard")
        lagging = current_round is not None and current_round - r > max_model_lag_rounds
        if lagging or any(t not in verify_models for t in rounds):
            verdict["reason_code"] = "stale"
            raise ValueError(f"weights outside accepted rounds: produced={r}, used={rounds}")
        ver_cfg = cfg_for_shard(path, lease, r)
        check_level = lease.get("check_level", "normal")
        producer = _uses_producer_outputs(arrays, ver_cfg, exempt)
        background = prepared.background if prepared is not None and producer else None
        stale = background is not None and _stale_reason(
            background, cfg=ver_cfg, model_digest=(model_digests or {}).get(r), audit=audit, check_level=check_level,
        )
        if stale:
            print(f"[background_check] {lease.get('shard_id', path.name)} checked again in the foreground: {stale}",
                  flush=True)
        if collect_outputs and background is not None and not stale:
            # The verdict was settled in the background; the history below only picks the games to admit.
            costs["verify_background_sec"] += background.seconds
            if background.error is not None:
                raise ValueError(background.error)
            check = background.check
            for k in VERIFY_COST_KEYS:
                if k not in VERIFY_TIME_KEYS:
                    costs[k] += check.costs[k]
        else:
            check = check_games(
                arrays,
                game,
                ver_cfg,
                load_model,
                check_level=check_level,
                tau_play=ver_cfg.tau_play_start if lease else meta["tau_play"],
                # An exempt shard's sample comes from its own stream: the same one a background check drew.
                rng=shard_rng(lease["sha256"]) if producer and lease.get("sha256") else rng,
                pre_unpacked=pre_unpacked,
                audit=audit,
                collect_outputs=collect_outputs,
                root_outputs=root_outputs_by_step(arrays) if producer else None,
            )
            for k in VERIFY_COST_KEYS:
                costs[k] += check.costs[k]
        batches, digests, verified, stats = admit(check, recent)
        for k in VERIFY_COST_KEYS:
            stats.pop(k)
        verdict["max_numeric_ratio"] = stats.pop("max_numeric_ratio")
        skips = stats.pop("duplicates")
        numeric_error = stats.pop("numeric_error")
        if meta["n_trajs_added"] != len(digests) + skips or meta["rows"] != stats.pop("rows_submitted"):
            raise ValueError("declared row or game count differs from replay")
    except (zipfile.BadZipFile, EOFError, zlib.error) as exc:
        verdict.update(reason_code="corrupt", reason=str(exc)[:500])
        return None
    except (ValueError, KeyError, TypeError, IndexError, OverflowError) as exc:
        verdict["reason"] = str(exc)[:500]
        return None
    if numeric_error:
        verdict.update(reason_code="numeric", reason=numeric_error, log_e=verified["log_e"])
        return None
    return meta, batches, digests, verified, stats, skips


def audit_shards_for_task(
    shards: list[dict[str, Any]],
    *,
    game,
    game_name: str,
    cfg_for_shard,
    verify_models,
    load_model,
    rng=None,
) -> dict[str, Any]:
    """Evaluator side of a deferred audit: fully re-verify shards a learner already ingested.

    Each shard dict is its Hub lease entry plus a local ``path``. Duplicates are only judged within a shard (the
    learner's replay history is not known here). Returns ``shard_verdicts`` (one per shard: "ingested" when the
    audit passed, else "rejected" with its reason) and the summed verification timings. No spool, replay buffer
    or quarantine state is touched.
    """
    started = perf_counter()
    rng = np.random.default_rng() if rng is None else rng
    verdicts = []
    totals: dict[str, Any] = dict.fromkeys(VERIFY_COST_KEYS, 0)
    for sh in shards:
        verdict = _new_verdict(sh["shard_id"])
        checked = _verify_leased_shard(
            Path(sh["path"]),
            sh,
            verdict,
            game=game,
            game_name=game_name,
            cfg_for_shard=cfg_for_shard,
            target_evals=int(sh["target_evals"]),
            current_round=None,
            max_model_lag_rounds=0,
            verify_models=verify_models,
            load_model=load_model,
            recent={},
            rng=rng,
            prepared=None,
            audit=True,
            collect_outputs=False,
            costs=totals,
        )
        if checked is not None:
            _, _, _, verified, _, skips = checked
            verdict.update(
                verified,
                outcome="ingested",
                reason_code=None,
                games_skipped=skips,
                reason=f"Skipped {skips} duplicate games" if skips else None,
            )
        verdicts.append(verdict)
    return dict(shard_verdicts=verdicts, verification_sec=perf_counter() - started, **totals)


def ingest_shards_for_round(
    spool_dir: Path,
    *,
    buf: RootReplayBuffer,
    game_name: str,
    cfg: PBBVWConfig,
    current_round: int,
    target_evals: int,
    max_model_lag_rounds: int,
    traj_counter_start: int,
    game=None,
    device=None,
    verify_models=None,
    shard_inputs=None,
    recent=None,
    verification_model=None,
    prepared_shards=None,
    shard_cfg_resolver=None,
    verify_model_digests=None,
) -> dict[str, Any]:
    """Verify each complete shard before changing the replay buffer.

    ``verify_model_digests`` (round -> weights SHA-256) lets a prefetched shard's background check stand in for the
    foreground one when both used the same weights.
    """
    started = perf_counter()
    spool = ActorSpool(spool_dir)
    game = game if game is not None else GAMES[game_name]
    recent = {} if recent is None else recent
    out = _zero_ingest_stats(traj_counter_start)
    verdicts = {}
    rng = np.random.default_rng()
    traj_counter = traj_counter_start
    device = torch.device("cpu") if device is None else device
    if verify_models is None:
        verify_models = {
            int(p.stem.split("_")[1]): p
            for suffix in ("pt", "safetensors")
            for p in spool.models_dir.glob(f"round_*.{suffix}")
            if 0 <= current_round - int(p.stem.split("_")[1]) <= max_model_lag_rounds
        }

    def _cfg_for_shard(path: Path, lease: dict[str, Any], model_round: int | None) -> PBBVWConfig:
        if shard_cfg_resolver is not None:
            return shard_cfg_resolver(lease, model_round)
        scfg = cfg
        r_cand = model_round
        if r_cand is None:
            if "model_round" in lease:
                r_cand = int(lease["model_round"])
            else:
                match = re.match(r"shard_r([0-9]+)_", path.name)
                if match:
                    r_cand = int(match[1])
        if r_cand is not None and r_cand in verify_models:
            mcfg = read_actor_config(verify_models[r_cand])
            if mcfg is not None and "n_evals_full" in mcfg:
                scfg = replace(scfg, n_evals_full=int(mcfg["n_evals_full"]), auto_scale_evals_full=False)
        return scfg

    @lru_cache(maxsize=2)
    def load_model(r):
        with torch.random.fork_rng(devices=[device] if device.type=="cuda" else []):
            model, _, _ = _build_gumbel_model_and_eval(game, cfg, device)
        model.load_state_dict(load_actor_weights(verify_models[r]))
        return model.eval()

    def priority(path):
        if shard_inputs is not None:
            return -shard_inputs[path.name]["model_round"], path.name
        match = re.match(r"shard_r([0-9]+)_", path.name)
        return -int(match[1]) if match else 0, path.name

    for path in sorted((p for p in spool.incoming_dir.glob("*.npz") if not p.name.startswith(".")), key=priority):
        lease = shard_inputs[path.name] if shard_inputs is not None else {}
        verdict = _new_verdict(lease.get("shard_id", path.name))
        verdicts[path.name] = verdict
        audit_inline = lease.get("audit") != AUDIT_DEFERRED
        is_exempt = lease.get("verification") == VERIFICATION_EXEMPT
        checked = _verify_leased_shard(
            path,
            lease,
            verdict,
            game=game,
            game_name=game_name,
            cfg_for_shard=_cfg_for_shard,
            target_evals=target_evals,
            current_round=current_round,
            max_model_lag_rounds=max_model_lag_rounds,
            verify_models=verify_models,
            load_model=verification_model or load_model,
            recent=recent,
            rng=rng,
            prepared=prepared_shards(path, lease) if prepared_shards is not None else None,
            audit=audit_inline,
            collect_outputs=True,
            costs=out,
            exempt=is_exempt,
            model_digests=verify_model_digests,
        )
        if checked is None:
            continue
        meta, batches, digests, verified, stats, skips = checked
        if shard_inputs is None and verified["games_verified"] and (
            out["ingested_evals"] >= target_evals
            or (
                out["ingested_evals"]
                and out["ingested_evals"] + verified["evals_verified"] > target_evals + max(64, target_evals // 4)
            )
        ):
            verdict.update(outcome="deferred", reason_code=None, reason="Round budget already filled")
            continue
        for batch in batches:
            if batch is not None:
                traj_counter += 1
                buf.add_batch(**batch, traj_id=traj_counter)
        recent.update(dict.fromkeys(digests))
        trim_recent_games(recent,buf,traj_counter)
        verdict.update(
            verified,
            outcome="ingested",
            reason_code=None,
            games_skipped=skips,
            reason=f"Skipped {skips} duplicate games" if skips else None,
        )
        if not audit_inline and not is_exempt:
            # Non-exempt deferred shards get their statistical evidence from the evaluator's later sidecar audit;
            # exempt shards have no subsequent evaluator audit, so their Bernoulli numeric pass evidence stands.
            verdict["log_e"] = None
        out["ingested_evals"] += verified["evals_verified"]
        out["n_trajs_added"] += len(batches)
        out["shards_consumed"] += 1
        for k, v in stats.items():
            out[k] += v
        _append_jsonl(
            spool.consumed_log,
            dict(
                max_numeric_ratio=verdict.get("max_numeric_ratio"),
                shard=path.name,
                round_consumed=current_round,
                model_round=meta["model_round"],
                actor_id=meta["actor_id"],
                evals=verified["evals_verified"],
                rows=meta["rows"],
                consumed_at=_utc_now_iso(),
            ),
        )
        path.unlink()
    for filename, v in verdicts.items():
        if v["outcome"] not in ("deferred", "ingested"):
            _quarantine_shard(spool, spool.incoming_dir / filename, v["reason_code"], {"detail": v["reason"], "max_numeric_ratio":v.get("max_numeric_ratio")})
    out.update(
        shard_verdicts=list(verdicts.values()),
        new_traj_counter=traj_counter,
        verification_sec=perf_counter() - started,
    )
    return out


class SelfPlayActorWorker:
    """Dedicated self-play GPU worker that hot-reloads latest weights in-place and produces compressed shards."""

    def __init__(
        self,
        game: Game,
        cfg: PBBVWConfig,
        *,
        spool_dir: Path,
        device: torch.device,
        epoch: int = 0,
        actor_id: str | None = None,
        evals_per_shard: int = 32768,
        max_pending_shards: int = 8,
        seed: int = 17,
        external_restart_states: list[tuple] | None = None,
        external_restart_prob: float = 0.0,
    ) -> None:
        self.game = game
        self.cfg = cfg
        self.epoch = epoch
        self.spool = ActorSpool(spool_dir)
        self.device = device
        self.actor_id = str(actor_id or f"actor_{os.getpid()}")
        self.evals_per_shard = int(evals_per_shard)
        self.max_pending_shards = int(max_pending_shards)
        if self.evals_per_shard <= 0:
            raise ValueError(f"evals_per_shard must be > 0, got {evals_per_shard}")
        if self.max_pending_shards <= 0:
            raise ValueError(f"max_pending_shards must be > 0, got {max_pending_shards}")

        self.seed = int(seed)
        self.rng = np.random.default_rng(self.seed)
        self.external_restart_states = external_restart_states
        self.external_restart_prob = float(external_restart_prob)
        self.amp_dtype, _ = select_amp_dtype(device, allow_fp16=cfg.allow_fp16)

        self.model, self.eval_model, _ = _build_gumbel_model_and_eval(game, cfg, device)
        self.model.eval()
        self.rgsc_pool = RegretStatePool(4096) if float(cfg.rgsc_prob) > 0.0 else None
        self.sp_slots: list[dict] = []

        self.loaded_sha256: str | None = None
        self.loaded_round: int = 0
        self.loaded_cum_evals: int = 0
        self.loaded_tau_play: float | None = None
        self.shard_seq: int = 0

    def pending_shard_count(self) -> int:
        return sum(1 for p in self.spool.incoming_dir.glob("*.npz") if not p.name.startswith("."))

    def _maybe_assemble_chunked_model(self, meta: dict[str, Any], pt_fp: Path, target_sha: str) -> bool:
        parts_name = str(meta.get("parts_dir") or "").strip()
        n_parts = int(meta.get("parts_count", 0) or 0)
        if not parts_name or n_parts <= 0:
            return False
        if Path(parts_name).is_absolute() or Path(parts_name).name != parts_name:
            return False
        parts_dir = self.spool.models_dir / parts_name
        if not parts_dir.is_dir():
            return False
        part_paths = [parts_dir / f"part_{idx:03d}.bin" for idx in range(n_parts)]
        if not all(p.is_file() for p in part_paths):
            return False

        tmp_gz = self.spool.models_dir / f".latest_actor_model.gz.tmp.{os.getpid()}"
        tmp_pt = self.spool.models_dir / f".latest_actor_model.pt.tmp.{os.getpid()}"
        try:
            with tmp_gz.open("wb") as gfh:
                for p in part_paths:
                    with p.open("rb") as pfh:
                        shutil.copyfileobj(pfh, gfh, length=8 * 1024 * 1024)
            compression = str(meta.get("compression", "gzip")).lower()
            if compression == "gzip":
                with gzip.GzipFile(tmp_gz, "rb") as gz_in, tmp_pt.open("wb") as out_f:
                    shutil.copyfileobj(gz_in, out_f, length=8 * 1024 * 1024)
            else:
                os.replace(tmp_gz, tmp_pt)
            if compute_file_sha256(tmp_pt) != target_sha:
                tmp_pt.unlink(missing_ok=True)
                return False
            os.replace(tmp_pt, pt_fp)
            shutil.rmtree(parts_dir, ignore_errors=True)
            return True
        except Exception:
            return False
        finally:
            tmp_gz.unlink(missing_ok=True)
            tmp_pt.unlink(missing_ok=True)

    def maybe_reload_model(self) -> bool:
        """Hot-reload weights in-place (`assign=False`) when `latest_actor_model.json` changes SHA-256."""
        json_fp = self.spool.model_json_path
        if not json_fp.is_file():
            return False
        try:
            meta = json.loads(json_fp.read_text(encoding="utf-8"))
        except Exception:
            return False

        pt_fp = self.spool.model_path if meta.get("weights_format") == "safetensors" else self.spool.model_path.with_suffix(".pt")
        target_sha = str(meta.get("sha256", ""))
        if not target_sha:
            return False

        if (
            str(meta.get("game_name")) != str(self.game.name)
            or str(meta.get("arch")) != str(self.cfg.arch)
            or int(meta.get("d_model", -1)) != int(self.cfg.d_model)
            or int(meta.get("depth", -1)) != int(self.cfg.depth)
            or bool(meta.get("continual", False)) != bool(self.cfg.replay_window_enabled)
        ):
            raise ValueError(
                f"Actor model spec mismatch: expected ({self.game.name}, {self.cfg.arch}, "
                f"{self.cfg.d_model}, {self.cfg.depth}, continual={bool(self.cfg.replay_window_enabled)}), got {meta}"
            )

        if target_sha == self.loaded_sha256:
            self.loaded_round = int(meta.get("round", self.loaded_round))
            self.loaded_cum_evals = int(meta.get("cum_evals", self.loaded_cum_evals))
            if meta.get("tau_play") is not None:
                self.loaded_tau_play = float(meta["tau_play"])
            next_fast = int(meta["n_evals_fast"]) if meta.get("n_evals_fast") is not None else self.cfg.n_evals_fast
            next_k = (
                int(meta["max_considered_actions"])
                if meta.get("max_considered_actions") is not None
                else self.cfg.max_considered_actions
            )
            if next_fast != self.cfg.n_evals_fast or next_k != self.cfg.max_considered_actions:
                self.cfg = replace(self.cfg, n_evals_fast=next_fast, max_considered_actions=next_k)
                self.sp_slots.clear()
            return False

        if meta.get("parts_dir") and (not pt_fp.is_file() or compute_file_sha256(pt_fp) != target_sha):
            if not self._maybe_assemble_chunked_model(meta, pt_fp, target_sha):
                return False

        if not pt_fp.is_file():
            return False

        raw_bytes: bytes | None = None
        for attempt in range(4):
            if pt_fp.is_file():
                cand_bytes = pt_fp.read_bytes()
                if hashlib.sha256(cand_bytes).hexdigest() == target_sha:
                    raw_bytes = cand_bytes
                    break
            if attempt < 3:
                time.sleep(0.25)
        if raw_bytes is None:
            return False

        sd = load_actor_weights(raw_bytes)
        raw_mod = getattr(self.model, "_orig_mod", self.model)
        # assign=False copies tensor contents in-place so CompiledEvalWrapper CUDA Graphs remain valid
        raw_mod.load_state_dict(sd, strict=True, assign=False)
        self.model.eval()
        if self.cfg.auto_scale_evals_full:
            mcfg = read_actor_config(raw_bytes)
            if mcfg is not None and "n_evals_full" in mcfg:
                self.cfg = replace(self.cfg, n_evals_full=int(mcfg["n_evals_full"]))
        next_fast = int(meta["n_evals_fast"]) if meta.get("n_evals_fast") is not None else self.cfg.n_evals_fast
        next_k = (
            int(meta["max_considered_actions"])
            if meta.get("max_considered_actions") is not None
            else self.cfg.max_considered_actions
        )
        if next_fast != self.cfg.n_evals_fast or next_k != self.cfg.max_considered_actions:
            self.cfg = replace(self.cfg, n_evals_fast=next_fast, max_considered_actions=next_k)
            self.sp_slots.clear()
        self.loaded_sha256 = target_sha
        self.loaded_round = int(meta.get("round", 0))
        self.loaded_cum_evals = int(meta.get("cum_evals", 0))
        self.loaded_tau_play = float(meta["tau_play"]) if meta.get("tau_play") is not None else None
        return True

    def _open_games(self, count, *, complete):
        slots = []
        cost = 0
        for _ in range(count):
            sl_ev: list[int] = []
            sl, _, _ = _spawn_gumbel_sp_slot(
                self.game, model_round=self.loaded_round,
                external_restart_states=self.external_restart_states,
                external_restart_prob=self.external_restart_prob,
                rgsc_pool=self.rgsc_pool,
                rgsc_prob=self.cfg.rgsc_prob,
                allow_rgsc=complete,
                random_opening_prob=self.cfg.random_opening_prob,
                random_opening_max_plies=self.cfg.random_opening_max_plies,
                random_opening_box_margin=self.cfg.random_opening_box_margin,
                balanced_opening_prob=self.cfg.balanced_opening_prob,
                balanced_opening_candidates=self.cfg.balanced_opening_candidates,
                balanced_opening_draw_penalty=self.cfg.balanced_opening_draw_penalty,
                balanced_opening_temp=self.cfg.balanced_opening_temp,
                balanced_opening_eps=self.cfg.balanced_opening_eps,
                eval_model=self.eval_model,
                device=self.device,
                amp_dtype=self.amp_dtype,
                out_evals=sl_ev,
                rng=self.rng,
            )
            slots.append(sl)
            if complete and sl["source"] == "rgsc":
                # The inherited moves are a fixed opening; this lease did not search them.
                sl["rounds"] = [-1] * sl["start_ply"]
            cost += sum(sl_ev)
        return slots, cost

    def run_complete_shard(self, estimated_cost):
        """Keep each Hub lease on one model and drain each cohort before opening another."""
        records = []
        rows = evals = roots = steps = batches = plies = 0
        cold = not estimated_cost

        def emit(traj):
            nonlocal rows
            if traj["batch"] is not None:
                rows += len(traj["batch"]["tokens"])

        while evals < self.evals_per_shard:
            remaining = self.evals_per_shard - evals
            wanted = max(1, round(remaining / estimated_cost)) if estimated_cost else 1
            count = min(self.cfg.n_parallel_sp, wanted, (MAX_HUB_ROOTS - rows) // max_game_plies(self.game))
            if count == 0:
                break
            slots, opening_cost = self._open_games(count, complete=True)
            st = collect_gumbel_selfplay_batch(
                self.game, self.cfg, self.eval_model, self.device, self.amp_dtype, slots,
                target_evals=None, model_round=self.loaded_round, out_records=records,
                tau_play=self.resolve_tau_play(), tau_m=1.0, rng=self.rng,
                rgsc_pool=self.rgsc_pool, emit_trajectory=emit,
            )
            evals += opening_cost + st["evals"]
            roots += opening_cost + st["root_evals"]
            steps += st["sp_steps"]
            batches += st["batches_played"]
            plies += sum(st["sp_lengths"])
            estimated_cost = evals / len(records)
            if not cold and count == wanted:
                break
        began = perf_counter()
        file = self._publish_shard(records, rows, evals, roots, self.resolve_tau_play())
        self.last_stats = dict(publish=perf_counter()-began, avg_game_length=plies/len(records), avg_batch_size=steps/batches)
        return file, estimated_cost

    def resolve_tau_play(self, tau_play: float | None = None) -> float:
        if tau_play is None or float(tau_play) < 0.0:
            if self.loaded_tau_play is not None:
                return float(self.loaded_tau_play)
            return 0.35
        return float(tau_play)

    def run_one_shard(self, *, tau_play: float | None = None, tau_m: float = 1.0) -> Path | None:
        """Produce one self-play shard if model is available and spool is below backpressure limit."""
        if self.pending_shard_count() >= self.max_pending_shards:
            return None
        self.maybe_reload_model()
        if self.loaded_sha256 is None:
            return None

        eff_tau_play = self.resolve_tau_play(tau_play)
        records = []
        row_count = 0

        def _emit_shard_trajectory(traj):
            nonlocal row_count
            if traj["batch"] is not None:
                row_count += len(traj["batch"]["tokens"])

        init_ev = 0
        if not self.sp_slots:
            self.sp_slots, init_ev = self._open_games(self.cfg.n_parallel_sp, complete=False)

        rem_shard_evals = max(0, int(self.evals_per_shard) - init_ev)
        if rem_shard_evals > 0:
            st = collect_gumbel_selfplay_batch(
                self.game,
                self.cfg,
                self.eval_model,
                self.device,
                self.amp_dtype,
                self.sp_slots,
                target_evals=rem_shard_evals, model_round=self.loaded_round, out_records=records,
                tau_play=eff_tau_play,
                tau_m=float(tau_m),
                rng=self.rng,
                emit_trajectory=_emit_shard_trajectory,
                external_restart_states=self.external_restart_states,
                external_restart_prob=self.external_restart_prob,
                rgsc_pool=self.rgsc_pool,
            )
        else:
            st = {"evals": 0, "root_evals": 0, "leaf_evals": 0}
        return self._publish_shard(records, row_count, st["evals"] + init_ev, st["root_evals"] + init_ev, eff_tau_play)

    def _publish_shard(self, records, row_count, evals, roots, eff_tau_play):
        self.shard_seq += 1
        rounds = sorted({r for record in records for r in record["rounds"].tolist() if r >= 0})
        meta = dict(schema_version=3, epoch=self.epoch, actor_id=self.actor_id, seq=self.shard_seq, model_round=self.loaded_round,
                    model_rounds=rounds, game_name=self.game.name, arch=self.cfg.arch, d_model=self.cfg.d_model,
                    depth=self.cfg.depth, continual=bool(self.cfg.replay_window_enabled), tau_play=eff_tau_play,
                    evals=evals, root_evals=roots, rows=row_count, n_trajs_added=len(records))
        return write_selfplay_shard(self.spool.root, meta=meta, records=records)

    def run_loop(
        self,
        *,
        max_shards: int = 0,
        poll_sec: float = 5.0,
        stop_sentinel: Path | None = None,
        tau_play: float | None = None,
    ) -> int:
        """Continuously emit self-play shards until `max_shards` reached or `stop_sentinel` exists."""
        produced = 0
        while True:
            if stop_sentinel is not None and stop_sentinel.exists():
                break
            if max_shards > 0 and produced >= max_shards:
                break
            shard_fp = self.run_one_shard(tau_play=tau_play)
            if shard_fp is not None:
                produced += 1
                print(
                    f"[actor:{self.actor_id}] WROTE {shard_fp.name} "
                    f"(model_r={self.loaded_round}, tau={self.resolve_tau_play(tau_play):.3f}, "
                    f"evals={self.evals_per_shard}, produced={produced})",
                    flush=True,
                )
            else:
                time.sleep(max(0.2, float(poll_sec)))
        return produced


EVAL_GAME_SPECS: dict[str, dict[str, Any]] = {
    "gomoku15_multirule": {
        "file_prefix": "gomoku15_multirule",
        "save_tag_fn": lambda arm, seed, continual=False: f"{arm}_{'allrules_cont' if continual else 'allrules'}_s{int(seed)}",
        "eval_script": REPO / "scripts" / "run_gomoku15_multirule_scale.py",
    },
    "xiangqi": {
        "file_prefix": "xiangqi",
        "save_tag_fn": lambda arm, seed, continual=False: f"{arm}_r6b_{'cont' if continual else 'bal'}_s{int(seed)}",
        "eval_script": REPO / "scripts" / "run_xiangqi_scale.py",
    },
}


class EvaluatorDaemon:
    """Sidecar evaluator that discovers completed milestone checkpoints and evaluates off-critical-path."""

    def __init__(
        self,
        *,
        save_dir: Path,
        game_kind: str,
        arm: str,
        seed: int,
        eval_script: Path | None = None,
        extra_args: list[str] | None = None,
        device: str = "cpu",
        continual: bool = False,
    ) -> None:
        if game_kind not in EVAL_GAME_SPECS:
            raise ValueError(f"Unsupported game_kind={game_kind!r}; expected one of {sorted(EVAL_GAME_SPECS)}")
        spec = EVAL_GAME_SPECS[game_kind]
        eff_extra_args = list(extra_args or ())
        eff_continual = bool(continual) or ("--continual" in eff_extra_args)
        if eff_continual and "--continual" not in eff_extra_args:
            eff_extra_args.append("--continual")
        self.save_dir = Path(save_dir)
        self.game_kind = str(game_kind)
        self.arm = str(arm)
        self.seed = int(seed)
        self.continual = eff_continual
        self.file_prefix = str(spec["file_prefix"])
        self.save_tag = str(spec["save_tag_fn"](arm, seed, eff_continual))
        self.prefix = f"{self.file_prefix}_{self.save_tag}"
        self.eval_script = Path(eval_script) if eval_script is not None else Path(spec["eval_script"])
        self.extra_args = eff_extra_args
        self.device = str(device)

    @property
    def meta_path(self) -> Path:
        return self.save_dir / f"{self.prefix}_meta.json"

    @property
    def sp_rounds_path(self) -> Path:
        return self.save_dir / f"{self.prefix}_sp_rounds.jsonl"

    @property
    def lock_path(self) -> Path:
        return self.save_dir / f".eval_daemon_{self.save_tag}.lock"

    def _sp_rounds_max_evals(self) -> int | None:
        if not self.sp_rounds_path.is_file():
            return None
        max_ev = -1
        for line in self.sp_rounds_path.read_text(encoding="utf-8", errors="replace").splitlines():
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
                max_ev = max(max_ev, int(rec.get("cum_nn_evals", -1)))
            except Exception:
                continue
        return max_ev if max_ev >= 0 else None

    def find_pending_milestones(self) -> list[int]:
        """Return ascending milestones whose weights, metadata, and heartbeat are ready and unevaluated."""
        if not self.meta_path.is_file():
            return []
        try:
            meta = json.loads(self.meta_path.read_text(encoding="utf-8"))
        except Exception:
            return []

        ms_recs = meta.get("milestone_records")
        candidate_ms: set[int] = set()
        if isinstance(ms_recs, dict):
            for k in ms_recs:
                try:
                    mv = int(k)
                    if mv > 0:
                        candidate_ms.add(mv)
                except ValueError:
                    pass
        else:
            pat = re.compile(rf"^{re.escape(self.prefix)}_e([0-9]+)\.pt$")
            for fp in self.save_dir.iterdir():
                m = pat.fullmatch(fp.name)
                if m:
                    candidate_ms.add(int(m.group(1)))

        sp_max_ev = self._sp_rounds_max_evals()
        pending: list[int] = []
        for mv in sorted(candidate_ms):
            if not is_recorded_milestone(meta, mv):
                continue
            if sp_max_ev is not None and sp_max_ev < mv:
                continue
            raw_fp = self.save_dir / f"{self.prefix}_e{mv}.pt"
            if not raw_fp.is_file():
                continue
            swa_cnt = resolve_milestone_swa_count(meta, mv)
            if swa_cnt > 0 and not (self.save_dir / f"{self.prefix}_e{mv}_swa.pt").is_file():
                continue
            out_fp = self.save_dir / f"eval_{self.save_tag}_m{mv}.json"
            if out_fp.exists():
                continue
            pending.append(mv)
        return pending

    def run_pending_evaluations(self) -> list[int]:
        """Acquire exclusive daemon lock and evaluate every pending milestone sequentially."""
        self.save_dir.mkdir(parents=True, exist_ok=True)
        evaluated: list[int] = []
        with self.lock_path.open("w", encoding="utf-8") as lock_fh:
            fcntl.flock(lock_fh.fileno(), fcntl.LOCK_EX)
            try:
                for mv in self.find_pending_milestones():
                    cmd = [
                        sys.executable,
                        "-u",
                        str(self.eval_script),
                        "--mode",
                        "eval",
                        "--arm",
                        self.arm,
                        "--seed",
                        str(self.seed),
                        "--save-dir",
                        str(self.save_dir),
                        "--milestone",
                        str(mv),
                        "--device",
                        self.device,
                        *self.extra_args,
                    ]
                    print(f"[eval_daemon:{self.save_tag}] Running milestone={mv}: {' '.join(cmd)}", flush=True)
                    existing_pp = os.environ.get("PYTHONPATH", "")
                    child_pp = f"{REPO}{os.pathsep}{existing_pp}" if existing_pp else str(REPO)
                    proc = subprocess.run(cmd, env={**os.environ, "PYTHONPATH": child_pp})
                    if proc.returncode != 0:
                        raise RuntimeError(f"Milestone {mv} eval failed with returncode={proc.returncode}")
                    out_fp = self.save_dir / f"eval_{self.save_tag}_m{mv}.json"
                    if not out_fp.is_file():
                        raise FileNotFoundError(f"Eval exited 0 but did not write {out_fp}")
                    evaluated.append(mv)
            finally:
                fcntl.flock(lock_fh.fileno(), fcntl.LOCK_UN)
        return evaluated

    def run_loop(
        self,
        *,
        poll_sec: float = 30.0,
        stop_at_milestone: int = 0,
        stop_sentinel: Path | None = None,
    ) -> list[int]:
        """Poll `save_dir` continuously and evaluate milestones as they appear."""
        all_done: list[int] = []
        while True:
            if stop_sentinel is not None and stop_sentinel.exists():
                break
            done_now = self.run_pending_evaluations()
            all_done.extend(done_now)
            if stop_at_milestone > 0 and (self.save_dir / f"eval_{self.save_tag}_m{stop_at_milestone}.json").is_file():
                break
            time.sleep(max(1.0, float(poll_sec)))
        return all_done
