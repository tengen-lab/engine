"""Decoupled Actor-Learner-Evaluator orchestration for scaling multi-game self-play and evaluation."""
from __future__ import annotations

from datetime import datetime, timezone
import fcntl
import gzip
import hashlib
import io
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import time
from typing import Any
import uuid

import numpy as np
import torch

from minimax_flow.games import Game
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

_REQUIRED_SHARD_KEYS: tuple[str, ...] = (
    "meta_json",
    "tokens",
    "masks",
    "pis",
    "vs",
    "fields",
    "log_works",
    "draw_probs",
    "scores",
    "st_vs",
    "has_opp_pi",
    "surprise_ws",
    "traj_ids",
)


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds").replace("+00:00", "Z")


def _clean_cpu_state_dict(
    model: torch.nn.Module,
    *,
    dtype: torch.dtype | None = None,
) -> dict[str, torch.Tensor]:
    raw = getattr(model, "_orig_mod", model)
    out: dict[str, torch.Tensor] = {}
    for k, v in raw.state_dict().items():
        t = v.detach().cpu()
        if dtype is not None and t.is_floating_point():
            t = t.to(dtype=dtype)
        out[k] = t.clone()
    return out


def _save_torch_atomic(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.parent / f".{path.name}.tmp.{os.getpid()}"
    try:
        torch.save(obj, tmp)
        os.replace(tmp, path)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise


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
    def model_pt_path(self) -> Path:
        return self.models_dir / "latest_actor_model.pt"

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
) -> dict[str, Any]:
    meta: dict[str, Any] = {
        "schema_version": 1,
        "round": int(round_idx),
        "cum_evals": int(cum_evals),
        "sha256": sha256,
        "save_dtype": save_dtype,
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
    shutil.copy2(model_path, spool.model_pt_path)
    meta = _actor_model_meta(
        sha256=compute_file_sha256(spool.model_pt_path),
        round_idx=round_idx,
        cum_evals=cum_evals,
        game_name=game.name,
        arm_name=arm_name,
        cfg=cfg,
        rule_cond_modes=int(getattr(game, "rule_cond_modes", 0)),
        save_dtype="preserve",
        tau_play=tau_play,
    )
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
    save_dtype: torch.dtype | None = torch.bfloat16,
) -> dict[str, Any]:
    """Atomically publish Learner's current weights (`.pt` first, then `.json` with SHA-256) for Actors."""
    spool = ActorSpool(spool_dir)
    sd = _clean_cpu_state_dict(model, dtype=save_dtype)
    _save_torch_atomic(spool.model_pt_path, sd)
    raw = getattr(model, "_orig_mod", model)
    meta = _actor_model_meta(
        sha256=compute_file_sha256(spool.model_pt_path),
        round_idx=round_idx,
        cum_evals=cum_evals,
        game_name=game_name,
        arm_name=arm_name,
        cfg=cfg,
        rule_cond_modes=int(getattr(raw, "rule_cond_modes", 0)),
        save_dtype=(str(save_dtype).replace("torch.", "") if save_dtype is not None else "preserve"),
        tau_play=tau_play,
    )
    save_json_atomic(spool.model_json_path, meta)
    return meta


def write_selfplay_shard(
    spool_dir: Path,
    *,
    meta: dict[str, Any],
    arrays: dict[str, np.ndarray | None],
) -> Path:
    """Atomically write a compressed `.npz` self-play shard into `spool_dir/incoming/`."""
    spool = ActorSpool(spool_dir)
    tokens = arrays.get("tokens")
    if tokens is None:
        raise ValueError("Shard arrays must contain non-None 'tokens'")
    n_rows = int(tokens.shape[0])

    npz_payload: dict[str, np.ndarray] = {
        "meta_json": np.frombuffer(json.dumps(meta, ensure_ascii=False).encode("utf-8"), dtype=np.uint8).copy(),
    }
    for key, arr in arrays.items():
        if arr is None:
            continue
        np_arr = np.asarray(arr)
        if int(np_arr.shape[0]) != n_rows:
            raise ValueError(f"Shard array {key!r} row count {np_arr.shape[0]} != tokens row count {n_rows}")
        npz_payload[key] = np_arr

    for req in _REQUIRED_SHARD_KEYS:
        if req not in npz_payload:
            raise ValueError(f"Shard missing required field {req!r}")

    safe_actor = re.sub(r"[^A-Za-z0-9_.-]+", "_", str(meta.get("actor_id", "actor")))
    seq = int(meta.get("seq", 0))
    model_round = int(meta.get("model_round", 0))
    fname = f"shard_r{model_round:05d}_{safe_actor}_{seq:06d}_{uuid.uuid4().hex[:8]}.npz"
    final_fp = spool.incoming_dir / fname
    tmp_fp = spool.incoming_dir / f".tmp_{fname}"
    try:
        with tmp_fp.open("wb") as fh:
            np.savez_compressed(fh, **npz_payload)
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
        "new_traj_counter": int(traj_counter),
        "sp_vol_term": 0,
        "sp_lt60": 0,
        "sp_end_pieces": [],
        "sp_lengths": [],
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
) -> dict[str, Any]:
    """Validate, sort newest-first, remap trajectory IDs, and ingest up to `target_evals` into `buf`."""
    spool = ActorSpool(spool_dir)
    out = _zero_ingest_stats(traj_counter_start)
    if int(target_evals) <= 0:
        return out

    candidates = [p for p in sorted(spool.incoming_dir.glob("*.npz")) if not p.name.startswith(".")]
    if not candidates:
        return out

    valid_items: list[tuple[Path, dict[str, Any]]] = []
    for path in candidates:
        try:
            with np.load(path, allow_pickle=False) as z:
                for req in _REQUIRED_SHARD_KEYS:
                    if req not in z.files:
                        raise KeyError(f"missing {req}")
                meta = json.loads(bytes(z["meta_json"].tobytes()).decode("utf-8"))
                if not isinstance(meta, dict):
                    raise ValueError("meta_json must decode to dict")
                tokens_shape0 = int(z["tokens"].shape[0])
                tids_shape0 = int(z["traj_ids"].shape[0])
                if tokens_shape0 != tids_shape0:
                    raise ValueError(f"tokens rows {tokens_shape0} != traj_ids rows {tids_shape0}")
        except Exception as exc:
            _quarantine_shard(spool, path, "corrupt_shard", {"error": str(exc)})
            continue

        if (
            str(meta.get("game_name")) != str(game_name)
            or str(meta.get("arch")) != str(cfg.arch)
            or int(meta.get("d_model", -1)) != int(cfg.d_model)
            or int(meta.get("depth", -1)) != int(cfg.depth)
        ):
            _quarantine_shard(
                spool,
                path,
                "spec_mismatch",
                {
                    "expected": {"game_name": game_name, "arch": cfg.arch, "d_model": cfg.d_model, "depth": cfg.depth},
                    "got": {k: meta.get(k) for k in ("game_name", "arch", "d_model", "depth")},
                },
            )
            continue

        if bool(meta.get("continual", False)) != bool(cfg.replay_window_enabled):
            _quarantine_shard(
                spool,
                path,
                "continual_mode_mismatch",
                {"expected": bool(cfg.replay_window_enabled), "got": bool(meta.get("continual", False))},
            )
            continue

        try:
            model_round = int(meta["model_round"])
            shard_evals = int(meta["evals"])
        except Exception as exc:
            _quarantine_shard(spool, path, "corrupt_shard", {"error": f"invalid numeric header: {exc}"})
            continue

        if shard_evals < 0 or model_round < 0 or model_round > int(current_round):
            _quarantine_shard(
                spool,
                path,
                "invalid_model_round",
                {"model_round": model_round, "current_round": int(current_round), "evals": shard_evals},
            )
            continue

        if (int(current_round) - model_round) > int(max_model_lag_rounds):
            _quarantine_shard(
                spool,
                path,
                "stale_model_lag",
                {
                    "model_round": model_round,
                    "current_round": int(current_round),
                    "max_model_lag_rounds": int(max_model_lag_rounds),
                },
            )
            continue

        valid_items.append((path, meta))

    # Consume freshest-policy shards first
    valid_items.sort(key=lambda item: (-int(item[1]["model_round"]), -int(item[1].get("model_cum_evals", 0)), item[0].name))

    overshoot_limit = int(target_evals) + max(64, int(target_evals) // 4)
    traj_counter = int(traj_counter_start)

    for path, meta in valid_items:
        if out["ingested_evals"] >= int(target_evals):
            break
        shard_evals = int(meta["evals"])
        if out["ingested_evals"] > 0 and shard_evals > 0 and (out["ingested_evals"] + shard_evals) > overshoot_limit:
            continue

        try:
            with np.load(path, allow_pickle=False) as z:
                n_rows = int(z["tokens"].shape[0])
                has_intra = all(k in z.files for k in ("intra_tokens", "intra_masks", "intra_pis", "intra_ws"))
                has_opp_arr = "opp_pis" in z.files
                if n_rows > 0:
                    if buf.store_intra and not has_intra:
                        raise ValueError("buffer_schema_mismatch: learner requires intra arrays")
                    if (buf.opp_pi_tgt is not None) and not has_opp_arr:
                        raise ValueError("buffer_schema_mismatch: learner requires opp_pis")
                    arrays = {k: np.array(z[k], copy=True) for k in z.files if k != "meta_json"}
                else:
                    arrays = {}
        except ValueError as exc:
            _quarantine_shard(spool, path, "buffer_schema_mismatch", {"error": str(exc)})
            continue
        except Exception as exc:
            _quarantine_shard(spool, path, "corrupt_shard", {"error": str(exc)})
            continue

        if n_rows > 0:
            local_tids = arrays["traj_ids"].astype(np.int64, copy=False)
            uniq_tids, inv = np.unique(local_tids, return_inverse=True)
            remap = np.arange(1, len(uniq_tids) + 1, dtype=np.int64) + traj_counter
            remapped_tids = remap[inv]
            traj_counter += int(len(uniq_tids))

            buf.add_batch(
                arrays["tokens"],
                arrays["masks"],
                arrays["pis"],
                arrays["vs"],
                arrays["fields"],
                has_pi=arrays.get("has_pi"),
                log_works=arrays["log_works"],
                draw_probs=arrays["draw_probs"],
                scores=arrays["scores"],
                st_vs=arrays["st_vs"],
                opp_pis=(arrays.get("opp_pis") if buf.opp_pi_tgt is not None else None),
                has_opp_pi=arrays["has_opp_pi"],
                surprise_ws=arrays["surprise_ws"],
                intra_tokens=(arrays["intra_tokens"] if buf.store_intra else None),
                intra_masks=(arrays["intra_masks"] if buf.store_intra else None),
                intra_pis=(arrays["intra_pis"] if buf.store_intra else None),
                intra_ws=(arrays["intra_ws"] if buf.store_intra else None),
                traj_id=remapped_tids,
            )

        path.unlink(missing_ok=True)
        out["shards_consumed"] += 1
        out["ingested_evals"] += shard_evals
        out["root_evals"] += int(meta.get("root_evals", shard_evals))
        out["leaf_evals"] += int(meta.get("leaf_evals", 0))
        out["sp_steps"] += int(meta.get("sp_steps", 0))
        out["sp_fast_steps"] += int(meta.get("sp_fast_steps", 0))
        out["n_trajs_added"] += int(meta.get("n_trajs_added", 0))
        out["sp_vol_term"] += int(meta.get("sp_vol_term", 0))
        out["sp_lt60"] += int(meta.get("sp_lt60", 0))
        out["sp_end_pieces"].extend(int(x) for x in meta.get("sp_end_pieces", ()))
        out["sp_lengths"].extend(int(x) for x in meta.get("sp_lengths", ()))
        out["sp_vol_promos"] += int(meta.get("sp_vol_promos", 0))
        out["sp_vol_promo_pass_kept"] += int(meta.get("sp_vol_promo_pass_kept", 0))
        out["sp_vol_promo_evals"] += int(meta.get("sp_vol_promo_evals", 0))
        out["sp_vol_promo_sec"] += float(meta.get("sp_vol_promo_sec", 0.0))
        out["unc_slots"] += float(meta.get("unc_slots", 0.0))
        out["unc_p_sum"] += float(meta.get("unc_p_sum", 0.0))
        out["unc_h_sum"] += float(meta.get("unc_h_sum", 0.0))
        out["unc_var_sum"] += float(meta.get("unc_var_sum", 0.0))
        out["unc_td_sum"] += float(meta.get("unc_td_sum", 0.0))
        out["dag_hits"] += int(meta.get("dag_hits", 0))
        out["rgsc_restarts"] += int(meta.get("rgsc_restarts", 0))
        out["ext_restarts"] += int(meta.get("ext_restarts", 0))
        out["intra_trees_seen"] += int(meta.get("intra_trees_seen", 0))
        out["intra_valid_trees"] += int(meta.get("intra_valid_trees", 0))
        out["intra_n1_trees"] += int(meta.get("intra_n1_trees", 0))
        out["intra_w_sum"] += float(meta.get("intra_w_sum", 0.0))
        out["intra_elig_sum"] += int(meta.get("intra_elig_sum", 0))

        _append_jsonl(
            spool.consumed_log,
            {
                "shard": path.name,
                "round_consumed": int(current_round),
                "model_round": int(meta["model_round"]),
                "actor_id": str(meta.get("actor_id", "")),
                "evals": shard_evals,
                "rows": n_rows,
                "consumed_at": _utc_now_iso(),
            },
        )

    out["new_traj_counter"] = int(traj_counter)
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
        actor_id: str | None = None,
        evals_per_shard: int = 32768,
        max_pending_shards: int = 8,
        seed: int = 17,
        external_restart_states: list[tuple] | None = None,
        external_restart_prob: float = 0.0,
    ) -> None:
        self.game = game
        self.cfg = cfg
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
        pt_fp = self.spool.model_pt_path
        if not json_fp.is_file():
            return False
        try:
            meta = json.loads(json_fp.read_text(encoding="utf-8"))
        except Exception:
            return False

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

        sd = torch.load(io.BytesIO(raw_bytes), map_location=self.device, weights_only=True)
        raw_mod = getattr(self.model, "_orig_mod", self.model)
        # assign=False copies tensor contents in-place so CompiledEvalWrapper CUDA Graphs remain valid
        raw_mod.load_state_dict(sd, strict=True, assign=False)
        self.model.eval()
        self.loaded_sha256 = target_sha
        self.loaded_round = int(meta.get("round", 0))
        self.loaded_cum_evals = int(meta.get("cum_evals", 0))
        self.loaded_tau_play = float(meta["tau_play"]) if meta.get("tau_play") is not None else None
        return True

    def _empty_shard_arrays(self) -> dict[str, np.ndarray | None]:
        n_cells = int(self.game.n_cells)
        n_acts = int(self.game.n_actions)
        store_opp = bool(self.cfg.enable_aux_heads and self.cfg.opp_policy_weight > 0.0)
        store_intra = bool(self.cfg.intra_tree_policy)
        return {
            "tokens": np.empty((0, n_cells), dtype=np.uint8),
            "masks": np.empty((0, n_acts), dtype=bool),
            "pis": np.empty((0, n_acts), dtype=np.float32),
            "vs": np.empty((0,), dtype=np.float32),
            "fields": np.empty((0, n_cells), dtype=np.uint8),
            "has_pi": np.empty((0,), dtype=bool) if self.cfg.train_fast_value_field else None,
            "log_works": np.empty((0,), dtype=np.float32),
            "draw_probs": np.empty((0,), dtype=np.float32),
            "scores": np.empty((0,), dtype=np.float32),
            "st_vs": np.empty((0,), dtype=np.float32),
            "opp_pis": np.empty((0, n_acts), dtype=np.float32) if store_opp else None,
            "has_opp_pi": np.empty((0,), dtype=bool),
            "surprise_ws": np.empty((0,), dtype=np.float32),
            "intra_tokens": np.empty((0, n_cells), dtype=np.uint8) if store_intra else None,
            "intra_masks": np.empty((0, n_acts), dtype=bool) if store_intra else None,
            "intra_pis": np.empty((0, n_acts), dtype=np.float32) if store_intra else None,
            "intra_ws": np.empty((0,), dtype=np.float32) if store_intra else None,
            "traj_ids": np.empty((0,), dtype=np.int64),
        }

    def save_unfinished_games(self, path: Path) -> None:
        """Persist in-flight games and the regret pool so the next process continues them instead of dropping them."""
        _save_torch_atomic(
            Path(path),
            {
                "schema_version": 1,
                "game_name": str(self.game.name),
                "n_parallel_sp": int(self.cfg.n_parallel_sp),
                "model_round": int(self.loaded_round),
                "sp_slots": self.sp_slots,
                "rgsc_pool": self.rgsc_pool.state_dict() if self.rgsc_pool is not None else None,
            },
        )

    def load_unfinished_games(self, path: Path, *, current_round: int, max_model_lag_rounds: int) -> bool:
        """Resume games saved by `save_unfinished_games`; ignore them when they exceed the shard freshness limit."""
        path = Path(path)
        if not path.is_file():
            return False
        # Written by this machine's previous actor task; never downloaded.
        sd = torch.load(path, map_location="cpu", weights_only=False)
        if (
            str(sd.get("game_name")) != str(self.game.name)
            or int(sd.get("n_parallel_sp", -1)) != int(self.cfg.n_parallel_sp)
            or not 0 <= int(current_round) - int(sd["model_round"]) <= int(max_model_lag_rounds)
        ):
            return False
        self.sp_slots = list(sd["sp_slots"])
        if self.rgsc_pool is not None and sd.get("rgsc_pool") is not None:
            self.rgsc_pool.load_state_dict(sd["rgsc_pool"])
        return True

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
        collected_batches: list[dict[str, Any]] = []
        collected_tids: list[np.ndarray] = []
        local_tid_seq = 0
        total_trajs = 0

        def _emit_shard_trajectory(traj_data: dict[str, Any]) -> None:
            nonlocal local_tid_seq, total_trajs
            total_trajs += 1
            batch = traj_data.get("batch")
            if batch is not None:
                local_tid_seq += 1
                n_r = int(batch["tokens"].shape[0])
                if n_r > 0:
                    collected_batches.append(batch)
                    collected_tids.append(np.full((n_r,), local_tid_seq, dtype=np.int64))

        if not self.sp_slots:
            init_evals: list[int] = []
            self.sp_slots = []
            for _ in range(self.cfg.n_parallel_sp):
                sl_ev: list[int] = []
                sl, _, _ = _spawn_gumbel_sp_slot(
                    self.game,
                    external_restart_states=self.external_restart_states,
                    external_restart_prob=self.external_restart_prob,
                    rgsc_pool=self.rgsc_pool,
                    rgsc_prob=self.cfg.rgsc_prob,
                    allow_rgsc=False,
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
                self.sp_slots.append(sl)
                if sl_ev and int(sl_ev[0]) > 0:
                    init_evals.append(int(sl_ev[0]))
            init_ev = int(sum(init_evals))
        else:
            init_ev = 0

        rem_shard_evals = max(0, int(self.evals_per_shard) - init_ev)
        if rem_shard_evals > 0:
            st = collect_gumbel_selfplay_batch(
                self.game,
                self.cfg,
                self.eval_model,
                self.device,
                self.amp_dtype,
                self.sp_slots,
                target_evals=rem_shard_evals,
                tau_play=eff_tau_play,
                tau_m=float(tau_m),
                rng=self.rng,
                emit_trajectory=_emit_shard_trajectory,
                external_restart_states=self.external_restart_states,
                external_restart_prob=self.external_restart_prob,
                rgsc_pool=self.rgsc_pool,
            )
        else:
            st = {
                "evals": 0,
                "root_evals": 0,
                "leaf_evals": 0,
                "sp_trajs": 0,
                "sp_vol_term": 0,
                "sp_lt60": 0,
                "sp_end_pieces": [],
                "sp_lengths": [],
                "sp_steps": 0,
                "sp_fast_steps": 0,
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
        total_shard_evals = int(st["evals"]) + init_ev
        total_shard_root_evals = int(st["root_evals"]) + init_ev

        if collected_batches:
            arr_keys = (
                "tokens", "masks", "pis", "vs", "fields", "log_works",
                "draw_probs", "scores", "st_vs", "has_opp_pi", "surprise_ws",
            )
            opt_keys = ("has_pi", "opp_pis", "intra_tokens", "intra_masks", "intra_pis", "intra_ws")
            arrays: dict[str, np.ndarray | None] = {
                k: np.concatenate([b[k] for b in collected_batches], axis=0)
                for k in arr_keys
            }
            for ok in opt_keys:
                if collected_batches[0].get(ok) is not None:
                    arrays[ok] = np.concatenate([b[ok] for b in collected_batches], axis=0)
                else:
                    arrays[ok] = None
            arrays["traj_ids"] = np.concatenate(collected_tids, axis=0)
        else:
            arrays = self._empty_shard_arrays()

        self.shard_seq += 1
        meta = {
            "schema_version": 1,
            "actor_id": self.actor_id,
            "seq": int(self.shard_seq),
            "model_round": int(self.loaded_round),
            "model_cum_evals": int(self.loaded_cum_evals),
            "model_sha256": str(self.loaded_sha256),
            "tau_play": float(eff_tau_play),
            "continual": bool(self.cfg.replay_window_enabled),
            "game_name": str(self.game.name),
            "arch": str(self.cfg.arch),
            "d_model": int(self.cfg.d_model),
            "n_heads": int(self.cfg.n_heads),
            "depth": int(self.cfg.depth),
            "evals": int(total_shard_evals),
            "root_evals": int(total_shard_root_evals),
            "leaf_evals": int(st["leaf_evals"]),
            "n_trajs_added": int(total_trajs),
            "sp_vol_term": int(st["sp_vol_term"]),
            "sp_lt60": int(st["sp_lt60"]),
            "sp_end_pieces": list(st["sp_end_pieces"]),
            "sp_lengths": list(st["sp_lengths"]),
            "sp_steps": int(st["sp_steps"]),
            "sp_fast_steps": int(st["sp_fast_steps"]),
            "sp_vol_promos": int(st["sp_vol_promos"]),
            "sp_vol_promo_pass_kept": int(st["sp_vol_promo_pass_kept"]),
            "sp_vol_promo_evals": int(st["sp_vol_promo_evals"]),
            "sp_vol_promo_sec": float(st["sp_vol_promo_sec"]),
            "unc_slots": float(st["unc_slots"]),
            "unc_p_sum": float(st["unc_p_sum"]),
            "unc_h_sum": float(st["unc_h_sum"]),
            "unc_var_sum": float(st["unc_var_sum"]),
            "unc_td_sum": float(st["unc_td_sum"]),
            "dag_hits": int(st["dag_hits"]),
            "rgsc_restarts": int(st["rgsc_restarts"]),
            "ext_restarts": int(st["ext_restarts"]),
            "intra_trees_seen": int(st["intra_trees_seen"]),
            "intra_valid_trees": int(st["intra_valid_trees"]),
            "intra_n1_trees": int(st["intra_n1_trees"]),
            "intra_w_sum": float(st["intra_w_sum"]),
            "intra_elig_sum": int(st["intra_elig_sum"]),
            "created_at": _utc_now_iso(),
        }
        return write_selfplay_shard(self.spool.root, meta=meta, arrays=arrays)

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
                    proc = subprocess.run(cmd, env={**os.environ, "PYTHONPATH": str(REPO)})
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
