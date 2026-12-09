"""Validate a legacy continual checkpoint before publishing either Hub artifact."""

import json
from pathlib import Path

import numpy as np
import torch

from minimax_flow.actor_weights import save_actor_weights
from minimax_flow.pb_bvw import (
    RootReplayBuffer,
    _PackedBoolMatrix,
    _SparsePolicyMatrix,
    _build_adamw_optimizer,
    _build_gumbel_model_and_eval,
    _validate_gumbel_resume,
    _unpack_replay_array,
    _pack_replay_array,
    should_reset_swa_on_scale_change,
)


def _load_checkpoint(path):
    # Legacy torch.save contains numeric NumPy replay arrays and NumPy RNG state.
    module = np._core.multiarray
    allowed = [
        bytes,
        np.ndarray,
        np.dtype,
        module._reconstruct,
        module.scalar,
        (module._reconstruct, "numpy.core.multiarray._reconstruct"),
        (module.scalar, "numpy.core.multiarray.scalar"),
    ]
    allowed.extend(
        type(np.dtype(t))
        for t in (
            "bool",
            "int8",
            "int16",
            "int32",
            "int64",
            "uint8",
            "uint16",
            "uint32",
            "uint64",
            "float16",
            "float32",
            "float64",
        )
    )
    with torch.serialization.safe_globals(allowed):
        return torch.load(path, map_location="cpu", weights_only=True)


def prepare_import(task, setup):
    source = Path(task["source_resume"])
    if task.get("meta"):
        path = Path(task["meta"])
    elif source.name.endswith("_resume.pt"):
        path = source.with_name(source.name.removesuffix("_resume.pt") + "_meta.json")
    else:
        raise ValueError("meta: specify --meta for a resume without the original _resume.pt filename")
    if not path.is_file():
        raise ValueError(f"meta: missing {path.name}; supply the original file with --meta")
    meta = json.loads(path.read_text(encoding="utf-8"))
    ck = _load_checkpoint(source)
    run, cfg = task["run"], setup.cfg
    overrides = task["config_overrides"]
    issues = []

    def check(obj, key, expected, label):
        if key not in obj:
            issues.append(f"{label}.{key} missing")
        elif obj[key] != expected:
            issues.append(f"{label}.{key}: got {obj[key]!r}, expected {expected!r}")

    check(meta, "game", run["game"], "meta")
    check(meta, "arm_short", run["arm"], "meta")
    check(meta, "arm", setup.save_tag, "meta")
    check(meta, "seed", run["seed"], "meta")
    check(meta, "continual", True, "meta")
    for key in (
        "arch",
        "d_model",
        "n_heads",
        "depth",
        "pos_mode",
        "pass_token_mode",
        "value_bins",
        "edge_dist_k",
        "loop_mid_iters",
        "cond_mode",
        "cond_start_layer",
        "cond_norm",
        "lr_warmup_rounds",
        "lr_min_ratio",
        "lr_power_alpha",
        "decouple_wd_groups",
        "adam_beta2",
        "random_opening_max_plies",
        "swa_start_round",
        "n_parallel_sp",
        "n_evals_full",
        "n_evals_fast",
        "root_buf_cap",
        "lr",
        "lr_schedule",
        "lr_decay_rounds",
        "replay_window_enabled",
        "replay_window_r0",
        "replay_window_beta",
        "replay_window_min",
        "intra_tree_min_visits",
        "rgsc_prob",
        "random_opening_prob",
        "balanced_opening_prob",
    ):
        check(meta, key, getattr(cfg, key), "meta")
    if "max_considered_actions" in meta or int(cfg.max_considered_actions) != 16:
        check(
            {"max_considered_actions": int(meta.get("max_considered_actions", 16))},
            "max_considered_actions",
            int(cfg.max_considered_actions),
            "meta",
        )
    if list(meta.get("loop_train_iters", [])) != list(cfg.loop_train_iters) or "loop_train_iters" not in meta:
        issues.append("meta.loop_train_iters")
    for key in ("compile_eval", "grad_checkpoint"):
        if key in overrides and overrides[key] != "auto":
            meta_key = "use_grad_checkpoint" if key == "grad_checkpoint" else key
            check(meta, meta_key, overrides[key] != "off", "meta")
            if key == "compile_eval" and cfg.compile_eval:
                check(meta, "compile_eval_mode", cfg.compile_eval_mode, "meta")
    if "swa_scale" not in meta:
        issues.append("meta.swa_scale missing")
    elif "swa_scale" in overrides:
        meta_swa = int(meta["swa_scale"])
        if meta_swa != int(cfg.swa_scale) and not (meta_swa > 0 and int(cfg.swa_scale) >= 0):
            issues.append(f"meta.swa_scale: got {meta['swa_scale']!r}, expected {cfg.swa_scale!r}")
    else:
        check(meta, "swa_scale", cfg.swa_scale, "meta")
    check(ck, "round", task["round"], "resume")
    check(ck, "cum_evals", run["total_evals"], "resume")
    check(ck, "n_trajs", run["total_games"], "resume")
    check(ck["buf"], "total_rows_added", run["total_rows"], "resume.buf")
    if not isinstance(meta.get("completed_rounds"), int) or not 0 <= meta["completed_rounds"] <= task["round"]:
        issues.append("meta.completed_rounds must not exceed resume.round")
    for key in ("seed", "arm_short", "game"):
        if key in ck:
            check(ck, key, meta.get(key), "resume")
    step_rows = cfg.node_batch_size + cfg.td_batch_size
    if run["samples_per_round"] % step_rows:
        issues.append("samples_per_round is not an integral number of optimizer steps")
    steps = run["samples_per_round"] // step_rows
    check(ck, "train_steps", steps, "resume")
    check(meta, "train_steps", steps, "meta")
    if cfg.root_buf_cap > 0:
        check(ck["buf"], "maxlen", cfg.root_buf_cap, "resume.buf")
        max_buf = cfg.root_buf_cap
    else:
        max_buf = ck["buf"].get("maxlen")
        if not isinstance(max_buf, int) or max_buf < 1:
            issues.append("resume.buf.maxlen invalid")
    for key in (
        "arch",
        "lr_schedule",
        "lr_decay_rounds",
        "replay_window_enabled",
        "replay_window_r0",
        "replay_window_beta",
        "replay_window_min",
    ):
        check(ck, key, getattr(cfg, key), "resume")
    layout = RootReplayBuffer(
        1,
        setup.game.n_cells,
        setup.game.n_actions,
        store_intra=cfg.intra_tree_policy,
        store_opp_pi=cfg.enable_aux_heads and cfg.opp_policy_weight > 0,
    )
    size = ck["buf"].get("size")
    if not isinstance(size, int) or not isinstance(max_buf, int) or max_buf < 1 or not 0 <= size <= max_buf:
        issues.append("resume.buf.size")
    else:
        for key, prototype in vars(layout).items():
            if isinstance(prototype, (np.ndarray, _PackedBoolMatrix, _SparsePolicyMatrix)):
                value = ck["buf"].get(key)
                try:
                    if isinstance(prototype, (_PackedBoolMatrix, _SparsePolicyMatrix)) and not isinstance(value, np.ndarray):
                        mat = type(prototype)(size, prototype.shape[1])
                        mat.load_packed_dict(value, size)
                        del mat
                    else:
                        decoded = _unpack_replay_array(value, (size, *prototype.shape[1:]), prototype.dtype)
                        if isinstance(value, np.ndarray):
                            ck["buf"][key] = _pack_replay_array(decoded)
                        del decoded
                except (KeyError, TypeError, ValueError) as exc:
                    issues.append(f"resume.buf.{key}: {exc}")
    model = _build_gumbel_model_and_eval(setup.game, cfg, torch.device("cpu"))[0]
    try:
        model.load_state_dict(ck["model"], strict=True)
    except (KeyError, RuntimeError) as exc:
        issues.append(f"resume.model (arm/shape): {exc}")
    optimizer = _build_adamw_optimizer(
        model,
        lr=cfg.lr,
        weight_decay=cfg.weight_decay,
        gate_lr_mult=cfg.gate_lr_mult,
        gate_weight_decay=cfg.gate_weight_decay,
        decouple_wd_groups=cfg.decouple_wd_groups,
        adam_beta2=cfg.adam_beta2,
    )
    names = [str(g.get("group_name", f"g{i}")) for i, g in enumerate(optimizer.param_groups)]
    counts = [len(g["params"]) for g in optimizer.param_groups]
    check(ck, "opt_group_names", names, "resume")
    check(ck, "opt_group_param_counts", counts, "resume")
    groups = ck.get("optimizer", {}).get("param_groups", [])
    if [len(g.get("params", [])) for g in groups] != counts or [
        str(g.get("group_name", f"g{i}")) for i, g in enumerate(groups)
    ] != names:
        issues.append("resume.optimizer.param_groups")
    else:
        for group, expected in zip(groups, optimizer.param_groups):
            for key, parameter in zip(group["params"], expected["params"]):
                moments = ck["optimizer"].get("state", {}).get(key, {})
                for name in ("exp_avg", "exp_avg_sq"):
                    if (
                        size
                        and ck.get("train_root_rows", 0) > 0
                        and moments
                        and (name not in moments or moments[name].shape != parameter.shape)
                    ):
                        issues.append(f"resume.optimizer.state[{key}].{name}")
    try:
        _validate_gumbel_resume(
            ck,
            cfg,
            rounds=setup.rounds,
            lr_horizon=setup.rounds,
            evals_per_round=None,
            train_steps_per_round=steps,
            base_lrs=[g["lr"] for g in optimizer.param_groups],
            swa_enabled=cfg.swa_scale > 0,
            opt_group_names=names,
            opt_group_param_counts=counts,
        )
    except (ValueError, KeyError) as exc:
        issues.append(str(exc))
    if issues:
        raise ValueError("import mismatch: " + "; ".join(issues))
    ck["sp_slots"] = []
    ck.pop("rgsc_pool", None)
    ck.setdefault("recent_games", [])
    ck.setdefault("latest_policy_loss", 0.0)
    ck.setdefault("latest_value_loss", 0.0)
    ck_swa_scale = int(ck.get("swa_scale", 0))
    ck_swa_count = max(0, int(ck.get("swa_count", 0)))
    ck_swa_params = ck.get("swa_params")
    if (
        cfg.swa_scale <= 0
        or ck_swa_params is None
        or ck_swa_count <= 0
        or should_reset_swa_on_scale_change(ck_swa_scale, cfg.swa_scale, ck_swa_count)
    ):
        ck["swa_params"] = None
        ck["swa_count"] = 0
    ck["swa_scale"] = int(cfg.swa_scale)
    use_swa_import = bool(cfg.publish_swa_actor and cfg.swa_scale > 0 and ck.get("swa_params") is not None and ck["swa_count"] > 0)
    save_actor_weights(
        task["output_actor_model_path"],
        model,
        run["game"],
        run["arm"],
        cfg,
        swa_params=ck["swa_params"] if use_swa_import else None,
        swa_count=ck["swa_count"] if use_swa_import else 0,
    )
    torch.save(ck, task["output_resume_path"])
    return dict(
        round=ck["round"],
        arm=meta["arm_short"],
        seed=meta["seed"],
        samples_per_round=steps * step_rows,
        config_overrides=overrides,
    )
