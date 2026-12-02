"""Lossless hot-reload upgrader: Freestyle GM15 checkpoint -> 4-mode multi-rule Gomoku checkpoint."""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
import sys

import torch

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from minimax_flow.games import GAMES
from minimax_flow.idea30_kit import build_idea30_model, save_json_atomic
from minimax_flow.muon import build_hybrid_muon_adamw
from minimax_flow.pb_bvw import _build_adamw_optimizer, _build_swa_state_dict


ARM_SPECS: dict[str, dict] = {
    "GM15_b3c320": {
        "arch": "u_dw_ray",
        "d_model": 320,
        "n_heads": 5,
        "depth": 9,
        "n_outer_override": 3,
        "d_outer_override": 320,
        "d_inner_override": 160,
        "n_heads_override": 5,
        "ffn_hidden_override": 320,
        "pos_mode": "edge_dist",
        "edge_dist_k": 8,
        "loop_mid_iters": 1,
        "loop_train_iters": (),
        "cond_mode": "sc_ada",
        "cond_start_layer": 1,
        "cond_norm": False,
        "lr": 5.0e-4,
    },
    "GM15_b4c384": {
        "arch": "u_dw_ray",
        "d_model": 384,
        "n_heads": 6,
        "depth": 12,
        "n_outer_override": 4,
        "d_outer_override": 384,
        "d_inner_override": 192,
        "n_heads_override": 6,
        "ffn_hidden_override": 512,
        "pos_mode": "edge_dist",
        "edge_dist_k": 8,
        "loop_mid_iters": 1,
        "loop_train_iters": (),
        "cond_mode": "sc_ada",
        "cond_start_layer": 1,
        "cond_norm": False,
        "lr": 5.0e-4,
    },
    "GM15_b6c512": {
        "arch": "u_dw_ray",
        "d_model": 512,
        "n_heads": 8,
        "depth": 18,
        "n_outer_override": 6,
        "d_outer_override": 512,
        "d_inner_override": 256,
        "n_heads_override": 8,
        "ffn_hidden_override": 768,
        "pos_mode": "edge_dist",
        "edge_dist_k": 8,
        "loop_mid_iters": 1,
        "loop_train_iters": (),
        "cond_mode": "sc_ada",
        "cond_start_layer": 1,
        "cond_norm": False,
        "lr": 4.0e-4,
    },
}


def _infer_spec(meta: dict | None, arm_name: str | None) -> dict:
    if meta:
        keys = (
            "arch",
            "d_model",
            "n_heads",
            "depth",
            "pos_mode",
            "edge_dist_k",
            "loop_mid_iters",
            "loop_train_iters",
            "n_outer_override",
            "d_outer_override",
            "d_inner_override",
            "n_heads_override",
            "ffn_hidden_override",
            "cond_mode",
            "cond_start_layer",
            "cond_norm",
            "gate_min_floor",
            "stem_mode",
            "n_registers",
            "use_cls_pool",
            "slot2_full_tokens",
            "geom_mode",
            "agg_mode",
            "sum_scale",
            "graph_connectivity",
            "flat_zero_init",
            "use_flex_attn",
            "adaptive_loop_root_iters",
            "adaptive_loop_leaf_iters",
        )
        out = {k: meta[k] for k in keys if k in meta and meta[k] is not None}
        out.setdefault("pos_mode", "edge_dist")
        out.setdefault("loop_mid_iters", 1)
        return out
    if arm_name and arm_name in ARM_SPECS:
        return dict(ARM_SPECS[arm_name])
    for k, sp in ARM_SPECS.items():
        if arm_name and arm_name.startswith(k):
            return dict(sp)
    raise ValueError(f"Cannot infer model spec from arm={arm_name!r} without meta JSON")


def _build_optimizer_for_model(model, ck: dict, spec: dict, meta: dict | None):
    opt_names = [str(x) for x in ck.get("opt_group_names", [])]
    base_lrs = ck.get("base_lrs") or []
    lr = float(base_lrs[0]) if base_lrs else float((meta or {}).get("lr", spec.get("lr", 5e-4)))
    wd = float((meta or {}).get("weight_decay", 1e-4))
    gate_lr_mult = float(ck.get("gate_lr_mult", 10.0))
    gate_wd = float(ck.get("gate_weight_decay", 0.0))
    if "muon" in opt_names:
        return build_hybrid_muon_adamw(
            model,
            muon_lr=float((meta or {}).get("muon_lr", 2e-3)),
            adamw_lr=lr,
            weight_decay=wd,
            muon_weight_decay=float((meta or {}).get("muon_wd", 0.01)),
            gate_lr_mult=gate_lr_mult,
            gate_weight_decay=gate_wd,
        )
    return _build_adamw_optimizer(
        model,
        lr=lr,
        weight_decay=wd,
        gate_lr_mult=gate_lr_mult,
        gate_weight_decay=gate_wd,
    )


def _remap_optimizer_state_dict(
    old_sd: dict,
    old_model: torch.nn.Module,
    old_opt: torch.optim.Optimizer,
    new_model: torch.nn.Module,
    new_opt: torch.optim.Optimizer,
) -> tuple[dict, list[int]]:
    old_template = old_opt.state_dict()
    new_template = new_opt.state_dict()

    old_ptr_to_name = {id(p): name for name, p in old_model.named_parameters()}
    new_ptr_to_name = {id(p): name for name, p in new_model.named_parameters()}

    if len(old_sd["param_groups"]) != len(old_template["param_groups"]):
        raise ValueError(
            f"Old optimizer group count {len(old_sd['param_groups'])} != template {len(old_template['param_groups'])}"
        )

    old_name_to_id: dict[str, int] = {}
    for g_idx, (pg_objs, pg_ids) in enumerate(zip(old_opt.param_groups, old_sd["param_groups"])):
        if len(pg_objs["params"]) != len(pg_ids["params"]):
            raise ValueError(
                f"Old optimizer group {g_idx} param count mismatch: ckpt={len(pg_ids['params'])} vs template={len(pg_objs['params'])}"
            )
        for p_obj, p_id in zip(pg_objs["params"], pg_ids["params"]):
            old_name_to_id[old_ptr_to_name[id(p_obj)]] = int(p_id)

    remapped_state: dict[int, dict] = {}
    remapped_groups: list[dict] = []
    for pg_old_ids, pg_new_objs, pg_new_ids in zip(
        old_sd["param_groups"], new_opt.param_groups, new_template["param_groups"]
    ):
        pg_copy = dict(pg_old_ids)
        pg_copy["params"] = list(pg_new_ids["params"])
        remapped_groups.append(pg_copy)
        for p_obj, new_id in zip(pg_new_objs["params"], pg_new_ids["params"]):
            pname = new_ptr_to_name[id(p_obj)]
            if pname in old_name_to_id:
                old_id = old_name_to_id[pname]
                if old_id in old_sd["state"]:
                    st_entry = {}
                    for k, v in old_sd["state"][old_id].items():
                        st_entry[k] = v.detach().cpu().clone() if isinstance(v, torch.Tensor) else v
                    remapped_state[int(new_id)] = st_entry

    out_sd = {"state": remapped_state, "param_groups": remapped_groups}
    counts = [len(pg["params"]) for pg in remapped_groups]
    return out_sd, counts


def _upgrade_model_state_dict(sd: dict, new_model: torch.nn.Module) -> dict[str, torch.Tensor]:
    out = {k: (v.detach().cpu().clone() if isinstance(v, torch.Tensor) else v) for k, v in sd.items()}
    if "rule_cls_emb.weight" not in out:
        ref = new_model.state_dict()["rule_cls_emb.weight"]
        out["rule_cls_emb.weight"] = torch.zeros_like(ref, device="cpu")
    return out


def _upgrade_swa_list(
    old_swa: list[torch.Tensor] | None,
    old_model: torch.nn.Module,
    new_model: torch.nn.Module,
) -> list[torch.Tensor] | None:
    if old_swa is None:
        return None
    old_names = [n for n, _ in old_model.named_parameters()]
    if len(old_swa) != len(old_names):
        raise ValueError(f"SWA length mismatch: ckpt={len(old_swa)} vs old_model={len(old_names)}")
    by_name = {n: t.detach().cpu().clone() for n, t in zip(old_names, old_swa)}
    new_list: list[torch.Tensor] = []
    for n, p in new_model.named_parameters():
        if n in by_name:
            new_list.append(by_name[n])
        else:
            new_list.append(torch.zeros_like(p.detach().cpu(), dtype=torch.float32))
    return new_list


def upgrade_checkpoint_dir(
    *,
    src_dir: Path,
    src_arm_tag: str,
    dst_dir: Path,
    dst_arm_tag: str,
    arm: str | None = None,
    pass_token_mode: str = "legacy",
    value_bins: int = 3,
) -> dict:
    src_dir = Path(src_dir)
    dst_dir = Path(dst_dir)
    dst_dir.mkdir(parents=True, exist_ok=True)

    src_resume = src_dir / f"gomoku15_{src_arm_tag}_resume.pt"
    if not src_resume.exists():
        raise FileNotFoundError(f"Missing source resume checkpoint: {src_resume}")
    src_meta_fp = src_dir / f"gomoku15_{src_arm_tag}_meta.json"
    meta = json.loads(src_meta_fp.read_text(encoding="utf-8")) if src_meta_fp.exists() else None

    ck = torch.load(src_resume, map_location="cpu", weights_only=False)
    spec = _infer_spec(meta, arm or src_arm_tag)
    eff_pass_mode = str((meta or {}).get("pass_token_mode", pass_token_mode))
    eff_value_bins = int((meta or {}).get("value_bins", value_bins))

    old_game = GAMES["gomoku15"]
    new_game = GAMES["gomoku15_multirule"]
    old_model = build_idea30_model(old_game, spec, pass_token_mode=eff_pass_mode, value_bins=eff_value_bins)
    new_model = build_idea30_model(new_game, spec, pass_token_mode=eff_pass_mode, value_bins=eff_value_bins)
    old_model.load_state_dict(ck["model"], strict=True)

    old_opt = _build_optimizer_for_model(old_model, ck, spec, meta)
    new_opt = _build_optimizer_for_model(new_model, ck, spec, meta)

    new_model_sd = _upgrade_model_state_dict(ck["model"], new_model)
    new_model.load_state_dict(new_model_sd, strict=True)

    new_opt_sd, new_counts = _remap_optimizer_state_dict(
        ck["optimizer"], old_model, old_opt, new_model, new_opt
    )
    new_opt.load_state_dict(new_opt_sd)

    new_swa = _upgrade_swa_list(ck.get("swa_params"), old_model, new_model)

    new_ck = dict(ck)
    new_ck["model"] = new_model_sd
    new_ck["optimizer"] = new_opt_sd
    new_ck["opt_group_param_counts"] = new_counts
    if new_swa is not None:
        new_ck["swa_params"] = new_swa
    new_ck.pop("sp_slots", None)
    new_ck.pop("rgsc_pool", None)

    prefix = f"gomoku15_multirule_{dst_arm_tag}"
    dst_ms_pat = re.compile(rf"^{re.escape(prefix)}_e[0-9]+(?:_swa)?\.pt$")
    for stale_fp in [p for p in dst_dir.iterdir() if p.is_file() and dst_ms_pat.match(p.name)] + [
        dst_dir / f"{prefix}.pt",
        dst_dir / f"{prefix}_swa.pt",
        dst_dir / f"{prefix}_meta.json",
    ]:
        if stale_fp.exists():
            stale_fp.unlink()

    def _torch_save_atomic(obj, target_fp: Path) -> None:
        tmp_fp = target_fp.with_name(target_fp.name + ".tmp")
        torch.save(obj, tmp_fp)
        tmp_fp.replace(target_fp)

    dst_resume = dst_dir / f"{prefix}_resume.pt"
    _torch_save_atomic(new_ck, dst_resume)

    src_pt = src_dir / f"gomoku15_{src_arm_tag}.pt"
    if src_pt.exists():
        pt_sd = _upgrade_model_state_dict(torch.load(src_pt, map_location="cpu", weights_only=True), new_model)
        _torch_save_atomic(pt_sd, dst_dir / f"{prefix}.pt")

    if new_swa is not None:
        _torch_save_atomic(_build_swa_state_dict(new_model, new_swa), dst_dir / f"{prefix}_swa.pt")

    src_prefix = f"gomoku15_{src_arm_tag}"
    src_ms_pat = re.compile(rf"^{re.escape(src_prefix)}_e[0-9]+(?:_swa)?\.pt$")
    for ms_fp in sorted(p for p in src_dir.iterdir() if p.is_file() and src_ms_pat.match(p.name)):
        suffix = ms_fp.name[len(src_prefix) :]
        ms_sd = _upgrade_model_state_dict(torch.load(ms_fp, map_location="cpu", weights_only=True), new_model)
        _torch_save_atomic(ms_sd, dst_dir / f"{prefix}{suffix}")

    if meta is not None:
        new_meta = dict(meta)
        new_meta["game"] = "gomoku15_multirule"
        new_meta["arm"] = dst_arm_tag
        new_meta["rule_cond_modes"] = 4
        new_meta["upgraded_from_freestyle"] = {
            "src_dir": str(src_dir),
            "src_arm": src_arm_tag,
            "round": int(ck.get("round", 0)),
            "cum_nn_evals": int(ck.get("cum_evals", ck.get("cum_nn_evals", 0))),
            "buf_size": int((ck.get("buf") or {}).get("size", 0)),
        }
        save_json_atomic(dst_dir / f"gomoku15_multirule_{dst_arm_tag}_meta.json", new_meta)

    return {
        "round": int(ck.get("round", 0)),
        "cum_nn_evals": int(ck.get("cum_evals", ck.get("cum_nn_evals", 0))),
        "buf_size": int((ck.get("buf") or {}).get("size", 0)),
        "swa_count": int(ck.get("swa_count", 0)),
        "old_param_count": sum(p.numel() for p in old_model.parameters()),
        "new_param_count": sum(p.numel() for p in new_model.parameters()),
        "old_opt_counts": [int(x) for x in ck.get("opt_group_param_counts", [])],
        "new_opt_counts": [int(x) for x in new_counts],
        "dst_resume": str(dst_resume),
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--src-dir", type=Path, required=True)
    ap.add_argument("--src-arm-tag", required=True)
    ap.add_argument("--dst-dir", type=Path, required=True)
    ap.add_argument("--dst-arm-tag", required=True)
    ap.add_argument("--arm", default=None)
    args = ap.parse_args()
    summary = upgrade_checkpoint_dir(
        src_dir=args.src_dir,
        src_arm_tag=args.src_arm_tag,
        dst_dir=args.dst_dir,
        dst_arm_tag=args.dst_arm_tag,
        arm=args.arm,
    )
    print(json.dumps(summary, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
