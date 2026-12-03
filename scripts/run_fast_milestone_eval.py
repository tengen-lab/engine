"""Fast batched + AMP + torch.compile milestone evaluator (Xiangqi & Multi-Rule Gomoku15)."""
from __future__ import annotations

import argparse
from collections import OrderedDict
import gc
from pathlib import Path
import json
import re
import sys
from time import perf_counter

import numpy as np
import torch

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from minimax_flow.batched_external_eval import (  # noqa: E402
    play_paired_pikafish_openings_batched,
    play_paired_rapfi_multirule_batched,
)
from minimax_flow.games import GAMES  # noqa: E402
from minimax_flow.gomoku_multirule import RULE_FREESTYLE, RULE_NAMES, RULE_RENJU, RULE_STANDARD  # noqa: E402
from minimax_flow.gomoku_opening import GumbelOpeningEvaluator, OpeningController, OpeningRule  # noqa: E402
from minimax_flow.idea30_kit import (  # noqa: E402
    Idea30Arena,
    _load_ladder_json_strict,
    compute_file_sha256,
    compute_openings_digest,
    is_allowed_meta_player,
    is_recorded_milestone,
    is_reusable_suite_match,
    load_idea30_model_with_sha,
    paired_stats_full,
    paths_refer_to_same_target,
    resolve_eval_identities,
    resolve_milestone_swa_count,
    runtime_hardware_info,
    save_json_atomic,
    select_eval_checkpoint,
    state_dicts_equal,
    update_milestone_ladder_file,
    wilson_one_sided_lcb,
)
from minimax_flow.pb_bvw import CompiledEvalWrapper, GumbelSearchAgent  # noqa: E402
from minimax_flow.xiangqi import XiangqiGame  # noqa: E402
from scripts.run_gomoku15_multirule_scale import (  # noqa: E402
    SPECS as GM_SPECS,
    load_rule_eval_moves,
    save_tag_for as gm_save_tag_for,
)
from scripts.run_xiangqi_scale import (  # noqa: E402
    XQ_SPECS,
    _default_pikafish_bin,
    load_xq_eval_openings,
    save_tag_for as xq_save_tag_for,
)


def _default_rapfi_bin() -> str:
    for cand in (
        "/home/user/tengen-pgrm/engines/rapfi/pbrain-rapfi-linux-clang-avx2",
        "/home/user/tengen-pgrm/engines/rapfi/pbrain-rapfi-linux-clang-avx2",
    ):
        if Path(cand).exists():
            return cand
    return "/home/user/tengen-pgrm/engines/rapfi/pbrain-rapfi-linux-clang-avx2"


def _resolve_compile_mode(requested: str, device: torch.device) -> str:
    req = str(requested)
    if device.type != "cuda":
        return "off"
    major, minor = torch.cuda.get_device_capability(device)
    if int(major) < 7:
        if req != "off":
            print(
                f"[fast_eval:info] CUDA capability {major}.{minor} < 7.0; using eager CUDA + native Triton kernels (compile_eval=off)",
                flush=True,
            )
        return "off"
    return "default" if req == "auto" else req


class _ModelCache:
    """Bounded LRU checkpoint loader keeping raw `state_dict` separate from `CompiledEvalWrapper`."""

    def __init__(self, meta_fp: Path, device: torch.device, compile_mode: str, *, max_models: int = 4) -> None:
        self.meta_fp = meta_fp
        self.device = device
        self.compile_mode = str(compile_mode)
        self.max_models = max(2, int(max_models))
        self._items: OrderedDict[tuple[Path, int, int], tuple[object, object, dict, str]] = OrderedDict()

    def _evict_if_needed(self) -> None:
        evicted = False
        while len(self._items) >= self.max_models:
            self._items.popitem(last=False)
            evicted = True
        if evicted and self.device.type == "cuda":
            gc.collect()
            torch.cuda.empty_cache()

    def drop_path(self, ckpt_fp: Path) -> None:
        resolved = ckpt_fp.resolve()
        keys = [k for k in self._items if k[0] == resolved]
        for k in keys:
            self._items.pop(k, None)
        if keys and self.device.type == "cuda":
            gc.collect()
            torch.cuda.empty_cache()

    def get(self, ckpt_fp: Path) -> tuple[object, object, dict, str]:
        resolved = ckpt_fp.resolve()
        st = resolved.stat()
        key = (resolved, int(st.st_mtime_ns), int(st.st_size))
        cached = self._items.get(key)
        if cached is not None:
            self._items.move_to_end(key)
            return cached
        self._evict_if_needed()
        raw_m, meta, sha = load_idea30_model_with_sha(ckpt_fp, self.meta_fp, self.device)
        infer_m = CompiledEvalWrapper(raw_m, mode=self.compile_mode) if self.compile_mode != "off" else raw_m
        entry = (raw_m, infer_m, meta, sha)
        self._items[key] = entry
        return entry


def _scan_milestone_ckpts(save_dir: Path, game_name: str, save_tag: str, meta: dict) -> list[tuple[int, Path]]:
    ms_pat = re.compile(rf"^{re.escape(game_name)}_{re.escape(save_tag)}_e([0-9]+)\.pt$")
    out: list[tuple[int, Path]] = []
    for p in save_dir.iterdir():
        if not p.is_file():
            continue
        m = ms_pat.match(p.name)
        if m is not None:
            mv = int(m.group(1))
            if is_recorded_milestone(meta, mv):
                out.append((mv, p))
    out.sort(key=lambda x: x[0])
    return out


def _collect_current_shas(
    save_dir: Path,
    game_name: str,
    save_tag: str,
    meta: dict,
    ckpt_ms_list: list[tuple[int, Path]],
) -> dict[str, str]:
    shas: dict[str, str] = {}
    for mv, p_ckpt in ckpt_ms_list:
        shas[f"e{mv}"] = compute_file_sha256(p_ckpt)
        if resolve_milestone_swa_count(meta, mv) > 0:
            p_sw = save_dir / f"{game_name}_{save_tag}_e{mv}_swa.pt"
            if p_sw.is_file():
                shas[f"e{mv}_swa"] = compute_file_sha256(p_sw)
    swa_ms_pat = re.compile(rf"^{re.escape(game_name)}_{re.escape(save_tag)}_e([0-9]+)_swa\.pt$")
    for p in save_dir.iterdir():
        if not p.is_file():
            continue
        m = swa_ms_pat.match(p.name)
        if m is not None:
            mv = int(m.group(1))
            if is_recorded_milestone(meta, mv) and resolve_milestone_swa_count(meta, mv) > 0:
                shas.setdefault(f"e{mv}_swa", compute_file_sha256(p))
    return shas


def _load_existing_reusable_match_ids(
    ladder_fp: Path,
    *,
    suite_id: str,
    meta: dict,
    current_shas: dict[str, str],
) -> tuple[dict | None, set[str], set[str]]:
    if not ladder_fp.exists():
        return None, set(), set()
    old_lad = _load_ladder_json_strict(ladder_fp)
    reserved = {
        p
        for r in (old_lad.get("matches", []) + old_lad.get("archived_matches", []))
        if isinstance(r, dict)
        for p in (str(r.get("player_a", "")), str(r.get("player_b", "")))
        if p
    }
    existing_ids = {
        str(r.get("match_id", ""))
        for r, is_arch in (
            [(row, False) for row in old_lad.get("matches", [])]
            + [(row, True) for row in old_lad.get("archived_matches", [])]
        )
        if is_reusable_suite_match(
            r,
            suite_id=suite_id,
            allowed_player_fn=lambda p: is_allowed_meta_player(meta, p),
            current_player_shas=current_shas,
            is_archived_row=is_arch,
            prev_active_suite_id=old_lad.get("suite_id"),
        )
    }
    return old_lad, reserved, existing_ids


def _print_xiangqi_ladder(arm: str, ladder_payload: dict) -> None:
    if not ladder_payload.get("leaderboard"):
        return
    print(
        f"[xq_ladder:{arm}] Bradley-Terry Elo (anchor {ladder_payload['anchor_player']}=1000.0, components={ladder_payload.get('n_components')}):",
        flush=True,
    )
    for row in ladder_payload["leaderboard"]:
        d_s = f"{row['delta_vs_prev']:+.1f}" if row["delta_vs_prev"] is not None else "   N/A"
        se_v = float(row.get("elo_se", 0.0))
        se_s = f"±{se_v:4.0f}" if se_v > 0.0 else " ±0  "
        disc_s = " [disconnected]" if not row.get("connected_to_anchor", True) else ""
        print(
            f"  {row['player']:14s}: Elo {row['elo']:7.1f} ({se_s}, step {d_s:>6s}, G={row['games']}, W{row['wins']}-D{row['draws']}-L{row['losses']}){disc_s}",
            flush=True,
        )


def _eval_xiangqi_one(
    args: argparse.Namespace,
    device: torch.device,
    cache: _ModelCache,
    compile_mode: str,
    ms_int: int,
    out_path: Path,
    op50_states: list[bytes],
    op50_moves: list[list[str]],
    ops_digest: str,
    suite_id: str,
) -> int:
    t0 = perf_counter()
    save_dir = Path(args.save_dir)
    save_tag = xq_save_tag_for(args.arm, seed=args.seed, continual=bool(args.continual))
    ladder_fp = save_dir / f"ladder_{save_tag}.json"
    if paths_refer_to_same_target(out_path, ladder_fp):
        raise ValueError(f"--out-file {out_path} refuses to overwrite persisted ladder file {ladder_fp}")

    meta_fp = save_dir / f"xiangqi_{save_tag}_meta.json"
    if not meta_fp.exists():
        raise FileNotFoundError(f"Missing meta JSON: {meta_fp}")
    meta = json.loads(meta_fp.read_text(encoding="utf-8"))
    if ms_int > 0 and not is_recorded_milestone(meta, ms_int):
        raise FileNotFoundError(f"Milestone {ms_int} not recorded in metadata {meta_fp}")
    select_eval_checkpoint(save_dir, "xiangqi", save_tag, meta, str(args.pikafish_weights), milestone=ms_int)
    ms_suf = f"_e{ms_int}" if ms_int > 0 else ""
    raw_fp = save_dir / f"xiangqi_{save_tag}{ms_suf}.pt"
    swa_fp = save_dir / f"xiangqi_{save_tag}{ms_suf}_swa.pt"
    swa_cnt = resolve_milestone_swa_count(meta, ms_int)
    if not raw_fp.exists():
        raise FileNotFoundError(f"Requested checkpoint not found: {raw_fp}")
    if swa_cnt > 0 and not swa_fp.exists() and str(args.pikafish_weights) != "raw":
        raise FileNotFoundError(f"Metadata reports swa_count={swa_cnt} but SWA checkpoint is missing: {swa_fp}")

    eval_max_moves = max(0, int(args.eval_max_moves))
    eval_match_game = XiangqiGame(max_moves=eval_max_moves)
    dev_name, amp_name = runtime_hardware_info(device)

    m_raw, inf_raw, meta_cand, sha_raw = cache.get(raw_fp)
    ms_recs = meta_cand.get("milestone_records") or {}
    ms_rec = ms_recs.get(str(ms_int), {}) if isinstance(ms_recs, dict) else {}
    ms_evals = ms_rec.get("cum_evals", ms_rec.get("cum_nn_evals", ms_int if ms_int > 0 else int(meta_cand.get("cum_nn_evals", 0))))
    eval_models: dict[str, tuple] = {"cand_raw": (inf_raw, None)}
    ckpts_info: dict[str, dict] = {"cand_raw": {"ckpt": str(raw_fp), "sha256": sha_raw, "cum_nn_evals": ms_evals}}

    m_swa = None
    inf_swa = None
    sha_swa = None
    if swa_cnt > 0 and swa_fp.exists():
        m_swa, inf_swa, _, sha_swa = cache.get(swa_fp)
        eval_models["cand_swa"] = (inf_swa, None)
        ckpts_info["cand_swa"] = {
            "ckpt": str(swa_fp),
            "sha256": sha_swa,
            "distinct_from_raw": not state_dicts_equal(m_raw.state_dict(), m_swa.state_dict()),
        }

    ckpt_ms_list = _scan_milestone_ckpts(save_dir, "xiangqi", save_tag, meta_cand)
    current_shas = _collect_current_shas(save_dir, "xiangqi", save_tag, meta_cand, ckpt_ms_list)
    _, reserved_names, existing_match_ids = _load_existing_reusable_match_ids(
        ladder_fp, suite_id=suite_id, meta=meta_cand, current_shas=current_shas
    )
    id_info = resolve_eval_identities(
        save_dir,
        "xiangqi",
        save_tag,
        meta_cand,
        ms_int,
        ckpt_ms_list,
        m_raw.state_dict(),
        m_swa.state_dict() if m_swa is not None else None,
        reserved_names=reserved_names,
    )
    current_shas.setdefault(str(id_info["cand_raw_name"]), sha_raw)
    if sha_swa is not None and id_info.get("cand_swa_name"):
        current_shas.setdefault(str(id_info["cand_swa_name"]), sha_swa)

    eff_ms = int(id_info["eff_ms"])
    cand_name = str(id_info["cand_raw_name"])
    raw_prev: list[int] = list(id_info["raw_prev"])
    cand_swa_name = id_info["cand_swa_name"]
    swa_prev: list[int] = list(id_info["swa_prev"])
    all_prev = sorted(set(raw_prev) | set(swa_prev))

    target_raw_ms: list[int] = list(raw_prev[-2:]) if raw_prev else []
    if 1024000 in raw_prev and 1024000 not in target_raw_ms:
        target_raw_ms = [1024000] + target_raw_ms
    target_swa_ms: list[int] = sorted(set(([swa_prev[-1]] if swa_prev else []) + ([1024000] if 1024000 in swa_prev else [])))

    def _ensure_ms_loaded(pms: int) -> bool:
        lbl = f"e{pms}"
        if lbl in eval_models:
            return True
        pfp = save_dir / f"xiangqi_{save_tag}_e{pms}.pt"
        if pfp.exists():
            _, inf_prev, _, sha_prev = cache.get(pfp)
            eval_models[lbl] = (inf_prev, None)
            ckpts_info[lbl] = {"ckpt": str(pfp), "sha256": sha_prev}
            return True
        return False

    xq_m = max(1, int(args.xq_ladder_eval_m))
    t_lad0 = perf_counter()
    h2h_summary: dict[str, dict] = {}
    ladder_matches: list[dict] = []
    if (not bool(args.skip_ladder)) and eff_ms > 0 and (raw_prev or ("cand_swa" in eval_models and swa_prev)):
        for pms in sorted(set(target_raw_ms) | set(target_swa_ms)):
            _ensure_ms_loaded(pms)
        if "e1024000" in eval_models:
            eval_models["anchor_1m"] = eval_models["e1024000"]

        arena = Idea30Arena(
            eval_match_game,
            eval_models,
            device,
            arena_batch_size=int(args.arena_batch_size),
            log_prefix=f"[xq_fast_eval:{args.arm}]",
        )
        cands_to_play: list[tuple[str, str, list[int]]] = [("cand_raw", cand_name, target_raw_ms)]
        if "cand_swa" in eval_models and cand_swa_name is not None and target_swa_ms:
            cands_to_play.append(("cand_swa", str(cand_swa_name), target_swa_ms))
        for clbl, player_a, opp_list in cands_to_play:
            summary_row: dict[str, float | int] = {}
            for pms in opp_list:
                ref_lbl = f"e{pms}"
                if ref_lbl not in eval_models:
                    continue
                _, rec64, _ = arena.play_cached(clbl, xq_m, ref_lbl, xq_m, op50_states, opening_seed=9301, max_considered_actions=16)
                summary_row[f"vs_e{pms}_m{xq_m}"] = float(rec64["score_a"])
                summary_row[f"elo_vs_e{pms}"] = float(rec64["elo_diff"])
                if rec64.get("paired_lcb95_conservative") is not None:
                    summary_row[f"paired_lcb95_vs_e{pms}_m{xq_m}"] = float(rec64["paired_lcb95_conservative"])
                if rec64.get("paired_lcb95_normal") is not None:
                    summary_row[f"paired_lcb95_normal_vs_e{pms}_m{xq_m}"] = float(rec64["paired_lcb95_normal"])
                if pms == 1024000:
                    summary_row[f"vs_anchor_1m_m{xq_m}"] = float(rec64["score_a"])
                    summary_row["elo"] = float(rec64["elo_diff"])
                ladder_matches.append(
                    {
                        "player_a": player_a,
                        "player_b": ref_lbl,
                        "sha_a": current_shas.get(player_a),
                        "sha_b": current_shas.get(ref_lbl),
                        "budget": xq_m,
                        "ops_digest": ops_digest,
                        "suite_id": suite_id,
                        "wins_a": int(rec64["wins_a"]),
                        "draws": int(rec64["draws"]),
                        "losses_a": int(rec64["losses_a"]),
                        "score_a": float(rec64["score_a"]),
                        "elo_diff": float(rec64["elo_diff"]),
                        "paired_se": rec64.get("paired_se"),
                        "paired_lcb95": rec64.get("paired_lcb95"),
                        "paired_lcb95_normal": rec64.get("paired_lcb95_normal"),
                        "paired_lcb95_conservative": rec64.get("paired_lcb95_conservative"),
                        "wilson_lcb95": rec64.get("wilson_lcb95"),
                    }
                )
            if summary_row:
                h2h_summary[clbl] = summary_row

        for idx in range(1, len(all_prev)):
            hi_p, lo_p = all_prev[idx], all_prev[idx - 1]
            link_id = f"e{hi_p}__vs__e{lo_p}__m{xq_m}"
            if link_id not in existing_match_ids and _ensure_ms_loaded(hi_p) and _ensure_ms_loaded(lo_p):
                _, rec_link, _ = arena.play_cached(f"e{hi_p}", xq_m, f"e{lo_p}", xq_m, op50_states, opening_seed=9301, max_considered_actions=16)
                ladder_matches.append(
                    {
                        "player_a": f"e{hi_p}",
                        "player_b": f"e{lo_p}",
                        "sha_a": current_shas.get(f"e{hi_p}"),
                        "sha_b": current_shas.get(f"e{lo_p}"),
                        "budget": xq_m,
                        "ops_digest": ops_digest,
                        "suite_id": suite_id,
                        "wins_a": int(rec_link["wins_a"]),
                        "draws": int(rec_link["draws"]),
                        "losses_a": int(rec_link["losses_a"]),
                        "score_a": float(rec_link["score_a"]),
                        "elo_diff": float(rec_link["elo_diff"]),
                        "paired_se": rec_link.get("paired_se"),
                        "paired_lcb95": rec_link.get("paired_lcb95"),
                        "paired_lcb95_normal": rec_link.get("paired_lcb95_normal"),
                        "paired_lcb95_conservative": rec_link.get("paired_lcb95_conservative"),
                        "wilson_lcb95": rec_link.get("wilson_lcb95"),
                    }
                )

    ladder_payload: dict | None = None
    if ladder_matches or (ms_int > 0 and ladder_fp.exists()):
        eph_players = ({cand_name} | ({str(cand_swa_name)} if ("cand_swa" in eval_models and cand_swa_name is not None) else set())) if ms_int == 0 else None
        ladder_payload = update_milestone_ladder_file(
            ladder_fp,
            ladder_matches,
            anchor_player=(f"e{all_prev[0]}" if all_prev else None),
            anchor_elo=1000.0,
            suite_id=suite_id,
            allowed_player_fn=lambda p: is_allowed_meta_player(meta_cand, p),
            ephemeral_players=eph_players,
            current_player_shas=current_shas,
            persist=(ms_int > 0 and not bool(args.skip_ladder)),
        )
        _print_xiangqi_ladder(args.arm, ladder_payload)
    ladder_s = float(perf_counter() - t_lad0)
    eval_models.clear()
    if ms_int > 0 and swa_fp.exists() and str(args.pikafish_weights) == "raw":
        cache.drop_path(swa_fp)

    t_pf0 = perf_counter()
    pikafish_rows: list[dict] = []
    pf_bin = Path(args.pikafish_bin) if args.pikafish_bin else Path("")
    if not bool(args.skip_pikafish):
        if not args.pikafish_bin or not pf_bin.exists():
            raise FileNotFoundError(f"Missing Pikafish binary {args.pikafish_bin!r}; pass --skip-pikafish to omit")
        n_pairs = int(args.pikafish_pairs)
        if n_pairs <= 0:
            raise ValueError(f"--pikafish-pairs must be >= 1 when Pikafish eval is enabled, got {n_pairs}")
        has_swa = swa_cnt > 0 and swa_fp.exists()
        if args.pikafish_weights == "swa":
            if not has_swa:
                raise FileNotFoundError("Requested --pikafish-weights swa, but SWA weights do not exist for this milestone")
            eval_w_lbl, eval_fp = "cand_swa", swa_fp
        elif args.pikafish_weights == "raw":
            eval_w_lbl, eval_fp = "cand_raw", raw_fp
        else:
            eval_w_lbl, eval_fp = ("cand_swa", swa_fp) if has_swa else ("cand_raw", raw_fp)
        _, eval_m, _, _ = cache.get(eval_fp)

        nodes_m64 = [int(x) for x in args.pikafish_nodes_m64.split(",") if x.strip()]
        nodes_m256 = [int(x) for x in args.pikafish_nodes_m256.split(",") if x.strip()]
        if not nodes_m64 and not nodes_m256:
            raise ValueError("At least one Pikafish node budget must be specified unless --skip-pikafish is set")
        if len(op50_moves) < n_pairs:
            raise ValueError(f"Requested --pikafish-pairs={n_pairs}, but {args.eval_openings_file} only contains {len(op50_moves)} openings")
        op_moves = op50_moves[:n_pairs]
        for our_m, n_list in ((64, nodes_m64), (256, nodes_m256)):
            for p_nodes in n_list:
                t_tier0 = perf_counter()
                ag = GumbelSearchAgent(
                    eval_match_game, eval_m, device, budget_evals=int(our_m), max_considered_actions=16,
                    c_visit=50.0, c_scale=1.0, use_proof_bounds=True,
                )
                res = play_paired_pikafish_openings_batched(
                    ag,
                    op_moves,
                    binary_path=pf_bin,
                    nodes=int(p_nodes),
                    threads=1,
                    hash_mb=int(args.pikafish_hash_mb),
                    opening_seed=9400 + our_m,
                    eval_max_moves=eval_max_moves,
                    max_workers=int(args.external_workers),
                    max_batch=int(args.external_batch_size),
                )
                tier_s = float(perf_counter() - t_tier0)
                wins_eq = float(res["wins"]) + 0.5 * float(res["draws"])
                rec = {
                    "weights": eval_w_lbl,
                    "our_evals": int(our_m),
                    "pikafish_nodes": int(p_nodes),
                    "wilson_lcb95": wilson_one_sided_lcb(wins_eq, int(res["games"])),
                    "wall_seconds": tier_s,
                    **res,
                }
                pikafish_rows.append(rec)
                pl_v = rec.get("paired_lcb95_conservative")
                n_p = int(rec.get("pairs", len(rec.get("opening_scores", []))))
                pl_s = f"{pl_v * 100:5.1f}%" if (n_p >= 2 and pl_v is not None) else "  N/A "
                print(
                    f"[xq_fast_pikafish:{args.arm}] {eval_w_lbl}@M{our_m} vs Pikafish(nodes={p_nodes}): "
                    f"{rec['score'] * 100:5.1f}% (pLCB95={pl_s}, W{rec['wins']}-D{rec['draws']}-L{rec['losses']}, "
                    f"Elo {rec['elo_diff']:+.1f}, Red={rec['score_red'] * 100:5.1f}%, Black={rec['score_black'] * 100:5.1f}%, "
                    f"t={tier_s:.1f}s)",
                    flush=True,
                )
    ext_s = float(perf_counter() - t_pf0)

    if swa_fp.exists() and ms_int > 0:
        cache.drop_path(swa_fp)

    total_s = float(perf_counter() - t0)
    payload = {
        "exp": "xiangqi_scale_eval",
        "arm": args.arm,
        "milestone": int(ms_int),
        "eff_milestone": int(eff_ms),
        "device": str(device),
        "device_name": dev_name,
        "amp_dtype": amp_name,
        "compile_eval_mode": compile_mode,
        "external_workers": int(args.external_workers),
        "external_batch_size": int(args.external_batch_size),
        "ckpts": ckpts_info,
        "h2h_summary": h2h_summary,
        "ladder": ladder_payload,
        "pikafish_rows": pikafish_rows,
        "wall_breakdown_s": {"ladder": ladder_s, "external": ext_s, "total": total_s},
        "seconds": total_s,
    }
    save_json_atomic(out_path, payload)
    print(f"[xq_fast_eval] SAVED {out_path} seconds={total_s:.2f} (ladder={ladder_s:.2f}s, pikafish={ext_s:.2f}s)", flush=True)
    return 0


def _print_gomoku_ladder(arm: str, ladder_payload: dict) -> None:
    if not ladder_payload.get("leaderboard"):
        return
    anc_p = str(ladder_payload.get("anchor_player") or "")
    by_rule_ladders = ladder_payload.get("by_rule") or {}
    print(
        f"[gm15_ladder:{arm}] Multi-rule Bradley-Terry Elo (anchor {anc_p}=1000.0, components={ladder_payload.get('n_components')}):",
        flush=True,
    )
    for row in ladder_payload["leaderboard"]:
        d_s = f"{row['delta_vs_prev']:+.1f}" if row["delta_vs_prev"] is not None else "   N/A"
        se_v = float(row.get("elo_se", 0.0))
        se_s = f"±{se_v:4.0f}" if se_v > 0.0 else " ±0  "
        pn = row["player"]
        rule_s = " ".join(
            f"{rn[:2]}={by_rule_ladders[rn]['ratings'][pn]['elo']:.0f}"
            for rn in ("freestyle", "standard", "renju")
            if rn in by_rule_ladders and pn in by_rule_ladders[rn].get("ratings", {})
        )
        disc_s = " [disconnected]" if not row.get("connected_to_anchor", True) else ""
        print(
            f"  {pn:14s}: Elo {row['elo']:7.1f} ({se_s}, step {d_s:>6s}, G={row['games']}, W{row['wins']}-D{row['draws']}-L{row['losses']}) [{rule_s}]{disc_s}",
            flush=True,
        )


def _eval_gomoku_one(
    args: argparse.Namespace,
    device: torch.device,
    cache: _ModelCache,
    compile_mode: str,
    ms: int,
    out_path: Path,
) -> int:
    t0 = perf_counter()
    save_dir = Path(args.save_dir)
    save_tag = gm_save_tag_for(args.arm, seed=args.seed, continual=bool(args.continual))
    ladder_fp = save_dir / f"ladder_{save_tag}.json"
    if paths_refer_to_same_target(out_path, ladder_fp):
        raise ValueError(f"--out-file {out_path} refuses to overwrite persisted ladder file {ladder_fp}")
    meta_fp = save_dir / f"gomoku15_multirule_{save_tag}_meta.json"
    if not meta_fp.exists():
        raise FileNotFoundError(f"Metadata missing for gomoku15_multirule fast eval: {meta_fp}")
    meta = json.loads(meta_fp.read_text(encoding="utf-8"))
    eff_ms = ms if ms > 0 else int(meta.get("cum_nn_evals", 0))
    if ms > 0 and not is_recorded_milestone(meta, ms):
        raise FileNotFoundError(f"Milestone {ms} not recorded in metadata {meta_fp}")
    swa_cnt = resolve_milestone_swa_count(meta, ms)
    target_fp, eval_lbl = select_eval_checkpoint(
        save_dir, "gomoku15_multirule", save_tag, meta, str(args.rapfi_weights), milestone=ms
    )
    raw_fp = save_dir / (f"gomoku15_multirule_{save_tag}_e{ms}.pt" if ms > 0 else f"gomoku15_multirule_{save_tag}.pt")
    swa_fp = save_dir / (f"gomoku15_multirule_{save_tag}_e{ms}_swa.pt" if ms > 0 else f"gomoku15_multirule_{save_tag}_swa.pt")
    swa_ok = (swa_cnt > 0 and swa_fp.exists())
    m_eval_raw, m_eval_inf, _, sha_eval = cache.get(target_fp)
    game = GAMES["gomoku15_multirule"]
    data_dir = Path(args.data_dir)
    dev_name, amp_name = runtime_hardware_info(device)

    t_rp0 = perf_counter()
    rapfi_bin = Path(args.rapfi_bin)
    rapfi_rows: list[dict] = []
    if not bool(args.skip_rapfi):
        if not rapfi_bin.exists():
            raise FileNotFoundError(f"Missing Rapfi binary {rapfi_bin}; pass --skip-rapfi to omit")
        nodes_list = [int(x) for x in args.rapfi_nodes.split(",") if x.strip()]
        if not nodes_list:
            raise ValueError("--rapfi-nodes must specify at least one node budget unless --skip-rapfi is set")
        n_pairs = int(args.rapfi_pairs)
        if n_pairs <= 0:
            raise ValueError(f"--rapfi-pairs must be >= 1 unless --skip-rapfi is set, got {n_pairs}")
        our_m = int(args.our_eval_m)
        ag = GumbelSearchAgent(game, m_eval_inf, device, budget_evals=our_m, max_considered_actions=16, use_proof_bounds=True)
        for rule_id in (RULE_FREESTYLE, RULE_STANDARD, RULE_RENJU):
            rname = RULE_NAMES[rule_id]
            all_ops = load_rule_eval_moves(data_dir / f"gomoku15_eval_{rname}_50.json", expected_rule=rule_id)
            if len(all_ops) < n_pairs:
                raise ValueError(f"Requested --rapfi-pairs={n_pairs}, but {rname} eval suite has only {len(all_ops)} openings")
            ops = all_ops[:n_pairs]
            for r_nodes in nodes_list:
                t_tier0 = perf_counter()
                res = play_paired_rapfi_multirule_batched(
                    ag,
                    rule=rule_id,
                    openings_moves=ops,
                    binary_path=rapfi_bin,
                    max_node=int(r_nodes),
                    threads=1,
                    max_workers=int(args.external_workers),
                    max_batch=int(args.external_batch_size),
                )
                tier_s = float(perf_counter() - t_tier0)
                w_eq = float(res["wins"]) + 0.5 * float(res["draws"])
                rec = {
                    "weights": eval_lbl,
                    "rule_name": rname,
                    "our_evals": our_m,
                    "rapfi_max_node": r_nodes,
                    "wilson_lcb95": wilson_one_sided_lcb(w_eq, res["games"]),
                    "wall_seconds": tier_s,
                    **res,
                }
                rapfi_rows.append(rec)
                pl_v = rec.get("paired_lcb95_conservative")
                n_p = int(rec.get("pairs", len(rec.get("opening_scores", []))))
                pl_s = f"{pl_v * 100:5.1f}%" if (n_p >= 2 and pl_v is not None) else "  N/A "
                print(
                    f"[gm15_fast_eval:{args.arm}|{rname}] {eval_lbl}@M{our_m} vs Rapfi(n={r_nodes}): "
                    f"{rec['score'] * 100:5.1f}% (pLCB95={pl_s}, W{rec['wins']}-D{rec['draws']}-L{rec['losses']}, "
                    f"Elo {rec['elo_diff']:+.1f}, t={tier_s:.1f}s)",
                    flush=True,
                )
    ext_s = float(perf_counter() - t_rp0)

    ag_open = GumbelSearchAgent(game, m_eval_inf, device, budget_evals=8, max_considered_actions=16, use_proof_bounds=True)
    ev = GumbelOpeningEvaluator(ag_open, budget_evals=8)
    ctrl = OpeningController(game)
    rng = np.random.default_rng(2026)
    opening_probes = []
    for op_rule in (OpeningRule.SWAP2, OpeningRule.TARAGUCHI10):
        _, b_holder, mvs, oinfo = ctrl.run_opening(rule=RULE_RENJU, op_rule=op_rule, eval_p1=ev, eval_p2=ev, rng=rng)
        opening_probes.append({"moves": mvs, "black_holder": b_holder, **oinfo})

    t_lad0 = perf_counter()
    h2h_summary: dict[str, dict] = {}
    ladder_payload: dict | None = None
    eval_suite_paths = [data_dir / f"gomoku15_eval_{RULE_NAMES[r]}_50.json" for r in (RULE_FREESTYLE, RULE_STANDARD, RULE_RENJU)]
    if (not bool(args.skip_ladder)) and all(p.exists() for p in eval_suite_paths):
        ladder_states: list[bytes] = []
        rule_slices: dict[str, tuple[int, int]] = {}
        for rule_id, ep in zip((RULE_FREESTYLE, RULE_STANDARD, RULE_RENJU), eval_suite_paths):
            rname = RULE_NAMES[rule_id]
            s_idx = len(ladder_states)
            for mvs in load_rule_eval_moves(ep, expected_rule=rule_id)[:16]:
                ladder_states.append(game.state_from_moves(rule_id, mvs) if mvs else game.initial_state(rule_id))
            rule_slices[rname] = (s_idx, len(ladder_states))

        ops_digest = compute_openings_digest(ladder_states)
        ladder_m = int(args.ladder_eval_m)
        suite_id = f"m{ladder_m}_n{len(ladder_states)}_{ops_digest}"
        ckpt_ms_list = _scan_milestone_ckpts(save_dir, "gomoku15_multirule", save_tag, meta)
        current_shas = _collect_current_shas(save_dir, "gomoku15_multirule", save_tag, meta, ckpt_ms_list)

        if eval_lbl == "raw":
            cand_raw_m, cand_raw_inf, sha_raw_cand = m_eval_raw, m_eval_inf, sha_eval
        else:
            cand_raw_m, cand_raw_inf, _, sha_raw_cand = cache.get(raw_fp)
        cand_swa_m = None
        cand_swa_inf = None
        sha_swa_cand: str | None = None
        if swa_ok:
            if eval_lbl == "swa":
                cand_swa_m, cand_swa_inf, sha_swa_cand = m_eval_raw, m_eval_inf, sha_eval
            else:
                cand_swa_m, cand_swa_inf, _, sha_swa_cand = cache.get(swa_fp)

        _, reserved_names, existing_ids = _load_existing_reusable_match_ids(
            ladder_fp, suite_id=suite_id, meta=meta, current_shas=current_shas
        )
        id_info = resolve_eval_identities(
            save_dir,
            "gomoku15_multirule",
            save_tag,
            meta,
            ms,
            ckpt_ms_list,
            cand_raw_m.state_dict(),
            cand_swa_m.state_dict() if cand_swa_m is not None else None,
            reserved_names=reserved_names,
        )
        current_shas.setdefault(str(id_info["cand_raw_name"]), sha_raw_cand)
        if sha_swa_cand is not None and id_info.get("cand_swa_name"):
            current_shas.setdefault(str(id_info["cand_swa_name"]), sha_swa_cand)

        eff_ms = int(id_info["eff_ms"])
        cand_name = str(id_info["cand_raw_name"])
        raw_prev: list[int] = list(id_info["raw_prev"])
        cand_swa_name = id_info["cand_swa_name"]
        swa_prev: list[int] = list(id_info["swa_prev"])
        all_prev = sorted(set(raw_prev) | set(swa_prev))

        ladder_matches: list[dict] = []
        if eff_ms > 0 and (raw_prev or (cand_swa_inf is not None and swa_prev)):
            def _rule_breakdown(rec_m: dict) -> dict[str, dict]:
                oscores_all = [float(x) for x in rec_m.get("opening_scores_a", [])]
                owdl_all = rec_m.get("opening_wdl_a")
                out_br: dict[str, dict] = {}
                for rn, (si, ei) in rule_slices.items():
                    sub_sc = oscores_all[si:ei]
                    if not sub_sc:
                        continue
                    g_r = 2 * len(sub_sc)
                    w_eq = 2.0 * float(sum(sub_sc))
                    if not (isinstance(owdl_all, list) and len(owdl_all) >= ei):
                        raise ValueError(f"Arena record missing exact opening_wdl_a slice for rule={rn}")
                    sub_wdl = owdl_all[si:ei]
                    pst_r = paired_stats_full(sub_sc)
                    out_br[rn] = {
                        "games": int(g_r),
                        "wins_a": int(sum(int(w) for w, _, _ in sub_wdl)),
                        "draws": int(sum(int(d) for _, d, _ in sub_wdl)),
                        "losses_a": int(sum(int(l) for _, _, l in sub_wdl)),
                        "score_a": float(w_eq / g_r),
                        "paired_se": pst_r["paired_se"],
                        "paired_lcb95": pst_r["paired_lcb95"],
                        "paired_lcb95_normal": pst_r["paired_lcb95_normal"],
                        "paired_lcb95_conservative": pst_r["paired_lcb95_conservative"],
                        "wilson_lcb95": wilson_one_sided_lcb(w_eq, g_r),
                    }
                return out_br

            ladder_models: dict[str, tuple] = {"cand_raw": (cand_raw_inf, None)}
            if cand_swa_inf is not None:
                ladder_models["cand_swa"] = (cand_swa_inf, None)
            target_raw = raw_prev[-2:]
            target_swa = [swa_prev[-1]] if (cand_swa_inf is not None and swa_prev) else []

            def _ensure_gm_ms(pms: int) -> bool:
                lbl = f"e{pms}"
                if lbl in ladder_models:
                    return True
                pfp = save_dir / f"gomoku15_multirule_{save_tag}_e{pms}.pt"
                if pfp.exists():
                    _, mp_inf, _, _ = cache.get(pfp)
                    ladder_models[lbl] = (mp_inf, None)
                    return True
                return False

            for pms in sorted(set(target_raw) | set(target_swa)):
                _ensure_gm_ms(pms)

            arena = Idea30Arena(
                game,
                ladder_models,
                device,
                arena_batch_size=int(args.arena_batch_size),
                log_prefix=f"[gm15_fast_ladder:{args.arm}]",
            )
            cands_gm: list[tuple[str, str, list[int]]] = [("cand_raw", cand_name, target_raw)]
            if "cand_swa" in ladder_models and cand_swa_name is not None and target_swa:
                cands_gm.append(("cand_swa", str(cand_swa_name), target_swa))
            for clbl, player_a, opps in cands_gm:
                srow: dict[str, float] = {}
                for pms in opps:
                    ref_lbl = f"e{pms}"
                    if ref_lbl not in ladder_models:
                        continue
                    _, rec_l, _ = arena.play_cached(clbl, ladder_m, ref_lbl, ladder_m, ladder_states, opening_seed=9501, max_considered_actions=16)
                    rec_br = _rule_breakdown(rec_l)
                    srow[f"vs_e{pms}_m{ladder_m}"] = float(rec_l["score_a"])
                    srow[f"elo_vs_e{pms}"] = float(rec_l["elo_diff"])
                    if rec_l.get("paired_lcb95_conservative") is not None:
                        srow[f"paired_lcb95_vs_e{pms}"] = float(rec_l["paired_lcb95_conservative"])
                    if rec_l.get("paired_lcb95_normal") is not None:
                        srow[f"paired_lcb95_normal_vs_e{pms}"] = float(rec_l["paired_lcb95_normal"])
                    for rn, rinfo in rec_br.items():
                        srow[f"vs_e{pms}_{rn}"] = float(rinfo["score_a"])
                        if rinfo.get("paired_lcb95_conservative") is not None:
                            srow[f"paired_lcb95_vs_e{pms}_{rn}"] = float(rinfo["paired_lcb95_conservative"])
                        if rinfo.get("paired_lcb95_normal") is not None:
                            srow[f"paired_lcb95_normal_vs_e{pms}_{rn}"] = float(rinfo["paired_lcb95_normal"])
                    ladder_matches.append(
                        {
                            "player_a": player_a,
                            "player_b": ref_lbl,
                            "sha_a": current_shas.get(player_a),
                            "sha_b": current_shas.get(ref_lbl),
                            "budget": ladder_m,
                            "ops_digest": ops_digest,
                            "suite_id": suite_id,
                            "wins_a": int(rec_l["wins_a"]),
                            "draws": int(rec_l["draws"]),
                            "losses_a": int(rec_l["losses_a"]),
                            "score_a": float(rec_l["score_a"]),
                            "elo_diff": float(rec_l["elo_diff"]),
                            "paired_se": rec_l.get("paired_se"),
                            "paired_lcb95": rec_l.get("paired_lcb95"),
                            "paired_lcb95_normal": rec_l.get("paired_lcb95_normal"),
                            "paired_lcb95_conservative": rec_l.get("paired_lcb95_conservative"),
                            "wilson_lcb95": rec_l.get("wilson_lcb95"),
                            "by_rule": rec_br,
                        }
                    )
                if srow:
                    h2h_summary[clbl] = srow

            for idx in range(1, len(all_prev)):
                hi_p, lo_p = all_prev[idx], all_prev[idx - 1]
                link_id = f"e{hi_p}__vs__e{lo_p}__m{ladder_m}"
                if link_id not in existing_ids and _ensure_gm_ms(hi_p) and _ensure_gm_ms(lo_p):
                    _, rec_lk, _ = arena.play_cached(f"e{hi_p}", ladder_m, f"e{lo_p}", ladder_m, ladder_states, opening_seed=9501, max_considered_actions=16)
                    ladder_matches.append(
                        {
                            "player_a": f"e{hi_p}",
                            "player_b": f"e{lo_p}",
                            "sha_a": current_shas.get(f"e{hi_p}"),
                            "sha_b": current_shas.get(f"e{lo_p}"),
                            "budget": ladder_m,
                            "ops_digest": ops_digest,
                            "suite_id": suite_id,
                            "wins_a": int(rec_lk["wins_a"]),
                            "draws": int(rec_lk["draws"]),
                            "losses_a": int(rec_lk["losses_a"]),
                            "score_a": float(rec_lk["score_a"]),
                            "elo_diff": float(rec_lk["elo_diff"]),
                            "paired_se": rec_lk.get("paired_se"),
                            "paired_lcb95": rec_lk.get("paired_lcb95"),
                            "paired_lcb95_normal": rec_lk.get("paired_lcb95_normal"),
                            "paired_lcb95_conservative": rec_lk.get("paired_lcb95_conservative"),
                            "wilson_lcb95": rec_lk.get("wilson_lcb95"),
                            "by_rule": _rule_breakdown(rec_lk),
                        }
                    )

        if ladder_matches or (ms > 0 and ladder_fp.exists()):
            eph_players = ({cand_name} | ({str(cand_swa_name)} if (cand_swa_inf is not None and cand_swa_name is not None) else set())) if ms == 0 else None
            ladder_payload = update_milestone_ladder_file(
                ladder_fp,
                ladder_matches,
                anchor_player=(f"e{all_prev[0]}" if all_prev else None),
                anchor_elo=1000.0,
                suite_id=suite_id,
                by_rule_names=("freestyle", "standard", "renju"),
                allowed_player_fn=lambda p: is_allowed_meta_player(meta, p),
                ephemeral_players=eph_players,
                current_player_shas=current_shas,
                persist=(ms > 0),
            )
            _print_gomoku_ladder(args.arm, ladder_payload)
        if swa_ok and ms > 0:
            cache.drop_path(swa_fp)
    ladder_s = float(perf_counter() - t_lad0)

    total_s = float(perf_counter() - t0)
    payload = {
        "exp": "gomoku15_multirule_eval",
        "arm": args.arm,
        "milestone": int(ms),
        "eff_milestone": int(eff_ms),
        "device": str(device),
        "device_name": dev_name,
        "amp_dtype": amp_name,
        "compile_eval_mode": compile_mode,
        "external_workers": int(args.external_workers),
        "external_batch_size": int(args.external_batch_size),
        "weights": eval_lbl,
        "h2h_summary": h2h_summary,
        "ladder": ladder_payload,
        "rapfi_rows": rapfi_rows,
        "opening_probes": opening_probes,
        "wall_breakdown_s": {"ladder": ladder_s, "external": ext_s, "total": total_s},
        "seconds": total_s,
    }
    save_json_atomic(out_path, payload)
    print(f"[gm15_fast_eval] SAVED {out_path} seconds={total_s:.2f} (ladder={ladder_s:.2f}s, rapfi={ext_s:.2f}s)", flush=True)
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--game", choices=["xiangqi", "gomoku15_multirule"], required=True)
    ap.add_argument("--arm", required=True)
    ap.add_argument("--save-dir", required=True)
    ap.add_argument("--seed", type=int, default=17)
    ap.add_argument("--continual", action="store_true")
    ap.add_argument("--milestone", type=int, default=0)
    ap.add_argument("--milestones", default="")
    ap.add_argument("--compile-eval", choices=["auto", "off", "default", "reduce-overhead"], default="auto")
    ap.add_argument("--arena-batch-size", type=int, default=64)
    ap.add_argument("--external-batch-size", type=int, default=64)
    ap.add_argument("--external-workers", type=int, default=16)
    ap.add_argument("--data-dir", default=str(REPO / "data"))
    ap.add_argument("--eval-openings-file", default=str(REPO / "data" / "xiangqi_balanced_eval_50.json"))
    ap.add_argument("--skip-ladder", action="store_true")
    ap.add_argument("--out-file", default="")
    ap.add_argument("--pikafish-bin", default=_default_pikafish_bin())
    ap.add_argument("--pikafish-nodes-m64", default="100,500,2000")
    ap.add_argument("--pikafish-nodes-m256", default="100,500,2000,10000")
    ap.add_argument("--pikafish-pairs", type=int, default=15)
    ap.add_argument("--pikafish-weights", choices=["auto", "raw", "swa"], default="raw")
    ap.add_argument("--pikafish-hash-mb", type=int, default=16)
    ap.add_argument("--xq-ladder-eval-m", type=int, default=64)
    ap.add_argument("--eval-max-moves", type=int, default=0)
    ap.add_argument("--skip-pikafish", action="store_true")
    ap.add_argument("--our-eval-m", type=int, default=64)
    ap.add_argument("--ladder-eval-m", type=int, default=32)
    ap.add_argument("--rapfi-bin", default=_default_rapfi_bin())
    ap.add_argument("--rapfi-nodes", default="64,256,1024")
    ap.add_argument("--rapfi-pairs", type=int, default=20)
    ap.add_argument("--rapfi-weights", choices=["auto", "raw", "swa"], default="raw")
    ap.add_argument("--skip-rapfi", action="store_true")
    ap.add_argument("--device", default="cuda:0")
    args = ap.parse_args(argv)

    if args.milestones.strip():
        ms_list = [int(x.strip()) for x in args.milestones.split(",") if x.strip()]
        if not ms_list:
            raise ValueError(f"--milestones={args.milestones!r} did not specify any milestone numbers")
    else:
        ms_list = [int(args.milestone)]
    if any(m < 0 for m in ms_list):
        raise ValueError(f"Milestones must be >= 0, got {ms_list}")
    if args.out_file and len(ms_list) != 1:
        raise ValueError("--out-file can only be specified when evaluating a single milestone")

    valid_arms = XQ_SPECS if args.game == "xiangqi" else GM_SPECS
    if args.arm not in valid_arms:
        raise ValueError(f"Unknown --arm {args.arm!r} for game={args.game}; expected one of {sorted(valid_arms)}")

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu") if args.device == "auto" else torch.device(args.device)
    compile_mode = _resolve_compile_mode(args.compile_eval, dev)
    save_dir = Path(args.save_dir)

    if args.game == "xiangqi":
        save_tag = xq_save_tag_for(args.arm, seed=args.seed, continual=bool(args.continual))
        meta_fp = save_dir / f"xiangqi_{save_tag}_meta.json"
        op50_states, op50_moves = load_xq_eval_openings(Path(args.eval_openings_file))
        ops_digest = compute_openings_digest(op50_states)
        xq_ladder_m = max(1, int(args.xq_ladder_eval_m))
        suite_id = f"m{xq_ladder_m}_n{len(op50_states)}_{ops_digest}"
        cache = _ModelCache(meta_fp, dev, compile_mode)
        for ms_int in ms_list:
            out_path = Path(args.out_file) if args.out_file else (save_dir / f"eval_{save_tag}_m{ms_int}.json")
            _eval_xiangqi_one(args, dev, cache, compile_mode, ms_int, out_path, op50_states, op50_moves, ops_digest, suite_id)
        return 0

    save_tag = gm_save_tag_for(args.arm, seed=args.seed, continual=bool(args.continual))
    meta_fp = save_dir / f"gomoku15_multirule_{save_tag}_meta.json"
    cache = _ModelCache(meta_fp, dev, compile_mode)
    for ms_int in ms_list:
        out_path = Path(args.out_file) if args.out_file else (save_dir / f"eval_{save_tag}_m{ms_int}.json")
        _eval_gomoku_one(args, dev, cache, compile_mode, ms_int, out_path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
