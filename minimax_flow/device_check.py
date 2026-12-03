"""Compare a reservoir of actual self-play/evaluation root predictions with independent CPU inference."""

from contextlib import contextmanager
from contextvars import ContextVar
import hashlib
import json
import logging
import os
from pathlib import Path
import tempfile
import time
from time import perf_counter

import numpy as np
import torch

_rule = json.loads((Path(__file__).resolve().parents[1] / "data/device_check.json").read_text())
_current = ContextVar("root_diagnostics", default=None)


class DeviceCheckFailed(ValueError):
    def __init__(self, reason, rows, cfg):
        super().__init__(reason)
        self.rows = rows
        self.network = dict(
            d_model=cfg.d_model, depth=cfg.depth, value_bins=cfg.value_bins
        )

    def save(self, logs, task, weights):
        logs = Path(logs)
        logs.mkdir(parents=True, exist_ok=True)
        with Path(weights).open("rb") as stream:
            raw_digest = hashlib.file_digest(stream, "sha256").hexdigest()
        meta = dict(
            lease_id=task.get("lease_id"),
            run_id=task["run"]["id"],
            round=task.get("model_round", task.get("milestone")),
            kind=task["kind"],
            game=task["run"].get("game"),
            arm=task["run"].get("arm"),
            network=self.network,
            model_raw_sha256=raw_digest,
            model_artifact_sha256=task.get("model_digest"),
            reason=str(self),
            samples=[],
        )
        arrays = {}
        for i, (info, values) in enumerate(self.rows):
            meta["samples"].append(info)
            arrays.update({f"{i}_{name}": value for name, value in values.items()})
        arrays["metadata"] = np.frombuffer(
            json.dumps(meta, allow_nan=False).encode(), np.uint8
        )
        with tempfile.NamedTemporaryFile(
            dir=logs, prefix=".device-check-", delete=False
        ) as f:
            tmp = Path(f.name)
        try:
            with tmp.open("wb") as stream:
                np.savez_compressed(stream, **arrays)
            if tmp.stat().st_size > 512 * 1024:
                raise ValueError("device check record exceeds 512 KiB")
            dst = logs / f"device-check-{time.time_ns()}-{tmp.name[-8:]}.npz"
            os.replace(tmp, dst)
            for old in sorted(logs.glob("device-check-*.npz"))[:-5]:
                old.unlink(missing_ok=True)
            return dst
        finally:
            tmp.unlink(missing_ok=True)


@contextmanager
def sample_roots(*, inference_counts=None):
    samples = []
    token = _current.set([np.random.default_rng(), samples, 0, inference_counts])
    try:
        yield samples
    finally:
        _current.reset(token)


def count_inference(n):
    ctx = _current.get()
    if ctx is not None and ctx[3] is not None:
        ctx[3][0] += int(n)
        ctx[3][1] += 1


def observe(game, states, out, tau, precision):
    ctx = _current.get()
    if ctx is None:
        return
    rng, samples, seen, _ = ctx
    for i, st in enumerate(states):
        seen += 1
        position = int(rng.integers(seen)) if seen > _rule["sample_count"] else seen - 1
        if position < _rule["sample_count"]:
            mask = game.legal_mask(st)
            lp = out["log_pi"][i].detach().float().cpu().numpy()[mask]
            row = (
                game.encode_tokens(st),
                mask,
                tau,
                precision,
                lp,
                out["v"][i].detach().item(),
            )
            if position == len(samples):
                samples.append(row)
            else:
                samples[position] = row
    ctx[2] = seen


def tolerance(delta, cfg, precision=None):
    # Forward differences can occur at both endpoints; gamma_n covers a float32
    # dot product of the widest layer followed by residual additions across depth.
    eps = np.finfo(np.float32).eps
    n = max(cfg.d_model * 4, cfg.depth) + cfg.depth
    # Two devices on opposite sides of a rounding midpoint can select adjacent values.
    # For a signed network value in [-1, 1] their spacing is at most eps(dtype)/2.
    spacing = (
        torch.finfo(precision).eps / 2
        if precision in (torch.float16, torch.bfloat16)
        else 0.0
    )
    return max(2 * delta, spacing) + n * eps / (1 - n * eps)


def check_device(samples, model, cfg, *, measure=None):
    start = perf_counter()
    threads = torch.get_num_threads()
    try:
        if threads > 4:
            torch.set_num_threads(4)
        _check_cpu(samples, model, cfg, measure)
    finally:
        if threads > 4:
            torch.set_num_threads(threads)
    return perf_counter() - start


@torch.no_grad()
def _check_cpu(samples, model, cfg, measure=None):
    model.eval()
    groups = {}
    for sample in samples:
        groups.setdefault((sample[2], sample[3] or torch.float32), []).append(sample)
    rows = []
    measured = {}
    for (tau, precision), group in groups.items():
        tok = torch.from_numpy(np.stack([row[0] for row in group]))
        masks = np.stack([row[1] for row in group])
        mask = torch.from_numpy(masks)
        kw = dict(tau=tau)
        if cfg.adaptive_loop_root_iters is not None:
            kw["n_iters"] = cfg.adaptive_loop_root_iters
        reference = model(tok, mask, **kw)
        low = reference
        if precision in (torch.float16, torch.bfloat16):
            with torch.autocast("cpu", dtype=precision):
                low = model(tok, mask, **kw)
        differences = [
            (reference["log_pi"][mask].float() - low["log_pi"][mask].float())
            .abs()
            .max()
            .item(),
            (reference["v"].float() - low["v"].float()).abs().max().item(),
        ]
        if cfg.value_bins == 3:
            high_draw = torch.softmax(reference["v_logits"].float(), -1)[:, 1]
            low_draw = torch.softmax(low["v_logits"].float(), -1)[:, 1]
            differences.append((high_draw - low_draw).abs().max().item())
        delta = float(np.max(differences))
        measured[precision] = float(np.maximum(measured.get(precision, 0.0), delta))
        for i, (_, _, _, _, lp, v) in enumerate(group):
            high_lp = reference["log_pi"][i].float().numpy()[masks[i]]
            high_v = reference["v"][i].item()
            rows.append(
                (
                    dict(
                        tau=float(tau),
                        precision=str(precision or torch.float32).removeprefix(
                            "torch."
                        ),
                    ),
                    dict(
                        tokens=tok[i].numpy(),
                        legal=np.flatnonzero(masks[i]),
                        gpu_log_pi=lp,
                        gpu_value=v,
                        cpu_log_pi=high_lp,
                        cpu_value=high_v,
                        cpu_low_log_pi=low["log_pi"][i].float().numpy()[masks[i]],
                        cpu_low_value=low["v"][i].item(),
                        **(
                            {
                                "cpu_draw": high_draw[i].item(),
                                "cpu_low_draw": low_draw[i].item(),
                            }
                            if cfg.value_bins == 3
                            else {}
                        ),
                    ),
                )
            )
    failures = []
    nonfinite = False
    for info, values in rows:
        precision = getattr(torch, info["precision"])
        delta = measured[precision]
        tol = tolerance(delta, cfg, precision)
        info.update(
            measured=delta if np.isfinite(delta) else None,
            tolerance=float(tol) if np.isfinite(tol) else None,
        )
        row_failures = []
        for field, diff in (
            ("log_pi", np.max(abs(values["cpu_log_pi"] - values["gpu_log_pi"]))),
            ("v", abs(values["cpu_value"] - values["gpu_value"])),
        ):
            if not np.isfinite(diff) or not np.isfinite(tol) or diff > tol:
                nonfinite |= not np.isfinite(diff) or not np.isfinite(tol)
                row_failures.append(
                    f"device_self_check_failed {field} difference={diff:.8g}, measured={delta:.8g}, tolerance={tol:.8g}"
                )
        if row_failures:
            failures.append(row_failures[0])
    if measure is not None:
        measure(self_check_outliers=len(failures))
    if nonfinite or len(failures) >= _rule["outliers_to_fail"]:
        raise DeviceCheckFailed(failures[0], rows, cfg)
    if failures:
        detail = failures[0].removeprefix("device_self_check_failed ")
        logging.getLogger(__name__).warning("One device check root exceeded tolerance: %s", detail)
