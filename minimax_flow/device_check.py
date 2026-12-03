"""Compare a reservoir of actual self-play/evaluation root predictions with independent CPU inference."""

from contextlib import contextmanager
from contextvars import ContextVar
from time import perf_counter

import numpy as np
import torch

_rounding = {}
_current = ContextVar("root_diagnostics", default=None)


class DeviceCheckFailed(ValueError):
    pass


@contextmanager
def sample_roots():
    samples = []
    token = _current.set([np.random.default_rng(), samples, 0])
    try:
        yield samples
    finally:
        _current.reset(token)


def observe(game, states, out, tau, precision):
    ctx = _current.get()
    if ctx is None:
        return
    rng, samples, seen = ctx
    for i, st in enumerate(states):
        seen += 1
        position = int(rng.integers(seen)) if seen > 4 else seen - 1
        if position < 4:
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


def check_device(samples, model, cfg):
    start = perf_counter()
    threads = torch.get_num_threads()
    try:
        if threads > 4:
            torch.set_num_threads(4)
        _check_cpu(samples, model, cfg)
    finally:
        if threads > 4:
            torch.set_num_threads(threads)
    return perf_counter() - start


@torch.no_grad()
def _check_cpu(samples, model, cfg):
    model.eval()
    groups = {}
    for sample in samples:
        groups.setdefault((sample[2], sample[3]), []).append(sample)
    for (tau, precision), group in groups.items():
        tok = torch.from_numpy(np.stack([row[0] for row in group]))
        masks = np.stack([row[1] for row in group])
        mask = torch.from_numpy(masks)
        kw = dict(tau=tau)
        if cfg.adaptive_loop_root_iters is not None:
            kw["n_iters"] = cfg.adaptive_loop_root_iters
        reference = model(tok, mask, **kw)
        cache_key = (repr(cfg), tok.shape[1], mask.shape[1], tau, precision)
        if precision in (torch.float16, torch.bfloat16) and cache_key not in _rounding:
            with torch.autocast("cpu", dtype=precision):
                low = model(tok, mask, **kw)
            delta = max(
                (reference["log_pi"][mask].float() - low["log_pi"][mask].float())
                .abs()
                .max()
                .item(),
                (reference["v"].float() - low["v"].float()).abs().max().item(),
            )
            if not np.isfinite(delta):
                raise DeviceCheckFailed(
                    "device_self_check_failed non-finite CPU calibration"
                )
            _rounding[cache_key] = delta
        delta = _rounding.get(cache_key, 0.0)
        tol = tolerance(delta, cfg, precision)
        for i, (_, _, _, _, lp, v) in enumerate(group):
            differences = (
                (
                    "log_pi",
                    np.max(abs(reference["log_pi"][i].float().numpy()[masks[i]] - lp)),
                ),
                ("v", abs(reference["v"][i].item() - v)),
            )
            for field, diff in differences:
                if not np.isfinite(diff) or diff > tol:
                    raise DeviceCheckFailed(
                        f"device_self_check_failed {field} difference={diff:.8g}, measured={delta:.8g}, tolerance={tol:.8g}"
                    )
