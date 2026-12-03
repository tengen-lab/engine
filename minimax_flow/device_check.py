"""Compare a reservoir of actual self-play/evaluation root predictions with independent CPU inference."""

from contextlib import contextmanager
from contextvars import ContextVar
from time import perf_counter

import numpy as np
import torch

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
            row = (game.encode_tokens(st), mask, tau, precision, lp, out["v"][i].detach().item())
            if position == len(samples):
                samples.append(row)
            else:
                samples[position] = row
    ctx[2] = seen


def tolerance(delta, cfg):
    # Forward differences can occur at both endpoints; gamma_n covers a float32
    # dot product of the widest layer followed by residual additions across depth.
    eps = np.finfo(np.float32).eps
    n = max(cfg.d_model * 4, cfg.depth) + cfg.depth
    return 2 * delta + n * eps / (1 - n * eps)


@torch.no_grad()
def check_device(samples, model, cfg):
    start = perf_counter()
    model.eval()
    for tok, mask, tau, precision, log_pi, value in samples:
        inputs = torch.from_numpy(tok)[None], torch.from_numpy(mask)[None]
        kw = dict(tau=tau)
        if cfg.adaptive_loop_root_iters is not None:
            kw["n_iters"] = cfg.adaptive_loop_root_iters
        reference = model(*inputs, **kw)
        with torch.autocast(
            "cpu", enabled=precision in (torch.float16, torch.bfloat16), dtype=precision or torch.bfloat16
        ):
            low = model(*inputs, **kw)
        for key, actual in (("log_pi", log_pi), ("v", value)):
            ref = reference[key][0].float().numpy()
            calibrated = low[key][0].float().numpy()
            if key == "log_pi":
                ref, calibrated = ref[mask], calibrated[mask]
            delta = float(np.max(np.abs(ref - calibrated)))
            diff = float(np.max(np.abs(ref - actual)))
            tol = tolerance(delta, cfg)
            if not np.isfinite(diff) or not np.isfinite(tol) or diff > tol:
                raise DeviceCheckFailed(
                    f"device_self_check_failed {key} difference={diff:.8g}, measured={delta:.8g}, tolerance={tol:.8g}"
                )
    return perf_counter() - start
