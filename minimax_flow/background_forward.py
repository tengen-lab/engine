"""Process-isolated CPU forward worker for background exempt-shard spot checks.

PyTorch's ``torch.compile`` / ``torch._dynamo`` (FakeTensor tracing + autocast) and
``torch.cuda.graph`` capture share process-global C++ locks (notably ``cached_casts_mutex``
against the Python GIL). Running ``torch.autocast`` in a background thread of the training
process causes an AB-BA deadlock during cold compilation.

This module isolates the background CPU spot-check forward pass into a dedicated child Python
process (``CUDA_VISIBLE_DEVICES=""``) communicating over length-prefixed unbuffered pipes.
The training process's prefetch thread executes zero PyTorch operations and shares no GIL,
RNG state, OpenMP pool, or CUDA context with the background model.
"""

from __future__ import annotations

import os
import pickle
import selectors
import struct
import subprocess
import sys
import threading
import weakref
from pathlib import Path
from typing import Any

from minimax_flow.shard_verification import PrefetchCancelled

_HEADER = struct.Struct("<I")
_REPO_ROOT = Path(__file__).resolve().parents[1]
_CPU_THREADS = "2"


def _write_frame(fd: int, payload: Any) -> None:
    data = pickle.dumps(payload, protocol=pickle.HIGHEST_PROTOCOL)
    view = memoryview(_HEADER.pack(len(data)) + data)
    written = 0
    while written < len(view):
        n = os.write(fd, view[written:])
        if n <= 0:
            raise EOFError("background forward pipe closed during write")
        written += n


def _read_exact(
    fd: int,
    size: int,
    cancel_event: threading.Event | None = None,
) -> bytes:
    buf = bytearray()
    selector = None
    if cancel_event is not None and os.name == "posix":
        selector = selectors.DefaultSelector()
        selector.register(fd, selectors.EVENT_READ)
    try:
        while len(buf) < size:
            if cancel_event is not None:
                if cancel_event.is_set():
                    raise PrefetchCancelled()
                if selector is not None and not selector.select(0.05):
                    continue
            chunk = os.read(fd, size - len(buf))
            if not chunk:
                raise EOFError("background forward worker exited unexpectedly")
            buf.extend(chunk)
        return bytes(buf)
    finally:
        if selector is not None:
            selector.close()


def _read_frame(
    fd: int,
    cancel_event: threading.Event | None = None,
) -> Any:
    header = _read_exact(fd, _HEADER.size, cancel_event=cancel_event)
    (length,) = _HEADER.unpack(header)
    body = _read_exact(fd, length, cancel_event=cancel_event)
    return pickle.loads(body)


def _terminate_proc(proc: subprocess.Popen[bytes] | None) -> None:
    if proc is None:
        return
    # Closing stdin signals EOF to the worker without risking a blocking write on a full pipe.
    try:
        if proc.stdin is not None and not proc.stdin.closed:
            try:
                proc.stdin.close()
            except OSError:
                pass
    finally:
        if proc.stdout is not None and not proc.stdout.closed:
            try:
                proc.stdout.close()
            except OSError:
                pass
    if proc.poll() is None:
        try:
            proc.wait(timeout=2.0)
        except subprocess.TimeoutExpired:
            proc.terminate()
            try:
                proc.wait(timeout=2.0)
            except subprocess.TimeoutExpired:
                proc.kill()
                try:
                    proc.wait(timeout=2.0)
                except subprocess.TimeoutExpired:
                    pass


class _RemoteVerificationModel:
    """Thin proxy returned by ``BackgroundNet.holding`` for ``shard_verification.forward``."""

    def __init__(self, net: "BackgroundNet") -> None:
        self._net = net

    def forward_verification_batch(
        self,
        tok_np,
        legal_np,
        precision: str,
        *,
        iters: int | None,
        measure_delta: bool,
        value_bins: int,
        cancel_event: threading.Event | None = None,
    ):
        return self._net.forward_batch(
            tok_np,
            legal_np,
            precision,
            iters=iters,
            measure_delta=measure_delta,
            value_bins=value_bins,
            cancel_event=cancel_event,
        )


class BackgroundNet:
    """A process-isolated CPU network owned by at most one background check thread at a time."""

    def __init__(self, key: tuple[Any, ...], game_name: str, cfg: Any) -> None:
        self.key = key
        self.game_name = game_name
        self.cfg = cfg
        self.digest: str | None = None
        self.load_count = 0
        self._proc: subprocess.Popen[bytes] | None = None
        self._finalizer: weakref.finalize | None = None

    @staticmethod
    def key_of(game: Any, cfg: Any) -> tuple[Any, ...]:
        return (game.name, cfg.arch, cfg.d_model, cfg.depth, cfg.value_bins)

    def _ensure_proc(self) -> subprocess.Popen[bytes]:
        if self._proc is not None and self._proc.poll() is None:
            return self._proc
        self.close()
        env = dict(os.environ)
        env["CUDA_VISIBLE_DEVICES"] = ""
        env["OMP_NUM_THREADS"] = _CPU_THREADS
        env["MKL_NUM_THREADS"] = _CPU_THREADS
        env["OPENBLAS_NUM_THREADS"] = _CPU_THREADS
        existing_pp = env.get("PYTHONPATH", "")
        root = str(_REPO_ROOT)
        if root not in existing_pp.split(os.pathsep):
            env["PYTHONPATH"] = f"{root}{os.pathsep}{existing_pp}" if existing_pp else root
        proc = subprocess.Popen(
            [sys.executable, "-u", "-m", "minimax_flow.background_forward"],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=None,
            bufsize=0,
            env=env,
        )
        self._proc = proc
        self.digest = None
        self._finalizer = weakref.finalize(self, _terminate_proc, proc)
        return proc

    def _rpc(self, request: tuple[Any, ...], cancel_event: threading.Event | None = None) -> Any:
        if cancel_event is not None and cancel_event.is_set():
            raise PrefetchCancelled()
        proc = self._ensure_proc()
        assert proc.stdin is not None and proc.stdout is not None
        try:
            _write_frame(proc.stdin.fileno(), request)
            reply = _read_frame(proc.stdout.fileno(), cancel_event=cancel_event)
        except PrefetchCancelled:
            self.close()
            raise
        except Exception:
            self.close()
            raise
        status = reply[0]
        if status == "ok":
            return reply[1]
        _, exc_name, exc_msg = reply
        raise RuntimeError(f"background forward worker {exc_name}: {exc_msg}")

    def holding(
        self,
        path: Path,
        digest: str,
        *,
        cancel_event: threading.Event | None = None,
    ) -> _RemoteVerificationModel:
        """Ensure the child process holds ``digest`` loaded from ``path`` and return a forward proxy."""
        if cancel_event is not None and cancel_event.is_set():
            raise PrefetchCancelled()
        alive = self._proc is not None and self._proc.poll() is None
        if not alive or self.digest != digest:
            self.digest = None
            loaded = self._rpc(
                ("load", self.game_name, self.cfg, str(path), digest),
                cancel_event=cancel_event,
            )
            self.digest = digest
            if loaded:
                self.load_count += 1
        return _RemoteVerificationModel(self)

    def forward_batch(
        self,
        tok_np,
        legal_np,
        precision: str,
        *,
        iters: int | None,
        measure_delta: bool,
        value_bins: int,
        cancel_event: threading.Event | None = None,
    ):
        return self._rpc(
            ("forward", tok_np, legal_np, precision, iters, measure_delta, value_bins),
            cancel_event=cancel_event,
        )

    def close(self) -> None:
        proc, self._proc = self._proc, None
        self.digest = None
        if self._finalizer is not None:
            self._finalizer.detach()
            self._finalizer = None
        _terminate_proc(proc)


def _worker_main() -> None:
    # Keep stdout strictly reserved for binary protocol frames; redirect any stray prints to stderr.
    proto_in_fd = sys.stdin.fileno()
    proto_out_fd = os.dup(sys.stdout.fileno())
    os.dup2(sys.stderr.fileno(), sys.stdout.fileno())
    sys.stdout = sys.stderr

    import torch
    from minimax_flow.actor_weights import load_actor_weights
    from minimax_flow.games import GAMES
    from minimax_flow.pb_bvw import _build_gumbel_model_and_eval
    from minimax_flow.shard_verification import forward_arrays

    torch.set_num_threads(int(_CPU_THREADS))
    cpu = torch.device("cpu")
    model = None
    model_key: tuple[Any, ...] | None = None
    loaded_digest: str | None = None

    try:
        while True:
            try:
                req = _read_frame(proto_in_fd)
            except EOFError:
                break
            op = req[0]
            if op == "close":
                break
            try:
                if op == "load":
                    _, game_name, cfg, path_str, digest = req
                    key = (game_name, cfg.arch, cfg.d_model, cfg.depth, cfg.value_bins)
                    if model is None or model_key != key:
                        model = _build_gumbel_model_and_eval(GAMES[game_name], cfg, cpu)[0].eval()
                        model_key = key
                        loaded_digest = None
                    if loaded_digest != digest:
                        loaded_digest = None
                        model.load_state_dict(load_actor_weights(Path(path_str)), strict=True, assign=False)
                        loaded_digest = digest
                        _write_frame(proto_out_fd, ("ok", True))
                    else:
                        _write_frame(proto_out_fd, ("ok", False))
                elif op == "forward":
                    if model is None:
                        raise RuntimeError("forward requested before weights were loaded")
                    _, tok_np, legal_np, precision, iters, measure_delta, value_bins = req
                    out = forward_arrays(
                        model,
                        tok_np,
                        legal_np,
                        precision,
                        iters=iters,
                        fixed_batch=False,
                        measure_delta=measure_delta,
                        value_bins=value_bins,
                    )
                    _write_frame(proto_out_fd, ("ok", out))
                else:
                    raise ValueError(f"unknown op {op!r}")
            except Exception as exc:
                _write_frame(proto_out_fd, ("err", type(exc).__name__, str(exc)))
    finally:
        try:
            os.close(proto_out_fd)
        except OSError:
            pass


if __name__ == "__main__":
    _worker_main()
