"""Play ladder games with Hub checkpoints using wave-level GPU batching, CUDA graphs, and sparse eval caching."""
from __future__ import annotations

import logging
import subprocess
import threading
import time
from collections import Counter, OrderedDict, deque
from collections.abc import Callable, Iterator
from concurrent.futures import Future
from contextlib import contextmanager, nullcontext
from copy import deepcopy
from dataclasses import dataclass
from pathlib import Path
from weakref import ref

import numpy as np
import torch

from minimax_flow.actor_weights import load_actor_weights
from minimax_flow.model import BoardTransformer
from minimax_flow.pb_bvw import GumbelSearchAgent, _build_gumbel_model_and_eval, select_amp_dtype
from minimax_flow.symmetry import BoardSymmetry, maybe_game_symmetry
from minimax_flow.xiangqi import XiangqiGame

_SHUFFLE_BLOCK = 65536  # crates/tengen-worker/src/artifacts.rs
_MAX_CACHED_MOVES = 100_000
_MAX_CACHED_EVALS = 200_000
_MOVE_TIMEOUT = 300.0
_ILLEGAL_LOG_PI = -1e9
_MAX_AFFINITY_STREAK = 4
_LOW_PREC_TRUNK_LINEARS = frozenset({
    "qkv", "proj", "w13", "w2", "v_proj", "out_gate", "o_proj", "down_proj", "up_proj", "pw",
})
_LOG = logging.getLogger(__name__)


def _decompress_zstd(path: Path) -> bytes:
    """Decompress a `.zst` checkpoint using Python stdlib/zstandard when available, else the `zstd` CLI."""
    try:
        from compression import zstd as stdlib_zstd  # type: ignore[import-not-found]

        return stdlib_zstd.decompress(path.read_bytes())
    except ImportError:
        pass
    try:
        import zstandard  # type: ignore[import-not-found]

        with path.open("rb") as f:
            return zstandard.ZstdDecompressor().stream_reader(f, read_across_frames=True).read()
    except ImportError:
        pass
    try:
        return subprocess.run(["zstd", "-dqc", str(path)], capture_output=True, check=True).stdout
    except FileNotFoundError as err:
        raise RuntimeError("Cannot decompress .pt.zst checkpoint: install `zstd` CLI or Python `zstandard`") from err


def read_hub_weights(path: Path) -> bytes:
    """Undo the Hub's zstd and byte-shuffle encoding of an actor network."""
    raw = np.frombuffer(_decompress_zstd(path), np.uint8)
    out = []
    for start in range(0, len(raw), _SHUFFLE_BLOCK):
        block = raw[start : start + _SHUFFLE_BLOCK]
        index = np.arange(len(block))
        out.append(block[index // 2 + (index % 2) * ((len(block) + 1) // 2)])
    return np.concatenate(out).tobytes()


def load_checkpoint_model(
    path: Path,
    *,
    arm: str,
    seed: int,
    device: torch.device,
    upload_guard: Callable[[], object] | None = None,
) -> torch.nn.Module:
    """Build and load one Hub Xiangqi actor checkpoint on CPU, then upload to `device` under `upload_guard`."""
    from scripts.run_hub_task import resolve_run_setup

    cpu = torch.device("cpu")
    run = {"game": "xiangqi", "arm": arm, "seed": seed, "samples_per_round": 65536, "reuse": 4}
    setup = resolve_run_setup(run, {}, cpu)
    setup.cfg.compile_eval = setup.cfg.compile_train = False
    model = _build_gumbel_model_and_eval(setup.game, setup.cfg, cpu)[0]
    weights = load_actor_weights(read_hub_weights(path))
    model.load_state_dict({k: v.float() if v.is_floating_point() else v for k, v in weights.items()}, strict=True)
    model.requires_grad_(False).eval()
    if device.type == "cpu":
        return model
    guard = upload_guard() if upload_guard is not None else nullcontext()
    with guard:
        return model.to(device)


def validate_checkpoint(path: Path, *, arm: str, seed: int) -> None:
    """Verify a downloaded checkpoint blob loads cleanly without touching the GPU."""
    load_checkpoint_model(path, arm=arm, seed=seed, device=torch.device("cpu"))


def resolve_inference_dtype(device: torch.device, precision: str = "auto") -> torch.dtype | None:
    """Resolve inference low-precision dtype (`None` means strict FP32).

    `auto` selects BF16 on Ampere+ (SM >= 8.0), FP16 on Volta/Turing (SM == 7.x),
    and FP32 on Pascal (SM < 7.0, where FP16 has 1/64 throughput) or CPU.
    """
    mode = str(precision).lower()
    if mode == "auto":
        return select_amp_dtype(device)[0]
    if mode == "fp32":
        return None
    if mode == "fp16":
        if device.type != "cuda":
            raise ValueError("fp16 inference requires a CUDA device")
        return torch.float16
    if mode == "bf16":
        if device.type == "cuda" and torch.cuda.get_device_capability(device) < (8, 0):
            raise ValueError("native bf16 inference requires CUDA SM >= 8.0")
        return torch.bfloat16
    raise ValueError(f"Unsupported inference precision {precision!r}; expected auto, fp32, fp16, or bf16")


def default_nn_threads(device: torch.device) -> int:
    """Use 2 overlapped CUDA streams on TensorCore GPUs (SM >= 7.0), and 1 on Pascal / CPU."""
    if device.type == "cuda" and torch.cuda.is_available() and torch.cuda.get_device_capability(device) >= (7, 0):
        return 2
    return 1


def canonicalize_symmetry_batch(
    tokens_u8: np.ndarray,
    legal_bool: np.ndarray,
    symmetry: BoardSymmetry | None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray | None]:
    """Map each position to its lexicographically smallest board symmetry canonical form."""
    if (
        symmetry is None
        or symmetry.n_elems <= 1
        or tokens_u8.shape[1] != symmetry.n_cells
        or legal_bool.shape[1] != symmetry.n_actions
    ):
        return tokens_u8, legal_bool, None
    n_rows = len(tokens_u8)
    canon_tokens = np.empty_like(tokens_u8)
    canon_legal = np.empty_like(legal_bool)
    group_ids = np.zeros(n_rows, dtype=np.int64)
    cell_gather = symmetry.cell_gather
    act_gather = symmetry.act_gather
    n_elems = symmetry.n_elems
    for i in range(n_rows):
        row_tok = tokens_u8[i]
        best_g = 0
        best_tok = row_tok
        best_key = row_tok.tobytes()
        for g in range(1, n_elems):
            cand_tok = row_tok[cell_gather[g]]
            cand_key = cand_tok.tobytes()
            if cand_key < best_key:
                best_g = g
                best_tok = cand_tok
                best_key = cand_key
        group_ids[i] = best_g
        canon_tokens[i] = best_tok
        canon_legal[i] = legal_bool[i] if best_g == 0 else legal_bool[i, act_gather[best_g]]
    return canon_tokens, canon_legal, group_ids


def uncanonicalize_log_pi(
    canon_log_pi: np.ndarray,
    group_ids: np.ndarray | None,
    symmetry: BoardSymmetry | None,
) -> np.ndarray:
    """Map canonical-orientation `log_pi` back to each input position's original orientation."""
    if group_ids is None or symmetry is None or not np.any(group_ids):
        return canon_log_pi
    out = canon_log_pi.copy()
    act_forward = symmetry.act_forward
    for i, g in enumerate(group_ids):
        if g:
            out[i] = canon_log_pi[i, act_forward[g]]
    return out


def _precast_trunk_weights(model: torch.nn.Module, dtype: torch.dtype | None) -> int:
    """Cast heavy trunk linear weights to `dtype` once so CUDA graph replays skip per-wave weight casts."""
    if dtype not in (torch.float16, torch.bfloat16):
        return 0
    converted = 0
    for name, module in model.named_modules():
        if not isinstance(module, torch.nn.Linear):
            continue
        leaf = name.rsplit(".", 1)[-1]
        if name.startswith("outer_blocks.") and leaf in _LOW_PREC_TRUNK_LINEARS:
            module.weight.data = module.weight.data.to(dtype=dtype)
            if module.bias is not None:
                module.bias.data = module.bias.data.to(dtype=dtype)
            converted += 1
    return converted


def _eval_model_lean(
    model: torch.nn.Module,
    tokens: torch.Tensor,
    legal: torch.Tensor,
    *,
    tau: float,
    n_iters: int | None = None,
) -> dict[str, torch.Tensor]:
    """Evaluate only `log_pi` and `v`, skipping training-only heads when supported."""
    if isinstance(model, BoardTransformer) and model.is_v2_arch and model.cond_mode != "manual_8bucket":
        h, _ = model.forward_v2_trunk(tokens, return_interface=False, n_iters=n_iters, use_outer_compile=False)
        out = model.forward_train_heads(
            h, legal, tau=tau, policy_only=False, need_field_logits=False, need_work=False, need_aux=False,
        )
        return {"log_pi": out["log_pi"], "v": out["v"]}
    kwargs: dict[str, object] = {"tau": tau}
    if n_iters is not None:
        kwargs["n_iters"] = int(n_iters)
    out = model(tokens, legal, **kwargs)
    return {"log_pi": out["log_pi"], "v": out["v"]}


_TF32_LOCK = threading.Lock()
_TF32_REFS = {False: 0, True: 0}
_TF32_SAVED: tuple[bool, bool] | None = None


@contextmanager
def _scoped_tf32(device: torch.device, *, allow_tf32: bool) -> Iterator[None]:
    """Thread-safe refcounted TF32 scope; strict FP32 (`allow_tf32=False`) always takes precedence."""
    global _TF32_SAVED
    if device.type != "cuda" or not torch.cuda.is_available() or torch.cuda.get_device_capability(device) < (8, 0):
        yield
        return
    flag = bool(allow_tf32)
    with _TF32_LOCK:
        if _TF32_REFS[False] == 0 and _TF32_REFS[True] == 0:
            _TF32_SAVED = (torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32)
        _TF32_REFS[flag] += 1
        effective = _TF32_REFS[False] == 0 and _TF32_REFS[True] > 0
        torch.backends.cuda.matmul.allow_tf32 = effective
        torch.backends.cudnn.allow_tf32 = effective
    try:
        yield
    finally:
        with _TF32_LOCK:
            _TF32_REFS[flag] -= 1
            if _TF32_REFS[False] == 0 and _TF32_REFS[True] == 0:
                if _TF32_SAVED is not None:
                    torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32 = _TF32_SAVED
                    _TF32_SAVED = None
            else:
                effective = _TF32_REFS[False] == 0 and _TF32_REFS[True] > 0
                torch.backends.cuda.matmul.allow_tf32 = effective
                torch.backends.cudnn.allow_tf32 = effective


class _CaptureGate:
    """Read-write gate allowing concurrent graph replays while serializing graph captures and GPU weight uploads."""

    def __init__(self) -> None:
        self._cond = threading.Condition()
        self._readers = 0
        self._writers_waiting = 0
        self._writer_active = False

    @contextmanager
    def shared(self) -> Iterator[None]:
        with self._cond:
            while self._writer_active or self._writers_waiting > 0:
                self._cond.wait()
            self._readers += 1
        try:
            yield
        finally:
            with self._cond:
                self._readers -= 1
                if self._readers == 0:
                    self._cond.notify_all()

    @contextmanager
    def exclusive(self) -> Iterator[None]:
        with self._cond:
            self._writers_waiting += 1
            try:
                while self._writer_active or self._readers > 0:
                    self._cond.wait()
                self._writer_active = True
            finally:
                self._writers_waiting -= 1
        try:
            yield
        finally:
            with self._cond:
                self._writer_active = False
                self._cond.notify_all()


class SparseEvalCache:
    """Thread-safe LRU cache storing sparse legal-action `(log_pi, v)` by exact canonical board tokens.

    Xiangqi NN inputs depend only on the canonical 90-cell board and side-to-move (no move history),
    so caching NN outputs preserves full repetition/perpetual-check history inside each search tree
    while eliminating redundant GPU evaluations on transpositions and shared openings.
    """

    def __init__(self, max_entries: int = _MAX_CACHED_EVALS) -> None:
        self.max_entries = max(0, int(max_entries))
        self._entries: OrderedDict[tuple[bytes, float, int | None], tuple[np.ndarray, np.ndarray, float]] = OrderedDict()
        self._lock = threading.Lock()
        self.hits = 0
        self.misses = 0

    def __len__(self) -> int:
        with self._lock:
            return len(self._entries)

    def lookup_batch(
        self,
        tokens_u8: np.ndarray,
        legal_bool: np.ndarray,
        *,
        tau: float,
        n_iters: int | None,
        count_stats: bool = True,
    ) -> tuple[np.ndarray, np.ndarray, list[int], list[tuple[bytes, float, int | None]]]:
        n_rows, n_acts = legal_bool.shape
        log_pi_out = np.full((n_rows, n_acts), _ILLEGAL_LOG_PI, dtype=np.float32)
        v_out = np.empty(n_rows, dtype=np.float32)
        miss_indices: list[int] = []
        miss_keys: list[tuple[bytes, float, int | None]] = []
        tau_f = float(tau)
        n_it = None if n_iters is None else int(n_iters)
        if self.max_entries <= 0:
            for i in range(n_rows):
                miss_indices.append(i)
                miss_keys.append((tokens_u8[i].tobytes(), tau_f, n_it))
            if count_stats:
                with self._lock:
                    self.misses += n_rows
            return log_pi_out, v_out, miss_indices, miss_keys

        with self._lock:
            for i in range(n_rows):
                key = (tokens_u8[i].tobytes(), tau_f, n_it)
                cached = self._entries.get(key)
                if cached is not None:
                    idx, vals, v_val = cached
                    legal_row = legal_bool[i]
                    if len(idx) == int(legal_row.sum()) and (len(idx) == 0 or bool(legal_row[idx].all())):
                        self._entries.move_to_end(key)
                        if len(idx):
                            log_pi_out[i, idx] = vals
                        v_out[i] = v_val
                        if count_stats:
                            self.hits += 1
                        continue
                miss_indices.append(i)
                miss_keys.append(key)
                if count_stats:
                    self.misses += 1
        return log_pi_out, v_out, miss_indices, miss_keys

    def store_batch(
        self,
        keys: list[tuple[bytes, float, int | None]],
        legal_bool: np.ndarray,
        log_pi_f32: np.ndarray,
        v_f32: np.ndarray,
    ) -> None:
        if self.max_entries <= 0 or not keys:
            return
        packed: list[tuple[tuple[bytes, float, int | None], tuple[np.ndarray, np.ndarray, float]]] = []
        for i, key in enumerate(keys):
            idx = np.flatnonzero(legal_bool[i]).astype(np.uint16, copy=False)
            vals = np.ascontiguousarray(log_pi_f32[i, idx], dtype=np.float32)
            packed.append((key, (idx, vals, float(v_f32[i]))))
        with self._lock:
            for key, entry in packed:
                self._entries[key] = entry
                self._entries.move_to_end(key)
                while len(self._entries) > self.max_entries:
                    self._entries.popitem(last=False)


def _model_layout_signature(model: torch.nn.Module) -> tuple:
    return (
        type(model),
        getattr(model, "arch", None),
        getattr(model, "agg_mode", None),
        getattr(model, "geom_mode", None),
        getattr(model, "cond_mode", None),
        getattr(model, "value_bins", None),
        tuple((p.shape, p.dtype) for p in model.parameters()),
        tuple((b.shape, b.dtype) for b in model.buffers()),
    )


class _CudaGraphRunner:
    """Fixed-bucket CUDA graph runner supporting SM >= 6.0, shared graph memory pool, and low-precision precasting."""

    buckets = (1, 2, 4, 8, 12, 16, 24, 32, 48, 64, 96, 128)

    def __init__(
        self,
        device: torch.device,
        *,
        enabled: bool = True,
        min_capability: tuple[int, int] = (6, 0),
        precision: str = "auto",
        gate: _CaptureGate | None = None,
    ) -> None:
        self.device = device
        self.precision = str(precision).lower()
        self.enabled = (
            enabled
            and device.type == "cuda"
            and torch.cuda.is_available()
            and torch.cuda.get_device_capability(device) >= min_capability
        )
        self.amp_dtype = resolve_inference_dtype(device, self.precision)
        self._allow_tf32 = self.amp_dtype is not None
        self._gate = gate or _CaptureGate()
        self._graphs: dict[tuple[int, float, int | None], tuple] = {}
        self._graph_pool = None
        self._model: torch.nn.Module | None = None
        self._src_layout: tuple | None = None
        self._loaded = None
        self._stream: torch.cuda.Stream | None = None
        self._host_tokens: torch.Tensor | None = None
        self._host_legal: torch.Tensor | None = None

    def _ensure_stream(self) -> torch.cuda.Stream:
        if self._stream is None:
            self._stream = torch.cuda.Stream(device=self.device)
        return self._stream

    def _load(self, source: torch.nn.Module) -> None:
        if self._loaded is not None and source is self._loaded():
            return
        src = (*source.parameters(), *source.buffers())
        layout = tuple((t.shape, t.dtype, t.device) for t in src)
        if self._model is None:
            self._model = deepcopy(source).requires_grad_(False).eval()
            if hasattr(self._model, "_compiled_train_outer"):
                self._model._compiled_train_outer = None
            _precast_trunk_weights(self._model, self.amp_dtype)
            self._src_layout = layout
        else:
            if layout != self._src_layout:
                raise ValueError("checkpoints do not share a network layout")
            dst = (*self._model.parameters(), *self._model.buffers())
            same_dst, same_src = [], []
            for d, s in zip(dst, src):
                if d.dtype == s.dtype:
                    same_dst.append(d)
                    same_src.append(s)
                else:
                    d.copy_(s)
            if same_dst:
                torch._foreach_copy_(same_dst, same_src)
        self._loaded = ref(source)

    def _ensure_host_staging(self, n_cells: int, n_acts: int) -> tuple[torch.Tensor, torch.Tensor]:
        max_b = self.buckets[-1]
        if self._host_tokens is None or self._host_tokens.shape != (max_b, n_cells):
            self._host_tokens = torch.empty((max_b, n_cells), dtype=torch.int64, pin_memory=True)
        if self._host_legal is None or self._host_legal.shape != (max_b, n_acts):
            self._host_legal = torch.empty((max_b, n_acts), dtype=torch.bool, pin_memory=True)
        return self._host_tokens, self._host_legal

    def _stage_inputs(
        self,
        tokens_u8: np.ndarray,
        legal_bool: np.ndarray,
        static_tokens: torch.Tensor,
        static_legal: torch.Tensor,
    ) -> None:
        rows, n_cells = tokens_u8.shape
        n_acts = legal_bool.shape[1]
        host_tokens, host_legal = self._ensure_host_staging(n_cells, n_acts)
        host_tokens[:rows].copy_(torch.from_numpy(tokens_u8), non_blocking=False)
        host_legal[:rows].copy_(torch.from_numpy(legal_bool), non_blocking=False)
        static_tokens[:rows].copy_(host_tokens[:rows], non_blocking=True)
        static_legal[:rows].copy_(host_legal[:rows], non_blocking=True)

    def _capture(
        self,
        source: torch.nn.Module,
        tokens_u8: np.ndarray,
        legal_bool: np.ndarray,
        bucket: int,
        *,
        tau: float,
        n_iters: int | None,
    ) -> tuple:
        stream = self._ensure_stream()
        amp = self.amp_dtype in (torch.float16, torch.bfloat16)
        amp_ctx = (
            torch.amp.autocast("cuda", enabled=True, dtype=self.amp_dtype, cache_enabled=False)
            if amp
            else nullcontext()
        )
        with self._gate.exclusive(), _scoped_tf32(self.device, allow_tf32=self._allow_tf32):
            self._load(source)
            assert self._model is not None
            if self._graph_pool is None:
                self._graph_pool = torch.cuda.graph_pool_handle()
            first_tok = torch.as_tensor(tokens_u8[:1], dtype=torch.int64, device=self.device)
            first_leg = torch.as_tensor(legal_bool[:1], dtype=torch.bool, device=self.device)
            static_tokens = first_tok.expand(bucket, -1).clone()
            static_legal = first_leg.expand(bucket, -1).clone()
            current = torch.cuda.current_stream(self.device)
            stream.wait_stream(current)
            graph = torch.cuda.CUDAGraph()
            with amp_ctx:
                with torch.cuda.stream(stream):
                    for _ in range(3):
                        _eval_model_lean(self._model, static_tokens, static_legal, tau=tau, n_iters=n_iters)
                stream.synchronize()
                with torch.cuda.stream(stream), torch.cuda.graph(
                    graph,
                    pool=self._graph_pool,
                    stream=stream,
                    capture_error_mode="thread_local",
                ):
                    out = _eval_model_lean(self._model, static_tokens, static_legal, tau=tau, n_iters=n_iters)
            return graph, static_tokens, static_legal, out["log_pi"], out["v"]

    def _replay(
        self,
        source: torch.nn.Module,
        tokens_u8: np.ndarray,
        legal_bool: np.ndarray,
        *,
        tau: float,
        n_iters: int | None,
    ) -> tuple[np.ndarray, np.ndarray]:
        rows = len(tokens_u8)
        bucket = next(b for b in self.buckets if b >= rows)
        key = (bucket, float(tau), None if n_iters is None else int(n_iters))
        if key not in self._graphs:
            self._graphs[key] = self._capture(source, tokens_u8, legal_bool, bucket, tau=tau, n_iters=n_iters)
        graph, static_tokens, static_legal, log_pi, value = self._graphs[key]
        stream = self._ensure_stream()
        with self._gate.shared(), torch.cuda.stream(stream):
            self._load(source)
            self._stage_inputs(tokens_u8, legal_bool, static_tokens, static_legal)
            graph.replay()
            lp_cpu = log_pi[:rows].float().cpu()
            v_cpu = value[:rows].float().cpu()
        return (
            np.ascontiguousarray(lp_cpu.numpy(), dtype=np.float32),
            np.ascontiguousarray(v_cpu.numpy(), dtype=np.float32),
        )

    def _eager(
        self,
        source: torch.nn.Module,
        tokens_u8: np.ndarray,
        legal_bool: np.ndarray,
        *,
        tau: float,
        n_iters: int | None,
    ) -> tuple[np.ndarray, np.ndarray]:
        tok_cpu = torch.from_numpy(tokens_u8.astype(np.int64, copy=False))
        msk_cpu = torch.from_numpy(np.ascontiguousarray(legal_bool, dtype=bool))
        amp = self.device.type == "cuda" and self.amp_dtype in (torch.float16, torch.bfloat16)
        amp_ctx = torch.amp.autocast(device_type=self.device.type, dtype=self.amp_dtype) if amp else nullcontext()
        with self._gate.shared(), _scoped_tf32(self.device, allow_tf32=self._allow_tf32):
            stream_ctx = torch.cuda.stream(self._ensure_stream()) if self.device.type == "cuda" else nullcontext()
            with stream_ctx, amp_ctx:
                tok_t = tok_cpu.to(self.device)
                msk_t = msk_cpu.to(self.device)
                out = _eval_model_lean(source, tok_t, msk_t, tau=tau, n_iters=n_iters)
                lp_cpu = out["log_pi"].float().cpu()
                v_cpu = out["v"].float().cpu()
        return (
            np.ascontiguousarray(lp_cpu.numpy(), dtype=np.float32),
            np.ascontiguousarray(v_cpu.numpy(), dtype=np.float32),
        )

    def clear(self) -> None:
        with self._gate.exclusive():
            self._graphs.clear()
            self._graph_pool = None
            self._model = None
            self._src_layout = None
            self._loaded = None
            self._stream = None
            self._host_tokens = None
            self._host_legal = None
            if self.device.type == "cuda" and torch.cuda.is_available():
                torch.cuda.empty_cache()

    @torch.no_grad()
    def forward_numpy(
        self,
        source: torch.nn.Module,
        tokens_u8: np.ndarray,
        legal_bool: np.ndarray,
        *,
        tau: float,
        n_iters: int | None = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        if self.enabled and isinstance(source, BoardTransformer) and source.arch == "u_dw_ray":
            try:
                limit = self.buckets[-1]
                with torch.cuda.device(self.device):
                    if len(tokens_u8) <= limit:
                        return self._replay(source, tokens_u8, legal_bool, tau=tau, n_iters=n_iters)
                    lp_parts, v_parts = [], []
                    for start in range(0, len(tokens_u8), limit):
                        lp_p, v_p = self._replay(
                            source,
                            tokens_u8[start : start + limit],
                            legal_bool[start : start + limit],
                            tau=tau,
                            n_iters=n_iters,
                        )
                        lp_parts.append(lp_p)
                        v_parts.append(v_p)
                    return np.concatenate(lp_parts, axis=0), np.concatenate(v_parts, axis=0)
            except Exception as exc:
                _LOG.warning("Public ladder CUDA graphs disabled, falling back to eager: %r", exc)
                self.enabled = False
                self.clear()
        return self._eager(source, tokens_u8, legal_bool, tau=tau, n_iters=n_iters)


@dataclass
class _WaveRequest:
    ckpt_id: str
    model: torch.nn.Module
    cache: SparseEvalCache
    tokens_u8: np.ndarray
    legal_bool: np.ndarray
    tau: float
    n_iters: int | None
    future: Future


class GpuBatchExecutor:
    """Multi-stream GPU executor dynamically merging search waves across games and budgets.

    With `num_workers >= 2` (default 2 on TensorCore GPUs, 1 on Pascal/CPU), each worker owns its own
    CUDA stream, pinned host staging buffers, and CUDA graph pool so CPU cache lookup, deduplication,
    and host copies overlap with GPU execution on the other stream.
    """

    def __init__(
        self,
        device: torch.device,
        *,
        max_batch: int = 128,
        batch_wait_s: float = 0.001,
        use_cuda_graphs: bool = True,
        precision: str = "auto",
        num_workers: int | None = None,
    ) -> None:
        self.device = device
        self.max_batch = max(1, int(max_batch))
        self.batch_wait_s = max(0.0, float(batch_wait_s))
        self.use_cuda_graphs = bool(use_cuda_graphs)
        self.precision = str(precision).lower()
        resolve_inference_dtype(device, self.precision)
        self.num_workers = max(1, int(default_nn_threads(device) if num_workers is None else num_workers))
        self._gate = _CaptureGate()
        self._cond = threading.Condition()
        self._queue: deque[_WaveRequest] = deque()
        self._active_searches: Counter[str] = Counter()
        self._closed = False
        self._stats_lock = threading.Lock()
        self.batches_executed = 0
        self.gpu_rows_executed = 0
        self.dedup_saved = 0
        self._threads = [
            threading.Thread(target=self._run, args=(idx,), name=f"ladder-gpu-batcher-{idx}", daemon=True)
            for idx in range(self.num_workers)
        ]
        for thread in self._threads:
            thread.start()

    @contextmanager
    def gpu_upload_guard(self) -> Iterator[None]:
        """Serialize model `.to(device)` uploads against active CUDA graph captures."""
        with self._gate.exclusive():
            yield

    @contextmanager
    def active_search(self, ckpt_id: str) -> Iterator[None]:
        with self._cond:
            self._active_searches[ckpt_id] += 1
        try:
            yield
        finally:
            with self._cond:
                self._active_searches[ckpt_id] = max(0, self._active_searches[ckpt_id] - 1)
                self._cond.notify_all()

    def submit_wave(
        self,
        ckpt_id: str,
        model: torch.nn.Module,
        cache: SparseEvalCache,
        tokens_u8: np.ndarray,
        legal_bool: np.ndarray,
        *,
        tau: float,
        n_iters: int | None,
        timeout: float = _MOVE_TIMEOUT,
    ) -> tuple[np.ndarray, np.ndarray]:
        if timeout <= 0:
            raise TimeoutError("Move search deadline exceeded")
        future: Future = Future()
        req = _WaveRequest(
            ckpt_id=ckpt_id,
            model=model,
            cache=cache,
            tokens_u8=tokens_u8,
            legal_bool=legal_bool,
            tau=float(tau),
            n_iters=None if n_iters is None else int(n_iters),
            future=future,
        )
        with self._cond:
            if self._closed:
                raise RuntimeError("GpuBatchExecutor is closed")
            self._queue.append(req)
            self._cond.notify_all()
        return future.result(timeout=timeout)

    def _pick_group_seed(self, preferred_ckpt_id: str | None, affinity_streak: int) -> _WaveRequest:
        if preferred_ckpt_id is not None and affinity_streak < _MAX_AFFINITY_STREAK:
            for req in self._queue:
                if req.ckpt_id == preferred_ckpt_id:
                    return req
        return self._queue[0]

    def _pop_batch(self, preferred_ckpt_id: str | None, affinity_streak: int) -> list[_WaveRequest]:
        with self._cond:
            while True:
                while not self._queue and not self._closed:
                    self._cond.wait()
                if not self._queue:
                    return []
                seed = self._pick_group_seed(preferred_ckpt_id, affinity_streak)
                group = (seed.ckpt_id, seed.tau, seed.n_iters)
                deadline = time.monotonic() + self.batch_wait_s
                while not self._closed:
                    matching = [r for r in self._queue if (r.ckpt_id, r.tau, r.n_iters) == group]
                    if not matching:
                        if not self._queue:
                            break  # Another worker drained the queue; loop back and wait unless closed.
                        seed = self._pick_group_seed(preferred_ckpt_id, affinity_streak)
                        group = (seed.ckpt_id, seed.tau, seed.n_iters)
                        matching = [r for r in self._queue if (r.ckpt_id, r.tau, r.n_iters) == group]
                    rows = sum(len(r.tokens_u8) for r in matching)
                    expected = max(1, self._active_searches[group[0]])
                    if rows >= self.max_batch or len(matching) >= expected:
                        break
                    remaining = deadline - time.monotonic()
                    if remaining <= 0:
                        break
                    self._cond.wait(timeout=remaining)

                if not self._queue:
                    if self._closed:
                        return []
                    continue

                batch: list[_WaveRequest] = []
                kept: deque[_WaveRequest] = deque()
                total_rows = 0
                while self._queue:
                    req = self._queue.popleft()
                    if (req.ckpt_id, req.tau, req.n_iters) == group and (not batch or total_rows + len(req.tokens_u8) <= self.max_batch):
                        batch.append(req)
                        total_rows += len(req.tokens_u8)
                    else:
                        kept.append(req)
                self._queue = kept
                if batch:
                    return batch

    def _execute_batch(self, batch: list[_WaveRequest], runners: dict[tuple, _CudaGraphRunner]) -> None:
        first = batch[0]
        tokens_all = np.concatenate([r.tokens_u8 for r in batch], axis=0)
        legal_all = np.concatenate([r.legal_bool for r in batch], axis=0)
        log_pi_all, v_all, miss_idx, miss_keys = first.cache.lookup_batch(
            tokens_all, legal_all, tau=first.tau, n_iters=first.n_iters, count_stats=False,
        )
        if miss_idx:
            # Deduplicate identical positions across concurrent games within the same wave.
            uniq_pos: dict[tuple[bytes, float, int | None], int] = {}
            uniq_rows: list[int] = []
            uniq_keys: list[tuple[bytes, float, int | None]] = []
            miss_to_uniq: list[int] = []
            for row_i, key in zip(miss_idx, miss_keys):
                slot = uniq_pos.get(key)
                if slot is None:
                    slot = len(uniq_rows)
                    uniq_pos[key] = slot
                    uniq_rows.append(row_i)
                    uniq_keys.append(key)
                miss_to_uniq.append(slot)
            uniq_tok = np.ascontiguousarray(tokens_all[uniq_rows], dtype=np.uint8)
            uniq_leg = np.ascontiguousarray(legal_all[uniq_rows], dtype=bool)
            sig = _model_layout_signature(first.model)
            runner = runners.get(sig)
            if runner is None:
                runner = _CudaGraphRunner(
                    self.device, enabled=self.use_cuda_graphs, precision=self.precision, gate=self._gate,
                )
                runners[sig] = runner
            uniq_lp, uniq_v = runner.forward_numpy(
                first.model, uniq_tok, uniq_leg, tau=first.tau, n_iters=first.n_iters,
            )
            with self._stats_lock:
                self.batches_executed += 1
                self.gpu_rows_executed += len(uniq_rows)
                self.dedup_saved += len(miss_idx) - len(uniq_rows)
            first.cache.store_batch(uniq_keys, uniq_leg, uniq_lp, uniq_v)
            for row_i, slot in zip(miss_idx, miss_to_uniq):
                log_pi_all[row_i] = uniq_lp[slot]
                v_all[row_i] = uniq_v[slot]

        offset = 0
        for req in batch:
            n = len(req.tokens_u8)
            if not req.future.done():
                req.future.set_result((log_pi_all[offset : offset + n].copy(), v_all[offset : offset + n].copy()))
            offset += n

    def _run(self, _worker_idx: int) -> None:
        runners: dict[tuple, _CudaGraphRunner] = {}
        last_ckpt: str | None = None
        affinity_streak = 0
        try:
            while True:
                batch = self._pop_batch(last_ckpt, affinity_streak)
                if not batch:
                    break
                ckpt_id = batch[0].ckpt_id
                affinity_streak = affinity_streak + 1 if ckpt_id == last_ckpt else 1
                last_ckpt = ckpt_id
                try:
                    self._execute_batch(batch, runners)
                except Exception as error:
                    self._fail_batch(batch, error)
                finally:
                    # Release strong references to evicted checkpoints/caches immediately before blocking again.
                    batch = None
        finally:
            for runner in runners.values():
                runner.clear()
            runners.clear()

    @staticmethod
    def _fail_batch(batch: list[_WaveRequest], error: Exception) -> None:
        for req in batch:
            if not req.future.done():
                req.future.set_exception(error)

    def close(self) -> None:
        with self._cond:
            self._closed = True
            self._cond.notify_all()
        for thread in self._threads:
            if thread.is_alive():
                thread.join(timeout=10.0)


class _WaveModelProxy:
    """Model adapter passed to `GumbelSearchAgent` routing each search wave through cache and `GpuBatchExecutor`."""

    def __init__(
        self,
        ckpt_id: str,
        model: torch.nn.Module,
        cache: SparseEvalCache,
        executor: GpuBatchExecutor,
        *,
        symmetry: BoardSymmetry | None = None,
        deadline: float | None = None,
    ) -> None:
        self._ckpt_id = ckpt_id
        self._model = model
        self._cache = cache
        self._executor = executor
        self._symmetry = symmetry
        self._deadline = deadline

    @property
    def training(self) -> bool:
        return False

    def eval(self) -> _WaveModelProxy:
        return self

    def train(self, mode: bool = True) -> _WaveModelProxy:
        return self

    def __getattr__(self, name: str):
        if name in ("adaptive_loop_root_iters", "adaptive_loop_leaf_iters"):
            return getattr(self._model, name, None)
        raise AttributeError(name)

    def __call__(self, tokens: torch.Tensor, legal: torch.Tensor, **kwargs) -> dict[str, torch.Tensor]:
        tau = float(kwargs.get("tau", 1.0))
        n_iters = kwargs.get("n_iters")
        tokens_u8 = np.ascontiguousarray(tokens.detach().cpu().numpy(), dtype=np.uint8)
        legal_bool = np.ascontiguousarray(legal.detach().cpu().numpy(), dtype=bool)
        canon_tok, canon_leg, group_ids = canonicalize_symmetry_batch(tokens_u8, legal_bool, self._symmetry)
        log_pi, v, miss_idx, _ = self._cache.lookup_batch(canon_tok, canon_leg, tau=tau, n_iters=n_iters)
        if miss_idx:
            timeout = _MOVE_TIMEOUT if self._deadline is None else (self._deadline - time.monotonic())
            miss_lp, miss_v = self._executor.submit_wave(
                self._ckpt_id,
                self._model,
                self._cache,
                np.ascontiguousarray(canon_tok[miss_idx], dtype=np.uint8),
                np.ascontiguousarray(canon_leg[miss_idx], dtype=bool),
                tau=tau,
                n_iters=n_iters,
                timeout=timeout,
            )
            log_pi[miss_idx] = miss_lp
            v[miss_idx] = miss_v
        log_pi = uncanonicalize_log_pi(log_pi, group_ids, self._symmetry)
        return {"log_pi": torch.from_numpy(log_pi), "v": torch.from_numpy(v)}


class NetworkServer:
    """One checkpoint serving any search budget (`evals`) concurrently via wave-level batching."""

    def __init__(
        self,
        path: Path,
        *,
        arm: str,
        seed: int,
        evals: int = 64,
        device: torch.device,
        max_batch: int = 128,
        executor: GpuBatchExecutor | None = None,
        cache_size: int = _MAX_CACHED_EVALS,
        use_cuda_graphs: bool = True,
        symmetry_cache: bool = False,
        precision: str = "auto",
        num_workers: int | None = None,
        ckpt_id: str | None = None,
        model: torch.nn.Module | None = None,
    ) -> None:
        self.game = XiangqiGame(max_moves=0)
        self.default_evals = int(evals)
        self.device = device
        self._owns_executor = executor is None
        self._executor = executor or GpuBatchExecutor(
            device,
            max_batch=max_batch,
            use_cuda_graphs=use_cuda_graphs,
            precision=precision,
            num_workers=num_workers,
        )
        try:
            self.model = (
                model
                if model is not None
                else load_checkpoint_model(
                    path, arm=arm, seed=seed, device=device, upload_guard=self._executor.gpu_upload_guard,
                )
            )
        except BaseException:
            if self._owns_executor:
                self._executor.close()
            raise
        self.eval_cache = SparseEvalCache(max_entries=cache_size)
        self.symmetry = maybe_game_symmetry(self.game) if symmetry_cache else None
        self._ckpt_id = ckpt_id or f"{path}:{id(self)}"
        self._move_caches: dict[int, OrderedDict[bytes, int]] = {}
        self._move_lock = threading.Lock()
        self._proxy = _WaveModelProxy(self._ckpt_id, self.model, self.eval_cache, self._executor, symmetry=self.symmetry)

    def _get_cached_move(self, budget: int, state: bytes) -> int | None:
        with self._move_lock:
            cache = self._move_caches.get(budget)
            if cache is None:
                return None
            action = cache.get(state)
            if action is not None:
                cache.move_to_end(state)
            return action

    def _put_cached_move(self, budget: int, state: bytes, action: int) -> None:
        with self._move_lock:
            cache = self._move_caches.setdefault(budget, OrderedDict())
            cache[state] = action
            cache.move_to_end(state)
            while len(cache) > _MAX_CACHED_MOVES:
                cache.popitem(last=False)

    def select(self, state: bytes, *, evals: int | None = None) -> int:
        budget = self.default_evals if evals is None else int(evals)
        cached = self._get_cached_move(budget, state)
        if cached is not None:
            return cached
        acts = self.game.legal_actions(state)
        if len(acts) == 1:
            action = int(acts[0])
            self._put_cached_move(budget, state, action)
            return action
        proxy = _WaveModelProxy(
            self._ckpt_id,
            self.model,
            self.eval_cache,
            self._executor,
            symmetry=self.symmetry,
            deadline=time.monotonic() + _MOVE_TIMEOUT,
        )
        agent = GumbelSearchAgent(
            self.game,
            proxy,
            torch.device("cpu"),
            budget_evals=budget,
            max_considered_actions=16,
            use_proof_bounds=True,
        )
        with self._executor.active_search(self._ckpt_id):
            action = int(agent.select_actions_batch([state], max_batch=1, synchronize=False)[0])
        self._put_cached_move(budget, state, action)
        return action

    def close(self) -> None:
        if self._owns_executor:
            self._executor.close()


class NetworkPool:
    """Loads checkpoints on demand, shares one loaded model across search budgets, and evicts only idle ones."""

    def __init__(
        self,
        load: Callable[[str], NetworkServer],
        limit: int = 4,
        *,
        key_of: Callable[[str], str] | None = None,
        evals_of: Callable[[str], int | None] | None = None,
    ) -> None:
        self._load = load
        self._limit = limit
        self._key_of = key_of or (lambda name: name)
        self._evals_of = evals_of or (lambda _name: None)
        self._lock = threading.Lock()
        self._servers: OrderedDict[str, NetworkServer] = OrderedDict()
        self._users: Counter[str] = Counter()

    @contextmanager
    def player(self, name: str) -> Iterator[NetworkPlayer]:
        key = self._key_of(name)
        evals = self._evals_of(name)
        with self._lock:
            if key not in self._servers:
                for old in [n for n in self._servers if not self._users[n]][: max(0, len(self._servers) - self._limit + 1)]:
                    self._servers.pop(old).close()
                self._servers[key] = self._load(key)
            self._servers.move_to_end(key)
            self._users[key] += 1
        try:
            yield NetworkPlayer(self._servers[key], evals=evals)
        finally:
            with self._lock:
                self._users[key] -= 1

    def close(self) -> None:
        with self._lock:
            servers = list(self._servers.values())
            self._servers.clear()
        for server in servers:
            server.close()


class NetworkPlayer:
    """Same interface as `EnginePlayer`, backed by a shared `NetworkServer`."""

    def __init__(self, server: NetworkServer, *, evals: int | None = None) -> None:
        self.server = server
        self.evals = evals

    def new_game(self) -> None:
        self.state, self.played = self.server.game.initial_state(), 0

    def best_move(self, moves: list[str]) -> str:
        game = self.server.game
        for move in moves[self.played :]:
            self.state = game.step(self.state, game.uci_to_action(self.state, move))
        self.played = len(moves)
        action = self.server.select(self.state) if self.evals is None else self.server.select(self.state, evals=self.evals)
        return game.action_to_uci(self.state, action)
