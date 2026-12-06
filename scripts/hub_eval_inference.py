"""Task-local CUDA graph inference for the internal Xiangqi ladder."""

from copy import deepcopy
import logging
from weakref import ref

import torch

from minimax_flow.model import BoardTransformer
from minimax_flow.pb_bvw import CompiledEvalWrapper


class LadderInference:
    # Historical batches are at most 16 early in the 160-game ladder. Most
    # larger batches are the current checkpoint's turns across all opponents.
    buckets = (1, 2, 4, 8, 12, 16, 24, 32, 48, 64, 96, 128)

    def __init__(self, game_name, device, *, enabled=True):
        self.device = device
        self.enabled = (
            enabled and game_name == "xiangqi" and device.type == "cuda"
            and torch.cuda.get_device_capability(device) >= (6, 0)
        )
        self._graphs = {}
        self._graph_pool = None
        self._model = None
        self._loaded = None
        self._source = None
        self._stream = None

    def select_actions(self, agent, states, *, max_batch):
        source = agent.model
        raw = source._raw if isinstance(source, CompiledEvalWrapper) else source
        if not self.enabled or type(raw) is not BoardTransformer or raw.arch != "u_dw_ray":
            return agent.select_actions_batch(states, max_batch=max_batch)
        was_training = source.training
        if was_training:
            source.eval()
        self._source = source
        agent.model = self
        try:
            return agent.select_actions_batch(states, max_batch=max_batch, synchronize=False)
        finally:
            agent.model = source
            self._source = None
            if was_training:
                source.train()

    @property
    def training(self):
        return False

    def eval(self):
        return self

    def train(self, mode=True):
        return self

    def __getattr__(self, name):
        # GumbelSearchAgent reads the source's root/leaf iteration settings.
        if name in ("adaptive_loop_root_iters", "adaptive_loop_leaf_iters"):
            return getattr(self._source, name)
        raise AttributeError(name)

    def _load(self):
        raw = self._source._raw if isinstance(self._source, CompiledEvalWrapper) else self._source
        if self._loaded is not None and raw is self._loaded():
            return
        if self._model is None:
            self._model = deepcopy(raw).requires_grad_(False).eval()
            self._model._compiled_train_outer = None
        else:
            # Hub builds every checkpoint in a ladder from the same run setup.
            # Keep the captured storage addresses stable while replacing the data.
            dst = (*self._model.parameters(), *self._model.buffers())
            src = (*raw.parameters(), *raw.buffers())
            if len(dst) != len(src) or any(
                (a.shape, a.dtype, a.device) != (b.shape, b.dtype, b.device)
                for a, b in zip(dst, src)
            ):
                raise ValueError("checkpoints do not share a network layout")
            torch._foreach_copy_(dst, src)
        self._loaded = ref(raw)

    @staticmethod
    def _stage_inputs(tokens, legal, static_tokens, static_legal):
        rows = len(tokens)
        static_tokens[:rows].copy_(tokens)
        static_legal[:rows].copy_(legal)

    def _capture(self, tokens, legal, bucket, kwargs):
        # Rows are independent, so padding can retain valid inputs from earlier
        # calls. Initialize it once, then update only the rows we will read.
        static_tokens = tokens[:1].expand(bucket, -1).clone()
        static_legal = legal[:1].expand(bucket, -1).clone()
        if self._stream is None:
            self._stream = torch.cuda.Stream(device=self.device)
        current = torch.cuda.current_stream(self.device)
        self._stream.wait_stream(current)
        # Autocast conversions must run on replay after every weight switch.
        dtype = torch.get_autocast_dtype("cuda")
        amp = torch.is_autocast_enabled("cuda")
        if self._graph_pool is None:
            self._graph_pool = torch.cuda.graph_pool_handle()
        graph = torch.cuda.CUDAGraph()
        with torch.amp.autocast("cuda", enabled=amp, dtype=dtype, cache_enabled=False):
            try:
                with torch.cuda.stream(self._stream):
                    for _ in range(3):
                        self._model(static_tokens, static_legal, **kwargs)
            finally:
                current.wait_stream(self._stream)
            # Restore the caller's stream even if capture_end raises.
            with torch.cuda.stream(self._stream), torch.cuda.graph(
                graph, pool=self._graph_pool, stream=self._stream, capture_error_mode="thread_local"
            ):
                out = self._model(static_tokens, static_legal, **kwargs)
        return graph, static_tokens, static_legal, out["log_pi"], out["v"]

    def _replay(self, tokens, legal, kwargs):
        self._load()
        rows = len(tokens)
        bucket = next(b for b in self.buckets if b >= rows)
        key = bucket, kwargs["tau"], kwargs.get("n_iters")
        if key not in self._graphs:
            self._graphs[key] = self._capture(tokens, legal, bucket, kwargs)
        graph, static_tokens, static_legal, log_pi, value = self._graphs[key]
        self._stage_inputs(tokens, legal, static_tokens, static_legal)
        graph.replay()
        # Search consumes CPU data immediately. Copy here so the root sampler
        # uses the same readback as the search tree.
        return {"log_pi": log_pi[:rows].cpu(), "v": value[:rows].cpu()}

    def __call__(self, tokens, legal, **kwargs):
        if self.enabled:
            try:
                # One search wave can ask for several leaves per game, so it may
                # exceed the largest graph. Rows are independent: split them.
                limit = self.buckets[-1]
                with torch.cuda.device(self.device):
                    parts = [self._replay(t, m, kwargs) for t, m in zip(tokens.split(limit), legal.split(limit))]
                return {key: torch.cat([part[key] for part in parts]) for key in parts[0]}
            except Exception as exc:
                logging.getLogger(__name__).warning("Internal ladder CUDA graphs disabled: %r", exc)
            self.enabled = False
            self._graphs.clear()
            self._model = self._loaded = self._stream = self._graph_pool = None
            torch.cuda.empty_cache()
        return self._source(tokens, legal, **kwargs)
