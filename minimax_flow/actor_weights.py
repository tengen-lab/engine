"""On-disk actor networks. Legacy torch state dictionaries are read with weights_only."""

from dataclasses import asdict
import io
import json
import os
from pathlib import Path
import tempfile

from safetensors.torch import load, load_file, save
import torch


def _legacy(prefix):
    return prefix.startswith((b"PK\x03\x04", b"\x80\x02\x8a\x0a"))


def load_actor_weights(source, device="cpu"):
    if isinstance(source, bytes):
        if _legacy(source[:8]):
            return torch.load(io.BytesIO(source), map_location=device, weights_only=True)
        state = load(source)
        return {k: v.to(device) for k, v in state.items()}
    with open(source, "rb") as f:
        if _legacy(f.read(8)):
            f.seek(0)
            return torch.load(f, map_location=device, weights_only=True)
    return load_file(source, device=str(device))


def actor_file_format(path):
    with open(path, "rb") as stream:
        return "pt" if _legacy(stream.read(8)) else "safetensors"


def read_actor_metadata(source) -> dict[str, str] | None:
    """Return the raw `__metadata__` dict from a `tengen-actor-1` safetensors file, or None for legacy `.pt`."""
    if isinstance(source, (bytes, bytearray, memoryview)):
        raw = bytes(source)
        if _legacy(raw[:8]) or len(raw) < 8:
            return None
        hdr_len = int.from_bytes(raw[:8], "little")
        if hdr_len <= 0 or 8 + hdr_len > len(raw):
            return None
        header = json.loads(raw[8 : 8 + hdr_len].decode("utf-8"))
    else:
        with open(source, "rb") as stream:
            prefix = stream.read(8)
            if _legacy(prefix) or len(prefix) < 8:
                return None
            hdr_len = int.from_bytes(prefix, "little")
            if hdr_len <= 0:
                return None
            header = json.loads(stream.read(hdr_len).decode("utf-8"))
    meta = header.get("__metadata__") if isinstance(header, dict) else None
    return meta if isinstance(meta, dict) else None


def read_actor_config(source) -> dict | None:
    """Return the parsed JSON `config` metadata from a `tengen-actor-1` safetensors file, or None for legacy `.pt`."""
    meta = read_actor_metadata(source)
    cfg_raw = meta.get("config") if isinstance(meta, dict) else None
    if not cfg_raw:
        return None
    parsed = json.loads(cfg_raw)
    return parsed if isinstance(parsed, dict) else None


def _swa_param_map(raw: torch.nn.Module, swa_params: list[torch.Tensor]) -> dict[str, torch.Tensor]:
    named_params = list(raw.named_parameters())
    if len(named_params) != len(swa_params):
        raise ValueError(f"SWA parameter count mismatch: model has {len(named_params)}, got {len(swa_params)}")
    mapping: dict[str, torch.Tensor] = {}
    for (name, param), sp in zip(named_params, swa_params, strict=True):
        if tuple(sp.shape) != tuple(param.shape):
            raise ValueError(f"SWA parameter shape mismatch for {name!r}: expected {tuple(param.shape)}, got {tuple(sp.shape)}")
        mapping[name] = sp
    return mapping


def build_swa_state_dict(model: torch.nn.Module, swa_params: list[torch.Tensor]) -> dict[str, torch.Tensor]:
    """Build CPU state_dict with FP32 SWA weights while preserving non-parameter buffers without mutating `model`."""
    raw = getattr(model, "_orig_mod", model)
    swa_by_name = _swa_param_map(raw, swa_params)
    sd: dict[str, torch.Tensor] = {}
    for name, tensor in raw.state_dict().items():
        src = swa_by_name.get(name, tensor)
        sd[name] = src.detach().to(device="cpu", copy=True)
    return sd


def save_actor_weights(path, model, game, arm, cfg, *, swa_params=None, swa_count: int = 0):
    path = Path(path)
    raw = getattr(model, "_orig_mod", model)
    swa_by_name = _swa_param_map(raw, swa_params) if swa_params is not None else None
    tensors = {}
    for name, tensor in raw.state_dict().items():
        src = swa_by_name[name] if (swa_by_name is not None and name in swa_by_name) else tensor
        dtype = torch.bfloat16 if tensor.is_floating_point() else tensor.dtype
        tensors[name] = src.detach().to(device="cpu", dtype=dtype, copy=True).contiguous()
    weights_source = "swa" if swa_by_name is not None else "raw"
    metadata = dict(
        format="tengen-actor-1",
        game=game,
        arm=arm,
        weights_source=weights_source,
        swa_count=str(int(swa_count) if swa_by_name is not None else 0),
        config=json.dumps(asdict(cfg), allow_nan=False),
    )
    # The library serializes metadata from a hash map. Canonicalize the small header
    # so publishing identical weights twice preserves the Hub artifact fingerprint.
    encoded = memoryview(save(tensors, metadata=metadata))
    payload = 8 + int.from_bytes(encoded[:8], "little")
    header = json.dumps(json.loads(bytes(encoded[8:payload])), sort_keys=True, separators=(",", ":")).encode()
    header += b" " * (-len(header) % 8)
    with tempfile.NamedTemporaryFile(dir=path.parent, prefix=f".{path.name}.", delete=False) as tmp:
        temp = Path(tmp.name)
        try:
            tmp.write(len(header).to_bytes(8, "little"))
            tmp.write(header)
            tmp.write(encoded[payload:])
            tmp.flush()
            os.replace(temp, path)
        finally:
            temp.unlink(missing_ok=True)
