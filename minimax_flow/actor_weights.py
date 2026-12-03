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


def save_actor_weights(path, model, game, arm, cfg):
    path = Path(path)
    raw = getattr(model, "_orig_mod", model)
    tensors = {}
    for name, tensor in raw.state_dict().items():
        dtype = torch.bfloat16 if tensor.is_floating_point() else tensor.dtype
        tensors[name] = tensor.detach().to(device="cpu", dtype=dtype, copy=True).contiguous()
    metadata = dict(format="tengen-actor-1", game=game, arm=arm, config=json.dumps(asdict(cfg), allow_nan=False))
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
