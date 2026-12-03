#!/bin/sh
set -eu
for tool in cc gcc clang c++ g++ ld; do
    if command -v "$tool"; then echo "Unexpected system tool: $tool" >&2; exit 1; fi
done
slot="$HOME/.local/share/tengen/current"
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
"$slot/run-python" - "$tmp/companions.txt" <<'PY'
import json, sys
from pathlib import Path
files = json.loads(Path("/test/locks/downloads.json").read_bytes())["wheels"]
companions = [f for f in files if "cu124" in f["flavors"] and f["name"] in ("ziglang", "triton")]
assert len(companions) == 2
Path(sys.argv[1]).write_text("".join(f"{f['name']}=={f['filename'].split('-')[1]} --hash=sha256:{f['sha256']}\n" for f in companions))
PY
UV_CACHE_DIR="$tmp/uv" "$slot/uv" pip install --no-deps --only-binary :all: --require-hashes --python "$slot/venv/bin/python" -r "$tmp/companions.txt"
curl -fsSL https://developer.download.nvidia.com/compute/cuda/repos/ubuntu2204/x86_64/cuda-driver-dev-12-4_12.4.127-1_amd64.deb -o "$tmp/stub.deb"
echo "8295c2bb9e5aca9502e3ec26437054b59ea60dce3580181298c07b81f14a30af  $tmp/stub.deb" | sha256sum -c -
dpkg-deb -x "$tmp/stub.deb" "$tmp/nvidia"
stub=$(find "$tmp/nvidia" -path '*/stubs/libcuda.so' -print -quit)
test -f "$stub"
mkdir -p "$tmp/check/work-cache/tmp"
cp "$slot/run-python" "$slot/cc" "$slot/cxx" "$tmp/check/"
ln -s "$slot/venv" "$tmp/check/venv"
echo cu124 > "$tmp/check/backend"
"$tmp/check/run-python" "$slot/engine/scripts/check_gpu_runtime.py" --link-only "$(dirname "$stub")"
UV_CACHE_DIR="$tmp/uv" "$slot/uv" pip uninstall --python "$slot/venv/bin/python" ziglang triton
