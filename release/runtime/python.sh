#!/bin/sh
set -eu
slot=$(CDPATH='' cd -- "${0%/*}" && pwd)
export TMPDIR="$slot/work-cache/tmp"
IFS= read -r backend < "$slot/backend" || :
if [ "$backend" != cpu ]; then
  [ -x "$slot/venv/lib/python3.12/site-packages/ziglang/zig" ] || { echo 'Bundled CUDA compiler is missing. Run tengen setup.' >&2; exit 1; }
  export CC="$slot/cc" CXX="$slot/cxx"
  export ZIG_GLOBAL_CACHE_DIR="$slot/work-cache/zig" ZIG_LOCAL_CACHE_DIR="$slot/work-cache/zig-local"
  export TRITON_CACHE_DIR="$slot/work-cache/triton" TORCHINDUCTOR_CACHE_DIR="$slot/work-cache/inductor"
  export TRITON_LIBCUDA_PATH="$slot/work-cache/driver" CUDA_CACHE_PATH="$slot/work-cache/cuda"
fi
exec "$slot/venv/bin/python" "$@"
