#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
: "${PYO3_PYTHON:=$(command -v python)}"
export PYO3_PYTHON PYTHONPATH="$PWD" OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 RAYON_NUM_THREADS=2
target_dir=${CARGO_TARGET_DIR:-target}/release
case "$(uname -s)" in
  Darwin)
    cargo rustc --release --locked -p pgrm_core --lib --features pyo3/extension-module -- -C link-arg=-undefined -C link-arg=dynamic_lookup
    extension="$target_dir/libpgrm_core.dylib"
    ;;
  Linux)
    python_lib=$("$PYO3_PYTHON" -c 'import sysconfig; print(sysconfig.get_config_var("LIBDIR"))')
    export LD_LIBRARY_PATH="$python_lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
    cargo build --release --locked -p pgrm_core --features pyo3/extension-module
    extension="$target_dir/libpgrm_core.so"
    ;;
  *) echo 'The development test suite supports Linux and macOS.' >&2; exit 1 ;;
esac
staged=$(mktemp pgrm_core/.test-extension.XXXXXXXX)
trap 'rm -f "$staged"' EXIT
install -m 755 "$extension" "$staged"
mv -f "$staged" pgrm_core/pgrm_core.so
cargo test --locked --workspace
"$PYO3_PYTHON" -W error -m unittest discover -v
