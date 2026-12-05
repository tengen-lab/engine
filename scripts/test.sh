#!/usr/bin/env bash
# Workspace tests. With no argument: build the native extension, run the Rust
# tests, then the Python suite in parallel workers. CI runs the steps separately:
#   scripts/test.sh ext            build pgrm_core/pgrm_core.so
#   scripts/test.sh rust           cargo test (needs the extension for Python-driven cases)
#   scripts/test.sh python [ARGS]  scripts/run_tests.py ARGS (e.g. --shard 2/3 -j 4)
set -euo pipefail
cd "$(dirname "$0")/.."
: "${PYO3_PYTHON:=$(command -v python)}"
export PYO3_PYTHON PYTHONPATH="$PWD" OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 RAYON_NUM_THREADS=2
target_dir=${CARGO_TARGET_DIR:-target}/release
if [[ $(uname -s) == Linux ]]; then
  python_lib=$("$PYO3_PYTHON" -c 'import sysconfig; print(sysconfig.get_config_var("LIBDIR"))')
  export LD_LIBRARY_PATH="$python_lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
fi

build_ext() {
  case "$(uname -s)" in
    Darwin)
      cargo rustc --release --locked -p pgrm_core --lib --features pyo3/extension-module -- -C link-arg=-undefined -C link-arg=dynamic_lookup
      extension="$target_dir/libpgrm_core.dylib"
      ;;
    Linux)
      cargo build --release --locked -p pgrm_core --features pyo3/extension-module
      extension="$target_dir/libpgrm_core.so"
      ;;
    *) echo 'The development test suite supports Linux and macOS.' >&2; exit 1 ;;
  esac
  staged=$(mktemp pgrm_core/.test-extension.XXXXXXXX)
  install -m 755 "$extension" "$staged"
  mv -f "$staged" pgrm_core/pgrm_core.so
}

step=${1:-all}
[[ $# -gt 0 ]] && shift
case "$step" in
  ext) build_ext ;;
  rust) cargo test --locked --workspace ;;
  python) "$PYO3_PYTHON" -W error scripts/run_tests.py "$@" ;;
  all)
    build_ext
    cargo test --locked --workspace
    "$PYO3_PYTHON" -W error scripts/run_tests.py "$@"
    ;;
  *) echo "usage: scripts/test.sh [all|ext|rust|python] [run_tests.py args]" >&2; exit 2 ;;
esac
