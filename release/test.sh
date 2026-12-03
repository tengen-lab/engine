#!/usr/bin/env bash
set -euo pipefail
scratch=$(mktemp -d)
trap 'rm -rf "$scratch"' EXIT
git archive HEAD | tar -xf - -C "$scratch"
image=python:3.12.13-bookworm@sha256:3cd9086bdb30f7c9bc08a3fa621d9842e0d3f6f9291aeb4677e0547817c10b12
docker run --rm -i --platform linux/amd64 -v "$scratch:/source:ro" "$image" bash -eu <<'TEST'
  cp -a /source /tmp/engine && cd /tmp/engine
  curl -fsSL https://static.rust-lang.org/rustup/archive/1.28.2/x86_64-unknown-linux-gnu/rustup-init -o /tmp/rustup-init
  echo "20a06e644b0d9bd2fbdbfd52d42540bdde820ea7df86e92e533c073da0cdd43c  /tmp/rustup-init" | sha256sum -c -
  chmod +x /tmp/rustup-init && /tmp/rustup-init -y --profile minimal --default-toolchain 1.96.0
  export PATH=/root/.cargo/bin:$PATH PYO3_PYTHON=$(command -v python) OMP_NUM_THREADS=1
  python -m pip install --only-binary :all: --require-hashes --extra-index-url https://download.pytorch.org/whl/cpu -r release/locks/cpu.txt
  cargo fetch --locked
  cargo build --locked --offline -p pgrm_core --features pyo3/extension-module
  cp target/debug/libpgrm_core.so pgrm_core/pgrm_core.so
  cargo test --locked --offline --workspace
  python -W error -m unittest minimax_flow.test_hub_continual_eval minimax_flow.test_hub_sessions minimax_flow.test_shard_verification minimax_flow.test_batched_external_eval minimax_flow.test_route3_ray2
TEST
