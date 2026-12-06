#!/usr/bin/env bash
set -euo pipefail
scratch=$(mktemp -d)
trap 'rm -rf "$scratch"' EXIT
git archive HEAD | tar -xf - -C "$scratch"
image=python:3.12.13-bookworm@sha256:3cd9086bdb30f7c9bc08a3fa621d9842e0d3f6f9291aeb4677e0547817c10b12
docker run --rm -i --platform linux/amd64 -e TENGEN_TEST_NO_ZYGOTE -v "$scratch:/source:ro" "$image" bash -eu <<'TEST'
  cp -a /source /tmp/engine && cd /tmp/engine
  curl -fsSL https://static.rust-lang.org/rustup/archive/1.28.2/x86_64-unknown-linux-gnu/rustup-init -o /tmp/rustup-init
  echo "20a06e644b0d9bd2fbdbfd52d42540bdde820ea7df86e92e533c073da0cdd43c  /tmp/rustup-init" | sha256sum -c -
  chmod +x /tmp/rustup-init && /tmp/rustup-init -y --profile minimal --default-toolchain 1.96.0
  export PATH=/root/.cargo/bin:$PATH PYO3_PYTHON=$(command -v python) OMP_NUM_THREADS=1
  python -m pip install --only-binary :all: --require-hashes --extra-index-url https://download.pytorch.org/whl/cpu -r release/locks/cpu.txt
  if ! openssl genpkey -algorithm ML-DSA-65 >/dev/null 2>&1 && ! python -c 'from cryptography.hazmat.primitives.asymmetric import mldsa' 2>/dev/null; then
    python -m pip install --quiet 'cryptography>=47'
  fi
  cargo fetch --locked
  CARGO_NET_OFFLINE=true bash scripts/test.sh
TEST
