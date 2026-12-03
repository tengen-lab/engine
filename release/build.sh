#!/usr/bin/env bash
set -euo pipefail
export COPYFILE_DISABLE=1
version=${1:?usage: build.sh numeric-release output-directory}
[[ $version =~ ^[1-9][0-9]*$ ]]
mkdir -p "${2:?output directory required}"
out=$(cd "$2" && pwd)
repo=$(git rev-parse --show-toplevel)
commit=$(git -C "$repo" rev-parse HEAD)
scratch=$(mktemp -d)
trap 'rm -rf "$scratch"' EXIT
git -C "$repo" archive "$commit" | tar -xf - -C "$scratch"
if find "$scratch" -name '._*' -print -quit | grep -q .; then echo 'Apple metadata in source tree' >&2; exit 1; fi
read -r py_name py_sha py_path < <(python3 -c 'import json,sys; p=json.load(open(sys.argv[1]))["cpython"]; print(p["filename"],p["sha256"],p["path"])' "$scratch/release/locks/downloads.json")
curl -fsSL --retry 3 "https://github.com/astral-sh/python-build-standalone/releases/download/$py_path" -o "$out/$py_name"
(cd "$out" && echo "$py_sha  $py_name" | sha256sum -c -)
cp "${TENGEN_BUILD_KEY_FILE:-$scratch/release/public-key}" "$scratch/build-key"
musl=rust:1.96.0-alpine3.23@sha256:5dc2af9dd547c33f64d5fc1d299ab93b51f39eaa16c426c476b990ce6caf5b3e
manylinux=quay.io/pypa/manylinux2014_x86_64@sha256:e41a4e96b1e908740d0664bcaba34455a81c7219f0c0b3e093abdc058a52f551
build=(docker run --rm -i --platform linux/amd64 -e COPYFILE_DISABLE=1 -e PYTHONDONTWRITEBYTECODE=1 -e SOURCE_DATE_EPOCH="$(git -C "$repo" show -s --format=%ct HEAD)" -v "$scratch:/src" -v "$out:/out" -w /src)
"${build[@]}" -e TENGEN_BUILD_RELEASE="$version" -e TENGEN_BUILD_KEY_FILE=/src/build-key -e TENGEN_BUILD_UV=/tmp/uv.zst -e TENGEN_BUILD_NOTICES=/src/notices "$musl" sh -eu <<'MUSL'
  apk add --no-cache build-base binutils curl python3 zstd
  curl --fail --location --silent --show-error https://files.pythonhosted.org/packages/84/21/210a5562a6a0eddfbe4890eb48e67f167be0307e75f029ca46b8f6386e5d/uv-0.11.21-py3-none-musllinux_1_1_x86_64.whl -o /tmp/uv.whl
  echo "88668a27959df9188ff72b0314f6b14f6acf6090964bb0748974239183ecb51c  /tmp/uv.whl" | sha256sum -c -
  python3 release/embedded_uv.py /tmp/uv.whl /tmp/uv /src/uv-notices
  python3 release/notices.py /src/uv-notices /src/notices
  zstd -q -19 /tmp/uv -o /tmp/uv.zst
  export CARGO_TARGET_DIR=/tmp/target
  export RUSTFLAGS="-C target-feature=+crt-static --remap-path-prefix=/root/.cargo=/cargo"
  cargo build --locked --release -p tengen-worker --target x86_64-unknown-linux-musl
  bin=$CARGO_TARGET_DIR/x86_64-unknown-linux-musl/release/tengen
  if readelf -l "$bin" | grep -q INTERP || readelf -d "$bin" | grep -q NEEDED; then exit 1; fi
  "$bin" release-info
  cp "$bin" /out/tengen-x86_64-unknown-linux-musl
MUSL
"${build[@]}" -e OUT_UID="$(id -u)" -e OUT_GID="$(id -g)" -e VERSION="$version" -e COMMIT="$commit" "$manylinux" bash -eu <<'MANYLINUX'
  export PATH=/opt/python/cp312-cp312/bin:/root/.cargo/bin:$PATH
  curl --fail --location --silent --show-error https://static.rust-lang.org/rustup/archive/1.28.2/x86_64-unknown-linux-gnu/rustup-init -o /tmp/rustup-init
  echo "20a06e644b0d9bd2fbdbfd52d42540bdde820ea7df86e92e533c073da0cdd43c  /tmp/rustup-init" | sha256sum -c -
  chmod +x /tmp/rustup-init
  /tmp/rustup-init -y --profile minimal --default-toolchain 1.96.0
  python -m pip install maturin==1.9.6
  export CARGO_TARGET_DIR=/tmp/target RUSTFLAGS="--remap-path-prefix=/root/.cargo=/cargo"
  maturin build --locked --release --manifest-path rust_core/Cargo.toml --interpreter python --features pyo3/extension-module,pyo3/abi3-py311 --compatibility manylinux2014 --out /tmp/wheels
  python release/pack_engine.py /tmp/wheels/*abi3*manylinux*.whl "$COMMIT" /tmp/engine.tar
  python -c "import tarfile; t=tarfile.open(\"/tmp/engine.tar\"); assert all(not m.pax_headers and not any(p.startswith(\"._\") for p in m.name.split(\"/\")) for m in t)"
  python -m pip install zstandard==0.24.0
  python -c "import sys,zstandard as z; z.ZstdCompressor(level=12).copy_stream(open(\"/tmp/engine.tar\",\"rb\"),open(sys.argv[1],\"wb\"))" "/out/engine-$VERSION.tar.zst"
  python release/assemble.py /out "$VERSION" "$COMMIT"
  chown "$OUT_UID:$OUT_GID" /out/tengen-x86_64-unknown-linux-musl "/out/engine-$VERSION.tar.zst" /out/{install.sh,manifest.json,SHA256SUMS}
MANYLINUX
(cd "$out" && sha256sum -c SHA256SUMS)
