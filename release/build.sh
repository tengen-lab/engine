#!/usr/bin/env bash
set -euo pipefail
export COPYFILE_DISABLE=1
raw_version=${1:?usage: build.sh release-version output-directory}
repo=$(git rev-parse --show-toplevel)
parsed=$(python3 "$repo/release/version.py" --allow-v "$raw_version")
read -r version _release _is_semver _tag <<< "$parsed"
mkdir -p "${2:?output directory required}"
out=$(cd "$2" && pwd)
commit=$(git -C "$repo" rev-parse HEAD)
scratch=$(mktemp -d)
trap 'rm -rf "$scratch"' EXIT
git -C "$repo" archive "$commit" | tar -xf - -C "$scratch"
if find "$scratch" -name '._*' -print -quit | grep -q .; then echo 'Apple metadata in source tree' >&2; exit 1; fi
read -r py_name py_sha py_path < <(python3 -c 'import json,sys; p=json.load(open(sys.argv[1]))["cpython"]; print(p["filename"],p["sha256"],p["path"])' "$scratch/release/locks/downloads.json")
curl -fsSL --retry 3 "https://github.com/astral-sh/python-build-standalone/releases/download/$py_path" -o "$out/$py_name"
(cd "$out" && echo "$py_sha  $py_name" | sha256sum -c -)
cp "${TENGEN_BUILD_KEY_FILE:-$scratch/release/public-key}" "$scratch/build-key"
manylinux=quay.io/pypa/manylinux2014_x86_64@sha256:e41a4e96b1e908740d0664bcaba34455a81c7219f0c0b3e093abdc058a52f551
build=(docker run --rm -i --platform linux/amd64 -e COPYFILE_DISABLE=1 -e PYTHONDONTWRITEBYTECODE=1 -e SOURCE_DATE_EPOCH="$(git -C "$repo" show -s --format=%ct HEAD)" -v "$scratch:/src" -v "$out:/out" -w /src)
"${build[@]}" -e TENGEN_BUILD_RELEASE="$version" -e TENGEN_BUILD_KEY_FILE=/src/build-key -e TENGEN_BUILD_UV=/tmp/uv.zst -e TENGEN_BUILD_NOTICES=/src/notices -e OUT_UID="$(id -u)" -e OUT_GID="$(id -g)" -e VERSION="$version" -e COMMIT="$commit" "$manylinux" bash -eu <<'MANYLINUX'
  export PATH=/opt/python/cp312-cp312/bin:/root/.cargo/bin:$PATH
  curl --fail --location --silent --show-error https://static.rust-lang.org/rustup/archive/1.28.2/x86_64-unknown-linux-gnu/rustup-init -o /tmp/rustup-init
  echo "20a06e644b0d9bd2fbdbfd52d42540bdde820ea7df86e92e533c073da0cdd43c  /tmp/rustup-init" | sha256sum -c -
  chmod +x /tmp/rustup-init
  /tmp/rustup-init -y --profile minimal --default-toolchain 1.96.0
  python -m pip install maturin==1.9.6 zstandard==0.24.0
  curl -fsSL https://files.pythonhosted.org/packages/de/70/3347f736911b73df1f31c0823d6502891f3c49fdeb157fe8060b18c08d1c/uv-0.11.21-py3-none-manylinux_2_17_x86_64.manylinux2014_x86_64.whl -o /tmp/uv.whl
  echo "b9ecdefa81db7e966d1655988cad6f840316228381dd69131ebc4ae9362bbccd  /tmp/uv.whl" | sha256sum -c -
  python release/embedded_uv.py /tmp/uv.whl /tmp/uv /src/uv-notices
  python release/notices.py /src/uv-notices /src/notices
  python -c "import zstandard as z; z.ZstdCompressor(level=19).copy_stream(open('/tmp/uv','rb'),open('/tmp/uv.zst','wb'))"
  export CARGO_TARGET_DIR=/tmp/target RUSTFLAGS="--remap-path-prefix=/root/.cargo=/cargo"
  target=x86_64-unknown-linux-gnu
  cargo build --locked --release -p tengen-worker --target "$target"
  bin="$CARGO_TARGET_DIR/$target/release/tengen"
  python release/check_client_abi.py "$bin"
  "$bin" --version
  "$bin" release-info
  cp "$bin" "/out/tengen-$target"
  maturin build --locked --release --manifest-path rust_core/Cargo.toml --interpreter python --features pyo3/extension-module,pyo3/abi3-py311 --compatibility manylinux2014 --out /tmp/wheels
  python release/pack_engine.py /tmp/wheels/*abi3*manylinux*.whl "$COMMIT" /tmp/engine.tar
  python -c "import tarfile; t=tarfile.open(\"/tmp/engine.tar\"); assert all(not m.pax_headers and not any(p.startswith(\"._\") for p in m.name.split(\"/\")) for m in t)"
  python -c "import sys,zstandard as z; z.ZstdCompressor(level=12).copy_stream(open(\"/tmp/engine.tar\",\"rb\"),open(sys.argv[1],\"wb\"))" "/out/engine-$VERSION.tar.zst"
  python release/assemble.py /out "$VERSION" "$COMMIT"
  chown "$OUT_UID:$OUT_GID" /out/tengen-x86_64-unknown-linux-gnu "/out/engine-$VERSION.tar.zst" /out/{install.sh,manifest.json,SHA256SUMS}
MANYLINUX
(cd "$out" && sha256sum -c SHA256SUMS)
