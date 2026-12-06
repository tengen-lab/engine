#!/usr/bin/env bash
# Build distribution artifacts in manylinux2014.
# Usage:
#   release/build.sh <release-version> <output-directory>
#   release/build.sh --batch <v1>:<out1> [<v2>:<out2> ...]
set -euo pipefail
export COPYFILE_DISABLE=1

repo=$(git rev-parse --show-toplevel)
specs=()
if [[ ${1:-} == --batch ]]; then
  shift
  [[ $# -ge 1 ]] || { echo "usage: build.sh --batch version:out [version:out ...]" >&2; exit 2; }
  specs=("$@")
else
  raw_version=${1:?usage: build.sh release-version output-directory}
  out_arg=${2:?output directory required}
  specs=("${raw_version}:${out_arg}")
fi

versions=()
outs=()
for spec in "${specs[@]}"; do
  raw_v=${spec%%:*}
  raw_out=${spec#*:}
  [[ -n $raw_v && -n $raw_out && $spec == *:* ]] || { echo "invalid batch spec: $spec" >&2; exit 2; }
  parsed=$(python3 "$repo/release/version.py" --allow-v "$raw_v")
  read -r version _release _is_semver _tag <<< "$parsed"
  mkdir -p "$raw_out"
  versions+=("$version")
  outs+=("$(cd "$raw_out" && pwd)")
done

commit=$(git -C "$repo" rev-parse HEAD)
scratch=$(mktemp -d)
trap 'rm -rf "$scratch"' EXIT
git -C "$repo" archive "$commit" | tar -xf - -C "$scratch"
# Cargo decides freshness by mtime. A cached target directory may hold output newer than
# this commit's files, so give every source file the current time: workspace crates always
# rebuild and only registry dependencies come from the cache.
find "$scratch" -type f -exec touch -c {} +
if find "$scratch" -name '._*' -print -quit | grep -q .; then echo 'Apple metadata in source tree' >&2; exit 1; fi
read -r py_name py_sha py_path < <(python3 -c 'import json,sys; p=json.load(open(sys.argv[1]))["cpython"]; print(p["filename"],p["sha256"],p["path"])' "$scratch/release/locks/downloads.json")
# TENGEN_BUILD_CACHE (optional) keeps the Rust toolchain, cargo registry, target directory,
# pip cache, build venv and pinned downloads between builds; every download is still checked by hash.
cache=${TENGEN_BUILD_CACHE:-}
if [[ -n $cache ]]; then
  mkdir -p "$cache"/{rustup,cargo,target,pip,downloads}
  cache=$(cd "$cache" && pwd)
fi
if [[ -n $cache && -f $cache/downloads/$py_name ]] && (cd "$cache/downloads" && echo "$py_sha  $py_name" | sha256sum -c - >/dev/null 2>&1); then
  py_src="$cache/downloads/$py_name"
else
  py_src="$scratch/$py_name"
  curl -fsSL --retry 3 "https://github.com/astral-sh/python-build-standalone/releases/download/$py_path" -o "$py_src"
  [[ -z $cache ]] || cp "$py_src" "$cache/downloads/$py_name"
fi
echo "$py_sha  $py_src" | sha256sum -c - >/dev/null
for out in "${outs[@]}"; do
  cp "$py_src" "$out/$py_name"
done

cp "${TENGEN_BUILD_KEY_FILE:-$scratch/release/public-key}" "$scratch/build-key"
if [[ -n ${TENGEN_BUILD_MLDSA65_KEY_FILE:-} ]]; then
  cp "$TENGEN_BUILD_MLDSA65_KEY_FILE" "$scratch/build-mldsa65-key"
elif [[ -f $scratch/release/mldsa65-public-key ]]; then
  cp "$scratch/release/mldsa65-public-key" "$scratch/build-mldsa65-key"
else
  : > "$scratch/build-mldsa65-key"
fi

client_profile=${TENGEN_BUILD_CLIENT_PROFILE:-release}
case "$client_profile" in
  release) ;;
  release-fast)
    [[ -n ${TENGEN_BUILD_KEY_FILE:-} ]] || {
      echo "TENGEN_BUILD_CLIENT_PROFILE=$client_profile is only allowed for test-key builds" >&2
      exit 2
    }
    ;;
  *)
    echo "unsupported TENGEN_BUILD_CLIENT_PROFILE: $client_profile" >&2
    exit 2
    ;;
esac

# pack_engine.py already zeroes tar mtimes; pinning SOURCE_DATE_EPOCH=0 keeps builds
# deterministic without invalidating cc-rs crates (ring, zstd-sys) on every commit.
manylinux=quay.io/pypa/manylinux2014_x86_64@sha256:e41a4e96b1e908740d0664bcaba34455a81c7219f0c0b3e093abdc058a52f551
build=(docker run --rm -i --platform linux/amd64 -e COPYFILE_DISABLE=1 -e PYTHONDONTWRITEBYTECODE=1 -e SOURCE_DATE_EPOCH=0 -v "$scratch:/src" -w /src)
batch_list=""
for i in "${!versions[@]}"; do
  build+=(-v "${outs[$i]}:/out/$i")
  batch_list+="${versions[$i]}:/out/$i"$'\n'
done
if [[ -n $cache ]]; then
  build+=(-v "$cache/rustup:/root/.rustup" -v "$cache/cargo:/root/.cargo" -v "$cache/target:/tmp/target" -v "$cache/pip:/root/.cache/pip" -v "$cache/downloads:/downloads" -e CACHE_UID="$(id -u)" -e CACHE_GID="$(id -g)")
fi

"${build[@]}" -e TENGEN_BUILD_KEY_FILE=/src/build-key -e TENGEN_BUILD_MLDSA65_KEY_FILE=/src/build-mldsa65-key -e TENGEN_BUILD_UV=/tmp/uv.zst -e TENGEN_BUILD_NOTICES=/src/notices -e CLIENT_PROFILE="$client_profile" -e OUT_UID="$(id -u)" -e OUT_GID="$(id -g)" -e COMMIT="$commit" -e BATCH_LIST="$batch_list" "$manylinux" bash -eu <<'MANYLINUX'
  export PATH=/opt/python/cp312-cp312/bin:/root/.cargo/bin:$PATH
  if [[ -n ${CACHE_UID:-} ]]; then trap 'chown -R "$CACHE_UID:$CACHE_GID" /root/.rustup /root/.cargo /tmp/target /root/.cache/pip /downloads' EXIT; fi
  if ! rustc +1.96.0 --version 2>/dev/null | grep -q '^rustc 1\.96\.0 '; then
    curl --fail --location --silent --show-error https://static.rust-lang.org/rustup/archive/1.28.2/x86_64-unknown-linux-gnu/rustup-init -o /tmp/rustup-init
    echo "20a06e644b0d9bd2fbdbfd52d42540bdde820ea7df86e92e533c073da0cdd43c  /tmp/rustup-init" | sha256sum -c -
    chmod +x /tmp/rustup-init
    /tmp/rustup-init -y --profile minimal --default-toolchain 1.96.0
  fi
  rustup default 1.96.0
  mkdir -p /downloads

  # Reuse cached build venv (maturin + zstandard) when available.
  bvenv=/downloads/build-venv-cp312-maturin1.9.6-zstd0.24.0
  if [[ ! -x $bvenv/bin/maturin ]] || ! "$bvenv/bin/python" -c 'import zstandard' 2>/dev/null; then
    rm -rf "$bvenv"
    python -m venv "$bvenv"
    "$bvenv/bin/python" -m pip install --quiet maturin==1.9.6 zstandard==0.24.0
  fi
  export PATH="$bvenv/bin:$PATH"

  uv_whl=/downloads/uv-0.11.21-manylinux2014_x86_64.whl
  uv_sha=b9ecdefa81db7e966d1655988cad6f840316228381dd69131ebc4ae9362bbccd
  uv_zst_cache="/downloads/uv-0.11.21-${uv_sha:0:12}.zst"
  uv_notices_cache="/downloads/uv-0.11.21-${uv_sha:0:12}.notices"
  if ! echo "$uv_sha  $uv_whl" | sha256sum -c - >/dev/null 2>&1; then
    curl -fsSL https://files.pythonhosted.org/packages/de/70/3347f736911b73df1f31c0823d6502891f3c49fdeb157fe8060b18c08d1c/uv-0.11.21-py3-none-manylinux_2_17_x86_64.manylinux2014_x86_64.whl -o "$uv_whl"
  fi
  echo "$uv_sha  $uv_whl" | sha256sum -c -
  if [[ -f $uv_zst_cache && -f $uv_notices_cache ]]; then
    cp "$uv_zst_cache" /tmp/uv.zst
    cp "$uv_notices_cache" /src/uv-notices
  else
    cp "$uv_whl" /tmp/uv.whl
    python release/embedded_uv.py /tmp/uv.whl /tmp/uv /src/uv-notices
    python -c "import zstandard as z; z.ZstdCompressor(level=19, threads=4).copy_stream(open('/tmp/uv','rb'),open('/tmp/uv.zst','wb'))"
    cp /tmp/uv.zst "$uv_zst_cache"
    cp /src/uv-notices "$uv_notices_cache"
  fi
  python release/notices.py /src/uv-notices /src/notices

  export CARGO_TARGET_DIR=/tmp/target RUSTFLAGS="--remap-path-prefix=/root/.cargo=/cargo"
  target=x86_64-unknown-linux-gnu

  # Build the shared abi3 engine archive once per commit (deterministic 4-thread zstd).
  maturin build --locked --release --manifest-path rust_core/Cargo.toml --interpreter /opt/python/cp312-cp312/bin/python --features pyo3/extension-module,pyo3/abi3-py311 --compatibility manylinux2014 --out /tmp/wheels
  python release/pack_engine.py /tmp/wheels/*abi3*manylinux*.whl "$COMMIT" /tmp/engine.tar
  python -c "import tarfile; t=tarfile.open(\"/tmp/engine.tar\"); assert all(not m.pax_headers and not any(p.startswith(\"._\") for p in m.name.split(\"/\")) for m in t)"
  python -c "import zstandard as z; z.ZstdCompressor(level=12, threads=4).copy_stream(open('/tmp/engine.tar','rb'),open('/tmp/engine.tar.zst','wb'))"

  cargo_profile_args=(--release)
  bin_profile_dir=release
  if [[ $CLIENT_PROFILE != release ]]; then
    cargo_profile_args=(--profile "$CLIENT_PROFILE")
    bin_profile_dir=$CLIENT_PROFILE
  fi

  while IFS=: read -r ver out_dir; do
    [[ -n $ver ]] || continue
    TENGEN_BUILD_RELEASE="$ver" cargo build --locked "${cargo_profile_args[@]}" -p tengen-worker --target "$target"
    bin="$CARGO_TARGET_DIR/$target/$bin_profile_dir/tengen"
    python release/check_client_abi.py "$bin"
    "$bin" --version
    "$bin" release-info
    cp "$bin" "$out_dir/tengen-$target"
    cp /tmp/engine.tar.zst "$out_dir/engine-$ver.tar.zst"
    python release/assemble.py "$out_dir" "$ver" "$COMMIT"
    chown "$OUT_UID:$OUT_GID" "$out_dir/tengen-$target" "$out_dir/engine-$ver.tar.zst" "$out_dir"/{install.sh,manifest.json,SHA256SUMS}
  done <<< "$BATCH_LIST"
MANYLINUX

for out in "${outs[@]}"; do
  (cd "$out" && sha256sum -c SHA256SUMS)
done
