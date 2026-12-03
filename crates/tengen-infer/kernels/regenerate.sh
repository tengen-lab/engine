#!/bin/sh
# Rebuild the embedded PTX on Linux x86-64. No GPU or system CUDA toolkit is needed.
set -eu
kernel_dir=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
build_dir=$(mktemp -d)
trap 'rm -rf "$build_dir"' EXIT
python_cmd=${PYTHON:-python3}
"$python_cmd" -m pip install --disable-pip-version-check --no-deps --no-compile \
  --only-binary=:all: --target "$build_dir" \
  nvidia-cuda-nvrtc-cu11==11.8.89 \
  nvidia-cuda-runtime-cu11==11.8.89 \
  nvidia-cuda-nvcc-cu11==11.8.89 \
  nvidia-cuda-cccl-cu11==11.8.89.post1 \
  nvidia-cutlass==3.5.1.0
nvrtc_dir="$build_dir/nvidia/cuda_nvrtc/lib"
LD_LIBRARY_PATH="$nvrtc_dir${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}" \
  "$python_cmd" "$kernel_dir/build_ptx.py" --nvrtc "$nvrtc_dir/libnvrtc.so.11.2" \
  -I "$build_dir/nvidia/cuda_cccl/include" \
  -I "$build_dir/nvidia/cuda_runtime/include" \
  -I "$build_dir/nvidia/cuda_nvcc/include" \
  -I "$build_dir/cutlass_library/source/include"
