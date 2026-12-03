"""Execute both CUDA compilation paths using the packaged runtime."""

import ctypes
import os
from pathlib import Path
import sys
import tempfile

import triton.language as tl


def link_driver():
    ctypes.CDLL("libcuda.so.1")
    for line in Path("/proc/self/maps").read_text().splitlines():
        columns = line.split(maxsplit=5)
        if len(columns) != 6:
            continue
        driver = Path(columns[5])
        if driver.name.startswith("libcuda.so.") and driver.is_file():
            stable = driver.with_name("libcuda.so.1")
            directory = Path(os.environ["TRITON_LIBCUDA_PATH"])
            directory.mkdir(exist_ok=True, parents=True)
            with tempfile.TemporaryDirectory(dir=directory) as tmp:
                link = Path(tmp) / "libcuda.so"
                link.symlink_to(stable if stable.exists() else driver)
                link.replace(directory / link.name)
            return
    raise RuntimeError("Cannot locate the loaded NVIDIA driver library libcuda.so.1")


def compile_launcher(stubs):
    from triton.backends.nvidia import driver
    from triton.runtime.build import _build

    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "main.c"
        source = driver.make_launcher(
            {}, {0: "*fp32"}, {"ids_of_const_exprs": (), "ids_of_tensormaps": ()}
        )
        path.write_text(source)
        so = Path(
            _build(
                "__triton_launcher",
                str(path),
                tmp,
                [stubs],
                list(driver.include_dir),
                ["cuda"],
            )
        )
        if not so.is_file() or b"libcuda.so" not in so.read_bytes():
            raise RuntimeError("Triton launcher failed to link the CUDA stub")
        print("Built a Triton launcher and linked the CUDA driver stub", flush=True)


def add_one(p, width: tl.constexpr):
    offsets = tl.arange(0, width)
    tl.store(p + offsets, tl.load(p + offsets) + 1)


def compile_kernels(device):
    import torch
    import triton

    link_driver()
    a = torch.zeros(256, device=device)
    triton.jit(add_one)[(1,)](a, width=256)
    torch.testing.assert_close(a, torch.ones_like(a))
    print(
        "triton.jit compiled and ran on",
        torch.cuda.get_device_name(a.device),
        flush=True,
    )

    @torch.compile(fullgraph=True)
    def reduce(x):
        return (x.sin() + x.cos()).sum(-1)

    x = a.reshape(16, 16)
    torch.testing.assert_close(reduce(x), (x.sin() + x.cos()).sum(-1))
    print(
        "torch.compile compiled and ran on",
        torch.cuda.get_device_name(a.device),
        flush=True,
    )


if __name__ == "__main__":
    # Fresh backend caches make doctor check compilation even after a successful installation.
    with tempfile.TemporaryDirectory() as tmp:
        os.environ["TRITON_CACHE_DIR"] = str(Path(tmp) / "triton")
        os.environ["TORCHINDUCTOR_CACHE_DIR"] = str(Path(tmp) / "inductor")
        if sys.argv[1] == "--link-only":
            compile_launcher(sys.argv[2])
        else:
            compile_kernels(sys.argv[1])
