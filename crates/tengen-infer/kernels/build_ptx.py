"""Regenerate the shipped modules with CUDA 11.8 NVRTC and CUTLASS 3.5.1 headers."""
import argparse
import ctypes as ct
from pathlib import Path


def compile_kernel(lib, name, capability, include_dirs):
    folder = Path(__file__).parent
    source = (folder / f"{name}.cu").read_bytes()
    program = ct.c_void_p()
    status = lib.nvrtcCreateProgram(ct.byref(program), source, f"{name}.cu".encode(), 0, None, None)
    if status:
        raise RuntimeError(f"nvrtcCreateProgram returned {status}")
    try:
        flags = ["-DNDEBUG", "--device-as-default-execution-space", "--std=c++17",
                 f"--gpu-architecture=compute_{capability}", f"-I{folder.resolve()}",
                 *[f"-I{p}" for p in include_dirs]]
        options = (ct.c_char_p * len(flags))(*(s.encode() for s in flags))
        status = lib.nvrtcCompileProgram(program, len(flags), options)
        size = ct.c_size_t()
        if status:
            lib.nvrtcGetProgramLogSize(program, ct.byref(size))
            log = ct.create_string_buffer(size.value)
            lib.nvrtcGetProgramLog(program, log)
            raise RuntimeError(log.value.decode())
        if lib.nvrtcGetPTXSize(program, ct.byref(size)):
            raise RuntimeError("cannot get compiled PTX size")
        result = ct.create_string_buffer(size.value)
        if lib.nvrtcGetPTX(program, result):
            raise RuntimeError("cannot read compiled PTX")
        notice = b""
        if name in ("gemm", "gemm_sm80"):
            notice = b"".join((b"// " + line).rstrip() + b"\n" for line in (folder / "CUTLASS-LICENSE").read_bytes().splitlines())
        (folder / f"{name}.ptx").write_bytes(notice + result.value.rstrip() + b"\n")
    finally:
        lib.nvrtcDestroyProgram(ct.byref(program))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--nvrtc", default="libnvrtc.so.11.2")
    parser.add_argument("-I", dest="includes", action="append", required=True)
    args = parser.parse_args()
    lib = ct.CDLL(args.nvrtc)
    major, minor = ct.c_int(), ct.c_int()
    if lib.nvrtcVersion(ct.byref(major), ct.byref(minor)) or (major.value, minor.value) != (11, 8):
        raise RuntimeError("use CUDA 11.8 to preserve the client driver minimum")
    for module, arch in [("actor", 60), ("simt", 60), ("gemm", 75), ("gemm_sm80", 80)]:
        compile_kernel(lib, module, arch, args.includes)
