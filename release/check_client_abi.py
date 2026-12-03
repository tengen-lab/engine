"""Check the public client on the manylinux2014 build host."""
import re
import subprocess
import sys


def check(binary):
    def objdump(option):
        return subprocess.check_output(["objdump", option, binary], text=True)

    headers = objdump("-p")
    needed = set(re.findall(r"^\s*NEEDED\s+(\S+)", headers, re.M))
    allowed = {"libc.so.6", "libm.so.6", "libdl.so.2", "libpthread.so.0", "librt.so.1", "libgcc_s.so.1",
               "ld-linux-x86-64.so.2"}
    if "elf64-x86-64" not in headers or "INTERP" not in headers or "libc.so.6" not in needed or needed - allowed:
        raise ValueError(f"Unexpected ELF target or shared libraries: {sorted(needed)}")
    versions = set(re.findall(r"\bGLIBC_([A-Za-z0-9_.]+)", objdump("-T")))
    if not versions or any(not re.fullmatch(r"[0-9]+(?:\.[0-9]+)+", v) for v in versions):
        raise ValueError(f"Unrecognized glibc versions: {sorted(versions)}")
    maximum = max(tuple(map(int, v.split("."))) for v in versions)
    print("Highest glibc symbol version:", ".".join(map(str, maximum)), "Shared libraries:", ", ".join(sorted(needed)))
    if maximum > (2, 17):
        raise ValueError("Public client requires glibc newer than 2.17")


if __name__ == "__main__":
    check(sys.argv[1])
