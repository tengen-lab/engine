"""Collect upstream license texts from the exact Cargo packages in the build."""

from pathlib import Path
import json
import subprocess
import sys

metadata = json.loads(
    subprocess.check_output(["cargo", "metadata", "--locked", "--format-version", "1"])
)
out = Path(sys.argv[2])
with out.open("wb") as dest:
    dest.write(Path(sys.argv[1]).read_bytes())
    dest.write(b"\nNVIDIA CUTLASS (BSD-3-Clause)\n")
    dest.write((Path(__file__).resolve().parents[1] / "crates/tengen-infer/kernels/CUTLASS-LICENSE").read_bytes())
    for package in sorted(
        metadata["packages"], key=lambda p: (p["name"], p["version"])
    ):
        if not package["source"]:
            continue
        directory = Path(package["manifest_path"]).parent
        dest.write(
            f"\n{package['name']} {package['version']} — {package['license'] or ''}\n".encode()
        )
        paths = {
            p
            for pat in ("LICENSE*", "LICENCE*", "COPYING*", "NOTICE*")
            for p in directory.glob(pat)
        }
        if package["license_file"]:
            paths.add(directory / package["license_file"])
        for p in sorted(paths):
            if p.is_file():
                dest.write(p.read_bytes() + b"\n")
