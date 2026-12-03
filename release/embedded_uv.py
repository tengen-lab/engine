"""Extract the pinned Linux uv executable and its notices from the verified wheel."""

import sys
import zipfile
from pathlib import Path

with zipfile.ZipFile(sys.argv[1]) as wheel:
    names = wheel.namelist()
    binaries = [name for name in names if name.endswith(".data/scripts/uv")]
    if len(binaries) != 1:
        raise ValueError("expected one standalone uv in the wheel")
    Path(sys.argv[2]).write_bytes(wheel.read(binaries[0]))
    notices = [
        n
        for n in names
        if ("/licenses/" in n or "/sboms/" in n) and not n.endswith("/")
    ]
    if not notices:
        raise ValueError("uv license text missing from wheel")
    Path(sys.argv[3]).write_bytes(b"\n".join(wheel.read(n) for n in sorted(notices)))
