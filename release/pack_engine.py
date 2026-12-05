"""Build a deterministic ustar containing only the modules used by the Hub executor."""

import argparse
import ast
import io
from pathlib import Path
import re
import tarfile
import zipfile


def modules(root):
    pending = [
        "scripts.run_hub_task",
        "scripts.hub_verify_eval",
        "scripts.hub_import",
        "scripts.check_gpu_runtime",
        "scripts.public_ladder",
    ]
    paths = set()
    while pending:
        name = pending.pop()
        path = Path(*name.split(".")).with_suffix(".py")
        if path in paths or not (root / path).is_file():
            continue
        paths.add(path)
        initializer = path.parent / "__init__.py"
        if initializer != path and (root / initializer).is_file():
            pending.append(".".join(initializer.with_suffix("").parts))
        for node in ast.walk(ast.parse((root / path).read_bytes())):
            if isinstance(node, ast.Import):
                deps = [item.name for item in node.names]
            elif isinstance(node, ast.ImportFrom):
                parts = name.split(".")[: -node.level] if node.level else []
                module = ".".join([*parts, *([node.module] if node.module else [])])
                deps = [module, *(module + "." + item.name for item in node.names)]
            else:
                continue
            pending.extend(
                d
                for d in deps
                if d.startswith(("minimax_flow.", "scripts.", "small_exact."))
            )
    return (
        paths
        | {
            p.parent / "__init__.py"
            for p in paths
            if (root / p.parent / "__init__.py").is_file()
        }
        | {Path("pgrm_core/__init__.py")}
    )


def pack(root, extension, commit, out):
    assert re.fullmatch("[0-9a-f]{40}", commit)
    files = {p.as_posix(): (root / p).read_bytes() for p in modules(root)}
    files.update(
        {
            str(p.relative_to(root)): p.read_bytes()
            for p in (root / "data").glob("*.json")
            if p.name != "xiangqi_repetition_cases.json"
        }
    )
    for p in (root / "release/locks").glob("*.txt"):
        files["locks/" + p.name] = p.read_bytes()
    for p in ["LICENSE", "THIRD_PARTY.md", "hub_client_version"]:
        files[p] = (root / p).read_bytes()
    files["THIRD_PARTY_NOTICES.txt"] = (root / "notices").read_bytes()
    files["ENGINE_COMMIT"] = (commit + "\n").encode()
    with zipfile.ZipFile(extension) as z:
        native = [p for p in z.namelist() if p.endswith("pgrm_core.abi3.so")]
        if len(native) != 1:
            raise ValueError(
                "expected one abi3 native extension in the manylinux wheel"
            )
        files["pgrm_core/pgrm_core.abi3.so"] = z.read(native[0])
    with tarfile.open(out, "w", format=tarfile.USTAR_FORMAT) as tar:
        for name, value in sorted(files.items()):
            if any(
                p.startswith("._") or p.startswith("test_") for p in Path(name).parts
            ):
                raise ValueError(name)
            info = tarfile.TarInfo(name)
            info.size = len(value)
            info.mode = 0o644
            tar.addfile(info, io.BytesIO(value))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("wheel", type=Path)
    p.add_argument("commit")
    p.add_argument("out", type=Path)
    args = p.parse_args()
    pack(Path(__file__).resolve().parents[1], args.wheel, args.commit, args.out)
