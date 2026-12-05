"""Build deterministic, verified `.tar.gz` engine packs and update `data/xiangqi_engine_packs.json`.

Archive filenames embed the first 12 hex chars of their SHA-256 so every published object is
genuinely content-addressed and safe under 1-year immutable CDN caching.
"""
from __future__ import annotations

import argparse
import gzip
import hashlib
import io
import json
import os
import stat
import tarfile
from dataclasses import dataclass
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
DEFAULT_PACK_SET = "xiangqi-v1"


def default_mirrors_for(pack_set: str) -> list[str]:
    return [
        f"https://tengen.atoma.one/releases/engines/{pack_set}",
        f"https://github.com/tengen-lab/engine/releases/download/engines-{pack_set}",
    ]


@dataclass(frozen=True)
class PackRecipe:
    engine_id: str
    platform: str  # "linux-x86_64" or "any"
    src_dir: str
    include_files: tuple[str, ...]
    required_files: tuple[str, ...]
    executables: tuple[str, ...] = ()
    requires_system_node: bool = False
    license_notice: str = ""


def recipes_for_platform(target_platform: str) -> list[PackRecipe]:
    return [
        PackRecipe(
            engine_id="pikafish-20260906",
            platform=target_platform,
            src_dir="pikafish-20260906",
            include_files=("pikafish", "pikafish.nnue", "Copying.txt", "NNUE-License.md"),
            required_files=("pikafish", "pikafish.nnue", "Copying.txt"),
            executables=("pikafish",),
        ),
        PackRecipe(
            engine_id="fairy-stockfish-14.0.1",
            platform=target_platform,
            src_dir="fairy-stockfish-14.0.1",
            include_files=("fairy-stockfish", "xiangqi-83f16c17fe26.nnue"),
            required_files=("fairy-stockfish", "xiangqi-83f16c17fe26.nnue", "LICENSE.txt"),
            executables=("fairy-stockfish",),
            license_notice=(
                "Fairy-Stockfish 14.0.1 XQ\n"
                "License: GPL-3.0-or-later\n"
                "Source: https://github.com/fairy-stockfish/Fairy-Stockfish\n"
                "Full license text: https://www.gnu.org/licenses/gpl-3.0.txt\n"
            ),
        ),
        PackRecipe(
            engine_id="eleeye-3.31",
            platform=target_platform,
            src_dir="eleeye-3.31",
            include_files=("eleeye",),
            required_files=("eleeye", "LICENSE.txt"),
            executables=("eleeye",),
            license_notice=(
                "ElephantEye (象眼) 3.31\n"
                "License: LGPL-2.1\n"
                "Source: https://github.com/xqbase/eleeye\n"
                "Full license text: https://www.gnu.org/licenses/old-licenses/lgpl-2.1.txt\n"
            ),
        ),
        PackRecipe(
            engine_id="pikafish-hce",
            platform=target_platform,
            src_dir="pikafish-hce",
            include_files=("pikafish-hce",),
            required_files=("pikafish-hce", "LICENSE.txt"),
            executables=("pikafish-hce",),
            license_notice=(
                "Pikafish-HCE 2024-11-03\n"
                "License: GPL-3.0-or-later\n"
                "Source: https://github.com/skystarspython/Pikafish-HCE\n"
                "Full license text: https://www.gnu.org/licenses/gpl-3.0.txt\n"
            ),
        ),
        # Pure-JS Wukong pack for hosts that already have `node` installed (~14 KB).
        PackRecipe(
            engine_id="wukong-1.0",
            platform="any",
            src_dir="wukong-1.0",
            include_files=("wukong.js", "uci.js", "LICENSE"),
            required_files=("wukong.js", "uci.js", "LICENSE"),
            requires_system_node=True,
        ),
        # Self-contained Wukong pack with bundled `node` for headless Linux hosts without system Node.js.
        PackRecipe(
            engine_id="wukong-1.0",
            platform=target_platform,
            src_dir="wukong-1.0",
            include_files=("node", "wukong.js", "uci.js", "LICENSE"),
            required_files=("node", "wukong.js", "uci.js", "LICENSE"),
            executables=("node",),
        ),
        # Pure-Python Elephantfish pack works across all OS/architectures.
        PackRecipe(
            engine_id="elephantfish",
            platform="any",
            src_dir="elephantfish",
            include_files=("elephantfish.py", "elephantfish_uci.py", "LICENSE.md"),
            required_files=("elephantfish.py", "elephantfish_uci.py", "LICENSE.md"),
        ),
    ]


def write_deterministic_targz(out_path: Path, files: dict[str, tuple[bytes, int]]) -> tuple[str, int]:
    """Create a reproducible gzip-compressed ustar archive with fixed mtime=0 and sorted members."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("wb") as raw_out:
        with gzip.GzipFile(filename="", mode="wb", fileobj=raw_out, mtime=0, compresslevel=6) as gz:
            with tarfile.open(fileobj=gz, mode="w", format=tarfile.USTAR_FORMAT) as tar:
                for rel_name in sorted(files):
                    data, mode = files[rel_name]
                    info = tarfile.TarInfo(name=rel_name)
                    info.size = len(data)
                    info.mode = mode
                    info.mtime = 0
                    info.uid = 0
                    info.gid = 0
                    info.uname = ""
                    info.gname = ""
                    tar.addfile(info, io.BytesIO(data))
    digest = sha256_file(out_path)
    return digest, out_path.stat().st_size


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while chunk := f.read(1024 * 1024):
            h.update(chunk)
    return h.hexdigest()


def cmd_pack(args: argparse.Namespace) -> None:
    catalog = json.loads(args.catalog.read_text(encoding="utf-8"))
    meta_by_id = {e["id"]: e for e in catalog["engines"]}
    args.out_dir.mkdir(parents=True, exist_ok=True)

    existing_packs: dict[tuple[str, str], dict] = {}
    if args.manifest.is_file():
        old = json.loads(args.manifest.read_text(encoding="utf-8"))
        for entry in old.get("packs", []):
            existing_packs[(entry["engine_id"], entry["platform"])] = entry

    built_sums: list[tuple[str, str]] = []
    for recipe in recipes_for_platform(args.platform):
        src_home = args.src_root / recipe.src_dir
        if not src_home.is_dir():
            raise FileNotFoundError(f"Missing source engine directory: {src_home}")
        payload: dict[str, tuple[bytes, int]] = {}
        for rel in recipe.include_files:
            fp = src_home / rel
            if not fp.is_file():
                raise FileNotFoundError(f"Missing expected file {fp} for {recipe.engine_id}")
            if fp.is_symlink():
                raise ValueError(f"Refusing to pack symlink: {fp}")
            raw = fp.read_bytes()
            mode = 0o755 if (rel in recipe.executables or bool(os.stat(fp).st_mode & stat.S_IXUSR)) else 0o644
            payload[rel] = (raw, mode)
        if recipe.license_notice and "LICENSE.txt" not in payload:
            payload["LICENSE.txt"] = (recipe.license_notice.encode("utf-8"), 0o644)

        staging = args.out_dir / f".{recipe.engine_id}-{recipe.platform}.tmp.tar.gz"
        digest, size_bytes = write_deterministic_targz(staging, payload)
        filename = f"{recipe.engine_id}-{recipe.platform}-{digest[:12]}.tar.gz"
        out_path = args.out_dir / filename
        os.replace(staging, out_path)
        built_sums.append((digest, filename))
        meta = meta_by_id[recipe.engine_id]
        entry = {
            "engine_id": recipe.engine_id,
            "version": meta["version"],
            "platform": recipe.platform,
            "filename": filename,
            "sha256": digest,
            "size_bytes": size_bytes,
            "required_files": list(recipe.required_files),
            "executables": list(recipe.executables),
            "license": meta["license"],
            "source": meta["source"],
        }
        if recipe.requires_system_node:
            entry["requires_system_node"] = True
        existing_packs[(recipe.engine_id, recipe.platform)] = entry
        print(f"packed {filename:60s}  {size_bytes / (1024 * 1024):6.2f} MiB", flush=True)

    packs_sorted = sorted(existing_packs.values(), key=lambda e: (e["engine_id"], e["platform"]))
    manifest = {
        "schema_version": 1,
        "game": catalog["game"],
        "pack_set": args.pack_set,
        "mirrors": args.mirrors or default_mirrors_for(args.pack_set),
        "packs": packs_sorted,
    }
    manifest_text = json.dumps(manifest, ensure_ascii=False, indent=2) + "\n"
    args.manifest.parent.mkdir(parents=True, exist_ok=True)
    args.manifest.write_text(manifest_text, encoding="utf-8")
    (args.out_dir / "manifest.json").write_text(manifest_text, encoding="utf-8")

    sums_lines = "".join(f"{digest}  {name}\n" for digest, name in sorted(built_sums, key=lambda x: x[1]))
    (args.out_dir / "SHA256SUMS").write_text(sums_lines, encoding="utf-8")
    print(f"wrote manifest to {args.manifest} and SHA256SUMS to {args.out_dir / 'SHA256SUMS'}", flush=True)


def cmd_verify(args: argparse.Namespace) -> None:
    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
    target_platforms = {args.platform, "any"} if args.platform else None
    expected = [
        entry
        for entry in manifest["packs"]
        if target_platforms is None or entry["platform"] in target_platforms
    ]
    if not expected:
        raise SystemExit(f"No matching pack entries in {args.manifest}")
    missing: list[str] = []
    for entry in expected:
        fp = args.dist_dir / entry["filename"]
        if not fp.is_file():
            missing.append(entry["filename"])
            continue
        actual_size = fp.stat().st_size
        actual_sha = sha256_file(fp)
        if actual_size != entry["size_bytes"] or actual_sha != entry["sha256"]:
            raise SystemExit(
                f"Mismatch for {entry['filename']}: size={actual_size} (want {entry['size_bytes']}), "
                f"sha256={actual_sha} (want {entry['sha256']})"
            )
    if missing:
        raise SystemExit(f"Missing required archives in {args.dist_dir}: {', '.join(missing)}")
    print(f"verified all {len(expected)} expected archives against {args.manifest}", flush=True)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="cmd", required=True)

    pk = sub.add_parser("pack", help="Pack built third-party engines into deterministic .tar.gz archives")
    pk.add_argument("--src-root", type=Path, required=True)
    pk.add_argument("--out-dir", type=Path, required=True)
    pk.add_argument("--catalog", type=Path, default=REPO / "data" / "public_ladder_xiangqi.json")
    pk.add_argument("--manifest", type=Path, default=REPO / "data" / "xiangqi_engine_packs.json")
    pk.add_argument("--platform", default="linux-x86_64")
    pk.add_argument("--pack-set", default=DEFAULT_PACK_SET)
    pk.add_argument("--mirror", dest="mirrors", action="append", default=[])

    vf = sub.add_parser("verify", help="Verify all expected archive files against manifest.json")
    vf.add_argument("--dist-dir", type=Path, required=True)
    vf.add_argument("--manifest", type=Path, default=REPO / "data" / "xiangqi_engine_packs.json")
    vf.add_argument("--platform", default=None, help="if set, verify all entries matching <platform> and 'any'")

    args = p.parse_args()
    if args.cmd == "pack":
        cmd_pack(args)
    else:
        cmd_verify(args)


if __name__ == "__main__":
    main()
