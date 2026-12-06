#!/usr/bin/env python3
"""Content-addressed test units for CI.

Each test module and the Rust workspace is a unit. A unit's key is a SHA-256
over every tracked file that can change its result:

* global inputs: every tracked file that is not Python, Rust, documentation or
  another workflow (lock files, data, fixtures, the test workflow, this script);
* the native extension sources the Python tests load (rust_core and its path
  dependencies, Cargo files);
* the unit's own Python closure: static imports anywhere in the file, plus any
  string constant naming a repository module ("minimax_flow.x") or script file
  ("run_x.py"), followed transitively.

A ledger of keys that already passed lets CI skip units whose inputs are
byte-identical to a passing run. The nightly run ignores the ledger.
"""

from __future__ import annotations

import argparse
import ast
import hashlib
import json
import math
import os
from pathlib import Path, PurePosixPath
import re
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parent.parent
SCHEMA = "1"
PACKAGE_ROOTS = ("minimax_flow", "small_exact", "scripts", "pgrm_core", "release")
EXT_INPUTS = ("Cargo.toml", "Cargo.lock", "rust_core/", "crates/tengen-games/")
RUST_INPUTS = ("Cargo.toml", "Cargo.lock", "rust_core/", "crates/")
NOT_GLOBAL = re.compile(
    r"(\.py$|\.rs$|\.md$|^docs/|^crates/|^rust_core/|^release/|^\.github/|^LICENSE$|^scripts/test_durations\.json$)"
)
EXTRA_GLOBAL = (".github/workflows/test.yml", ".github/actions/", "release/locks/cpu.txt")
# Release packaging files (install script template, sources, runtime wrappers) are read only
# by the release tests and compiled into the Rust client.
RELEASE_INPUTS = "release/"
WORKER_ROOTS = ("scripts.run_hub_task", "scripts.hub_verify_eval", "scripts.hub_import", "scripts.check_gpu_runtime")


def tracked():
    out = subprocess.check_output(["git", "ls-files", "-z"], cwd=ROOT)
    return sorted(p for p in out.decode().split("\0") if p and (ROOT / p).is_file())


def digest(paths):
    h = hashlib.sha256()
    for p in sorted(set(paths)):
        h.update(p.encode() + b"\0")
        h.update(hashlib.sha256((ROOT / p).read_bytes()).digest())
    return h.hexdigest()


class Graph:
    def __init__(self, files):
        self.modules = {}
        for p in files:
            if p.endswith(".py"):
                parts = PurePosixPath(p).with_suffix("").parts
                if parts[-1] == "__init__":
                    parts = parts[:-1]
                if parts:
                    self.modules[".".join(parts)] = p
        self.by_path = {p: n for n, p in self.modules.items()}
        self.by_filename = {}
        for name, p in self.modules.items():
            self.by_filename.setdefault(PurePosixPath(p).name, set()).add(name)
        self._deps = {}

    def resolve(self, dotted):
        """Longest repository module prefix of a dotted name (plus its packages)."""
        parts = dotted.split(".")
        found = []
        for i in range(1, len(parts) + 1):
            name = ".".join(parts[:i])
            if name in self.modules:
                found.append(name)
        return found

    def deps(self, name):
        if name in self._deps:
            return self._deps[name]
        path = self.modules[name]
        text = (ROOT / path).read_text(encoding="utf-8", errors="replace")
        out = set()
        package = name if path.endswith("__init__.py") else name.rpartition(".")[0]
        try:
            tree = ast.parse(text)
        except SyntaxError:
            tree = None
        if tree is not None:
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    for a in node.names:
                        out.update(self.resolve(a.name))
                elif isinstance(node, ast.ImportFrom):
                    base = node.module or ""
                    if node.level:
                        anchor = package.split(".") if package else []
                        anchor = anchor[: len(anchor) - (node.level - 1)] if node.level > 1 else anchor
                        base = ".".join([*anchor, *([base] if base else [])])
                    out.update(self.resolve(base))
                    for a in node.names:
                        out.update(self.resolve(f"{base}.{a.name}" if base else a.name))
                elif isinstance(node, ast.Constant) and isinstance(node.value, str):
                    out.update(self.strings(node.value))
        else:
            out.update(self.strings(text))
        # Importing a.b.c runs a/__init__.py and a/b/__init__.py first.
        for m in list(out):
            parts = m.split(".")
            out.update(".".join(parts[:i]) for i in range(1, len(parts)) if ".".join(parts[:i]) in self.modules)
        out.discard(name)
        self._deps[name] = out
        return out

    def strings(self, s):
        found = set()
        for token in re.findall(r"[A-Za-z_][A-Za-z0-9_]*(?:\.[A-Za-z_][A-Za-z0-9_]*)+", s):
            if token.endswith(".py"):
                found.update(self.by_filename.get(PurePosixPath(token).name, ()))
            else:
                found.update(self.resolve(token))
        for token in re.findall(r"[A-Za-z0-9_]+\.py\b", s):
            found.update(self.by_filename.get(token, ()))
        return found

    def closure(self, roots):
        seen, stack = set(), [r for r in roots if r in self.modules]
        while stack:
            m = stack.pop()
            if m in seen:
                continue
            seen.add(m)
            stack.extend(self.deps(m) - seen)
        return {self.modules[m] for m in seen}


def test_modules(files):
    """Modules unittest discovery imports from the repository root."""
    found = []
    for p in files:
        path = PurePosixPath(p)
        if not (path.name.startswith("test") and path.suffix == ".py") or len(path.parts) < 2:
            continue
        if all((ROOT / Path(*path.parts[:i]) / "__init__.py").is_file() for i in range(1, len(path.parts))):
            found.append(".".join(path.with_suffix("").parts))
    return sorted(found)


def units():
    files = tracked()
    graph = Graph(files)
    glob = [p for p in files if not NOT_GLOBAL.search(p) or p.startswith(EXTRA_GLOBAL)]
    glob += ["scripts/ci_units.py", "scripts/run_tests.py"]
    ext = [p for p in files if p.startswith(EXT_INPUTS) or p in EXT_INPUTS]
    base = digest(glob + ext)
    result = {}
    release = [p for p in files if p.startswith(RELEASE_INPUTS) and not p.endswith(".py")]
    for mod in test_modules(files):
        own = graph.closure([mod]) | (set(release) if mod.startswith("release.") else set())
        result["py:" + mod] = hashlib.sha256(f"{SCHEMA}\0{base}\0{digest(own)}".encode()).hexdigest()
    rust = [p for p in files if p.startswith(RUST_INPUTS) or p in RUST_INPUTS]
    referenced = set(WORKER_ROOTS)
    for p in rust:
        if p.endswith((".rs", ".py", ".toml")):
            referenced |= graph.strings((ROOT / p).read_text(encoding="utf-8", errors="replace"))
    referenced |= {graph.by_path[p] for p in rust if p in graph.by_path}
    rust_py = graph.closure(referenced)
    result["rust"] = hashlib.sha256(f"{SCHEMA}\0{digest(glob + rust + release)}\0{digest(rust_py)}".encode()).hexdigest()
    return result


def load_ledger(path):
    try:
        data = json.loads(Path(path).read_text())
    except (OSError, ValueError):
        return {}
    return data if isinstance(data, dict) else {}


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("keys", help="print every unit key as JSON")
    s = sub.add_parser("plan", help="write GitHub step outputs for the units that must run")
    s.add_argument("--ledger", default="")
    s.add_argument("--full", default="false")
    s.add_argument("--worker-seconds", type=float, default=20.0, help="target test seconds per worker")
    s.add_argument("--workers", type=int, default=4)
    s.add_argument("--max-shards", type=int, default=16)
    s = sub.add_parser("record", help="add passing unit keys to a ledger")
    s.add_argument("--ledger", required=True)
    s.add_argument("--keys", required=True, help="JSON object of unit -> key that passed")
    s.add_argument("--keep-days", type=float, default=30)
    s = sub.add_parser("check", help="exit 0 only if every unit key of HEAD is in the ledger")
    s.add_argument("--ledger", required=True)
    args = p.parse_args()

    if args.cmd == "keys":
        print(json.dumps(units(), indent=1, sort_keys=True))
        return 0

    if args.cmd == "record":
        ledger = load_ledger(args.ledger)
        now = time.time()
        ledger = {k: v for k, v in ledger.items() if isinstance(v, (int, float)) and now - v < args.keep_days * 86400}
        for unit, key in json.loads(args.keys).items():
            ledger[f"{unit}@{key}"] = now
        Path(args.ledger).parent.mkdir(parents=True, exist_ok=True)
        Path(args.ledger).write_text(json.dumps(ledger, sort_keys=True) + "\n")
        print(f"ledger now holds {len(ledger)} passing unit keys")
        return 0

    keys = units()
    ledger = load_ledger(args.ledger) if args.ledger else {}
    if args.cmd == "check":
        missing = [u for u, k in sorted(keys.items()) if f"{u}@{k}" not in ledger]
        for u in missing:
            print(f"not yet passed: {u}", file=sys.stderr)
        print(f"{len(keys) - len(missing)}/{len(keys)} units passed for this tree")
        return 1 if missing else 0

    full = args.full.lower() == "true"
    need = {u: k for u, k in keys.items() if full or f"{u}@{k}" not in ledger}
    py = sorted(u[3:] for u in need if u.startswith("py:"))
    durations = {}
    try:
        durations = json.loads((ROOT / "scripts/test_durations.json").read_text())
    except (OSError, ValueError):
        pass
    default = sorted(durations.values())[len(durations) // 2] if durations else 2.0
    per_module = {m: sum(v for t, v in durations.items() if t.startswith(m + ".")) or default * 5 for m in py}
    total = sum(per_module.values())
    # Enough shards that the longest test ends up nearly alone on its machine.
    shards = max(1, min(args.max_shards, math.ceil(total / (args.workers * args.worker_seconds))))
    if not py:
        shards = 0
    out = {
        "rust": "true" if "rust" in need else "false",
        "python": "true" if py else "false",
        "modules": " ".join(py),
        "shards": json.dumps([f"{i}/{shards}" for i in range(1, shards + 1)]),
        "keys": json.dumps(need, sort_keys=True),
    }
    skipped = len(keys) - len(need)
    print(f"{len(keys)} units, {skipped} unchanged since a passing run, running: rust={out['rust']} python modules={len(py)} "
          f"(~{total:.0f}s of test time in {shards} shard(s))", file=sys.stderr)
    for m in py:
        print(f"  run {m}", file=sys.stderr)
    target = os.environ.get("GITHUB_OUTPUT")
    lines = "".join(f"{k}={v}\n" for k, v in out.items())
    if target:
        with open(target, "a") as f:
            f.write(lines)
    else:
        sys.stdout.write(lines)
    return 0


if __name__ == "__main__":
    sys.exit(main())
