#!/usr/bin/env python3
"""Run the unittest suite in parallel worker processes.

The suite has no class or module fixtures, so each test method is an independent
unit. Tests are discovered exactly like "python -m unittest discover" from the
repository root, ordered longest-first from recorded durations, optionally split
into deterministic shards, and handed to persistent workers one at a time. Every
worker runs with the same interpreter flags as the parent (so -W error holds)
and its stdout/stderr go to a log file; results travel on a separate pipe.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import selectors
import subprocess
import sys
import tempfile
import time
import traceback
import unittest

ROOT = Path(__file__).resolve().parent.parent
DURATIONS = ROOT / "scripts" / "test_durations.json"


def flatten(suite):
    for item in suite:
        if isinstance(item, unittest.TestSuite):
            yield from flatten(item)
        else:
            yield item


def discover():
    loader = unittest.TestLoader()
    suite = loader.discover(str(ROOT), top_level_dir=str(ROOT))
    tests = list(flatten(suite))
    broken = [t for t in tests if type(t).__module__ == "unittest.loader"]
    if loader.errors or broken:
        for err in loader.errors:
            print(err, file=sys.stderr)
        unittest.TextTestRunner(stream=sys.stderr, verbosity=2).run(unittest.TestSuite(broken))
        raise SystemExit("test discovery failed")
    ids = [t.id() for t in tests]
    if len(ids) != len(set(ids)):
        raise SystemExit("duplicate test ids")
    return ids


# ---------------------------------------------------------------- worker side

def _format(err):
    return "".join(traceback.format_exception(*err))


ORDER = ["ok", "skipped", "expected_failure", "unexpected_success", "failure", "error"]


class _Result(unittest.TestResult):
    def __init__(self):
        super().__init__()
        self.outcome = "ok"
        self.detail = ""

    def set(self, outcome, detail=""):
        if ORDER.index(outcome) >= ORDER.index(self.outcome):
            self.outcome = outcome
        self.detail = (self.detail + "\n" + detail).strip()

    def addError(self, test, err):
        super().addError(test, err)
        self.set("error", _format(err))

    def addFailure(self, test, err):
        super().addFailure(test, err)
        self.set("failure", _format(err))

    def addSubTest(self, test, subtest, err):
        super().addSubTest(test, subtest, err)
        if err is not None:
            kind = "failure" if err[0] is not None and issubclass(err[0], test.failureException) else "error"
            self.set(kind, f"{subtest}\n" + _format(err))

    def addSkip(self, test, reason):
        super().addSkip(test, reason)
        self.set("skipped", reason)

    def addExpectedFailure(self, test, err):
        super().addExpectedFailure(test, err)
        self.set("expected_failure")

    def addUnexpectedSuccess(self, test):
        super().addUnexpectedSuccess(test)
        self.set("unexpected_success")


def worker(result_fd):
    out = os.fdopen(result_fd, "w", buffering=1)
    loader = unittest.TestLoader()
    for line in sys.stdin:
        name = line.strip()
        if not name:
            continue
        print(f"\n===== {name}", flush=True)
        start = time.perf_counter()
        result = _Result()
        try:
            loader.loadTestsFromName(name)(result)
        except BaseException:  # noqa: BLE001 - a crash while loading counts as a test error
            result.set("error", traceback.format_exc())
        sys.stdout.flush()
        sys.stderr.flush()
        out.write(json.dumps({"id": name, "outcome": result.outcome, "seconds": time.perf_counter() - start, "detail": result.detail}) + "\n")
    return 0


# ---------------------------------------------------------------- parent side


def interpreter_flags():
    flags = [f"-W{w}" for w in sys.warnoptions]
    return flags + [f"-X{k}" if v is True else f"-X{k}={v}" for k, v in sys._xoptions.items()]


class Worker:
    def __init__(self, index, logdir):
        self.index = index
        self.log_path = logdir / f"worker-{index}-{time.monotonic_ns()}.log"
        self.log = open(self.log_path, "wb")
        read_fd, write_fd = os.pipe()
        path = os.pathsep.join(filter(None, [str(ROOT), os.environ.get("PYTHONPATH")]))
        self.proc = subprocess.Popen(
            [sys.executable, *interpreter_flags(), str(Path(__file__).resolve()), "--worker", str(write_fd)],
            cwd=ROOT,
            stdin=subprocess.PIPE,
            stdout=self.log,
            stderr=subprocess.STDOUT,
            pass_fds=(write_fd,),
            env={**os.environ, "PYTHONPATH": path},
            text=True,
        )
        os.close(write_fd)
        self.results = os.fdopen(read_fd, "r")
        self.current = None
        self.started = 0.0
        self.offset = 0

    def send(self, name):
        self.offset = self.log_path.stat().st_size
        self.current, self.started = name, time.perf_counter()
        stdin = self.proc.stdin
        assert stdin is not None
        stdin.write(name + "\n")
        stdin.flush()

    def output(self):
        with open(self.log_path, "rb") as f:
            f.seek(self.offset)
            return f.read().decode(errors="replace")

    def close(self):
        try:
            if self.proc.stdin is not None:
                self.proc.stdin.close()
        except OSError:
            pass
        self.proc.wait()
        self.results.close()
        self.log.close()


def lpt(ids, weights, bins):
    """Longest-processing-time-first partition; identical on every shard."""
    loads = [0.0] * bins
    groups = [[] for _ in range(bins)]
    for name in sorted(ids, key=lambda n: (-weights[n], n)):
        i = min(range(bins), key=lambda b: (loads[b], b))
        loads[i] += weights[name]
        groups[i].append(name)
    return groups


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--worker", type=int, help=argparse.SUPPRESS)
    p.add_argument("-j", "--jobs", default="auto", help="worker processes (default: CPU count)")
    p.add_argument("--shard", default="1/1", help="K/N: run the K-th of N duration-balanced shards")
    p.add_argument("--record", type=Path, help="write measured durations (JSON) to this file")
    p.add_argument("--list", action="store_true", help="print the selected test ids and exit")
    p.add_argument("-k", action="append", default=[], help="only run test ids containing this substring")
    p.add_argument("--modules", default="", help="space-separated test modules to run (default: all discovered)")
    args = p.parse_args()
    if args.worker is not None:
        return worker(args.worker)

    t0 = time.perf_counter()
    ids = discover()
    if args.modules.strip():
        wanted = set(args.modules.split())
        unknown = wanted - {i.rsplit(".", 2)[0] for i in ids}
        if unknown:
            raise SystemExit(f"unknown test modules: {sorted(unknown)}")
        ids = [i for i in ids if i.rsplit(".", 2)[0] in wanted]
    if args.k:
        ids = [i for i in ids if any(s in i for s in args.k)]
    known = json.loads(DURATIONS.read_text()) if DURATIONS.exists() else {}
    default = sorted(known.values())[len(known) // 2] if known else 1.0
    weights = {i: float(known.get(i, default)) for i in ids}
    k, n = (int(x) for x in args.shard.split("/"))
    if not 1 <= k <= n:
        raise SystemExit("--shard must be K/N with 1 <= K <= N")
    ids = lpt(ids, weights, n)[k - 1]
    if args.list:
        print("\n".join(ids))
        return 0
    jobs = (os.cpu_count() or 1) if args.jobs == "auto" else int(args.jobs)
    jobs = max(1, min(jobs, len(ids) or 1))
    expected = sum(weights[i] for i in ids)
    print(f"[run_tests] {len(ids)} tests, shard {k}/{n}, {jobs} workers, ~{expected:.0f}s of recorded test time", flush=True)

    pending = sorted(ids, key=lambda i: (-weights[i], i))
    results = {}
    logdir = Path(tempfile.mkdtemp(prefix="run_tests-"))
    sel = selectors.DefaultSelector()
    workers = []

    def start(index):
        wk = Worker(index, logdir)
        sel.register(wk.results, selectors.EVENT_READ, wk)
        return wk

    def feed(wk):
        if pending:
            wk.send(pending.pop(0))
        else:
            wk.current = None

    try:
        for i in range(jobs):
            workers.append(start(i))
            feed(workers[-1])
        while any(wk.current for wk in workers):
            for key, _ in sel.select(timeout=5):
                wk = key.data
                line = wk.results.readline()
                if line:
                    r = json.loads(line)
                else:  # the worker process died while running wk.current
                    code = wk.proc.wait()
                    r = {"id": wk.current, "outcome": "error", "seconds": time.perf_counter() - wk.started,
                         "detail": f"worker process exited with status {code}"}
                r["output"] = wk.output()
                if not line:
                    sel.unregister(wk.results)
                    wk.close()
                    wk = workers[wk.index] = start(wk.index)
                results[r["id"]] = r
                mark = {"ok": "ok", "skipped": "skip", "expected_failure": "xfail"}.get(r["outcome"], r["outcome"].upper())
                print(f"{mark:>8} {r['seconds']:7.2f}s  {r['id']}", flush=True)
                feed(wk)
    finally:
        for wk in workers:
            try:
                sel.unregister(wk.results)
            except (KeyError, ValueError):
                pass
            wk.close()

    bad = [r for r in results.values() if r["outcome"] in ("failure", "error", "unexpected_success")]
    for r in bad:
        print("=" * 70 + f"\n{r['outcome'].upper()}: {r['id']}\n" + "-" * 70, file=sys.stderr)
        print(r["output"][-20000:], file=sys.stderr)
        print(r["detail"], file=sys.stderr)
    if args.record:
        args.record.write_text(json.dumps({i: round(r["seconds"], 3) for i, r in sorted(results.items())}, indent=1) + "\n")
    slow = sorted(results.values(), key=lambda r: -r["seconds"])[:8]
    print("[run_tests] slowest: " + ", ".join(f"{r['id'].rsplit('.', 1)[-1]} {r['seconds']:.1f}s" for r in slow))
    skipped = sum(r["outcome"] == "skipped" for r in results.values())
    missing = set(ids) - set(results)
    print(f"Ran {len(results)} tests in {time.perf_counter() - t0:.1f}s ({jobs} workers, skipped={skipped})")
    if missing:
        print(f"{len(missing)} tests never ran: {sorted(missing)[:5]}", file=sys.stderr)
    if bad or missing:
        print(f"FAILED ({len(bad)} failing)", file=sys.stderr)
        return 1
    print("OK")
    return 0


if __name__ == "__main__":
    sys.exit(main())
