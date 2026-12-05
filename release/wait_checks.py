#!/usr/bin/env python3
"""Wait until the given workflows have passed for a commit.

A release tag does not repeat work: it requires the workspace tests and the
release candidate (test-key builds and container acceptance) to have passed for
the tagged commit on a branch of this repository. Pending runs are awaited;
a failed or cancelled run, or none at all, stops the release. Prints the state
on every poll and the id of the passing run of each workflow as
"<workflow>=<run id>" lines in GITHUB_OUTPUT.
"""

import argparse
import json
import os
import subprocess
import sys
import time


def runs(repo, workflow, sha):
    out = subprocess.check_output(
        ["gh", "api", f"repos/{repo}/actions/workflows/{workflow}/runs?head_sha={sha}&per_page=50"],
        text=True,
    )
    found = json.loads(out)["workflow_runs"]
    own = [r for r in found if r["head_repository"]["full_name"] == repo and r["event"] in ("push", "workflow_dispatch")]
    return sorted(own, key=lambda r: (r["created_at"], r["run_attempt"]), reverse=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--repo", default=os.environ.get("GITHUB_REPOSITORY"))
    p.add_argument("--sha", default=os.environ.get("GITHUB_SHA"))
    p.add_argument("--workflow", action="append", required=True, help="workflow file name, e.g. test.yml")
    p.add_argument("--appear-timeout", type=float, default=180, help="seconds to wait for a run to be created")
    p.add_argument("--timeout", type=float, default=2700, help="seconds to wait in total")
    p.add_argument("--interval", type=float, default=15)
    args = p.parse_args()
    start = time.monotonic()
    passed = {}
    while True:
        waiting = []
        for wf in args.workflow:
            if wf in passed:
                continue
            found = runs(args.repo, wf, args.sha)
            good = [r for r in found if r["conclusion"] == "success"]
            if good:
                passed[wf] = good[0]["id"]
                print(f"{wf}: passed in run {good[0]['html_url']}", flush=True)
                continue
            active = [r for r in found if r["status"] != "completed"]
            if active:
                r = active[0]
                waiting.append(f"{wf}: {r['status']} {r['html_url']}")
                continue
            if found:
                r = found[0]
                print(f"{wf}: {r['conclusion']} for {args.sha} in {r['html_url']}; fix it or re-run it before tagging", file=sys.stderr)
                return 1
            if time.monotonic() - start > args.appear_timeout:
                print(f"{wf}: no run for {args.sha}; push the commit to a branch of {args.repo} first", file=sys.stderr)
                return 1
            waiting.append(f"{wf}: no run yet")
        if not waiting:
            break
        elapsed = time.monotonic() - start
        print(f"[{elapsed:5.0f}s] waiting: " + "; ".join(waiting), flush=True)
        if elapsed > args.timeout:
            print("timed out", file=sys.stderr)
            return 1
        time.sleep(args.interval)
    target = os.environ.get("GITHUB_OUTPUT")
    lines = "".join(f"{wf.removesuffix('.yml')}={run}\n" for wf, run in passed.items())
    if target:
        with open(target, "a") as f:
            f.write(lines)
    else:
        sys.stdout.write(lines)
    return 0


if __name__ == "__main__":
    sys.exit(main())
