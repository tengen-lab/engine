#!/usr/bin/env python3
"""Sync verified release files to the immutable R2 release bucket concurrently.

All per-file presence checks, uploads, and read-back SHA-256 verifications run in
parallel so publishing a release is bounded by the single largest file rather than
the sum of all assets.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import os
from pathlib import Path
import subprocess
import sys
import time
import urllib.error
import urllib.request


USER_AGENT = "tengen-release-sync/1.0"


def sha256_file(path: Path) -> str:
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def http_head_status(url: str, *, timeout: float = 30.0) -> int:
    req = urllib.request.Request(url, method="HEAD", headers={"User-Agent": USER_AGENT})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return resp.status
    except urllib.error.HTTPError as exc:
        return exc.code


def http_sha256(url: str, *, retries: int = 3, timeout: float = 120.0) -> str:
    last_err: Exception | None = None
    for attempt in range(retries):
        try:
            h = hashlib.sha256()
            req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                if resp.status != 200:
                    raise RuntimeError(f"GET {url} returned HTTP {resp.status}")
                while chunk := resp.read(1024 * 1024):
                    h.update(chunk)
            return h.hexdigest()
        except Exception as exc:
            last_err = exc
            if attempt + 1 < retries:
                time.sleep(1.5 * (attempt + 1))
    raise RuntimeError(f"failed to fetch {url}: {last_err}") from last_err


def aws_env() -> dict[str, str]:
    env = dict(os.environ)
    env.setdefault("AWS_DEFAULT_REGION", "auto")
    # R2 rejects the CRC checksums newer AWS CLI versions send by default.
    env.setdefault("AWS_REQUEST_CHECKSUM_CALCULATION", "when_required")
    env.setdefault("AWS_RESPONSE_CHECKSUM_VALIDATION", "when_required")
    return env


def sync_one(
    name: str,
    *,
    directory: Path,
    version: str,
    site: str,
    bucket: str,
    endpoint: str,
    env: dict[str, str],
) -> tuple[str, str, str]:
    local_path = directory / name
    want = sha256_file(local_path)
    url = f"{site.rstrip('/')}/releases/download/v{version}/{name}"
    code = http_head_status(url)
    if code == 200:
        got = http_sha256(url)
        if got != want:
            raise RuntimeError(f"v{version}/{name} is already on the site with different content")
        return ("present", name, want)
    if code != 404:
        raise RuntimeError(f"unexpected HTTP {code} for {url}")
    subprocess.run(
        [
            "aws",
            "s3",
            "cp",
            str(local_path),
            f"s3://{bucket}/v{version}/{name}",
            "--endpoint-url",
            endpoint,
            "--only-show-errors",
        ],
        check=True,
        env=env,
    )
    return ("uploaded", name, want)


def verify_one(name: str, want: str, *, version: str, site: str) -> None:
    url = f"{site.rstrip('/')}/releases/download/v{version}/{name}"
    got = http_sha256(url)
    if got != want:
        raise RuntimeError(f"site serves a different {name}: got {got}, want {want}")


def promote_latest(
    *,
    directory: Path,
    version: str,
    site: str,
    bucket: str,
    endpoint: str,
    env: dict[str, str],
    poll_interval: float = 2.0,
    max_wait: float = 200.0,
) -> None:
    subprocess.run(
        [
            "aws",
            "s3",
            "cp",
            "-",
            f"s3://{bucket}/latest",
            "--endpoint-url",
            endpoint,
            "--only-show-errors",
        ],
        input=f"{version}\n".encode(),
        check=True,
        env=env,
    )
    want = sha256_file(directory / "latest.json")
    latest_url = f"{site.rstrip('/')}/releases/latest/download/latest.json"
    deadline = time.monotonic() + max_wait
    attempt = 0
    while True:
        attempt += 1
        got = http_sha256(latest_url, retries=1)
        print(f"[{attempt}] site latest.json {got} (want {want})", flush=True)
        if got == want:
            print(f"site now serves v{version} as current", flush=True)
            return
        if time.monotonic() >= deadline:
            raise SystemExit(
                f"the site still serves another current version after {int(max_wait)} s (60 s cache expected)"
            )
        time.sleep(poll_interval)


def sync_release(
    *,
    directory: Path,
    files: list[str],
    version: str,
    site: str,
    bucket: str,
    endpoint: str,
    promote: bool = False,
    env: dict[str, str] | None = None,
    poll_interval: float = 2.0,
    max_wait: float = 200.0,
) -> None:
    run_env = aws_env() if env is None else env
    workers = max(1, min(len(files), 6))
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futs = [
            pool.submit(
                sync_one,
                name,
                directory=directory,
                version=version,
                site=site,
                bucket=bucket,
                endpoint=endpoint,
                env=run_env,
            )
            for name in files
        ]
        results = [f.result() for f in futs]

    uploaded: list[tuple[str, str]] = []
    for status, name, want in results:
        print(f"{status:8s} {name}", flush=True)
        if status == "uploaded":
            uploaded.append((name, want))

    if uploaded:
        with ThreadPoolExecutor(max_workers=max(1, min(len(uploaded), 6))) as pool:
            vfuts = [
                pool.submit(verify_one, name, want, version=version, site=site)
                for name, want in uploaded
            ]
            for f in vfuts:
                f.result()

    print(f"all files of v{version} are served by {site}", flush=True)
    if promote:
        promote_latest(
            directory=directory,
            version=version,
            site=site,
            bucket=bucket,
            endpoint=endpoint,
            env=run_env,
            poll_interval=poll_interval,
            max_wait=max_wait,
        )


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dir", required=True, type=Path)
    p.add_argument("--files", required=True, type=Path)
    p.add_argument("--version", required=True)
    p.add_argument("--promote", action="store_true")
    p.add_argument("--site", default=os.environ.get("SITE", "https://tengen.atoma.one"))
    p.add_argument("--bucket", default=os.environ.get("BUCKET", "tengen-releases"))
    p.add_argument("--endpoint", default=os.environ.get("R2_ENDPOINT", ""))
    args = p.parse_args(argv)

    for var in ("AWS_ACCESS_KEY_ID", "AWS_SECRET_ACCESS_KEY"):
        if not os.environ.get(var):
            raise SystemExit(f"{var} secret is missing")
    if not args.endpoint:
        raise SystemExit("R2_ENDPOINT secret is missing")

    files = [line.strip() for line in args.files.read_text().splitlines() if line.strip()]
    sync_release(
        directory=args.dir.resolve(),
        files=files,
        version=args.version,
        site=args.site,
        bucket=args.bucket,
        endpoint=args.endpoint,
        promote=args.promote,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
