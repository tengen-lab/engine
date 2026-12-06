"""Build two test-key releases and exercise intact and damaged updates in clean Linux containers."""

import argparse
import base64
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import subprocess
import tempfile
import time
import uuid

from sign import generate_mldsa65_keypair, sign
from version import parse_version

FIRST_VERSION = "1"
SECOND_VERSION = "0.2.0"
SECOND_RELEASE = str(parse_version(SECOND_VERSION).release)

HERE = Path(__file__).resolve().parent
UBUNTU = "ubuntu:22.04@sha256:b682e31336cc8e0a73ed91ab32b7a95e32591c5ff09994490a20accf9b3600f9"
DEBIAN = "debian:12-slim@sha256:311f7a192fd9a92b165a86b32fa3aae9005b11849bfb1db2d4fd784559ee464f"
ROCKY = "rockylinux/rockylinux:9-minimal@sha256:c266f8ca78d9824161314dce5979c6929ece3723cb9f3a73ff0acbba357685d4"
HUB = "python:3.12-slim-bookworm@sha256:1475c4f5b6bcb7d35e57661d6f5d7429ec4041275633c15f2b49350ac898276d"


def cmd(*args, **kw):
    return subprocess.check_output(args, text=True, **kw).strip()


def container_test(root, official, os_name, image, driver):
    prefix = "tengen-test-" + uuid.uuid4().hex[:12]
    server = prefix + "-hub"
    test = prefix + "-client"
    for name in ("results.json", "failure", "refuse-once"):
        (root / name).unlink(missing_ok=True)
    (root / "latest").write_text("1")
    docker = lambda *args: cmd("docker", *args)

    def inside(script, *, ok=True, user="65534"):
        p = subprocess.run(
            ["docker", "exec", "-u", user, test, "sh", "-eu", "-c", script],
            text=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
        )
        print(p.stdout, flush=True)
        if ok != (p.returncode == 0):
            raise AssertionError((script, p.returncode))
        return p.stdout.strip()

    try:
        with ThreadPoolExecutor(max_workers=2) as pool:
            list(pool.map(lambda img: cmd("docker", "pull", "-q", img), (HUB, image)))
        docker(
            "run",
            "-d",
            "--name",
            server,
            "-v",
            f"{root}:/fixture",
            "-v",
            f"{HERE}:/test:ro",
            HUB,
            "python",
            "/test/acceptance_hub.py",
            "/fixture",
        )
        docker(
            "run",
            "-d",
            "--network",
            "container:" + server,
            "--name",
            test,
            "-v",
            f"{official}:/official:ro",
            "-v",
            f"{HERE}:/test:ro",
            "--tmpfs",
            "/scarce:rw,exec,mode=1777,size=1m",
            "-e",
            "HOME=/tmp/test-user",
            "-e",
            "TENGEN_RELEASE_BASE=http://127.0.0.1:18763",
            "-e",
            "OMP_NUM_THREADS=1",
            "-e",
            "NO_PROXY=127.0.0.1,localhost",
            image,
            "sleep",
            "7200",
        )
        inside("mkdir -p /tmp/test-user; chown 65534 /tmp/test-user", user="0")
        if image != ROCKY:
            inside(
                "apt-get update -qq && apt-get install -y -qq --no-install-recommends curl ca-certificates",
                user="0",
            )
        inside(
            'for x in python python3 rustc cargo cc gcc clang ld nvcc; do ! command -v "$x" || exit 1; done'
        )
        version = json.loads((official / "manifest.json").read_bytes())
        assert (
            inside("/official/tengen-x86_64-unknown-linux-gnu release-info")
            == f"{version['release']} {version['client_version']}"
        )
        start = time.monotonic()
        net = lambda: int(inside("cat /sys/class/net/eth0/statistics/rx_bytes"))
        before = net()
        install = "curl -fsSL http://127.0.0.1:18763/latest/download/install.sh | sh"
        inside(install)
        cli = '"$HOME/.local/bin/tengen"'
        inside(cli + " login --hub http://127.0.0.1:18763 --token local-acceptance")
        once = cli + " join --driver " + driver + " --device cpu --once"
        inside(once)
        inside(once)
        elapsed = time.monotonic() - start
        results = json.loads((root / "results.json").read_text())
        assert [r["kind"] for r in results] == [
            "learn_done",
            "self_play_done",
        ] and results[-1]["games_count"] > 0
        size = net() - before
        snapshot = json.loads(
            docker(
                "exec",
                server,
                "python",
                "-c",
                "import urllib.request;print(urllib.request.urlopen('http://127.0.0.1:18763/state').read().decode())",
            )
        )
        lease = snapshot["first_lease"]
        print(
            f"PASS {os_name} cold install to first lease {lease['at'] - start:.2f}s, "
            f"{lease['rx'] - before} external network bytes and {lease['mirror_bytes']} signed release mirror bytes; "
            f"first game finished at {elapsed:.2f}s ({size} external bytes)",
            flush=True,
        )
        if driver == "pytorch":
            inside("sh /test/verify_launcher.sh")
        inside(install)
        running = 'readlink "$HOME/.local/share/tengen/current"'
        old = inside(running)
        (root / "latest").write_text(SECOND_VERSION)
        signed = root / SECOND_VERSION / "latest.json"
        original = signed.read_bytes()
        damaged = json.loads(original)
        damaged["signature"] = base64.b64encode(bytes(64)).decode()
        signed.write_text(json.dumps(damaged))
        setup = cli + " setup --driver " + driver + " --device cpu"
        try:
            err = inside(setup, ok=False)
            assert "signature" in err.lower() and inside(running) == old
            # Also verify corrupted and missing ML-DSA-65 signatures are rejected.
            bad_ml = json.loads(original)
            if "mldsa65_signature" in bad_ml:
                ml_raw = bytearray(base64.b64decode(bad_ml["mldsa65_signature"]))
                ml_raw[0] ^= 1
                bad_ml["mldsa65_signature"] = base64.b64encode(bytes(ml_raw)).decode()
                signed.write_text(json.dumps(bad_ml))
                err = inside(setup, ok=False)
                assert "signature" in err.lower() and inside(running) == old
                bad_ml.pop("mldsa65_signature")
                signed.write_text(json.dumps(bad_ml))
                err = inside(setup, ok=False)
                assert "signature" in err.lower() and inside(running) == old
        finally:
            signed.write_bytes(original)
        asset = (
            root
            / SECOND_VERSION
            / (
                f"engine-{SECOND_VERSION}.tar.zst"
                if driver == "pytorch"
                else "tengen-x86_64-unknown-linux-gnu"
            )
        )
        with asset.open("r+b") as f:
            first = f.read(1)
            f.seek(0)
            f.write(bytes([first[0] ^ 1]))
        try:
            err = inside(setup, ok=False)
            assert "SHA-256" in err and inside(running) == old
            inside(once)
        finally:
            with asset.open("r+b") as f:
                f.write(first)
        inside(
            'mkdir -p /scarce/home; ln -s "$(readlink "$HOME/.local/share/tengen/current")" /scarce/home/current'
        )
        err = inside("TENGEN_HOME=/scarce/home " + setup, ok=False)
        assert (
            "Insufficient disk space" in err
            and inside("readlink /scarce/home/current") == old
        )
        inside(f'mkdir "$HOME/.local/share/tengen/releases/v{SECOND_VERSION}-interrupted"')
        if driver == "pytorch":
            inside('cache=$(find "$HOME/.local/share/tengen/cache/cpython" -name "*.tar.gz"); '
                   'test -f "$cache"; printf x | dd of="$cache" bs=1 count=1 conv=notrunc status=none')
        (root / "latest").write_text(FIRST_VERSION)
        (root / "refuse-once").touch()
        inside(once)
        assert (
            inside(running) != old
            and inside(cli + " release-info").split()[0] == SECOND_RELEASE
            and inside(cli + " --version") == f"tengen {SECOND_VERSION}"
        )
        assert inside('readlink -f "$HOME/.local/share/tengen/previous"') == old
        inside(f'test ! -e "$HOME/.local/share/tengen/releases/v{SECOND_VERSION}-interrupted"')
        if driver == "pytorch":
            inside('root="$HOME/.local/share/tengen"; "$root/previous/venv/bin/python" -c "import torch"; '
                   'cache=$(find "$root/cache/cpython" -name "*.tar.gz"); '
                   f'echo "{version["cpython"]["sha256"]}  $cache" | sha256sum -c -')
        reports = json.loads((root / "results.json").read_text())
        assert len(reports) == 4 and reports[1]["model_rounds"] == [1]
        learned, played = reports[2:]
        assert learned["kind"] == "learn_done" and learned["new_round"] == 2
        assert [(v["shard_id"], v["outcome"]) for v in learned["shard_verdicts"]] == [("first", "ingested")]
        if driver == "pytorch":
            assert learned["samples_trained"] == 512
        assert played["kind"] == "self_play_done" and played["games_count"] > 0
        assert played["model_round"] == learned["new_round"] and played["model_rounds"] == [2]
        inside(cli + " doctor --device cpu")
        no_driver = inside(cli + " doctor --device cuda", ok=False)
        assert "NVIDIA driver not found" in no_driver and "Install or update" in no_driver
        print(
            f"PASS {os_name} signature rejection, damaged package and low-disk rollback, HTTP 426 update and next task",
            flush=True,
        )
    finally:
        subprocess.run(
            ["docker", "rm", "-f", test, server],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )


SYSTEMS = {
    "ubuntu": ("Ubuntu 22.04", UBUNTU, "rust-rollout"),
    "debian": ("Debian 12", DEBIAN, "rust-rollout"),
    "rocky": ("Rocky 9", ROCKY, "rust-rollout"),
    "ubuntu-pytorch": ("Ubuntu 22.04 PyTorch", UBUNTU, "pytorch"),
}
OFFICIAL_CHECK_IMAGES = {"Ubuntu 22.04": UBUNTU, "Debian 12": DEBIAN, "Rocky 9": ROCKY}


def build_fixtures(root):
    """Build and sign the two test-key releases the container tests update between."""
    # The throwaway signing keys exist only in this process. The workflow has no production key.
    secret = subprocess.check_output(["openssl", "genpkey", "-algorithm", "ED25519"])
    der = subprocess.check_output(
        ["openssl", "pkey", "-pubout", "-outform", "DER"], input=secret
    )
    key = base64.b64encode(der[-32:])
    mldsa_secret, mldsa_key = generate_mldsa65_keypair()
    root.mkdir(parents=True, exist_ok=True)
    public = root / "test.pub"
    public.write_bytes(key)
    mldsa_public = root / "test-mldsa65.pub"
    mldsa_public.write_text(mldsa_key + "\n")
    batch_specs = [f"{version}:{root / version}" for version in (FIRST_VERSION, SECOND_VERSION)]
    subprocess.run(
        ["bash", str(HERE / "build.sh"), "--batch", *batch_specs],
        env={
            **os.environ,
            "TENGEN_BUILD_KEY_FILE": str(public),
            "TENGEN_BUILD_MLDSA65_KEY_FILE": str(mldsa_public),
            "TENGEN_BUILD_CLIENT_PROFILE": "release-fast",
        },
        check=True,
    )
    for version in (FIRST_VERSION, SECOND_VERSION):
        out = root / version
        (out / "latest.json").write_text(
            json.dumps(
                sign(
                    out / "manifest.json",
                    secret,
                    key,
                    mldsa65_secret=mldsa_secret,
                    mldsa65_public=mldsa_key,
                )
            )
        )
    engines = {fixture_engine(root, v) for v in (FIRST_VERSION, SECOND_VERSION)}
    assert len(engines) == 1, "engine package differs across builds"


def fixture_engine(root, version):
    return json.loads((root / version / "manifest.json").read_bytes())["engine"]["sha256"]


def check_official(official, fixtures):
    """The official build carries the tested engine and its client runs on every system."""
    manifest = json.loads((official / "manifest.json").read_bytes())
    tested = fixture_engine(fixtures, FIRST_VERSION)
    assert manifest["engine"]["sha256"] == tested, (
        "official engine package differs from the one the acceptance builds tested"
    )
    expected = f"{manifest['release']} {manifest['client_version']}"

    def run_one(item):
        name, image = item
        got = cmd(
            "docker", "run", "--rm", "--platform", "linux/amd64", "-u", "65534",
            "-v", f"{official}:/official:ro", image,
            "/official/tengen-x86_64-unknown-linux-gnu", "release-info",
        )
        assert got == expected, (name, got, expected)
        return f"PASS {name} official client release-info {got}"

    with ThreadPoolExecutor(max_workers=len(OFFICIAL_CHECK_IMAGES)) as pool:
        for line in pool.map(run_one, OFFICIAL_CHECK_IMAGES.items()):
            print(line, flush=True)


def main():
    parser = argparse.ArgumentParser(
        description=__doc__,
        epilog="Without --fixtures, the test releases are built into a temporary directory.",
    )
    parser.add_argument(
        "unsigned_release", type=Path, nargs="?",
        help="official build to check against the tested engine (default: the first test release)",
    )
    parser.add_argument("--fixtures", type=Path, help="signed test releases; built here when missing")
    parser.add_argument("--build-only", action="store_true", help="only build the test releases")
    parser.add_argument("--official-only", action="store_true",
                        help="only compare the official engine with the fixtures and run its client on every system")
    parser.add_argument("--system", action="append", choices=sorted(SYSTEMS),
                        help="run only these container tests (default: all)")
    args = parser.parse_args()
    with tempfile.TemporaryDirectory() as td:
        root = (args.fixtures or Path(td)).resolve()
        if not all((root / v / "latest.json").is_file() for v in (FIRST_VERSION, SECOND_VERSION)):
            if args.official_only:
                raise SystemExit(f"no signed test releases in {root}")
            build_fixtures(root)
        if args.build_only:
            return
        official = (args.unsigned_release or root / FIRST_VERSION).resolve()
        if args.unsigned_release is not None:
            check_official(official, root)
        if args.official_only:
            return
        for name in args.system or SYSTEMS:
            container_test(root, official, *SYSTEMS[name])


if __name__ == "__main__":
    main()
