"""Run repository command-line scripts from tests without paying interpreter start-up each time.

Tests that drive scripts as subprocesses ("python scripts/x.py ...") spend most of each
call importing PyTorch. On Linux, run_script() forks the script from a "zygote": a plain
interpreter started the same way as the real subprocess would be, which has imported only
third-party libraries (torch, numpy) and nothing from this repository. The forked child
applies the caller's working directory and environment, re-seeds global random state,
runs the script as __main__ and reports its exit status and output exactly like
subprocess.run(). Anything the zygote cannot reproduce faithfully (other platforms,
stdin, timeouts, environment variables read when torch is imported) falls back to a
real subprocess, as does TENGEN_TEST_NO_ZYGOTE=1. TENGEN_TEST_ZYGOTE=1 enables it on other
POSIX systems for experiments.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
import threading

__all__ = ["run_script"]

# Variables that change how torch or numpy initialise when they are imported.
_IMPORT_SENSITIVE_PREFIXES = ("OMP_", "MKL_", "OPENBLAS_", "VECLIB_", "TORCH", "PYTORCH", "CUDA", "NUMEXPR", "KMP_", "LD_", "PYTHON")

_ZYGOTE = r'''
import json, os, sys
import numpy, torch  # the expensive imports every repository script repeats
ctl_in = os.fdopen(int(sys.argv[1]), "r")
ctl_out = os.fdopen(int(sys.argv[2]), "w", buffering=1)
ctl_out.write("ready\n")
for line in ctl_in:
    req = json.loads(line)
    pid = os.fork()
    if pid == 0:
        try:
            ctl_in.close(); ctl_out.close()
            fd = os.open(os.devnull, os.O_RDONLY); os.dup2(fd, 0); os.close(fd)
            for target, path in ((1, req["stdout"]), (2, req["stderr"])):
                fd = os.open(path, os.O_WRONLY | os.O_TRUNC); os.dup2(fd, target); os.close(fd)
            os.chdir(req["cwd"])
            os.environ.clear(); os.environ.update(req["env"])
            numpy.random.seed()
            import runpy
            argv = req["argv"]
            if argv[0] == "-m":
                sys.argv = [argv[1], *argv[2:]]
                sys.path[0] = os.getcwd()
                code = 0
                try:
                    runpy.run_module(argv[1], run_name="__main__", alter_sys=True)
                except SystemExit as e:
                    code = e.code
            else:
                sys.argv = list(argv)
                sys.path[0] = os.path.dirname(os.path.abspath(argv[0]))
                code = 0
                try:
                    runpy.run_path(argv[0], run_name="__main__")
                except SystemExit as e:
                    code = e.code
            if code is None:
                code = 0
            elif not isinstance(code, int):
                print(code, file=sys.stderr)
                code = 1
        except BaseException:
            import traceback
            traceback.print_exc()
            code = 1
        try:
            # Normal interpreter exit: join non-daemon threads, run atexit hooks, flush.
            import atexit, threading as _t
            _t._shutdown()
            atexit._run_exitfuncs()
        except BaseException:
            import traceback
            traceback.print_exc()
        finally:
            try:
                sys.stdout.flush(); sys.stderr.flush()
            finally:
                os._exit(code & 0xFF)
    _, status = os.waitpid(pid, 0)
    ctl_out.write(json.dumps({"status": status}) + "\n")
'''


class _Zygote:
    def __init__(self, env):
        self.env = dict(env)
        req_r, req_w = os.pipe()
        res_r, res_w = os.pipe()
        self.proc = subprocess.Popen(
            [sys.executable, "-c", _ZYGOTE, str(req_r), str(res_w)],
            pass_fds=(req_r, res_w),
            stdin=subprocess.DEVNULL,
            env=self.env,
        )
        os.close(req_r)
        os.close(res_w)
        self.requests = os.fdopen(req_w, "w", buffering=1)
        self.results = os.fdopen(res_r, "r")
        if self.results.readline().strip() != "ready":
            raise RuntimeError("zygote failed to start")
        self.lock = threading.Lock()

    def compatible(self, env):
        def sensitive(e):
            return {k: v for k, v in e.items() if k.startswith(_IMPORT_SENSITIVE_PREFIXES)}
        return self.proc.poll() is None and sensitive(env) == sensitive(self.env)

    def run(self, argv, cwd, env):
        with tempfile.TemporaryDirectory(prefix="zygote-") as td:
            out, err = os.path.join(td, "out"), os.path.join(td, "err")
            for p in (out, err):
                open(p, "wb").close()
            with self.lock:
                self.requests.write(json.dumps({"argv": argv, "cwd": cwd, "env": env, "stdout": out, "stderr": err}) + "\n")
                line = self.results.readline()
            if not line:
                raise RuntimeError("zygote exited")
            status = json.loads(line)["status"]
            code = os.waitstatus_to_exitcode(status)
            with open(out, "rb") as f:
                stdout = f.read()
            with open(err, "rb") as f:
                stderr = f.read()
        return code, stdout, stderr


_zygote: _Zygote | None = None


def _get_zygote(env):
    global _zygote
    if _zygote is None or not _zygote.compatible(env):
        if _zygote is not None:
            _zygote.proc.kill()
        _zygote = _Zygote(env)
    return _zygote


def run_script(args, *, cwd=None, capture_output=False, text=False, check=False, **kwargs):
    """subprocess.run() for "[sys.executable, script.py | -m module, *args]"."""
    args = [os.fspath(a) for a in args]
    env = dict(kwargs.pop("env", None) or os.environ)
    usable = (
        (sys.platform == "linux" or os.environ.get("TENGEN_TEST_ZYGOTE") == "1")
        and os.environ.get("TENGEN_TEST_NO_ZYGOTE") != "1"
        and not kwargs
        and capture_output
        and len(args) >= 2
        and args[0] == sys.executable
        and (args[1].endswith(".py") or (args[1] == "-m" and len(args) >= 3))
    )
    if not usable:
        return subprocess.run(args, cwd=cwd, capture_output=capture_output, text=text, check=check, env=env, **kwargs)
    script = args[1:]
    if script[0] != "-m":
        script[0] = os.path.abspath(os.path.join(cwd or os.getcwd(), script[0]))
    code, stdout, stderr = _get_zygote(env).run(script, os.path.abspath(cwd or os.getcwd()), env)
    if text:
        stdout, stderr = stdout.decode(errors="replace"), stderr.decode(errors="replace")
    result = subprocess.CompletedProcess(args, code, stdout, stderr)
    if check:
        result.check_returncode()
    return result
