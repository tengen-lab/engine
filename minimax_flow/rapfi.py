from __future__ import annotations

import os
from pathlib import Path
import select
import subprocess
import tempfile
from time import monotonic


class RapfiGomocupPlayer:
    """Managed persistent Rapfi process via standard Gomocup stdin/stdout protocol."""

    def __init__(
        self,
        *,
        binary_path: str | Path,
        work_dir: str | Path | None = None,
        max_node: int = 16,
        timeout_turn_ms: int = 5000,
        threads: int = 1,
        rule: int = 0,  # 0 = Freestyle Gomoku (5 or more wins)
        cmd_timeout: float = 30.0,
    ) -> None:
        self.binary_path = str(Path(binary_path).resolve())
        self.work_dir = str(Path(work_dir).resolve() if work_dir is not None else Path(self.binary_path).parent)
        self.max_node = int(max_node)
        self.timeout_turn_ms = int(timeout_turn_ms)
        self.threads = int(threads)
        self.rule = int(rule)
        self.cmd_timeout = float(cmd_timeout)

        self.proc: subprocess.Popen[bytes] | None = None
        self._stderr_tmp = tempfile.NamedTemporaryFile(mode="w+", prefix="rapfi_err_", suffix=".log", delete=False)
        self._stderr_path = Path(self._stderr_tmp.name)
        self._rx_buf = bytearray()
        try:
            self.proc = subprocess.Popen(
                [self.binary_path],
                cwd=self.work_dir,
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=self._stderr_tmp,
                bufsize=0,
            )
            ok = self._expect_line(prefix_filter=("MESSAGE", "DEBUG", "INFO"), timeout=self.cmd_timeout, send="START 15")
            if not ok.upper().startswith("OK"):
                raise RuntimeError(f"Rapfi rejected START 15: {ok!r}")
            self._configure()
        except BaseException:
            self.close()
            raise

    def _send(self, line: str) -> None:
        assert self.proc.stdin is not None
        if self.proc.poll() is not None:
            raise RuntimeError(f"Rapfi exited unexpectedly with code {self.proc.returncode}")
        self.proc.stdin.write((line.strip() + "\n").encode("utf-8"))
        self.proc.stdin.flush()

    def _readline_timeout(self, deadline: float, cmd: str | None) -> str:
        assert self.proc.stdout is not None
        fd = self.proc.stdout.fileno()
        while True:
            nl = self._rx_buf.find(b"\n")
            if nl != -1:
                line = bytes(self._rx_buf[:nl + 1]).decode("utf-8", errors="replace")
                del self._rx_buf[:nl + 1]
                return line
            rem = deadline - monotonic()
            if rem <= 0:
                self.proc.kill()
                raise TimeoutError(f"Rapfi timed out waiting for response to {cmd!r}")
            ready, _, _ = select.select([fd], [], [], rem)
            if not ready:
                self.proc.kill()
                raise TimeoutError(f"Rapfi timed out waiting for response to {cmd!r}")
            chunk = os.read(fd, 4096)
            if not chunk:
                if self._rx_buf:
                    line = bytes(self._rx_buf).decode("utf-8", errors="replace")
                    self._rx_buf.clear()
                    return line
                raise RuntimeError(f"Rapfi EOF while awaiting response to {cmd!r}")
            self._rx_buf.extend(chunk)

    def _expect_line(self, *, prefix_filter: tuple[str, ...], timeout: float, send: str | None = None) -> str:
        if send is not None:
            self._send(send)
        deadline = monotonic() + timeout
        while True:
            raw = self._readline_timeout(deadline, send)
            s = raw.strip()
            if not s:
                continue
            up = s.upper()
            if any(up.startswith(p) for p in prefix_filter):
                continue
            if up.startswith("ERROR") or up.startswith("UNKNOWN"):
                raise RuntimeError(f"Rapfi protocol error on {send!r}: {s}")
            return s

    def _configure(self) -> None:
        self._send(f"INFO rule {self.rule}")
        self._send(f"INFO thread_num {self.threads}")
        self._send(f"INFO timeout_turn {self.timeout_turn_ms}")
        self._send("INFO timeout_match 0")
        if self.max_node > 0:
            self._send(f"INFO max_node {self.max_node}")

    def new_game(self) -> None:
        ok = self._expect_line(prefix_filter=("MESSAGE", "DEBUG", "INFO"), timeout=self.cmd_timeout, send="RESTART")
        if not ok.upper().startswith("OK"):
            raise RuntimeError(f"Rapfi rejected RESTART: {ok!r}")
        self._configure()

    def _parse_coord(self, resp: str) -> int:
        parts = resp.strip().split(",")
        if len(parts) != 2:
            raise RuntimeError(f"Unrecognized Rapfi move response: {resp!r}")
        x, y = int(parts[0]), int(parts[1])
        if not (0 <= x < 15 and 0 <= y < 15):
            raise RuntimeError(f"Rapfi move out of bounds: {x},{y}")
        return y * 15 + x

    def begin(self) -> int:
        resp = self._expect_line(prefix_filter=("MESSAGE", "DEBUG", "INFO"), timeout=self.cmd_timeout, send="BEGIN")
        return self._parse_coord(resp)

    def turn(self, opp_act: int) -> int:
        x, y = int(opp_act) % 15, int(opp_act) // 15
        resp = self._expect_line(prefix_filter=("MESSAGE", "DEBUG", "INFO"), timeout=self.cmd_timeout, send=f"TURN {x},{y}")
        return self._parse_coord(resp)

    def play_board_openings(self, moves: list[int]) -> int:
        """Send full alternating history `[m0, m1, ...]` where it is now Rapfi's turn; returns Rapfi's reply."""
        self._send("BOARD")
        # In Gomocup `BOARD`: 1 = engine's own stone (side to move at DONE!), 2 = opponent's stone.
        # Since players alternate starting with idx=0, whoever moved at `idx` matches Rapfi iff
        # `(len(moves) - idx) % 2 == 0`!
        n = len(moves)
        for idx, mv in enumerate(moves):
            x, y = int(mv) % 15, int(mv) // 15
            stone_code = 1 if ((n - idx) % 2 == 0) else 2
            self._send(f"{x},{y},{stone_code}")
        resp = self._expect_line(prefix_filter=("MESSAGE", "DEBUG", "INFO"), timeout=self.cmd_timeout, send="DONE")
        return self._parse_coord(resp)

    def close(self) -> None:
        try:
            if self.proc is not None and self.proc.poll() is None:
                try:
                    self._send("END")
                except Exception:
                    pass
                try:
                    self.proc.wait(timeout=3)
                except subprocess.TimeoutExpired:
                    self.proc.kill()
                    self.proc.wait(timeout=3)
        finally:
            for stream in (
                (getattr(self.proc, "stdin", None) if self.proc is not None else None),
                (getattr(self.proc, "stdout", None) if self.proc is not None else None),
            ):
                if stream is not None:
                    try:
                        stream.close()
                    except Exception:
                        pass
            try:
                self._stderr_tmp.close()
                self._stderr_path.unlink(missing_ok=True)
            except Exception:
                pass

    def __enter__(self) -> "RapfiGomocupPlayer":
        return self

    def yxshowforbid(self, black_sqs: list[int], white_sqs: list[int]) -> set[int]:
        """Query exact Rapfi forbidden points under current rule (must be Black's turn in YXBOARD)."""
        if self.rule != 4:
            raise ValueError(f"YXSHOWFORBID expects Rapfi rule=4 (Renju), got rule={self.rule}")
        self._send("YXBOARD")
        n_b, n_w = len(black_sqs), len(white_sqs)
        n_min = min(n_b, n_w)
        # First stone sets selfColor=BLACK when piece=1. Alternate B(1), W(2) cleanly.
        for i in range(n_min):
            bx, by = int(black_sqs[i]) % 15, int(black_sqs[i]) // 15
            wx, wy = int(white_sqs[i]) % 15, int(white_sqs[i]) // 15
            self._send(f"{bx},{by},1")
            self._send(f"{wx},{wy},2")
        for i in range(n_min, n_b):
            bx, by = int(black_sqs[i]) % 15, int(black_sqs[i]) // 15
            self._send(f"{bx},{by},1")
        if n_b > n_w and n_b > 0:
            # Put one harmless PASS via extra opponent if needed? No, Rapfi handles piece=1/2 directly,
            # though caller should ensure even ply so sideToMove() == BLACK!
            pass
        for i in range(n_min, n_w):
            wx, wy = int(white_sqs[i]) % 15, int(white_sqs[i]) // 15
            self._send(f"{wx},{wy},2")
        self._send("DONE")
        resp = self._expect_line(prefix_filter=("MESSAGE", "DEBUG", "INFO"), timeout=self.cmd_timeout, send="YXSHOWFORBID")
        up = resp.strip().upper()
        if not up.startswith("FORBID"):
            raise RuntimeError(f"Unexpected YXSHOWFORBID response: {resp!r}")
        payload = resp.strip()[6:].strip()
        if payload.endswith("."):
            payload = payload[:-1]
        out: set[int] = set()
        if len(payload) % 4 != 0:
            raise RuntimeError(f"Malformed FORBID coordinate string: {resp!r}")
        for k in range(0, len(payload), 4):
            cx = int(payload[k : k + 2])
            cy = int(payload[k + 2 : k + 4])
            out.add(cy * 15 + cx)
        return out

    def swap2board(self, moves: list[int]) -> tuple[str, list[int]]:
        """Send Gomocup SWAP2BOARD with existing moves and return ('SWAP'|'MOVE'|'ADD2'|'OPEN3', coords)."""
        self._send("SWAP2BOARD")
        # First move in SWAP2BOARD is BLACK (piece=1), then alternating (2, 1, ...)
        for idx, mv in enumerate(moves):
            x, y = int(mv) % 15, int(mv) // 15
            piece = 1 if (idx % 2 == 0) else 2
            self._send(f"{x},{y},{piece}")
        resp = self._expect_line(prefix_filter=("MESSAGE", "DEBUG", "INFO"), timeout=self.cmd_timeout, send="DONE").strip()
        up = resp.upper()
        if up == "SWAP":
            return "SWAP", []
        parts = [p for p in resp.split() if p]
        coords = [self._parse_coord(p) for p in parts]
        if len(coords) == 3 and len(moves) == 0:
            return "OPEN3", coords
        if len(coords) == 2:
            return "ADD2", coords
        return "MOVE", coords

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()
