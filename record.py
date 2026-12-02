"""Run recorder: the one way a run writes down what it did.

Everything the board shows comes from the files written here (contract: RECORDS.md).
Standard library only, so the same module can run on a laptop, a home GPU box, Colab,
or a community volunteer's machine.
"""
from __future__ import annotations

import datetime as dt
import json
import os
import re
import tempfile

SCHEMA = 1
STAGES = ("queued", "preparing", "training", "evaluating", "judged")
KINDS = ("baseline", "repeat", "experiment", "match", "selfplay", "probe")
DECISIONS = ("baseline", "repeat", "calibration", "keep", "discard", "inconclusive", "pass", "fail")
ID_RE = re.compile(r"^[a-z0-9][a-z0-9.-]*$")


def now() -> str:
    return dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds")


def _write_json(path: str, obj) -> None:
    """Atomic replace, so a reader never sees a half-written file."""
    fd, tmp = tempfile.mkstemp(dir=os.path.dirname(path), suffix=".tmp")
    with os.fdopen(fd, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=1)
        f.write("\n")
    os.replace(tmp, path)


def notice(root: str, text: str, at: str | None = None) -> None:
    """A dated, plain-language note for humans: restarts, mistakes, changes of plan."""
    os.makedirs(root, exist_ok=True)
    with open(os.path.join(root, "notices.jsonl"), "a", encoding="utf-8") as f:
        f.write(json.dumps({"at": at or now(), "text": text}, ensure_ascii=False) + "\n")


class Run:
    def __init__(self, root: str, data: dict):
        self.dir = os.path.join(root, "runs", data["id"])
        self.data = data

    @classmethod
    def create(cls, root: str, run_id: str, *, title: str, track: str, contributor: str,
               backend: str, device: str, kind: str = "experiment", change: str = "",
               idea: str | None = None, sources: list[str] | None = None,
               parent: str | None = None, at: str | None = None) -> "Run":
        if not ID_RE.match(run_id):
            raise ValueError(f"bad run id: {run_id!r}")
        if kind not in KINDS:
            raise ValueError(f"kind must be one of {KINDS}")
        at = at or now()
        run = cls(root, {
            "schema": SCHEMA, "id": run_id, "title": title, "kind": kind, "track": track,
            "change": change, "idea": idea, "sources": list(sources or []), "parent": parent,
            "contributor": contributor,
            "compute": {"backend": backend, "device": device, "seconds": 0.0,
                        "energy_wh": None, "cost": None, "currency": "CNY", "cost_basis": ""},
            "status": "queued", "stage": "queued", "stages": [{"name": "queued", "at": at}],
            "progress": None, "metrics": {}, "verdict": None, "error": None,
            "created_at": at, "started_at": None, "finished_at": None,
        })
        os.makedirs(run.dir, exist_ok=False)
        run._save()
        return run

    def _save(self) -> None:
        _write_json(os.path.join(self.dir, "run.json"), self.data)

    def stage(self, name: str, at: str | None = None) -> None:
        if name not in STAGES:
            raise ValueError(f"stage must be one of {STAGES}")
        at = at or now()
        d = self.data
        d["stage"] = name
        d["stages"].append({"name": name, "at": at})
        if name != "queued" and d["status"] == "queued":
            d["status"], d["started_at"] = "running", at
        self._save()

    def progress(self, done: float, total: float, unit: str) -> None:
        self.data["progress"] = {"done": done, "total": total, "unit": unit}
        self._save()

    def point(self, step: int, seconds: float, values: dict[str, float]) -> None:
        """One point of the live curve. `values` is name -> number; names are free-form."""
        with open(os.path.join(self.dir, "curve.jsonl"), "a", encoding="utf-8") as f:
            f.write(json.dumps({"step": step, "seconds": round(seconds, 2), "values": values}) + "\n")

    def finish(self, metrics: dict[str, float], *, seconds: float, energy_wh: float | None = None,
               cost: float | None = None, cost_basis: str = "", verdict: dict | None = None,
               at: str | None = None) -> None:
        if verdict is not None and verdict.get("decision") not in DECISIONS:
            raise ValueError(f"verdict.decision must be one of {DECISIONS}")
        at = at or now()
        d = self.data
        d["metrics"] = metrics
        d["compute"].update(seconds=seconds, energy_wh=energy_wh, cost=cost, cost_basis=cost_basis)
        d["verdict"] = verdict
        d["status"], d["stage"], d["finished_at"] = "finished", "judged", at
        d["stages"].append({"name": "judged", "at": at})
        self._save()

    def crash(self, reason: str, *, seconds: float = 0.0, cost: float | None = None,
              cost_basis: str = "", at: str | None = None) -> None:
        d = self.data
        d["status"], d["error"], d["finished_at"] = "crashed", reason, at or now()
        d["compute"].update(seconds=seconds, cost=cost, cost_basis=cost_basis)
        self._save()
