"""Pack or restore portable, sparse JSON standard data for the inference CLI."""

import argparse
import gzip
import json
from pathlib import Path

import numpy as np

from inference import inputs
from reference import report


def pack(directory, path, cuda_report):
    m, tokens, legal, tau = inputs(directory)
    origin = json.loads((directory / "positions.json").read_text())
    cuda = json.loads(cuda_report.read_text())
    if cuda["precision"] != "float16" or cuda["rows"] != m["n"]:
        raise ValueError("CUDA report and fixture dimensions/precision differ")
    with np.load(directory / "reference.npz", allow_pickle=False) as ref:
        rows = []
        for i, src in enumerate(origin):
            ids = np.flatnonzero(legal[i])
            rows.append(
                dict(
                    **src,
                    tokens=tokens[i].tolist(),
                    legal=ids.tolist(),
                    tau=float(tau[i]),
                    log_pi=ref["log_pi"][i, ids].tolist(),
                    **{
                        k: float(ref[k][i])
                        for k in (
                            "value",
                            "draw",
                            "tol_float32",
                            "tol_float16",
                            "row_tol_float16",
                        )
                    },
                )
            )
    data = json.dumps(
        dict(manifest=m, rows=rows, cuda_fp16=cuda),
        allow_nan=False,
        separators=(",", ":"),
    )
    path.write_bytes(gzip.compress(data.encode(), mtime=0))


def unpack(path, out):
    data = json.loads(gzip.decompress(path.read_bytes()))
    m, rows = data["manifest"], data["rows"]
    n, a = m["n"], m["n_actions"]
    out.mkdir(parents=True, exist_ok=False)
    legal = np.zeros((n, a), "u1")
    lp = np.full((n, a), -np.inf, "<f4")
    for i, row in enumerate(rows):
        legal[i, row["legal"]] = 1
        lp[i, row["legal"]] = row["log_pi"]
    legal.tofile(out / "legal.u8")
    np.array([row["tokens"] for row in rows], "u1").tofile(out / "tokens.u8")
    np.array([row["tau"] for row in rows], "<f4").tofile(out / "tau.f32")
    np.savez_compressed(
        out / "reference.npz",
        log_pi=lp,
        **{
            k: np.array([row[k] for row in rows], "<f8" if "tol_" in k else "<f4")
            for k in ("value", "draw", "tol_float32", "tol_float16", "row_tol_float16")
        },
    )
    report(m, out / "manifest.json")
    report(
        [{k: r[k] for k in ("game_digest", "ply", "categories")} for r in rows],
        out / "positions.json",
    )
    report(data["cuda_fp16"], out / "cuda-fp16.json")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    sub = cli.add_subparsers(dest="action", required=True)
    p = sub.add_parser("pack")
    p.add_argument("directory", type=Path)
    p.add_argument("cuda_report", type=Path)
    p.add_argument("file", type=Path)
    u = sub.add_parser("unpack")
    u.add_argument("file", type=Path)
    u.add_argument("directory", type=Path)
    args = cli.parse_args()
    if args.action == "pack":
        pack(args.directory, args.file, args.cuda_report)
    else:
        unpack(args.file, args.directory)
