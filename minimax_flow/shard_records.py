"""Typed wire representation of completed self-play games."""

import json
import zipfile

import numpy as np

SOURCES = ("initial", "random", "balanced", "book", "rgsc")
PRECISIONS = ("float32", "bfloat16", "float16")
DTYPES = {
    "meta_json": np.dtype("u1"),
    "games": np.dtype([("rule", "i1"), ("source", "u1"), ("start", "<u4"), ("length", "<u4"), ("result", "i1")]),
    "moves": np.dtype("<u2"),
    "rounds": np.dtype("<i8"),
    "steps": np.dtype(
        [
            ("mode", "u1"),
            ("precision", "u1"),
            ("edges", "<u4"),
            ("intra", "<u4"),
            ("pi_size", "<u4"),
            ("intra_size", "<u4"),
            ("value", "<f8"),
            ("weight", "<f4"),
        ]
    ),
    "edges": np.dtype([("parent", "<u4"), ("action", "<u2"), ("child", "<u4"), ("visits", "<u4")]),
    "policies": np.dtype("<f8"),
}


def pack_game(game, sl, terminal):
    rule = game.state_rule(sl["state"]) if game.name == "gomoku15_multirule" else 0
    record = {
        "games": [(rule, SOURCES.index(sl["source"]), sl["start_ply"], len(sl["moves"]), int(terminal))],
        "moves": sl["moves"],
        "rounds": sl["rounds"],
        "steps": [],
        "edges": [],
        "policies": [],
    }
    for i, search in enumerate(sl["searches"]):
        full = sl["is_full"][i]
        pi = search["policy"] if full else []
        inode = search.get("intra", 0)
        intra = sl["intra_pis"][i][sl["intra_masks"][i]] if inode else []
        edges = search.get("edges", [])
        mode = 2 if search.get("promoted") else int(full)
        record["steps"].append(
            (
                mode,
                PRECISIONS.index(search["precision"]),
                len(edges),
                inode,
                len(pi),
                len(intra),
                sl["vmix"][i],
                sl["intra_w"][i] if inode else 0,
            )
        )
        record["edges"].extend(edges)
        record["policies"].extend(pi)
        record["policies"].extend(intra)
    return {k: np.asarray(v, dtype=DTYPES[k]) for k, v in record.items()}


def encode(meta, records):
    return {
        k: np.frombuffer(json.dumps(meta, allow_nan=False).encode(), dtype=dt)
        if k == "meta_json"
        else np.concatenate([r[k] for r in records])
        if records
        else np.empty(0, dt)
        for k, dt in DTYPES.items()
    }


def limits(game, cfg, target):
    parallel = cfg.n_parallel_sp
    search = max(cfg.n_evals_full, cfg.n_evals_fast)
    # Last fast batch can promote every slot and every resulting new game can balance its opening.
    spent = target + parallel * (search + 1 + max(2, cfg.balanced_opening_candidates))
    plies = getattr(game, "max_moves", 0) or (
        2 * game.n_cells + 2 if game.name.startswith("othello") else game.n_cells
    )
    steps = spent + parallel * plies
    moves = steps + spent * max(plies, cfg.random_opening_max_plies)
    counts = dict(
        meta_json=4096 + parallel * 32,
        games=spent,
        moves=moves,
        rounds=moves,
        steps=steps,
        edges=2 * search * steps,
        policies=2 * game.n_actions * steps,
    )
    return spent, {k: n * DTYPES[k].itemsize + 1024 for k, n in counts.items()}


def read_shard(path, game, cfg, target):
    spent, caps = limits(game, cfg, target)
    with zipfile.ZipFile(path) as z:
        names = [k + ".npy" for k in DTYPES]
        infos = z.infolist()
        if sorted(i.filename for i in infos) != sorted(names):
            raise ValueError("archive member list differs from schema 2")
        if sum(i.file_size for i in infos) > sum(caps.values()):
            raise ValueError("archive total exceeds task limit")
        for i in infos:
            if i.file_size > caps[i.filename[:-4]]:
                raise ValueError(f"{i.filename} exceeds task limit ({i.file_size} bytes)")
        arrays = {}
        for k, dt in DTYPES.items():
            with z.open(k + ".npy") as member:
                if np.lib.format.read_magic(member) != (1, 0):
                    raise ValueError(f"invalid NPY version for {k}")
                shape, fortran, actual = np.lib.format.read_array_header_1_0(member, max_header_size=1024)
                if actual != dt or len(shape) != 1 or shape[0] < 0 or fortran:
                    raise ValueError(f"invalid dtype or dimensions for {k}")
                size = shape[0] * dt.itemsize
                if size != z.getinfo(k + ".npy").file_size - member.tell():
                    raise ValueError(f"invalid byte count for {k}")
                arrays[k] = np.frombuffer(member.read(), dtype=dt)
    meta = json.loads(arrays.pop("meta_json").tobytes())
    if type(meta) is not dict or meta.get("schema_version") != 2:
        raise ValueError("expected schema_version 2")
    for arr in (arrays["policies"], arrays["steps"]["value"], arrays["steps"]["weight"]):
        if not np.isfinite(arr).all():
            raise ValueError("non-finite search data")
    for k in ("actor_id", "game_name", "arch"):
        if type(meta[k]) is not str:
            raise ValueError(f"invalid {k}")
    if type(meta["tau_play"]) not in (int, float) or not np.isfinite(meta["tau_play"]) or meta["tau_play"] < 0:
        raise ValueError("invalid tau_play")
    if type(meta["model_rounds"]) is not list or any(type(r) is not int for r in meta["model_rounds"]):
        raise ValueError("invalid round inventory")
    for k in ("evals", "model_round", "rows", "n_trajs_added"):
        if type(meta[k]) is not int or meta[k] < 0:
            raise ValueError(f"invalid {k}")
    if meta["evals"] > spent:
        raise ValueError(f"claimed {meta['evals']} evaluations exceeds {spent}")
    return meta, arrays
