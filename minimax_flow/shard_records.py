"""Typed wire representation of completed self-play games."""

import ast
import json
import hashlib
import math
import struct
import zipfile

import numpy as np

SOURCES = ("initial", "random", "balanced", "book", "rgsc")
MAX_HUB_ROOTS = 65_536


def max_game_plies(game):
    return getattr(game, "max_moves", 0) or (2 * game.n_cells + 2 if game.name.startswith("othello") else game.n_cells)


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
    "root_q": np.dtype("<f4"),
    "policies": np.dtype("<f8"),
}
# Optional member written by actors whose lease asks for it (client 17+): the actor's own network outputs at every
# full-search root, in step order, each `value, draw, log_pi[pi_size]` over the legal moves in policy order. A
# learner only reads them for shards the Hub marks `verification: "exempt"`; every other shard is root-checked
# with the learner's own forward exactly as before.
ROOT_OUTPUTS = "root_outputs"
OPTIONAL_DTYPES = {ROOT_OUTPUTS: np.dtype("<f4")}
# Shard formats this reader accepts: `schema_version` 3 has the eight members above, 4 adds `root_outputs`.
SHARD_FORMATS = (3, 4)


_INITIAL_FINGERPRINT_PREFIX: dict[tuple[str, type, int, int], bytes] = {}


def game_fingerprint(game, rule, start, moves):
    gdict = getattr(game, "__dict__", {})
    can_cache = "encode_tokens" not in gdict and "initial_state" not in gdict
    cache_key = (game.name, type(game), int(game.n_cells), int(rule))
    prefix = _INITIAL_FINGERPRINT_PREFIX.get(cache_key) if can_cache else None
    if prefix is None:
        initial = game.initial_state(rule) if game.name == "gomoku15_multirule" else game.initial_state()
        prefix = game.name.encode() + bytes([rule]) + game.encode_tokens(initial).tobytes()
        if can_cache and len(_INITIAL_FINGERPRINT_PREFIX) < 64:
            _INITIAL_FINGERPRINT_PREFIX[cache_key] = prefix
    return hashlib.sha256(
        prefix
        + int(start).to_bytes(4, "little")
        + np.asarray(moves, dtype=DTYPES["moves"]).tobytes()
    ).digest()


def trim_recent_games(recent, buf, traj_counter):
    oldest = int(buf.traj_id[: buf.size].min()) if buf.size else traj_counter
    capacity = max(1, traj_counter - oldest + 1)
    while len(recent) > capacity:
        del recent[next(iter(recent))]


def pack_game(game, sl, terminal):
    rule = game.state_rule(sl["state"]) if game.name == "gomoku15_multirule" else 0
    record = {
        "games": [(rule, SOURCES.index(sl["source"]), sl["start_ply"], len(sl["moves"]), int(terminal))],
        "moves": sl["moves"],
        "rounds": sl["rounds"],
        "steps": [],
        "edges": [],
        "root_q": [],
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
        record["root_q"].extend(search.get("root_q", []))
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


def limits(game, cfg, target, *, complete=False):
    parallel = cfg.n_parallel_sp
    search = max(cfg.n_evals_full, cfg.n_evals_fast)
    # Last fast batch can promote every slot and every resulting new game can balance its opening.
    spent = target + parallel * (search + 1 + max(2, cfg.balanced_opening_candidates))
    plies = max_game_plies(game)
    steps = spent + parallel * plies
    moves = steps + spent * max(plies, cfg.random_opening_max_plies)
    games = spent
    if complete:
        # Every earlier cohort spent less than target. The last can play to the rule limit.
        games = target + parallel
        steps = target + parallel * plies
        moves = games * plies
        spent = target + parallel * (plies * (search + 1) + max(2, cfg.balanced_opening_candidates))
    counts = dict(
        meta_json=4096 + parallel * 32,
        games=games,
        moves=moves,
        rounds=moves,
        steps=steps,
        edges=2 * search * steps,
        root_q=search * steps,
        policies=2 * game.n_actions * (min(steps, MAX_HUB_ROOTS) if complete else steps),
        root_outputs=(2 + game.n_actions) * (min(steps, MAX_HUB_ROOTS) if complete else steps),
    )
    return spent, {k: n * {**DTYPES, **OPTIONAL_DTYPES}[k].itemsize + 1024 for k, n in counts.items()}


def _check_root_outputs(arrays):
    steps = arrays["steps"]
    full = steps["mode"] != 0
    sizes = steps["pi_size"][full].astype(np.int64) + 2
    out = arrays[ROOT_OUTPUTS]
    if int(sizes.sum()) != len(out):
        raise ValueError("root_outputs length differs from the full-search roots")
    if not np.isfinite(out).all():
        raise ValueError("non-finite root_outputs")
    starts = np.cumsum(sizes) - sizes
    values, draws = out[starts], out[starts + 1]
    log_pi = np.ones(len(out), dtype=bool)
    log_pi[starts] = log_pi[starts + 1] = False
    if not (np.all(np.abs(values) <= 1) and np.all((0 <= draws) & (draws <= 1)) and np.all(out[log_pi] <= 1e-6)):
        raise ValueError("root_outputs outside the value, draw or log-probability range")


def root_outputs_by_step(arrays):
    """The actor's root outputs per step index, `(log_pi, value, draw)` like `forward`, or None for fast steps."""
    out = arrays[ROOT_OUTPUTS]
    result, at = [], 0
    for mode, size in zip(arrays["steps"]["mode"].tolist(), arrays["steps"]["pi_size"].tolist()):
        if not mode:
            result.append(None)
            continue
        result.append((out[at + 2 : at + 2 + size].astype(np.float64), float(out[at]), float(out[at + 1])))
        at += 2 + size
    return result


def read_shard(path, game, cfg, target, *, complete=False):
    try:
        return _read_shard(path, game, cfg, target, complete)
    except (struct.error, NotImplementedError, EOFError) as exc:
        raise zipfile.BadZipFile(f"unreadable shard directory: {exc}") from exc
    except (KeyError, RecursionError, UnicodeError, OverflowError, TypeError) as exc:
        raise ValueError(f"invalid schema-3 record: {exc}") from exc


def _read_shard(path, game, cfg, target, complete):
    spent, caps = limits(game, cfg, target, complete=complete)
    # NumPy writes a comment-free single-disk archive. Bound the central directory
    # before ZipFile constructs one ZipInfo object per member, including ZIP64.
    with open(path, "rb") as raw:
        end = raw.seek(0, 2)
        if end < 22:
            raise zipfile.BadZipFile("truncated zip directory")
        raw.seek(-22, 2)
        marker, disk, cd_disk, _, entries, cd_size, offset, comment = struct.unpack("<4s4H2IH", raw.read(22))
        if marker != b"PK\x05\x06" or comment or disk or cd_disk:
            raise zipfile.BadZipFile("invalid end of zip directory")
        directory_end = end - 22
        if offset == 0xFFFFFFFF or entries == 0xFFFF or cd_size == 0xFFFFFFFF:
            if end < 98:
                raise zipfile.BadZipFile("truncated ZIP64 directory")
            raw.seek(-42, 2)
            marker, _, pos, _ = struct.unpack("<4sIQI", raw.read(20))
            if marker != b"PK\x06\x07" or pos > end - 98:
                raise zipfile.BadZipFile("invalid ZIP64 locator")
            directory_end = pos
            raw.seek(pos)
            marker, _, _, _, _, _, _, entries, cd_size, offset = struct.unpack("<4sQ2H2I4Q", raw.read(56))
            if marker != b"PK\x06\x06":
                raise zipfile.BadZipFile("invalid ZIP64 directory")
        most = len(DTYPES) + len(OPTIONAL_DTYPES)
        if not len(DTYPES) <= entries <= most or cd_size > most * 256 or offset + cd_size != directory_end:
            raise ValueError("central directory exceeds schema bounds")
    with zipfile.ZipFile(path) as z:
        names = [k + ".npy" for k in DTYPES]
        infos = z.infolist()
        present = sorted(i.filename for i in infos)
        if present not in (sorted(names), sorted(names + [ROOT_OUTPUTS + ".npy"])):
            raise ValueError("archive member list differs from schema 3")
        dtypes = {**DTYPES, **({ROOT_OUTPUTS: OPTIONAL_DTYPES[ROOT_OUTPUTS]} if len(present) > len(names) else {})}
        if sum(i.file_size for i in infos) > sum(caps[k] for k in dtypes):
            raise ValueError("archive total exceeds task limit")
        for i in infos:
            if not 0 <= i.header_offset < offset:
                raise zipfile.BadZipFile("invalid member offset")
            if i.file_size > caps[i.filename[:-4]]:
                raise ValueError(f"{i.filename} exceeds task limit ({i.file_size} bytes)")
            if i.compress_type != zipfile.ZIP_STORED or i.flag_bits & ~0x808:
                raise ValueError("unexpected member compression or ZIP flags")
        arrays = {}
        for k, dt in dtypes.items():
            with z.open(k + ".npy") as member:
                prefix = member.read(10)
                if len(prefix) != 10 or prefix[:8] != b"\x93NUMPY\x01\x00":
                    raise ValueError(f"invalid NPY version for {k}")
                header_size = int.from_bytes(prefix[8:], "little")
                if header_size > 1024:
                    raise ValueError(f"oversized NPY header for {k}")
                try:
                    desc = ast.literal_eval(member.read(header_size).decode("ascii").strip())
                except (SyntaxError, RecursionError) as exc:
                    raise ValueError(f"invalid NPY header for {k}") from exc
                if (
                    not isinstance(desc, dict)
                    or desc.get("descr") != np.lib.format.dtype_to_descr(dt)
                    or desc.get("fortran_order") is not False
                ):
                    raise ValueError(f"invalid dtype or storage order for {k}")
                shape = desc.get("shape")
                if type(shape) is not tuple or len(shape) != 1 or type(shape[0]) is not int or shape[0] < 0:
                    raise ValueError(f"invalid dimensions for {k}")
                size = shape[0] * dt.itemsize
                if size != z.getinfo(k + ".npy").file_size - member.tell():
                    raise ValueError(f"invalid byte count for {k}")
                arrays[k] = np.frombuffer(member.read(), dtype=dt)
    try:
        meta = json.loads(arrays.pop("meta_json").tobytes())
    except RecursionError as exc:
        raise ValueError("nested shard metadata") from exc
    if type(meta) is not dict or meta.get("schema_version") not in SHARD_FORMATS:
        raise ValueError("expected schema_version 3 or 4")
    if (meta["schema_version"] == 4) != (ROOT_OUTPUTS in arrays):
        raise ValueError("archive member list differs from the declared schema_version")
    for arr in (arrays["root_q"], arrays["policies"], arrays["steps"]["value"], arrays["steps"]["weight"]):
        if not np.isfinite(arr).all():
            raise ValueError("non-finite search data")
    if ROOT_OUTPUTS in arrays:
        _check_root_outputs(arrays)
    for k in ("actor_id", "game_name", "arch"):
        if type(meta[k]) is not str:
            raise ValueError(f"invalid {k}")
    if (
        type(meta["tau_play"]) not in (int, float)
        or not 0 <= meta["tau_play"] <= np.finfo(float).max
        or not math.isfinite(meta["tau_play"])
    ):
        raise ValueError("invalid tau_play")
    if type(meta["model_rounds"]) is not list or any(type(r) is not int for r in meta["model_rounds"]):
        raise ValueError("invalid round inventory")
    for k in ("evals", "model_round", "rows", "n_trajs_added"):
        if type(meta[k]) is not int or meta[k] < 0:
            raise ValueError(f"invalid {k}")
    if meta["evals"] > spent:
        raise ValueError(f"claimed {meta['evals']} evaluations exceeds {spent}")
    if complete and (meta["rows"] > MAX_HUB_ROOTS or np.count_nonzero(arrays["steps"]["mode"]) > MAX_HUB_ROOTS):
        raise ValueError("shard exceeds 65536 full-search roots")
    return meta, arrays
