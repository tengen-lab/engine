"""Content-addressed download, verification, and caching for third-party ladder engine packs."""
from __future__ import annotations

import hashlib
import http.client
import json
import os
import platform
import re
import shutil
import stat
import tarfile
import tempfile
import urllib.error
import urllib.request
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Iterator

try:
    import fcntl
except ImportError:  # pragma: no cover - non-POSIX fallback
    fcntl = None  # type: ignore[assignment]

DEFAULT_CACHE_ENV = "TENGEN_ENGINES_CACHE"
DEFAULT_MIRRORS_ENV = "TENGEN_ENGINE_PACK_MIRRORS"
MAX_EXTRACTED_BYTES = 512 * 1024 * 1024  # 512 MiB safety ceiling per pack
MAX_ARCHIVE_MEMBERS = 4096
DOWNLOAD_CHUNK_BYTES = 1024 * 1024
_SAFE_TOKEN_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$")


@dataclass(frozen=True)
class EnginePackArtifact:
    engine_id: str
    platform: str
    filename: str
    sha256: str
    size_bytes: int
    required_files: tuple[str, ...]
    executables: tuple[str, ...] = ()
    license: str = ""
    source: str = ""
    requires_system_node: bool = False
    requires_cuda: bool = False


def default_engines_cache_dir() -> Path:
    override = os.environ.get(DEFAULT_CACHE_ENV, "").strip()
    if override:
        return Path(override).expanduser()
    xdg = os.environ.get("XDG_CACHE_HOME", "").strip()
    base = Path(xdg).expanduser() if xdg else Path.home() / ".cache"
    return base / "tengen" / "engines"


def host_platform() -> str:
    system = platform.system().lower()
    machine = platform.machine().lower()
    arch_map = {
        "x86_64": "x86_64",
        "amd64": "x86_64",
        "aarch64": "arm64",
        "arm64": "arm64",
    }
    return f"{system}-{arch_map.get(machine, machine)}"


def _validate_token(label: str, value: str) -> str:
    if not _SAFE_TOKEN_RE.fullmatch(value) or value in (".", "..") or ".." in value:
        raise ValueError(f"Unsafe {label} in engine pack manifest: {value!r}")
    return value


def load_pack_manifest(path: Path) -> dict:
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict) or not isinstance(data.get("packs"), list):
        raise ValueError(f"Invalid engine pack manifest: {path}")
    return data


def _validate_sha256(digest: str) -> str:
    low = digest.lower()
    if len(low) != 64 or any(c not in "0123456789abcdef" for c in low):
        raise ValueError(f"Invalid sha256 digest in engine pack manifest: {digest!r}")
    return low


def _artifact_from_entry(chosen: dict) -> EnginePackArtifact:
    size_bytes = int(chosen["size_bytes"])
    if size_bytes <= 0:
        raise ValueError(f"Invalid size_bytes for {chosen.get('engine_id')}: {size_bytes}")
    return EnginePackArtifact(
        engine_id=_validate_token("engine_id", str(chosen["engine_id"])),
        platform=_validate_token("platform", str(chosen["platform"])),
        filename=_validate_token("filename", str(chosen["filename"])),
        sha256=_validate_sha256(str(chosen["sha256"])),
        size_bytes=size_bytes,
        required_files=tuple(str(x) for x in chosen.get("required_files", ())),
        executables=tuple(str(x) for x in chosen.get("executables", ())),
        license=str(chosen.get("license", "")),
        source=str(chosen.get("source", "")),
        requires_system_node=bool(chosen.get("requires_system_node", False)),
        requires_cuda=bool(chosen.get("requires_cuda", False)),
    )


def candidate_pack_artifacts(
    manifest: dict,
    engine_id: str,
    *,
    target_platform: str | None = None,
    has_system_node: bool | None = None,
    has_cuda: bool | None = None,
) -> list[EnginePackArtifact]:
    """Return runnable artifacts for `engine_id` ordered by preference."""
    plat = target_platform or host_platform()
    if has_system_node is None:
        has_system_node = shutil.which("node") is not None

    matches = [
        p
        for p in manifest.get("packs", [])
        if p.get("engine_id") == engine_id and (has_cuda is not False or not bool(p.get("requires_cuda", False)))
    ]
    if not matches:
        return []

    exact = next((p for p in matches if p.get("platform") == plat), None)
    generic = next((p for p in matches if p.get("platform") == "any"), None)
    generic_needs_node = bool(generic and generic.get("requires_system_node"))

    ordered: list[dict] = []
    if generic is not None and generic_needs_node and has_system_node:
        ordered.append(generic)
        if exact is not None:
            ordered.append(exact)
    else:
        if exact is not None:
            ordered.append(exact)
        if generic is not None and (not generic_needs_node or has_system_node):
            ordered.append(generic)

    return [_artifact_from_entry(entry) for entry in ordered]


def select_pack_artifact(
    manifest: dict,
    engine_id: str,
    *,
    target_platform: str | None = None,
    has_system_node: bool | None = None,
    has_cuda: bool | None = None,
) -> EnginePackArtifact | None:
    """Pick the best matching artifact for `engine_id` on `target_platform`."""
    candidates = candidate_pack_artifacts(
        manifest,
        engine_id,
        target_platform=target_platform,
        has_system_node=has_system_node,
        has_cuda=has_cuda,
    )
    return candidates[0] if candidates else None


def _is_safe_relpath(raw: str) -> bool:
    if not raw or raw.startswith(("/", "\\")):
        return False
    p = Path(raw)
    if p.is_absolute():
        return False
    return all(part not in ("", ".", "..") for part in p.parts)


def _verify_installed_dir(target: Path, artifact: EnginePackArtifact) -> bool:
    marker = target / ".verified"
    if not marker.is_file():
        return False
    try:
        if marker.read_text(encoding="utf-8").strip().lower() != artifact.sha256:
            return False
    except OSError:
        return False
    for rel in artifact.required_files:
        if not _is_safe_relpath(rel) or not (target / rel).is_file():
            return False
    for rel in artifact.executables:
        if not _is_safe_relpath(rel):
            return False
        exe = target / rel
        if not exe.is_file() or not os.access(exe, os.X_OK):
            return False
    return True


def _safe_extract_targz(archive_path: Path, dest_dir: Path) -> None:
    dest_resolved = dest_dir.resolve()
    total_bytes = 0
    members_seen = 0
    with tarfile.open(archive_path, mode="r:gz") as tar:
        for member in tar:
            members_seen += 1
            if members_seen > MAX_ARCHIVE_MEMBERS:
                raise ValueError(f"Archive {archive_path.name} exceeds max member count ({MAX_ARCHIVE_MEMBERS})")
            raw_name = member.name
            while raw_name.startswith("./"):
                raw_name = raw_name[2:]
            if not raw_name or raw_name == ".":
                continue
            if not _is_safe_relpath(raw_name):
                raise ValueError(f"Unsafe archive member path: {member.name!r}")
            if member.issym() or member.islnk() or member.isdev() or member.ischr() or member.isblk() or member.isfifo():
                raise ValueError(f"Disallowed archive member type for {member.name!r}")
            target = (dest_resolved / raw_name).resolve()
            try:
                target.relative_to(dest_resolved)
            except ValueError as err:
                raise ValueError(f"Archive member escapes target directory: {member.name!r}") from err

            if member.isdir():
                target.mkdir(parents=True, exist_ok=True)
                continue
            if not member.isfile():
                raise ValueError(f"Unsupported archive member: {member.name!r}")

            if member.size < 0:
                raise ValueError(f"Negative file size for {member.name!r}")
            target.parent.mkdir(parents=True, exist_ok=True)
            src = tar.extractfile(member)
            if src is None:
                raise ValueError(f"Failed to read archive member {member.name!r}")
            # Measure actual bytes copied rather than trusting tar header size alone.
            with src, target.open("wb") as out:
                while True:
                    chunk = src.read(DOWNLOAD_CHUNK_BYTES)
                    if not chunk:
                        break
                    total_bytes += len(chunk)
                    if total_bytes > MAX_EXTRACTED_BYTES:
                        raise ValueError(
                            f"Archive {archive_path.name} exceeds extracted size limit ({MAX_EXTRACTED_BYTES} bytes)"
                        )
                    out.write(chunk)
            mode = stat.S_IMODE(member.mode)
            safe_mode = (mode & 0o755) | 0o600
            os.chmod(target, safe_mode)


def _download_verified(urls: list[str], dest_file: Path, expected_sha256: str, expected_size: int, *, timeout: float) -> None:
    if not expected_sha256 or len(expected_sha256) != 64 or any(c not in "0123456789abcdef" for c in expected_sha256):
        raise ValueError(f"Invalid expected sha256 digest: {expected_sha256!r}")
    if expected_size <= 0:
        raise ValueError(f"Invalid expected size: {expected_size}")
    errors: list[str] = []
    for url in urls:
        tmp = dest_file.with_name(f".{dest_file.name}.{os.getpid()}.part")
        try:
            req = urllib.request.Request(url, headers={"user-agent": "tengen-engine-packs/1"})
            hasher = hashlib.sha256()
            written = 0
            with urllib.request.urlopen(req, timeout=timeout) as resp, tmp.open("wb") as out:
                while True:
                    chunk = resp.read(DOWNLOAD_CHUNK_BYTES)
                    if not chunk:
                        break
                    written += len(chunk)
                    if written > expected_size:
                        raise ValueError(f"size overflow ({written} > {expected_size})")
                    hasher.update(chunk)
                    out.write(chunk)
            if written != expected_size:
                raise ValueError(f"size mismatch ({written} != {expected_size})")
            digest = hasher.hexdigest()
            if digest != expected_sha256:
                raise ValueError(f"sha256 mismatch ({digest} != {expected_sha256})")
            os.replace(tmp, dest_file)
            return
        except (OSError, urllib.error.URLError, http.client.HTTPException, ValueError) as err:
            errors.append(f"{url}: {err}")
            try:
                tmp.unlink(missing_ok=True)
            except OSError:
                pass
    raise RuntimeError(f"Failed to download verified engine pack from all mirrors: {'; '.join(errors)}")


@contextmanager
def _pack_lock(lock_path: Path) -> Iterator[None]:
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    with lock_path.open("a+b") as handle:
        if fcntl is not None:
            fcntl.flock(handle.fileno(), fcntl.LOCK_EX)
        try:
            yield
        finally:
            if fcntl is not None:
                fcntl.flock(handle.fileno(), fcntl.LOCK_UN)


def resolve_mirrors(manifest: dict, mirrors: list[str] | None = None) -> list[str]:
    if mirrors:
        return [m.rstrip("/") for m in mirrors if m.strip()]
    env_mirrors = os.environ.get(DEFAULT_MIRRORS_ENV, "").strip()
    if env_mirrors:
        return [m.strip().rstrip("/") for m in env_mirrors.split(",") if m.strip()]
    return [str(m).rstrip("/") for m in manifest.get("mirrors", []) if str(m).strip()]


def ensure_engine_pack(
    artifact: EnginePackArtifact,
    *,
    mirrors: list[str],
    cache_dir: Path | None = None,
    timeout: float = 300.0,
    allow_download: bool = True,
) -> Path:
    """Return the verified local directory for `artifact`, downloading and unpacking if needed."""
    _validate_token("engine_id", artifact.engine_id)
    _validate_token("platform", artifact.platform)
    _validate_token("filename", artifact.filename)
    sha256 = _validate_sha256(artifact.sha256)
    root = (cache_dir or default_engines_cache_dir()).expanduser().resolve()
    root.mkdir(parents=True, exist_ok=True)
    install_dir = root / f"{artifact.engine_id}-{artifact.platform}-{sha256[:12]}"
    if _verify_installed_dir(install_dir, artifact):
        return install_dir
    if not allow_download:
        raise FileNotFoundError(f"Engine pack {artifact.engine_id} not cached at {install_dir} and downloads are disabled")
    if not mirrors:
        raise RuntimeError(f"No mirrors configured to download engine pack {artifact.engine_id}")

    lock_path = root / ".locks" / f"{artifact.engine_id}-{artifact.platform}-{artifact.sha256[:12]}.lock"
    with _pack_lock(lock_path):
        if _verify_installed_dir(install_dir, artifact):
            return install_dir

        urls = [f"{base}/{artifact.filename}" for base in mirrors]
        stage_root = Path(tempfile.mkdtemp(prefix=f".stage-{artifact.engine_id}-", dir=root))
        try:
            archive_path = stage_root / artifact.filename
            extract_dir = stage_root / "unpacked"
            extract_dir.mkdir()
            _download_verified(urls, archive_path, artifact.sha256, artifact.size_bytes, timeout=timeout)
            _safe_extract_targz(archive_path, extract_dir)
            for rel in artifact.executables:
                if not _is_safe_relpath(rel):
                    raise ValueError(f"Unsafe executable path in manifest: {rel!r}")
                exe = extract_dir / rel
                if not exe.is_file():
                    raise FileNotFoundError(f"Missing expected executable {rel!r} in {artifact.filename}")
                os.chmod(exe, (os.stat(exe).st_mode & 0o777) | 0o755)
            for rel in artifact.required_files:
                if not _is_safe_relpath(rel) or not (extract_dir / rel).is_file():
                    raise FileNotFoundError(f"Missing required file {rel!r} in {artifact.filename}")
            (extract_dir / ".verified").write_text(f"{artifact.sha256}\n", encoding="utf-8")

            if install_dir.exists():
                stale = root / f".stale-{install_dir.name}-{os.getpid()}"
                shutil.rmtree(stale, ignore_errors=True)
                os.replace(install_dir, stale)
                shutil.rmtree(stale, ignore_errors=True)
            os.replace(extract_dir, install_dir)
            return install_dir
        finally:
            shutil.rmtree(stage_root, ignore_errors=True)


def _dir_referenced_path(raw: str, home: Path) -> Path | None:
    idx = raw.find("{dir}")
    if idx < 0:
        return None
    return Path(raw[idx:].replace("{dir}", str(home)))


def _local_engine_ready(home: Path, engine: dict) -> bool:
    if not home.is_dir():
        return False
    for idx, part in enumerate(engine.get("command", ())):
        resolved = _dir_referenced_path(str(part), home)
        if resolved is None:
            continue
        if idx == 0 and str(part).startswith("{dir}"):
            if not resolved.is_file() or resolved.stat().st_size <= 0 or not os.access(resolved, os.X_OK):
                return False
        elif not resolved.is_file() or resolved.stat().st_size <= 0:
            return False
    for val in engine.get("options", {}).values():
        resolved = _dir_referenced_path(str(val), home)
        if resolved is not None and (not resolved.is_file() or resolved.stat().st_size <= 0):
            return False
    return True


def resolve_engine_homes(
    catalog_path: Path,
    *,
    root: Path | None = None,
    manifest_path: Path | None = None,
    cache_dir: Path | None = None,
    engine_ids: set[str] | None = None,
    mirrors: list[str] | None = None,
    allow_download: bool = True,
    target_platform: str | None = None,
    has_system_node: bool | None = None,
    has_cuda: bool | None = None,
    timeout: float = 300.0,
) -> tuple[dict[str, Path], list[str]]:
    """Resolve home directories for each engine in `catalog_path`.

    When `root` is explicitly provided, uses `root/<dir>` directly without triggering any network
    downloads (full backward compatibility). Otherwise fetches content-addressed packs from
    `manifest_path` into `cache_dir`. Engines unavailable on the host (or uncached when
    `allow_download=False`) are returned in `skipped_engine_ids`.
    """
    catalog = json.loads(catalog_path.read_text(encoding="utf-8"))
    if root is not None:
        resolved_root = root.expanduser().resolve()
        homes: dict[str, Path] = {}
        skipped: list[str] = []
        for e in catalog["engines"]:
            eid = str(e["id"])
            if engine_ids is not None and eid not in engine_ids:
                continue
            if e.get("device", "cpu") == "gpu" and has_cuda is False:
                skipped.append(eid)
                continue
            local_dir = resolved_root / e["dir"]
            if bool(e.get("optional", False)) and not _local_engine_ready(local_dir, e):
                skipped.append(eid)
                continue
            homes[eid] = local_dir
        return homes, skipped

    manifest = load_pack_manifest(manifest_path) if manifest_path and manifest_path.is_file() else None
    resolved_mirrors = resolve_mirrors(manifest, mirrors) if manifest else []
    base_cache_dir = (cache_dir or default_engines_cache_dir()).expanduser().resolve()

    homes = {}
    skipped = []
    for engine in catalog["engines"]:
        eid = str(engine["id"])
        if engine_ids is not None and eid not in engine_ids:
            continue
        if engine.get("device", "cpu") == "gpu" and has_cuda is False:
            skipped.append(eid)
            continue
        if manifest is None:
            if bool(engine.get("optional", False)):
                local_dir = (base_cache_dir / engine["dir"]).resolve()
                if _local_engine_ready(local_dir, engine):
                    homes[eid] = local_dir
                    continue
            skipped.append(eid)
            continue
        candidates = candidate_pack_artifacts(
            manifest,
            eid,
            target_platform=target_platform,
            has_system_node=has_system_node,
            has_cuda=has_cuda,
        )
        if not candidates:
            if bool(engine.get("optional", False)):
                local_dir = (base_cache_dir / engine["dir"]).resolve()
                if _local_engine_ready(local_dir, engine):
                    homes[eid] = local_dir
                    continue
            skipped.append(eid)
            continue
        # 若已有任一可运行候选项命中本地缓存（例如已缓存带 node 的包），直接复用，避免离线跳过或多余下载。
        cached_hit: Path | None = None
        for cand in candidates:
            try:
                cached_hit = ensure_engine_pack(cand, mirrors=[], cache_dir=cache_dir, allow_download=False)
                break
            except FileNotFoundError:
                continue
        if cached_hit is not None:
            homes[eid] = cached_hit
            continue
        if not allow_download:
            skipped.append(eid)
            continue
        homes[eid] = ensure_engine_pack(
            candidates[0],
            mirrors=resolved_mirrors,
            cache_dir=cache_dir,
            timeout=timeout,
            allow_download=True,
        )
    return homes, skipped
