#!/usr/bin/env bash
# Feed the Base64 PEM on stdin after independently reviewing the draft files.
set -euo pipefail
raw_version=${1:?usage: publish.sh release-version reviewed-directory}
dir=$(cd "${2:?reviewed release directory}" && pwd)
here=$(cd "$(dirname "$0")" && pwd)
parsed=$(python3 -I "$here/version.py" --allow-v "$raw_version")
read -r version release is_semver tag <<< "$parsed"
[[ $tag != v1 ]] || { echo "v1 is reserved as an unpublished draft" >&2; exit 1; }
repo=$(cat "$here/repository")
[[ $(gh release view "$tag" --repo "$repo" --json isDraft --jq .isDraft) == true ]]
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
mkdir "$tmp/draft"
gh release download "$tag" --repo "$repo" --dir "$tmp/draft" --pattern '*'
commit=$(git -C "$here" rev-parse "$tag^{commit}")
git -C "$here" show "$tag:release/public-key" > "$tmp/public-key"
if git -C "$here" show "$tag:release/mldsa65-public-key" > "$tmp/mldsa65-public-key" 2>/dev/null; then
  :
else
  : > "$tmp/mldsa65-public-key"
fi
python3 -I "$here/sign.py" "$dir/manifest.json" --public-key "$tmp/public-key" --mldsa65-public-key "$tmp/mldsa65-public-key" > "$tmp/latest.json"
git -C "$here" show "$tag:release/locks/downloads.json" > "$tmp/catalog.json"
python3 -I - "$dir" "$tmp" "$version" "$release" "$is_semver" "$commit" <<'PY'
import hashlib
import json
import sys
from pathlib import Path

reviewed, tmp = map(Path, sys.argv[1:3])
draft = tmp / "draft"
version = sys.argv[3]
release = int(sys.argv[4])
is_semver = sys.argv[5] == "1"
commit = sys.argv[6]
manifest = json.loads((reviewed / "manifest.json").read_bytes())
assert manifest["release"] == release and manifest["engine_commit"] == commit, "unexpected source"
if is_semver:
    assert manifest.get("version") == version, "unexpected semver version"
else:
    assert "version" not in manifest, "unexpected version field on numeric release"
assets = ["install.sh", "tengen-x86_64-unknown-linux-gnu", f"engine-{version}.tar.zst"]
assert [manifest[k]["filename"] for k in ("client", "engine")] == assets[1:]
cpython = manifest["cpython"]["filename"]
assert Path(cpython).name == cpython and cpython.startswith("cpython-") and cpython.endswith(".tar.gz")
pin = json.loads((tmp / "catalog.json").read_bytes())["cpython"]
assert manifest["cpython"] == {"filename": pin["filename"], "size_bytes": pin["size"], "sha256": pin["sha256"]}
assets.append(cpython)

def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()

def sums(path):
    return {name: value for value, name in (line.split() for line in path.read_text().splitlines())}

checked = {name: digest(reviewed / name) for name in assets}
assert {name: digest(draft / name) for name in assets} == checked
for key in ("client", "engine", "cpython"):
    entry = manifest[key]
    name = entry["filename"]
    assert checked[name] == entry["sha256"] and (draft / name).stat().st_size == entry["size_bytes"]
original = dict(checked, **{"manifest.json": digest(reviewed / "manifest.json")})
public = dict(checked, **{"latest.json": digest(tmp / "latest.json")})
assert sums(reviewed / "SHA256SUMS") == original
# Allow resuming an interrupted publication using the same reviewed files.
if (draft / "SHA256SUMS").exists():
    assert sums(draft / "SHA256SUMS") in (original, public)
assert set(p.name for p in draft.iterdir()) <= set(original) | {"latest.json", "SHA256SUMS"}
if (draft / "latest.json").exists():
    assert digest(draft / "latest.json") == public["latest.json"]
if (draft / "manifest.json").exists():
    assert digest(draft / "manifest.json") == original["manifest.json"]
else:
    assert (draft / "latest.json").exists()
(tmp / "SHA256SUMS").write_text("".join(f"{h}  {name}\n" for name, h in public.items()))
PY
if [[ ! -e "$tmp/draft/latest.json" ]]; then
  gh release upload "$tag" --repo "$repo" "$tmp/latest.json"
fi
if ! cmp -s "$tmp/SHA256SUMS" "$tmp/draft/SHA256SUMS"; then
  gh release upload "$tag" --repo "$repo" "$tmp/SHA256SUMS" --clobber
fi
if [[ -e "$tmp/draft/manifest.json" ]]; then
  gh release delete-asset "$tag" manifest.json --repo "$repo" --yes
fi
gh release edit "$tag" --repo "$repo" --draft=false --latest --notes "Signed Tengen release $tag."
