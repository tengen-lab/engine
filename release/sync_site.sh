#!/usr/bin/env bash
# Upload verified release assets to the immutable R2 version path, read every
# file back from the release site to verify SHA-256, and optionally switch the
# site's `latest` pointer and wait for it to take effect.
set -euo pipefail

dir=""
files_list=""
version=""
promote=false

while [[ $# -gt 0 ]]; do
  case "$1" in
    --dir) dir=${2:?}; shift 2 ;;
    --files) files_list=${2:?}; shift 2 ;;
    --version) version=${2:?}; shift 2 ;;
    --promote) promote=true; shift ;;
    *) echo "unknown argument: $1" >&2; exit 2 ;;
  esac
done

: "${dir:?--dir is required}"
: "${files_list:?--files is required}"
: "${version:?--version is required}"
: "${SITE:?SITE is required}"
: "${BUCKET:?BUCKET is required}"
: "${R2_ENDPOINT:?R2_ENDPOINT secret is missing}"
: "${AWS_ACCESS_KEY_ID:?R2_ACCESS_KEY_ID secret is missing}"
: "${AWS_SECRET_ACCESS_KEY:?R2_SECRET_ACCESS_KEY secret is missing}"

export AWS_DEFAULT_REGION="${AWS_DEFAULT_REGION:-auto}"
# R2 rejects the CRC checksums newer AWS CLI versions send by default.
export AWS_REQUEST_CHECKSUM_CALCULATION="${AWS_REQUEST_CHECKSUM_CALCULATION:-when_required}"
export AWS_RESPONSE_CHECKSUM_VALIDATION="${AWS_RESPONSE_CHECKSUM_VALIDATION:-when_required}"

site_sha() {
  curl -fsSL --retry 3 "$SITE/releases/download/v$version/$1" | sha256sum | cut -d' ' -f1
}

while IFS= read -r f; do
  [[ -n $f ]] || continue
  want=$(sha256sum "$dir/$f" | cut -d' ' -f1)
  code=$(curl -s -o /dev/null -w '%{http_code}' -I "$SITE/releases/download/v$version/$f")
  if [[ $code == 200 ]]; then
    [[ $(site_sha "$f") == "$want" ]] || {
      echo "v$version/$f is already on the site with different content" >&2
      exit 1
    }
    echo "present  $f"
    continue
  fi
  [[ $code == 404 ]] || {
    echo "unexpected HTTP $code for $f" >&2
    exit 1
  }
  aws s3 cp "$dir/$f" "s3://$BUCKET/v$version/$f" --endpoint-url "$R2_ENDPOINT" --only-show-errors
  echo "uploaded $f"
done < "$files_list"

while IFS= read -r f; do
  [[ -n $f ]] || continue
  [[ $(site_sha "$f") == $(sha256sum "$dir/$f" | cut -d' ' -f1) ]] || {
    echo "site serves a different $f" >&2
    exit 1
  }
done < "$files_list"
echo "all files of v$version are served by $SITE"

if [[ $promote == true ]]; then
  printf '%s\n' "$version" | aws s3 cp - "s3://$BUCKET/latest" --endpoint-url "$R2_ENDPOINT" --only-show-errors
  want=$(sha256sum "$dir/latest.json" | cut -d' ' -f1)
  for i in $(seq 1 20); do
    got=$(curl -fsSL "$SITE/releases/latest/download/latest.json" | sha256sum | cut -d' ' -f1)
    echo "[$i] site latest.json $got (want $want)"
    if [[ $got == "$want" ]]; then
      echo "site now serves v$version as current"
      exit 0
    fi
    sleep 10
  done
  echo "the site still serves another current version after 200 s (60 s cache expected)" >&2
  exit 1
fi
