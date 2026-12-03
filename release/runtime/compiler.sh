#!/bin/sh
set -eu
slot=$(CDPATH='' cd -- "${0%/*}" && pwd)
case ${0##*/} in cxx) mode=c++ ;; *) mode=cc ;; esac
exec "$slot/venv/lib/python3.12/site-packages/ziglang/zig" "$mode" -target x86_64-linux-gnu.2.28 "$@"
