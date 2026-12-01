#!/bin/sh
# Apply the vendor patches. vendor/ holds PRISTINE upstream cranelift
# (cranelift-codegen 0.137.0, cranelift-object 0.137.0); every modification is a
# patch here, expressed against those pristine sources (no renames).
#
# Idempotent: a patch that is already applied is skipped.
set -e
here=$(cd "$(dirname "$0")" && pwd)
root=$(dirname "$here")

apply() {
    p=$1
    if patch -d "$root/vendor" -p1 --dry-run --forward --silent < "$p" >/dev/null 2>&1; then
        patch -d "$root/vendor" -p1 --forward --silent < "$p"
        echo "[patches] applied $(basename "$p")"
    elif patch -d "$root/vendor" -p1 -R --dry-run --forward --silent < "$p" >/dev/null 2>&1; then
        echo "[patches] already applied $(basename "$p")"
    else
        echo "[patches] ERROR: cannot apply $(basename "$p")" >&2
        exit 1
    fi
}

apply "$here/vendor-0001-codegen-modifications.patch"
apply "$here/vendor-0002-object-modifications.patch"
