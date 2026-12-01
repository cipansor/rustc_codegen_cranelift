#!/bin/sh
# Populate vendor/ from crates.io.
#
# vendor/ is NOT checked in. Only the crates we actually patch are kept:
# cranelift-codegen, cranelift-object and regalloc2. Everything else is an
# ordinary crates.io dependency (like upstream cg_clif), so a fresh checkout
# builds with:
#
#     ./y.sh build --sysroot cranelift
#
# which calls this script (when vendor/ is missing) and then apply-vendor.sh.
set -e
here=$(cd "$(dirname "$0")" && pwd)
root=$(dirname "$here")

if [ -d "$root/vendor/cranelift-codegen" ] && [ -d "$root/vendor/cranelift-object" ] \
   && [ -d "$root/vendor/regalloc2" ]; then
    echo "[vendor] already present"
    exit 0
fi

tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
mkdir -p "$tmp/manifest/src"
cat > "$tmp/manifest/Cargo.toml" <<'MANIFEST'
[package]
name = "vendor-fetch"
version = "0.0.0"
edition = "2021"

[dependencies]
cranelift-codegen = { version = "=0.137.0", default-features = false, features = ["std", "timing", "unwind", "all-native-arch"] }
cranelift-object = { version = "=0.137.0", default-features = false }
regalloc2 = "=0.15.3"
MANIFEST
printf 'fn main() {}\n' > "$tmp/manifest/src/main.rs"

echo "[vendor] fetching cranelift-codegen / cranelift-object / regalloc2 from crates.io" >&2
(cd "$tmp/manifest" && CARGO_TARGET_DIR="$tmp/target" cargo vendor "$tmp/out" > "$tmp/vendor.log" 2>&1) || {
    echo "[vendor] ERROR: cargo vendor failed (need a network connection the first time):" >&2
    tail -20 "$tmp/vendor.log" >&2
    exit 1
}

mkdir -p "$root/vendor"
for c in cranelift-codegen cranelift-object regalloc2; do
    rm -rf "$root/vendor/$c"
    cp -r "$tmp/out/$c" "$root/vendor/$c"
    # The patches change these files, so the vendored checksums are stale.
    rm -f "$root/vendor/$c/.cargo-checksum.json"
done
echo "[vendor] populated $root/vendor"
