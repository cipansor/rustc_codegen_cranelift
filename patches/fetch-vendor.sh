#!/bin/sh
# Populate vendor/ from crates.io.
#
# vendor/ is NOT checked in and is empty in a fresh checkout, so Cargo takes
# cranelift from crates.io exactly like upstream cg_clif and the patch-only LICM
# and vectorizer passes are absent. To build with them:
#
#     ./patches/fetch-vendor.sh
#     ./patches/apply-vendor.sh
#     ./y.sh build
#
# `build_backend` adds a `paths` override for every vendored crate it finds, so
# the patched copies are used from then on without touching `Cargo.lock` (a
# `[patch]` section would change the resolved sources and `--locked` would
# refuse the build). Delete vendor/ to go back to the registry sources.
set -e
here=$(cd "$(dirname "$0")" && pwd)
root=$(dirname "$here")

# The versions are read back from the cached manifests, so bumping a pin
# invalidates the cache instead of leaving an older copy that the patches no
# longer match ("cannot apply" with no way out but deleting vendor/ by hand).
codegen_ver=0.138.0
object_ver=0.138.0
regalloc_ver=0.15.2

manifest_version_is() {
    [ -f "$root/vendor/$1/Cargo.toml" ] \
        && grep -q "^version = \"$2\"$" "$root/vendor/$1/Cargo.toml"
}

if manifest_version_is cranelift-codegen "$codegen_ver" \
   && manifest_version_is cranelift-object "$object_ver" \
   && manifest_version_is regalloc2 "$regalloc_ver"; then
    echo "[vendor] already present"
    exit 0
fi
if [ -d "$root/vendor/cranelift-codegen" ]; then
    echo "[vendor] cached sources do not match the pins, refetching" >&2
fi

tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
mkdir -p "$tmp/manifest/src"
cat > "$tmp/manifest/Cargo.toml" <<MANIFEST
[package]
name = "vendor-fetch"
version = "0.0.0"
edition = "2021"

[dependencies]
cranelift-codegen = { version = "=$codegen_ver", default-features = false, features = ["std", "timing", "unwind", "all-native-arch"] }
cranelift-object = { version = "=$object_ver", default-features = false }
regalloc2 = "=$regalloc_ver"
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
