#!/usr/bin/env bash
# Build each release CLI and link its own debug library into the frame helper.
set -euo pipefail
root=$(cd "${1:?supply the prepared replay directory}" && pwd)
here=$(cd "$(dirname "$0")" && pwd)
export CARGO_HOME="$root/cargo" CARGO_BUILD_JOBS=1 CARGO_INCREMENTAL=0
export CARGO_PROFILE_DEV_DEBUG=0 CARGO_PROFILE_RELEASE_LTO=false CARGO_NET_OFFLINE=true
export CARGO_TARGET_DIR=$(mktemp -d "$root/gates-target.XXXXXXXX")
dest="$root/gate-binaries"
mkdir -p "$dest"
python3 -B "$here/sources.py" verify "$root"
budget() {
    if [[ $(uname -s) == Darwin ]]; then
        if (( $(memory_pressure -Q | tail -1 | awk '{print int($NF)}') < 16 )); then
            echo "Deferring build due to memory pressure" >&2
            exit 3
        fi
    fi
    if (( $(df -Pk "$root" | tail -1 | awk '{print $4}') < ${MIN_FREE_KIB:-1048576} )); then
        echo "Disk floor reached" >&2
        exit 3
    fi
}
for port in "$root"/refs/ttfx-zoo/alternates/*/port; do
    name=$(basename "${port%/port}")
    echo "$name"
    args=(--locked --offline --manifest-path "$port/Cargo.toml")
    budget
    (ulimit -t 90; nice -n 15 cargo build "${args[@]}" --release -j 1)
    cp "$CARGO_TARGET_DIR/release/ttfx" "$dest/$name"
    budget
    (ulimit -t 90; nice -n 15 cargo build "${args[@]}" --lib -j 1)
    lib="$CARGO_TARGET_DIR/debug"
    (ulimit -t 30; nice -n 15 rustc --edition=2021 --extern "ttfx=$lib/libttfx.rlib" \
        -L "dependency=$lib/deps" "$here/gates.rs" -o "$dest/$name-helper")
    # Every package has the same name and version. Clear both profiles.
    cargo clean "${args[@]}" -p ttfx
    cargo clean "${args[@]}" --release -p ttfx
done
