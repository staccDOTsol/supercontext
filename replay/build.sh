#!/usr/bin/env bash
# Run from the repository root. All output and downloads stay under the replay directory.
set -euo pipefail
root=$(cd "${1:?supply a prepared replay directory}" && pwd)
here=$(cd "$(dirname "$0")" && pwd)
python3 -B "$here/sources.py" verify "$root"
export CARGO_HOME="$root/cargo" CARGO_BUILD_JOBS=1 CARGO_PROFILE_DEV_DEBUG=0 CARGO_INCREMENTAL=0
export CARGO_NET_RETRY=1 CARGO_HTTP_TIMEOUT=25
mkdir -p "$root/binaries"
# These unrelated manifests have the SAME name and version. Force fresh package
# artifacts every time, while sharing only locked, third-party dependencies.
export CARGO_TARGET_DIR=$(mktemp -d "$root/target.XXXXXXXX")
for dir in "$root/refs/ttfx" "$root/refs/ttfx-qa" "$root"/refs/ttfx-zoo/alternates/*/port; do
    name=$(basename "${dir%/port}")
    if [[ $(uname -s) == Darwin ]]; then
        free=$(memory_pressure -Q | tail -1 | awk '{print int($NF)}')
        if (( free < 16 )); then echo "Memory pressure, stopping before $name" >&2; exit 3; fi
    fi
    if (( $(df -Pk "$root" | tail -1 | awk '{print $4}') < ${MIN_FREE_KIB:-1048576} )); then
        echo "Disk floor reached" >&2
        exit 3
    fi
    (ulimit -t 60; nice -n 15 cargo build --locked -j 1 --manifest-path "$dir/Cargo.toml")
    cp "$CARGO_TARGET_DIR/debug/ttfx" "$root/binaries/$name"
    cargo clean --offline --locked --manifest-path "$dir/Cargo.toml" -p ttfx
done
