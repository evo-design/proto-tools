#!/bin/bash
# Setup script for the Absolut! standalone environment.
#
# Absolut! is user-provisioned: its Inven2 license allows non-commercial use only and forbids
# distribution outside the licensee's organization, so it is NOT auto-downloaded, vendored into
# this repository, or baked into an image. Obtain it under that license (see SETUP.md), then
# stage either a compiled AbsolutNoLib binary or the source tree (or its GitHub archive) under
# $ABSOLUT_HOME, PROTO_ABSOLUT_WEIGHTS_DIR, or PROTO_MODEL_CACHE/absolut/weights. A staged source
# is compiled here into the tool env.
set -euo pipefail
source standalone_helpers.sh

# ─── Fail-fast install precheck ─────────────────────────────────────────────
# Search the same roots the runtime resolves: $ABSOLUT_HOME, then the managed weights cache.
# proto_resolve_weights_dir honors PROTO_ABSOLUT_WEIGHTS_DIR, PROTO_MODEL_CACHE, and the
# PROTO_HOME default, so a drop-in under the default cache is found without any env var. If an
# install is found we continue; if the user explicitly pointed us somewhere invalid we fail
# (exit 1); if nothing is configured we emit the skip sentinel (exit 64) so the env build and
# tests skip cleanly on un-provisioned hosts.
proto_resolve_weights_dir absolut   # sets $WEIGHTS_DIR (default cache + overrides)

absolut_binary=""
absolut_source=""
for candidate in "${ABSOLUT_HOME:-}" "${WEIGHTS_DIR:-}"; do
    [ -n "$candidate" ] && [ -d "$candidate" ] || continue
    for binary in "$candidate/AbsolutNoLib" "$candidate/bin/AbsolutNoLib"; do
        if [ -x "$binary" ]; then
            absolut_binary="$binary"
            break 2
        fi
    done
    if [ -f "$candidate/src/Makefile" ]; then
        absolut_source="$candidate"
        break
    fi
    archive=$(find "$candidate" -maxdepth 1 -name 'Absolut-*.tar.gz' -print -quit)
    if [ -n "$archive" ]; then
        absolut_source="$archive"
        break
    fi
done

absolut_configured=""
[ -n "${ABSOLUT_HOME:-}" ] && absolut_configured="yes"
[ -n "${PROTO_ABSOLUT_WEIGHTS_DIR:-}" ] && absolut_configured="yes"

if [ -z "$absolut_binary" ] && [ -z "$absolut_source" ]; then
    if [ -n "$absolut_configured" ]; then
        echo "ERROR: an Absolut! path is set but holds no AbsolutNoLib binary, src/Makefile, or Absolut-*.tar.gz." >&2
        echo "Checked ABSOLUT_HOME / PROTO_ABSOLUT_WEIGHTS_DIR / PROTO_MODEL_CACHE/absolut/weights; see SETUP.md." >&2
        exit 1
    fi
    {
        echo "[proto-tools] ASSET_NOT_AVAILABLE: absolut:install"
        echo "Absolut! (AbsolutNoLib) is not provisioned; it is required by the absolut-binding tool."
        echo "License / access: Inven2 non-commercial license; distribution outside the licensee's"
        echo "organization is forbidden, so proto-tools never downloads or ships it."
        echo "Provisioning steps (see the toolkit's SETUP.md for copy-paste commands):"
        echo "  1. Obtain Absolut! under its license (https://github.com/csi-greifflab/Absolut)."
        echo "  2. Stage a compiled AbsolutNoLib binary, the source tree, or its Absolut-<commit>.tar.gz"
        echo "     archive in PROTO_MODEL_CACHE/absolut/weights, or set ABSOLUT_HOME to that directory."
        echo "  3. Stage the precomputed Structures files of the antigens you need in <root>/Structures/."
    } >&2
    exit 64
fi

BIN_DIR="${VENV_PATH}/bin"
if [ -n "$absolut_binary" ]; then
    echo "[absolut] Using staged binary ${absolut_binary}"
    install -m 755 "$absolut_binary" "$BIN_DIR/AbsolutNoLib"
else
    echo "[absolut] Compiling AbsolutNoLib from ${absolut_source}"
    if ! command -v g++ &>/dev/null; then
        echo "ERROR: g++ not found; compiling Absolut! needs a C++ compiler." >&2
        exit 1
    fi
    BUILD_DIR=$(mktemp -d)
    trap 'rm -rf -- "$BUILD_DIR"' EXIT
    if [ -d "$absolut_source" ]; then
        cp -a "$absolut_source/src" "$BUILD_DIR/src"
    else
        tar -xzf "$absolut_source" -C "$BUILD_DIR"
        mv "$BUILD_DIR"/Absolut-*/src "$BUILD_DIR/src"
    fi
    # LFLAGS= drops upstream's bare "-Wl", which GNU ld rejects; it is the only Makefile edit needed.
    make -C "$BUILD_DIR/src" -j "${SLURM_CPUS_PER_TASK:-2}" LFLAGS= AbsolutNoLib > "$BUILD_DIR/build.log" 2>&1 || {
        echo "ERROR: compiling AbsolutNoLib failed; last lines of the build log:" >&2
        tail -30 "$BUILD_DIR/build.log" >&2
        exit 1
    }
    install -m 755 "$BUILD_DIR/src/AbsolutNoLib" "$BIN_DIR/AbsolutNoLib"
fi

# Confirm the binary runs on this host and knows its antigen library.
if ! "$BIN_DIR/AbsolutNoLib" listAntigens 2>&1 | grep -q '1FBI_X'; then
    echo "ERROR: AbsolutNoLib did not list its antigen library; the binary does not run on this host." >&2
    exit 1
fi

echo "Absolut! setup complete!"
