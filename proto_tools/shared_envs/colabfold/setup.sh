#!/bin/bash
# Shared env: the `colabfold` backend's native ports (cf-af3, cf-af2, cf-ef2, cf-rfd4p), for every
# toolkit with a standalone_colabfold/ folder.
#
# Installs one evo-design/colabfold-binaries release tarball, pinned in release.json, as
# <site-packages>/colabfold_binaries/: the Metal build on Apple silicon, a CUDA build on Linux plus the
# cuBLAS its binaries link from <site-packages>/nvidia/cublas/lib (their RPATH is
# $ORIGIN/../lib:$ORIGIN/../../nvidia/cublas/lib, so that sibling layout is required). No PyTorch or JAX.
# PROTO_COLABFOLD_TARBALL=<path> installs a local tarball instead: the pinned asset is checked against
# release.json, any other build against the <path>.sha256 beside it.
set -euo pipefail
source standalone_helpers.sh

SITE=$(python -c 'import sysconfig; print(sysconfig.get_paths()["purelib"])')

# --- Platform and variant (proto_tools/backends/colabfold.py's colabfold_variant) ---
# Metal on a Mac. On Linux: cu128 for Blackwell (compute capability 10.x and 12.x) and on aarch64, its
# only build; cu126 for every other GPU, whatever its driver.
case "$(uname -s)-$(uname -m)" in
    Darwin-arm64) PLATFORM=darwin-arm64 ;;
    Linux-x86_64) PLATFORM=linux-x86_64 ;;
    Linux-aarch64 | Linux-arm64) PLATFORM=linux-aarch64 ;;
    *) echo "ERROR: colabfold-binaries ships no build for $(uname -s)-$(uname -m)." >&2; exit 1 ;;
esac
ARCH="${TORCH_CUDA_ARCH_LIST:-0}"  # the GPU's compute capability as <major>.0; unset with no GPU
if [ "$PLATFORM" = darwin-arm64 ]; then
    VARIANT=metal
elif [ "$PLATFORM" = linux-aarch64 ] || [ "${ARCH%%.*}" -ge 10 ]; then
    VARIANT=cu128
else
    VARIANT=cu126
fi

read -r VERSION TAG ASSET SHA256 REPOSITORY < <(python - "$PLATFORM" "$VARIANT" <<'PY'
import json, sys

release = json.load(open("release.json"))
platform, variant = sys.argv[1:]
asset = release["assets"].get(platform, {}).get(variant)
if asset is None:
    sys.exit(f"colabfold-binaries {release['version']} has no {variant} build for {platform}")
print(release["version"], release["tag"], asset["name"], asset["sha256"], release["repository"])
PY
)
[ -n "${ASSET:-}" ] || exit 1  # release.json has no build for this platform (reported above)
echo "colabfold-binaries $VERSION, $VARIANT for $PLATFORM"

# --- The tarball: a local build, or the pinned release asset ---
WORK=$(mktemp -d)
trap 'rm -rf "$WORK"' EXIT
if [ -n "${PROTO_COLABFOLD_TARBALL:-}" ]; then
    TARBALL="$PROTO_COLABFOLD_TARBALL"
    if [ "$(basename "$TARBALL")" = "$ASSET" ]; then
        EXPECTED="$SHA256" CHECKED_BY=release.json
    elif [ -f "$TARBALL.sha256" ]; then
        EXPECTED=$(awk '{print $1}' "$TARBALL.sha256") CHECKED_BY="$TARBALL.sha256"
    else
        echo "ERROR: PROTO_COLABFOLD_TARBALL=$TARBALL is not the pinned $ASSET and has no $TARBALL.sha256 beside it." >&2
        exit 1
    fi
    if [ ! -f "$TARBALL" ] || [ "$(proto_sha256 "$TARBALL")" != "$EXPECTED" ]; then
        echo "ERROR: $TARBALL is missing or does not match $CHECKED_BY." >&2
        exit 1
    fi
    echo "Installing $TARBALL (checked against $CHECKED_BY)"
else
    TARBALL="$WORK/$ASSET"
    proto_download_verified "https://github.com/$REPOSITORY/releases/download/$TAG/$ASSET" "$TARBALL" "$SHA256"
fi

# --- Install as <site-packages>/colabfold_binaries/ ---
tar -xzf "$TARBALL" -C "$WORK"
EXTRACTED=$(find "$WORK" -mindepth 1 -maxdepth 1 -type d -name 'colabfold_binaries-*' | head -n 1)
if [ -z "$EXTRACTED" ] || [ ! -f "$EXTRACTED/manifest.json" ]; then
    echo "ERROR: $TARBALL holds no colabfold_binaries-<version>-<variant>-<platform>/ tree with a manifest.json." >&2
    exit 1
fi
read -r BUILT_VARIANT BUILT_PLATFORM BUILT_CUBLAS < <(python - "$EXTRACTED/manifest.json" <<'PY'
import json, sys

manifest = json.load(open(sys.argv[1]))
print(manifest["variant"], manifest["platform"], manifest.get("cublas", "-"))
PY
)
if [ "$BUILT_PLATFORM" != "$PLATFORM" ] || [ "$BUILT_VARIANT" != "$VARIANT" ]; then
    echo "ERROR: $TARBALL is the $BUILT_VARIANT build for $BUILT_PLATFORM; this machine needs $VARIANT for $PLATFORM." >&2
    exit 1
fi
rm -rf "$SITE/colabfold_binaries"
mv "$EXTRACTED" "$SITE/colabfold_binaries"
if [ "$VARIANT" != metal ]; then
    uv pip install "nvidia-cublas-cu12==$BUILT_CUBLAS"
fi

"$SITE/colabfold_binaries/bin/cf-af3" --help > /dev/null
echo "colabfold env setup complete!"
