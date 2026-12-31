# shellcheck shell=bash
# Sourced by standalone_helpers.sh. Source builds, git checkouts and prebuilt binaries.


# ---------------------------------------------------------------------------
# proto_install_mkdssp <link>
#
# Install DSSP 4.6.0 (mkdssp) from conda-forge into its own prefix inside the
# env and symlink it at <link> (symlinked, since a copy loses its RPATH). For
# toolkits whose bundled dssp binary is x86_64-only.
#
# Its own prefix because that build needs zlib>=1.3.2 while PyRosetta 2023.11,
# the only linux-aarch64 build, pins zlib 1.2.13: installing it into the env
# silently removes PyRosetta. The 4.6.1 builds' mkdssp needs a libmcfp symbol
# no libmcfp release has; the 4.6.0 _0 build predates that dependency.
#
# Reference: tools/binder_design/bindcraft/standalone/setup.sh
# ---------------------------------------------------------------------------
proto_install_mkdssp() {
    local link="$1" prefix="$VENV_PATH/dssp_env"
    "$MAMBA_BIN" create -y -p "$prefix" -c conda-forge "dssp=4.6.0=*_0"
    mkdir -p "$(dirname "$link")"
    ln -sf "$prefix/bin/mkdssp" "$link"
    # Fail setup here rather than mid-design if mkdssp cannot load its libraries.
    "$link" --version >/dev/null
}


# ---------------------------------------------------------------------------
# proto_build_dalphaball <dest>
#
# Build DAlphaBall (the alpha-shape SASA helper Rosetta's BUNS filter runs)
# from source into <dest>, for toolkits whose bundled binary is x86_64-only.
# Its gfortran/gmp toolchain gets its own prefix inside the env, and the binary
# carries a DT_RPATH to it (which, unlike RUNPATH, outranks LD_LIBRARY_PATH),
# so the env's own solve is untouched.
#
# Reference: tools/binder_design/bindcraft/standalone/setup.sh
# ---------------------------------------------------------------------------
# The body runs in a subshell, so its EXIT trap removes the clone on any exit
# without replacing the calling setup.sh's own trap, and its variables stay
# private without `local` (which the trap would outlive).
proto_build_dalphaball() (
    dest="$1" prefix="$VENV_PATH/dalphaball_env"
    "$MAMBA_BIN" create -y -p "$prefix" -c conda-forge gfortran gmp
    # Exits even where a caller's `if` or `||` turns off errexit, so the trap is only set on a
    # path mktemp just created.
    src=$(mktemp -d) || exit 1
    trap 'rm -rf -- "$src"' EXIT
    git clone https://github.com/outpace-bio/DAlphaBall.git "$src"
    git -C "$src" checkout 7b9dc05fa2a40f7ea36c6d89973d150eaed459d9
    # The Makefile defaults FC to f77, which conda's gfortran does not provide.
    make -C "$src/src" FC="$prefix/bin/gfortran" CFLAGS="-I$prefix/include" \
        LDFLAGS="-L$prefix/lib -Wl,-rpath,$prefix/lib -Wl,--disable-new-dtags"
    mkdir -p "$(dirname "$dest")"
    install -m 755 "$src/src/DAlphaBall.gcc" "$dest"
)


# ---------------------------------------------------------------------------
# proto_ensure_git_checkout <url> <dir> <commit>
#
# Make <dir> a checkout of <commit> from <url> with every tracked file present.
# A checkout whose files were deleted since (a scratch purge) gets them back,
# including one whose .git the purge emptied: git can no longer read it, so a
# fresh .git is cloned beside it and moved in. Files git does not track are
# left alone, so a user's own checkout (a PROTO_<TOOL>_WEIGHTS_DIR override)
# is never deleted. Returns non-zero when the clone fails.
#
# Example:
#   proto_resolve_weights_dir puffin
#   proto_ensure_git_checkout https://github.com/jzhoulab/puffin.git "$WEIGHTS_DIR/puffin_repo" "$PUFFIN_COMMIT"
#
# Reference: tools/sequence_scoring/puffin/standalone/setup.sh
# ---------------------------------------------------------------------------
proto_ensure_git_checkout() {
    local url="$1" dir="$2" commit="$3" tmp
    mkdir -p "$dir"
    if [ -d "$dir/.git" ] && ! _proto_git_has_commit "$dir" "$commit"; then
        git -C "$dir" fetch --quiet origin "$commit" 2>/dev/null || git -C "$dir" fetch --quiet origin 2>/dev/null || true
    fi
    if ! _proto_git_has_commit "$dir" "$commit"; then
        echo "Cloning ${url} into ${dir}..."
        tmp="$(mktemp -d "$(dirname "$dir")/.$(basename "$dir").clone.XXXXXX")"
        if ! git clone --quiet --no-checkout "$url" "$tmp"; then
            rm -rf "$tmp"
            echo "ERROR: could not clone ${url}" >&2
            return 1
        fi
        rm -rf "${dir}/.git"
        mv "${tmp}/.git" "${dir}/.git"
        rm -rf "$tmp"
    fi
    # --force restores tracked files that were deleted since the last checkout
    git -C "$dir" checkout --quiet --force "$commit"
}

# Whether <dir> is itself the root of a repository holding <commit> (git -C would
# otherwise find a repository in a parent directory).
_proto_git_has_commit() {
    local dir="$1" commit="$2" top
    top="$(git -C "$dir" rev-parse --show-toplevel 2>/dev/null)" || return 1
    [ "$top" = "$(cd "$dir" && pwd -P)" ] || return 1
    git -C "$dir" rev-parse --verify --quiet "${commit}^{commit}" >/dev/null
}


# ---------------------------------------------------------------------------
# proto_install_binary <toolkit>
#
# Download the platform-specific binary described by binary_config.py in the
# current directory (the env-def dir setup.sh runs from) into the venv's bin/.
# The installer is proto_tools/utils/install_binary.py, located through
# $PROTO_INSTALL_BINARY; <toolkit> labels its progress and error messages.
#
# Example:
#   proto_install_binary blast
#
# Reference: tools/sequence_alignment/blast/standalone/setup.sh
# ---------------------------------------------------------------------------
proto_install_binary() {
    local toolkit="$1"
    python "${PROTO_INSTALL_BINARY:?PROTO_INSTALL_BINARY is unset; run setup.sh through proto-tools}" "$toolkit"
}
