#!/bin/bash
set -euo pipefail

echo "Setting up EternaFold standalone environment..."

if ! command -v g++ &>/dev/null || ! command -v make &>/dev/null; then
    echo "ERROR: g++ and make are required to compile EternaFold." >&2
    exit 1
fi

# EternaFold v1.3.1 (tag v1.3.1). The trap removes the clone on any exit, including a failed compile.
COMMIT=702d3e485e768a6f2355d5d065e1241b04618e61
BUILD_DIR=$(mktemp -d)
trap 'rm -rf -- "$BUILD_DIR"' EXIT
git clone https://github.com/eternagame/EternaFold.git "$BUILD_DIR/EternaFold"
git -C "$BUILD_DIR/EternaFold" checkout "$COMMIT"

echo "Compiling contrafold with the upstream Makefile..."
make -C "$BUILD_DIR/EternaFold/src" contrafold

# Confirm the binary runs and reproduces the README's MEA structure for its hammerhead example.
SRC="$BUILD_DIR/EternaFold"
"$SRC/src/contrafold" predict "$SRC/test.seq" --params "$SRC/parameters/EternaFoldParams.v1" > "$BUILD_DIR/check.txt" 2>&1 || true
if ! grep -qx '(((((((((((((......))))))..)....((((.....))))...))))))' "$BUILD_DIR/check.txt"; then
    echo "ERROR: the compiled contrafold did not reproduce the README prediction. Output:" >&2
    head -20 "$BUILD_DIR/check.txt" >&2
    exit 1
fi

install -m 755 "$SRC/src/contrafold" "$VENV_PATH/bin/contrafold"
install -d "$VENV_PATH/share/eternafold"
install -m 644 "$SRC/parameters/EternaFoldParams.v1" "$SRC/LICENSE" "$VENV_PATH/share/eternafold/"

echo "EternaFold setup complete!"
