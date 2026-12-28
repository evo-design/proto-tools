#!/bin/bash
# Setup script for CRISPRtracrRNA standalone environment
set -euo pipefail

source standalone_helpers.sh

echo "Setting up CRISPRtracrRNA standalone environment..."

# Detect platform for package installation.
# scikit-learn 0.22, vmatch, and several bioconda tools only have x86_64
# builds.  On macOS arm64 we force osx-64 packages and run via Rosetta 2.
# Linux aarch64 is unsupported because there is no transparent x86_64
# emulation layer equivalent to Rosetta.
ARCH=$(uname -m)
OS=$(uname -s)

if [ "$OS" = "Linux" ] && [ "$ARCH" != "x86_64" ]; then
    echo "ERROR: CRISPRtracrRNA requires x86_64 bioconda packages (vmatch, etc.)" >&2
    echo "       that are not available on Linux $ARCH." >&2
    exit 1
fi

# Platform for package installation (force x86_64 on macOS arm64)
MAMBA_EXTRA_ARGS=()
if [ "$OS" = "Darwin" ] && [ "$ARCH" = "arm64" ]; then
    if ! arch -x86_64 /usr/bin/true 2>/dev/null; then
        echo "ERROR: crispr_tracr_rna setup: needs Rosetta 2 on Apple silicon, because vmatch and its other programs are x86_64 only. Install it with: softwareupdate --install-rosetta" >&2
        exit 1
    fi
    echo "Detected macOS arm64 — using osx-64 packages via Rosetta 2..."
    # Newer libcxx drops symbols scikit-learn 0.22 links to, and crashes IntaRNA.
    MAMBA_EXTRA_ARGS=(--platform osx-64 libcxx=18.1.8)
fi

CRISPR_TRACR_RNA_COMMIT="d4cbbbb2172d4114c28fdb8a93c8abae871140f3"
CRISPR_IDENTIFY_COMMIT="474896ce3c9b89a609e69ac9d2fcdf78e4e2aad4"
CRISPR_CAS_IDENTIFIER_COMMIT="0a7f2e743a63f15a64776ccb686ddebd9523e30c"
HMM_SETS_SHA256="1fa356d92c949e83281ff2af8b821b6d0fdfc42a75cbe775c81fd92d3ae0e0b6"
TRAINED_MODELS_SHA256="8867d714ac44de0537e6799c1c7228f9ec1a3f3106fec04d5d9bf1333e7c7888"

echo "Cloning CRISPRtracrRNA repository..."
INSTALL_DIR="${PREFIX:-$VENV_PATH}/CRISPRtracrRNA"
if [ ! -d "$INSTALL_DIR" ]; then
    git clone https://github.com/BackofenLab/CRISPRtracrRNA.git "$INSTALL_DIR"
    git -C "$INSTALL_DIR" checkout "$CRISPR_TRACR_RNA_COMMIT"
fi

echo "Cloning CRISPRidentify into CRISPRtracrRNA tools directory..."
IDENTIFY_DIR="$INSTALL_DIR/tools/CRISPRidentify/CRISPRidentify"
if [ ! -f "$IDENTIFY_DIR/CRISPRidentify.py" ]; then
    git clone https://github.com/BackofenLab/CRISPRidentify.git "$IDENTIFY_DIR"
    git -C "$IDENTIFY_DIR" checkout "$CRISPR_IDENTIFY_COMMIT"
fi

echo "Cloning CRISPRcasIdentifier into CRISPRtracrRNA tools directory..."
CAS_ID_DIR="$INSTALL_DIR/tools/CRISPRcasIdentifier/CRISPRcasIdentifier"
if [ ! -f "$CAS_ID_DIR/CRISPRcasIdentifier.py" ]; then
    git clone https://github.com/BackofenLab/CRISPRcasIdentifier.git "$CAS_ID_DIR"
    git -C "$CAS_ID_DIR" checkout "$CRISPR_CAS_IDENTIFIER_COMMIT"
fi

# CRISPRcasIdentifier expects models at BASE_DIR/{HMM_sets,trained_models}.tar.gz.
# Pre-extract here: upstream's lazy tar.extractall() lands in CWD, which is wrong
# when invoked from a per-worker temp dir.
CAS_MODELS_SENTINEL="$CAS_ID_DIR/.proto_models_downloaded"
if [ ! -f "$CAS_MODELS_SENTINEL" ]; then
    echo "Downloading CRISPRcasIdentifier HMM/ML models from Google Drive..."
    proto_download_gdrive 1YbTxkn9KuJP2D7U1-6kL1Yimu_4RqSl1 "$CAS_ID_DIR/HMM_sets.tar.gz"
    proto_download_gdrive 1Nc5o6QVB6QxMxpQjmLQcbwQwkRLk-thM "$CAS_ID_DIR/trained_models.tar.gz"
    if [ "$(proto_sha256 "$CAS_ID_DIR/HMM_sets.tar.gz")" != "$HMM_SETS_SHA256" ] ||
        [ "$(proto_sha256 "$CAS_ID_DIR/trained_models.tar.gz")" != "$TRAINED_MODELS_SHA256" ]; then
        echo "ERROR: crispr_tracr_rna setup: a CRISPRcasIdentifier model archive does not match its expected SHA-256" >&2
        exit 1
    fi
    ( cd "$CAS_ID_DIR" && tar -xzf HMM_sets.tar.gz && tar -xzf trained_models.tar.gz )
    touch "$CAS_MODELS_SENTINEL"
fi

echo "Creating isolated conda environment (Python 3.8 + scikit-learn 0.22)..."
echo "CRISPRidentify's pickled models require sklearn 0.22 (incompatible with 3.12)."
echo "Using $VENV_PATH/conda_deps to avoid polluting base env..."

# Program versions follow upstream's environment.yml. Left open, the solver can fall back to IntaRNA 1.2.5, which lacks -q.
echo "Creating conda environment with micromamba..."
"$MAMBA_BIN" create -p "$VENV_PATH/conda_deps" -y -c conda-forge -c bioconda \
    ${MAMBA_EXTRA_ARGS[@]+"${MAMBA_EXTRA_ARGS[@]}"} \
    python=3.8 scikit-learn=0.22.1 \
    numpy=1.23.5 h5py=3.11.0 dill=0.3.9 networkx=3.1 pyyaml=6.0.2 regex=2024.7.24 requests=2.32.3 \
    biopython=1.83 pandas=2.0.3 scipy=1.10.1 joblib=1.4.2 python-levenshtein=0.25.1 \
    intarna=3.2.0 infernal=1.1.4 prodigal=2.6.3 hmmer=3.3.2 viennarna=2.4.15 \
    vmatch=2.3.0 clustalo=1.2.3 blast=2.5.0 fasta3=36.3.8

echo "Applying upstream patches..."
python3 -c "
from pathlib import Path; import sys; d = Path(sys.argv[1])
patches = [
    ('modules/run_identify_and_identifyer.py',
     '--fast_run True\"', '--fast_run True --strand False\"', '--strand False'),
    ('modules/consistency_score_maker.py',
     'header, info_lines = lines[0]',
     'if not lines:\n            return\n        header, info_lines = lines[0]', 'if not lines'),
    ('modules/candidate_ranking.py',
     'header, info_lines = lines[0]',
     'if not lines:\n            return\n        header, info_lines = lines[0]', 'if not lines'),
    # Fix fasta36 arg order: -m8 before positional args (macOS Rosetta compat)
    ('modules/anti_repeat_search.py', ' -m 8', '', '-m8'),
    ('modules/anti_repeat_search.py', 'fasta36 ', 'fasta36 -m8 ', 'fasta36 -m8'),
]
for rel, find, repl, guard in patches:
    p = d / rel
    if not p.exists(): continue
    t = p.read_text()
    if guard in t or find not in t: print(f'  OK: {rel}'); continue
    p.write_text(t.replace(find, repl)); print(f'  PATCHED: {rel}')
" "$INSTALL_DIR"

echo "Setting CRISPR_TRACR_RNA_PATH..."
export CRISPR_TRACR_RNA_PATH="$INSTALL_DIR"

echo "CRISPRtracrRNA setup complete!"
echo "Set CRISPR_TRACR_RNA_PATH=$INSTALL_DIR to use this installation."
