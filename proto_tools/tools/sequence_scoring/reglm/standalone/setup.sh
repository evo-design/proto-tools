#!/bin/bash
# Setup script for the regLM yeast promoter regression-oracle environment.
#
# regLM (https://github.com/Genentech/regLM, MIT) is installed from a pinned commit with --no-deps:
# its setup.cfg pins torch<2.0 plus captum and bpnet-lite, which only its training and
# interpretation code uses. requirements.txt pins what reglm.regression needs instead.
#
# The two "separate" yeast regression checkpoints are published in the paper's Zenodo record
# 12668907 (CC-BY-4.0) inside yeast_promoters.tar.gz. Only those two files are extracted, then
# checked against their SHA-256. Keep the file names in sync with _BUNDLED_CHECKPOINTS in inference.py.
set -euo pipefail
source standalone_helpers.sh

echo "Setting up regLM standalone environment..."

proto_install_pytorch

echo "Installing remaining dependencies..."
uv pip install -r requirements.txt

REGLM_COMMIT="ad394ceea51da8f9ed34a00d8b7344546a8c46a5"
echo "Installing regLM at ${REGLM_COMMIT}..."
uv pip install --no-deps "regLM @ git+https://github.com/Genentech/regLM.git@${REGLM_COMMIT}"

proto_resolve_weights_dir reglm
CKPT_DIR="${WEIGHTS_DIR}/yeast_regression_separate"
ZENODO_ARCHIVE="https://zenodo.org/records/12668907/files/yeast_promoters.tar.gz"
MEMBER_PREFIX="yeast_promoters/03_regression_separate"
COMPLEX_CKPT="yeast_regression_separate_complex.ckpt"
DEFINED_CKPT="yeast_regression_separate_defined.ckpt"
COMPLEX_SHA256="dca31f3b25b36f58d44919e3b82bf7f81b8ff4746237b0e1484c2f01f485d17f"
DEFINED_SHA256="316897d8d216f9b46ee86aebed55a9a27d1b9e6d136c53faae98f698b9d64062"

echo "Fetching regLM yeast regression checkpoints..."
proto_download_archive "$ZENODO_ARCHIVE" "$CKPT_DIR" -z --strip-components=2 \
    "${MEMBER_PREFIX}/${COMPLEX_CKPT}" "${MEMBER_PREFIX}/${DEFINED_CKPT}"

for pair in "${COMPLEX_CKPT}:${COMPLEX_SHA256}" "${DEFINED_CKPT}:${DEFINED_SHA256}"; do
    name="${pair%%:*}"
    expected="${pair##*:}"
    if [ "$(proto_sha256 "${CKPT_DIR}/${name}")" != "$expected" ]; then
        echo "ERROR: ${name} failed SHA-256 verification; removing ${CKPT_DIR} so the next setup re-downloads it" >&2
        rm -rf "$CKPT_DIR"
        exit 1
    fi
done

echo "regLM setup complete!"
