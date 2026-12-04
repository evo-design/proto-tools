#!/bin/bash
# Setup script for the Therapeutic Antibody Profiler (TAP) standalone environment.
#
# TAP numbers chains with ANARCII, models the Fv with ABodyBuilder2 (ImmuneBuilder), refines it
# with OpenMM and annotates it with DSSP. ABodyBuilder2's four antibody models (Zenodo 7258553,
# CC-BY-4.0) are downloaded into the weights cache and verified, and ImmuneBuilder's weights
# directory is pointed at them, since TAP calls the ABodyBuilder2 command line, which has no
# weights option.
set -euo pipefail
source standalone_helpers.sh

echo "Setting up TAP standalone environment..."

proto_install_pytorch

echo "Installing ANARCI, HMMER and DSSP from conda..."
# libmcfp=1.4.2 excludes the dssp 4.6.1 builds whose mkdssp needs a libmcfp symbol no release has.
"$MAMBA_BIN" install -p "$VENV_PATH" -c conda-forge -c bioconda -y \
    "anarci=2024.05.21" "hmmer=3.4" "dssp=4.6.1" "libmcfp=1.4.2"

echo "Installing Python dependencies from requirements.txt..."
uv pip install -r requirements.txt

# ─── ABodyBuilder2 weights ──────────────────────────────────────────────────
proto_resolve_weights_dir tap
ZENODO=https://zenodo.org/records/7258553/files
declare -A MODEL_SHA256=(
    [antibody_model_1]=ecefff604457a105fe405dcca44a76b046609ff2ac3c355329974659f6881e09
    [antibody_model_2]=91dd9f5ebca8cc68f292d3a40ccdbc8a86974e7cebc4853e19565ecb8a8d508b
    [antibody_model_3]=33085a728cfb1059d9e817b785a21f1dda74eff8f083a0c2a033ae88bdbdcd45
    [antibody_model_4]=e2d666a22b1f0a7219baec778e67f36e448ad0cd8eed8dae044af20eec163a04
)
for model in antibody_model_1 antibody_model_2 antibody_model_3 antibody_model_4; do
    proto_download_verified "$ZENODO/$model?download=1" "$WEIGHTS_DIR/$model" "${MODEL_SHA256[$model]}"
done

IB_WEIGHTS="$(python -c 'import ImmuneBuilder, os; print(os.path.join(os.path.dirname(ImmuneBuilder.__file__), "trained_model"))')"
if [ -d "$IB_WEIGHTS" ] && [ ! -L "$IB_WEIGHTS" ]; then
    # The ImmuneBuilder wheel ships empty placeholder files there; drop them, keep anything real.
    find "$IB_WEIGHTS" -maxdepth 1 -type f \( -size 0 -o -name .gitkeep \) -delete
    rmdir "$IB_WEIGHTS" || {
        echo "ERROR: $IB_WEIGHTS already holds files; remove it so it can point at $WEIGHTS_DIR" >&2
        exit 1
    }
fi
ln -sfn "$WEIGHTS_DIR" "$IB_WEIGHTS"

echo "Verifying TAP installation..."
command -v ABodyBuilder2 >/dev/null
command -v mkdssp >/dev/null
python -c "from tap_developability.cli import profile_sequence; import anarci, anarcii, openmm, pdbfixer"

echo "TAP setup complete!"
