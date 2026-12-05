#!/bin/bash
# Install antiSMASH 8.0.4 from bioconda (with its HMMER, DIAMOND, BLAST+ and prodigal) and xz for unpacking its databases.
# The databases are a registered dataset (antismash-databases), provisioned separately.
set -euo pipefail
source standalone_helpers.sh

echo "Installing antiSMASH 8.0.4 from bioconda..."
"$MAMBA_BIN" install -y -p "$VENV_PATH" -c conda-forge -c bioconda "antismash=8.0.4" xz

# Prepare antiSMASH's packaged module data (aggregate and press its detection HMMs, build CSS).
# A database path containing "mounted_at_runtime" makes every module skip the large databases,
# as antiSMASH's own Docker build does. prepare_module_data() is called directly because
# `antismash --prepare-data` first checks every module's prerequisites, and the MITE check
# raises when no database is present.
export PATH="$VENV_PATH/bin:$PATH" MPLCONFIGDIR="$(mktemp -d)"
"$VENV_PATH/bin/python" - "$VENV_PATH/databases_mounted_at_runtime" <<'PY'
import sys

import antismash
from antismash.main import prepare_module_data

antismash.config.build_config(["--databases", sys.argv[1], "--cpus", "1"], modules=antismash.get_all_modules())
prepare_module_data()
PY

echo "antiSMASH setup complete!"
