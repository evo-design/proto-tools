#!/bin/bash
# Setup script for the DeepTMHMM 2 standalone environment.
#
# DeepTMHMM 2 (github.com/fteufel/DeepTMHMM2) and its ten checkpoints are fetched from GitHub at a
# pinned commit with no registration step. Its README states the downloadable version is free for
# academic use only, with commercial licensing on request (see the toolkit's license.yaml).
# The ESM-2 650M backbone is downloaded by fair-esm into this toolkit's torch cache on first use.
set -euo pipefail
source standalone_helpers.sh

DEEPTMHMM2_COMMIT="526f6c60f93c0868c7315413da8e669d12373cc3"

echo "Setting up DeepTMHMM 2 standalone environment..."
# Upstream pins torch==2.10.0.
proto_install_pytorch "torch==2.10.0"
uv pip install -r requirements.txt

proto_resolve_weights_dir deeptmhmm
BASE_URL="https://raw.githubusercontent.com/fteufel/DeepTMHMM2/${DEEPTMHMM2_COMMIT}/checkpoints"
while read -r name sha256; do
    proto_download_verified "${BASE_URL}/${name}" "${WEIGHTS_DIR}/${name}" "$sha256"
done <<'CKPTS'
topology_0.ckpt 26a328dd56a2860c1de0df10bd59d2937b77ec44ed6ba87ea32c43babf0c7d4d
topology_1.ckpt 76ad835b43204b7261d760706810292d927cb4dc17fc2f5555eda75ed16352fb
topology_2.ckpt 51045cb02b522ff1ff1c16778b6f7a1064136f1f7de3626c0fab015ee6560cd6
topology_3.ckpt f55679c10d8e88261d044fff5b3c7133eb9503405662e40708a03ae2ed0d51a5
topology_4.ckpt ba86bade6a5da73c66bbf031d6f6ac1d01ed5cdc542ef4c2be1f8919311ec3eb
memtype_0.ckpt 271d08374d0cc77328eba3df279a2a7cdbaac7ac03248cd9b105fdec261510aa
memtype_1.ckpt 2e758a6e7964dd5293bb9053831486c57671370f05864ae1686c81aebe5a97eb
memtype_2.ckpt f8513b413bb3f7f34f741f4ba7a71100798573e20f90fae2659fdea1af55af51
memtype_3.ckpt 01738ba5a15a48c66946448cbf6728374638b3cc3ce58222cf05296c0ec61231
memtype_4.ckpt 705cf7ffcb1eba6ee37e9750398241dcd5452ceeee521b5ef9772493de2ed218
CKPTS

echo "DeepTMHMM 2 setup complete!"
