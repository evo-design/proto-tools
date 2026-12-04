#!/bin/bash
# AkitaV2: basenji at a pinned commit on TensorFlow 2.15, plus the eight cross-validation fold models.
set -euo pipefail
source standalone_helpers.sh

echo "Setting up AkitaV2 standalone environment..."
uv pip install "tensorflow-cpu~=2.15.0"
uv pip install -r requirements.txt

# basenji's modules have no __init__.py, so find_packages() installs nothing; upstream uses
# `python setup.py develop`. The equivalent here is a .pth entry for the pinned source tree.
BASENJI_COMMIT="06ce5d387e20b47184d05433b3983163c5f923cd"
BASENJI_DIR="$VENV_PATH/opt/basenji"
proto_download_archive "https://codeload.github.com/calico/basenji/tar.gz/${BASENJI_COMMIT}" "$BASENJI_DIR" -z --strip-components=1
SITE_PACKAGES="$(python -c 'import sysconfig; print(sysconfig.get_paths()["purelib"])')"
echo "$BASENJI_DIR" > "$SITE_PACKAGES/basenji_src.pth"

BASE_URL="https://storage.googleapis.com/basenji_hic/3-2021/models"
PARAMS_SHA256="7bac19679644f7e35c4ca5eb23d180e6d8dc4ba3c55ebccd48e301427c2ed7b2"
proto_resolve_weights_dir akitav2
while read -r fold human_sha256 mouse_sha256; do
    proto_download_verified "${BASE_URL}/${fold}/train/params.json" "$WEIGHTS_DIR/${fold}_params.json" "$PARAMS_SHA256"
    proto_download_verified "${BASE_URL}/${fold}/train/model0_best.h5" "$WEIGHTS_DIR/${fold}_model0_best.h5" "$human_sha256"
    proto_download_verified "${BASE_URL}/${fold}/train/model1_best.h5" "$WEIGHTS_DIR/${fold}_model1_best.h5" "$mouse_sha256"
done <<'FOLDS'
f0c0 ab52570ec9bd90fc267f39f8711c92c2eb4670ea8ede0a3bfaf7eb18db355eb0 651f8c4c07599cc9c164da2ebb7eb088ced6e89ed3e2873176844d028f03530a
f1c0 8bbe1f6ef07bfeed1b272a85894dc93715a79f5e7fcb33b3d3e386bcad9bf0c6 c70f6793d2a183e11682e3c9b64671ca898b415f72f7df738777493a00e00699
f2c0 460aa8117a77d8be89eeaf2e8ded702d922ddccac22bee0fdd7a952ac8851362 43a95b7c73011feb12804af40768d06a7a34781005960c601af09e71bb369402
f3c0 1f0e474c82ad79966113b626d42905b4e3faf17e67bf28b3118a06ac6a65d26c fd639887ef2e7313550311597363c5461b737d16cfb02f3a391332221239bf6b
f4c0 7b58b333e10f418bc4e4bad114e9c7b1fd3c43a7bef7b8d2dfa3c76e4e6c2f8e 9b47acc22f59907d68ac8655b92b52816651c6d127fc3fe85d0e71582c6a4ce5
f5c0 f415784778fe31322a77f0aa7834c0831c732bc016a3193b27b3d18fd7532b05 7560bcc8e3ab8c72b5d2587ca56fcc38a02227dc28cc3ed707a5c91f97ce9dd6
f6c0 93c50c9b2d51c74c8e5065393a2c8196ce9f55e5a2bd4bf84e812a5d615b2f32 8007722e761856e1b0927b5de3c9fd42eb5754d8ff8b57c6248bc66133effc37
f7c0 e13adabe26f13b5779516a2541a96d0e62ce412998f23c00e0108f7400094e2b e64a408fa488be3589eb2c749e4a4df6c07d1dfba0ef80f8d3b231e79985166c
FOLDS

python -c "from basenji import seqnn; import tensorflow as tf; print('AkitaV2 OK: TF', tf.__version__)"
echo "AkitaV2 setup complete!"
