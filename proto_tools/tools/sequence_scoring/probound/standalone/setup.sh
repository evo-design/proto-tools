#!/bin/bash
# ProBoundTools (Bussemaker lab) built from a pinned commit, plus the MotifCentral v1.0.0 model catalog.
set -euo pipefail
source standalone_helpers.sh

PROBOUNDTOOLS_COMMIT="a79b75f0c08cac461fb438186b81882cdff599d0"
MOTIFCENTRAL_URL="https://motifcentral-resources.s3.us-west-2.amazonaws.com/MotifCentral.v1.0.0.json"
MOTIFCENTRAL_SHA256="7c3558f2a304bbc6cd8f183eccb2345e901c8f1f47cd4304a5bef32c6b305530"

echo "Installing OpenJDK 11 and Maven..."
"$MAMBA_BIN" install -p "$VENV_PATH" -c conda-forge -y "openjdk=11" maven

# The jar finds config/schema.general.json at <jar>/../../config, so keep the repository layout.
PBT_DIR="$VENV_PATH/opt/ProBoundTools"
proto_download_archive "https://codeload.github.com/BussemakerLab/ProBoundTools/tar.gz/${PROBOUNDTOOLS_COMMIT}" \
    "$PBT_DIR" -z --strip-components=1
JAR="$PBT_DIR/ProBoundTools/target/ProBound-jar-with-dependencies.jar"
if [ ! -f "$JAR" ]; then
    echo "Building ProBoundTools..."
    # The pom leaves ${jdk.version} undefined, so it is passed explicitly.
    M2_REPO="$(mktemp -d)"
    (cd "$PBT_DIR/ProBoundTools" && "$VENV_PATH/bin/mvn" -B -q -Djdk.version=1.8 -Dmaven.repo.local="$M2_REPO" package -DskipTests)
    rm -rf "$M2_REPO"
fi
test -f "$JAR"

proto_resolve_weights_dir probound
proto_download_verified "$MOTIFCENTRAL_URL" "$WEIGHTS_DIR/MotifCentral.v1.0.0.json" "$MOTIFCENTRAL_SHA256"

echo "ProBoundTools setup complete!"
