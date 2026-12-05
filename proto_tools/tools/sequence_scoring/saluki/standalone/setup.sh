#!/bin/bash
# Saluki: basenji at a pinned commit on TensorFlow 2.15, plus the 50 published train_gru models.
set -euo pipefail
source standalone_helpers.sh

echo "Setting up Saluki standalone environment..."
uv pip install "tensorflow-cpu~=2.15.0"
uv pip install -r requirements.txt

# basenji's modules have no __init__.py, so find_packages() installs nothing; upstream uses
# `python setup.py develop`. The equivalent here is a .pth entry for the pinned source tree.
BASENJI_COMMIT="06ce5d387e20b47184d05433b3983163c5f923cd"
BASENJI_DIR="$VENV_PATH/opt/basenji"
proto_download_archive "https://codeload.github.com/calico/basenji/tar.gz/${BASENJI_COMMIT}" "$BASENJI_DIR" -z --strip-components=1
SITE_PACKAGES="$(python -c 'import sysconfig; print(sysconfig.get_paths()["purelib"])')"
echo "$BASENJI_DIR" > "$SITE_PACKAGES/basenji_src.pth"

# The models ship only inside Zenodo record 6326409's 18.75 GB datasets.zip, under
# datasets/deeplearning/train_gru/f{fold}_c{cycle}/train/. Rather than download the archive,
# read just the 150 needed members (about 208 MB) with HTTP range requests. Files already in the
# weights directory (for example unzipped from a local copy, see the README) are kept when their
# checksum matches weights_sha256.txt.
proto_resolve_weights_dir saluki
proto_with_lock "$WEIGHTS_DIR/.saluki_weights.lock" python - "$WEIGHTS_DIR" "$(pwd)/weights_sha256.txt" <<'PY'
import hashlib, io, os, sys, urllib.request, zipfile

URL = "https://zenodo.org/api/records/6326409/files/datasets.zip/content"
PREFIX = "datasets/deeplearning/train_gru/"
weights_dir, manifest = sys.argv[1], sys.argv[2]


def sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


class HttpRangeFile(io.RawIOBase):
    """Seekable read-only view of a remote file, one HTTP range request per read."""

    def __init__(self, url):
        self.url, self.pos = url, 0
        with urllib.request.urlopen(urllib.request.Request(url, method="HEAD"), timeout=60) as response:
            self.size = int(response.headers["Content-Length"])

    def seekable(self):
        return True

    def readable(self):
        return True

    def tell(self):
        return self.pos

    def seek(self, offset, whence=0):
        self.pos = {0: offset, 1: self.pos + offset, 2: self.size + offset}[whence]
        return self.pos

    def readinto(self, buffer):
        end = min(self.pos + len(buffer), self.size) - 1
        if end < self.pos:
            return 0
        request = urllib.request.Request(self.url, headers={"Range": f"bytes={self.pos}-{end}"})
        with urllib.request.urlopen(request, timeout=300) as response:
            data = response.read()
        buffer[: len(data)] = data
        self.pos += len(data)
        return len(data)


expected = dict(line.split()[::-1] for line in open(manifest) if line.strip())
missing = [rel for rel, digest in sorted(expected.items())
           if not (os.path.exists(os.path.join(weights_dir, rel)) and sha256(os.path.join(weights_dir, rel)) == digest)]
if missing:
    print(f"[saluki] Fetching {len(missing)} model files from Zenodo 6326409 datasets.zip", flush=True)
    with zipfile.ZipFile(io.BufferedReader(HttpRangeFile(URL), buffer_size=4 << 20)) as archive:
        for rel in missing:
            model, name = rel.split("/")
            dest = os.path.join(weights_dir, rel)
            os.makedirs(os.path.dirname(dest), exist_ok=True)
            with archive.open(f"{PREFIX}{model}/train/{name}") as src, open(dest + ".part", "wb") as dst:
                dst.write(src.read())
            if sha256(dest + ".part") != expected[rel]:
                raise SystemExit(f"[saluki] checksum mismatch for {rel}")
            os.replace(dest + ".part", dest)
print(f"[saluki] {len(expected)} model files verified in {weights_dir}")
PY

python -c "from basenji import rnann; import tensorflow as tf; print('Saluki OK: TF', tf.__version__)"
echo "Saluki setup complete!"
