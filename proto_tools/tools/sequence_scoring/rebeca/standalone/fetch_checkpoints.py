"""Fetch the two pre-trained REBECA CNN-LSTM checkpoints out of the Zenodo rebeca.zip archive.

The published models are two ``starting_model.pth`` members of a 12.5 GB zip (Zenodo record
11081336, CC BY 4.0) that otherwise holds ~2,000 fine-tuning checkpoints. Only the two 4.7 MB
members are needed, so each is read with HTTP Range requests (Zenodo serves byte ranges) at the
offsets of the record's immutable archive, inflated, and checked against its SHA-256 before being
moved into place. The ``standalone_helpers.sh`` download helpers fetch whole files only, which
is why this does not go through them.

Usage (called by setup.sh):
    python fetch_checkpoints.py <weights_dir>
"""

import hashlib
import os
import struct
import sys
import time
import urllib.request
import zlib

from standalone_helpers import get_logger

logger = get_logger(__name__)

ARCHIVE_URL = "https://zenodo.org/api/records/11081336/files/rebeca.zip/content"

# name -> (zip member, local header offset, compressed size, uncompressed size, sha256).
# The offsets and sizes come from the archive's central directory; both members are deflated.
CHECKPOINTS = {
    "kuo_all.pth": (
        "rebeca/rebeca/experiments/exp_142_rep_random/starting_model.pth",
        2964303836,
        4387753,
        4726795,
        "f4cfd463e14e5ed937e922568c667ecec2e2fd3f14ee481d1d5c8099ff97f3c2",
    ),
    "fepb.pth": (
        "rebeca/rebeca/experiments/exp_123_random/starting_model.pth",
        1931938439,
        4385878,
        4726795,
        "beced8f3cc9743f5d95042e9e42577fe1b1aef528e9056f69845c65343dbe320",
    ),
}

_LOCAL_HEADER = struct.Struct("<IHHHHHIIIHH")
_LOCAL_HEADER_SIGNATURE = 0x04034B50
_STALL_SECONDS = float(os.environ.get("PROTO_DOWNLOAD_STALL_SECONDS", "300"))


def fetch_range(start: int, length: int) -> bytes:
    """Return ``length`` bytes of the archive from ``start``, retrying transient failures."""
    request = urllib.request.Request(ARCHIVE_URL, headers={"Range": f"bytes={start}-{start + length - 1}"})
    for attempt in range(5):
        try:
            with urllib.request.urlopen(request, timeout=_STALL_SECONDS) as response:
                if response.status != 206:
                    raise RuntimeError(f"rebeca: expected HTTP 206 for a byte range, got {response.status}")
                data: bytes = response.read()
            if len(data) != length:
                raise RuntimeError(f"rebeca: short range read ({len(data)} of {length} bytes)")
            return data
        except (OSError, RuntimeError) as exc:  # noqa: PERF203 -- retry each range request
            if attempt == 4:
                raise
            logger.warning(f"rebeca: range request failed ({exc}); retrying")
            time.sleep(5 * (attempt + 1))
    raise AssertionError("unreachable")


def fetch_member(member: str, offset: int, compressed: int, size: int) -> bytes:
    """Read one deflated zip member from its local header onward and inflate it."""
    header = fetch_range(offset, _LOCAL_HEADER.size)
    fields = _LOCAL_HEADER.unpack(header)
    if fields[0] != _LOCAL_HEADER_SIGNATURE or fields[3] != 8:
        raise RuntimeError(f"rebeca: no deflated local header for {member} at offset {offset}")
    name_length, extra_length = fields[9], fields[10]
    body = fetch_range(offset + _LOCAL_HEADER.size, name_length + extra_length + compressed)
    if body[:name_length].decode() != member:
        raise RuntimeError(f"rebeca: archive member at offset {offset} is not {member}")
    data = zlib.decompress(body[name_length + extra_length :], -zlib.MAX_WBITS)
    if len(data) != size:
        raise RuntimeError(f"rebeca: {member} inflated to {len(data)} bytes, expected {size}")
    return data


def main(weights_dir: str) -> None:
    """Fetch every checkpoint not already present with the right checksum."""
    os.makedirs(weights_dir, exist_ok=True)
    for name, (member, offset, compressed, size, sha256) in CHECKPOINTS.items():
        dest = os.path.join(weights_dir, name)
        if os.path.exists(dest):
            with open(dest, "rb") as f:
                if hashlib.sha256(f.read()).hexdigest() == sha256:
                    logger.info(f"rebeca: {name} already present")
                    continue
        logger.info(f"rebeca: fetching {name} ({member})")
        data = fetch_member(member, offset, compressed, size)
        digest = hashlib.sha256(data).hexdigest()
        if digest != sha256:
            raise RuntimeError(f"rebeca: {name} has sha256 {digest}, expected {sha256}")
        tmp = f"{dest}.tmp.{os.getpid()}"
        with open(tmp, "wb") as f:
            f.write(data)
        os.replace(tmp, dest)


if __name__ == "__main__":
    if len(sys.argv) != 2:
        raise SystemExit("usage: python fetch_checkpoints.py <weights_dir>")
    main(sys.argv[1])
