"""In-env dump of the MSA rows ``cf-af3``'s featuriser builds for Boltz-2, for the feature-parity test.

Run by ``test_boltz2_msa_rows_match_the_reference`` in ``test_boltz2_colabfold.py`` in the colabfold
env, with a scenarios file (``{name: {"job": <cf-af3 job path>}}``) and an output path. For each job
it runs the release's ``af3-featurise --no-weights --family=boltz2`` and decodes ``batch.msaPacked``,
whose cells hold ``residue | deletion << 8 | mask << 16 | paired << 17``, row by row over the tokens.

It writes ``{name: {"rows": [...], "deletions": [...], "paired": [...]}}`` over the protein tokens: each
row's residues as one-letter codes (``-`` for a gap), its deletion counts, and its paired flags. The
reference's ``_boltz2_msa_features_env_check.py`` writes the same shape from Boltz-2's own featuriser.
"""

from __future__ import annotations

import json
import struct
import subprocess
import sys
import sysconfig
import tempfile
from pathlib import Path

# cf-af3's residue codes: AlphaFold 3's order, then unknown and gap.
_LETTERS = "ARNDCQEGHILKMFPSTWYVX-"


def _ints(index: dict[str, list[str]], blob: bytes, name: str) -> tuple[int, ...]:
    """Return a tensor of ``model.bin`` as integers; ``model.idx`` gives its offset and length in 4-byte words."""
    offset, length = int(index[name][2]), int(index[name][3])
    return struct.unpack(f"<{length}i", blob[offset * 4 : (offset + length) * 4])


def _rows(featurise: Path, job: str) -> dict[str, list]:
    with tempfile.TemporaryDirectory() as out:
        subprocess.run(
            [str(featurise), out, "--no-weights", "--family=boltz2", f"--job={job}"], check=True, capture_output=True
        )
        index = {line.split()[1]: line.split() for line in (Path(out) / "model.idx").read_text().splitlines()}
        blob = (Path(out) / "model.bin").read_bytes()
    tokens = int(index["batch.tokens"][2])
    polymer = [
        not any(flags)
        for flags in zip(*(_ints(index, blob, f"batch.{kind}") for kind in ("isDna", "isRna", "isLigand")), strict=True)
    ]
    packed = _ints(index, blob, "batch.msaPacked")
    result: dict[str, list] = {"rows": [], "deletions": [], "paired": []}
    for start in range(0, len(packed), tokens):
        cells = [cell for cell, keep in zip(packed[start : start + tokens], polymer, strict=True) if keep]
        assert all(cell >> 16 & 1 for cell in cells), "a masked MSA cell"
        result["rows"].append("".join(_LETTERS[cell & 0xFF] for cell in cells))
        result["deletions"].append([cell >> 8 & 0xFF for cell in cells])
        result["paired"].append([cell >> 17 & 1 for cell in cells])
    return result


scenarios = json.loads(Path(sys.argv[1]).read_text())
featurise = Path(sysconfig.get_paths()["purelib"]) / "colabfold_binaries" / "cpp" / "featurise" / "af3-featurise"
Path(sys.argv[2]).write_text(
    json.dumps({name: _rows(featurise, scenario["job"]) for name, scenario in scenarios.items()})
)
print("COLABFOLD_MSA_FEATURES_OK")
