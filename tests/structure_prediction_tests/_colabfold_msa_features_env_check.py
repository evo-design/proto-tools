"""In-env dump of the MSA rows ``cf-af3``'s featuriser builds for a model, for the feature-parity tests.

Run by each predictor's ``test_<toolkit>_msa_rows_match_the_reference`` in the colabfold env, with the
model's ``--family=`` name, a scenarios file (``{name: {"job": <cf-af3 job path>}}``) and an output
path. For each job it runs the release's ``af3-featurise --no-weights --family=<family>`` and decodes
``batch.msaPacked``, whose cells hold ``residue | deletion << 8 | mask << 16 | paired << 17``, row by
row over the tokens. A family that keeps each cell's pairing and database apart (Chai-1) has them in
``batch.msaPaired`` and ``batch.msaSource`` instead of bit 17.

It writes ``{name: {"rows": [...], "deletions": [...], "paired": [...], "masks": [...]}}`` over the
protein tokens: each row's residues as one-letter codes (``-`` for a gap), its deletion counts, its
paired flags and its mask, plus ``"sources"`` (each cell's database) when the family has them. A
masked cell is written as a gap with no deletions, and a row masked on every protein token is left
out. Each reference's ``_<toolkit>_msa_features_env_check.py`` writes the
same shape from its own featuriser; one whose featuriser has no mask leaves ``masks`` out.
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


def _rows(featurise: Path, family: str, job: str) -> dict[str, list]:
    with tempfile.TemporaryDirectory() as out:
        subprocess.run(
            [str(featurise), out, "--no-weights", f"--family={family}", f"--job={job}"], check=True, capture_output=True
        )
        index = {line.split()[1]: line.split() for line in (Path(out) / "model.idx").read_text().splitlines()}
        blob = (Path(out) / "model.bin").read_bytes()
    tokens = int(index["batch.tokens"][2])
    polymer = [
        not any(flags)
        for flags in zip(*(_ints(index, blob, f"batch.{kind}") for kind in ("isDna", "isRna", "isLigand")), strict=True)
    ]
    packed = _ints(index, blob, "batch.msaPacked")
    paired = _ints(index, blob, "batch.msaPaired") if "batch.msaPaired" in index else None
    sources = _ints(index, blob, "batch.msaSource") if "batch.msaSource" in index else None
    result: dict[str, list] = {"rows": [], "deletions": [], "paired": [], "masks": []}
    if sources is not None:
        result["sources"] = []
    for start in range(0, len(packed), tokens):

        def protein(values: tuple[int, ...], start: int = start) -> list[int]:
            return [value for value, keep in zip(values[start : start + tokens], polymer, strict=True) if keep]

        cells = protein(packed)
        mask = [cell >> 16 & 1 for cell in cells]
        if not any(mask):
            continue
        result["rows"].append(
            "".join(_LETTERS[cell & 0xFF] if on else "-" for cell, on in zip(cells, mask, strict=True))
        )
        result["deletions"].append([cell >> 8 & 0xFF if on else 0 for cell, on in zip(cells, mask, strict=True)])
        result["paired"].append(protein(paired) if paired is not None else [cell >> 17 & 1 for cell in cells])
        result["masks"].append(mask)
        if sources is not None:
            result["sources"].append(protein(sources))
    return result


family = sys.argv[1]
scenarios = json.loads(Path(sys.argv[2]).read_text())
featurise = Path(sysconfig.get_paths()["purelib"]) / "colabfold_binaries" / "cpp" / "featurise" / "af3-featurise"
Path(sys.argv[3]).write_text(
    json.dumps({name: _rows(featurise, family, scenario["job"]) for name, scenario in scenarios.items()})
)
print("COLABFOLD_MSA_FEATURES_OK")
