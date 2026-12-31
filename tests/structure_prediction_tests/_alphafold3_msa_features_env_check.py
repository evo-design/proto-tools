"""In-env dump of the MSA rows AlphaFold 3's featuriser builds, for the feature-parity test.

Run by ``test_alphafold3_msa_rows_match_the_reference`` in ``test_af3_colabfold.py`` in the alphafold3
env, with a scenarios file (``{name: {"json": <AlphaFold 3 input JSON path>}}``) and an output path.
For each input it runs AlphaFold 3's own ``featurise_input`` and reads the rows of the ``msa``
feature that ``msa_mask`` marks present.

It writes ``{name: {"rows": [...], "deletions": [...]}}`` over the protein tokens: each row's residues
as one-letter codes (``-`` for a gap) and its deletion counts. AlphaFold 3 keeps no paired flags.
``_colabfold_msa_features_env_check.py`` writes the same shape from ``cf-af3``'s featuriser.
"""

from __future__ import annotations

import json
import pathlib
import sys

import numpy as np
from alphafold3.common import folding_input
from alphafold3.constants import chemical_components
from alphafold3.data import featurisation

# AlphaFold 3's residue codes: the twenty amino acids, then unknown and gap.
_LETTERS = "ARNDCQEGHILKMFPSTWYVX-"


def _rows(path: str) -> dict[str, list]:
    (fold_input,) = folding_input.load_fold_inputs_from_path(pathlib.Path(path))
    ccd = chemical_components.Ccd(user_ccd=fold_input.user_ccd)
    batch = featurisation.featurise_input(fold_input, ccd=ccd, buckets=None)[0]
    msa, mask = np.asarray(batch["msa"]), np.asarray(batch["msa_mask"])
    deletions = np.asarray(batch["deletion_matrix"])
    result: dict[str, list] = {"rows": [], "deletions": []}
    for row, present, deleted in zip(msa, mask, deletions, strict=True):
        if not present.any():
            continue
        assert present.all(), "a partly masked MSA row"
        result["rows"].append("".join(_LETTERS[code] for code in row))
        result["deletions"].append([int(count) for count in deleted])
    return result


scenarios = json.loads(pathlib.Path(sys.argv[1]).read_text())
pathlib.Path(sys.argv[2]).write_text(
    json.dumps({name: _rows(scenario["json"]) for name, scenario in scenarios.items()})
)
print("ALPHAFOLD3_MSA_FEATURES_OK")
