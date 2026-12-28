"""In-env dump of the MSA rows OpenDDE's featuriser builds, for the feature-parity tests.

Run by ``test_opendde_msa_rows_match_the_reference`` in ``test_opendde_colabfold.py`` in the opendde
or opendde_v2 env, with a scenarios file (``{name: {"json": <OpenDDE input JSON path>, "use_msa":
bool}}``) and an output path. For each input it runs OpenDDE's own inference MSA featuriser, with
the paired rows merged into the unpaired ones as its inference config has it. With ``use_msa`` off
OpenDDE featurises no MSA and the model reads its placeholder, the query row alone.

It writes ``{name: {"rows": [...], "deletions": [...]}}``: each row's residues as one-letter codes
(``-`` for a gap) and its deletion counts. OpenDDE keeps no paired flags.
``_colabfold_msa_features_env_check.py`` writes the same shape from ``cf-af3``'s featuriser.
"""

from __future__ import annotations

import json
import os
import pathlib
import sys

import numpy as np
from standalone_helpers import export_weights_dir

# OpenDDE binds its CCD assets' root at import, as the worker sets it; one script serves both toolkits' envs.
export_weights_dir("OPENDDE_ROOT_DIR", pathlib.Path(os.environ["TOOL_VENV_PATH"]).name.removesuffix("_env"))

from opendde.data.inference.json_to_feature import SampleDictToFeatures  # noqa: E402
from opendde.data.msa.msa_featurizer import InferenceMSAFeaturizer  # noqa: E402
from opendde.data.utils import make_dummy_feature  # noqa: E402

# OpenDDE's residue codes: the twenty amino acids and unknown, RNA and DNA (21 to 30), then gap (31).
_LETTERS = "ARNDCQEGHILKMFPSTWYVX" + "?" * 10 + "-"


def _rows(path: str, use_msa: bool) -> dict[str, list]:
    (sample,) = json.loads(pathlib.Path(path).read_text())
    features, atom_array, _ = SampleDictToFeatures(sample).get_feature_dict()
    if use_msa:
        built = InferenceMSAFeaturizer.make_msa_feature(
            bioassembly=sample["sequences"], atom_array=atom_array, msa_pair_as_unpair=True, use_rna_msa=False
        )
    else:
        built = make_dummy_feature(features_dict=features, dummy_feats=["msa"])
    msa = np.asarray(built["msa"])
    # The no-MSA placeholder has no deletion_matrix: a query alone has no deletions.
    deletions = np.asarray(built["deletion_matrix"]) if "deletion_matrix" in built else np.zeros_like(msa)
    return {
        "rows": ["".join(_LETTERS[code] for code in row) for row in msa],
        "deletions": [[int(count) for count in row] for row in deletions],
    }


scenarios = json.loads(pathlib.Path(sys.argv[1]).read_text())
pathlib.Path(sys.argv[2]).write_text(
    json.dumps({name: _rows(scenario["json"], scenario["use_msa"]) for name, scenario in scenarios.items()})
)
print("OPENDDE_MSA_FEATURES_OK")
