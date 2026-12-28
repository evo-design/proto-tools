"""In-env dump of the MSA rows Protenix's featuriser builds, for the feature-parity tests.

Run by ``test_protenix_msa_rows_match_the_reference`` in ``test_protenix_colabfold.py`` in the
protenix env, with a scenarios file (``{name: {"json": <Protenix input JSON path>, "use_msa":
bool}}``) and an output path. For each input it runs Protenix's own inference MSA featuriser, with
the paired rows merged into the unpaired ones as its inference config has it. With ``use_msa`` off
Protenix featurises no MSA and the model reads its placeholder, the query row alone.

It writes ``{name: {"rows": [...], "deletions": [...]}}``: each row's residues as one-letter codes
(``-`` for a gap) and its deletion counts. Protenix keeps no paired flags.
``_colabfold_msa_features_env_check.py`` writes the same shape from ``cf-af3``'s featuriser.
"""

from __future__ import annotations

import json
import pathlib
import sys

import numpy as np
from standalone_helpers import export_weights_dir

# Protenix binds its CCD assets' root at import, as the worker sets it.
_ROOT = export_weights_dir("PROTENIX_ROOT_DIR", "protenix")

from protenix.data.core import ccd  # noqa: E402
from protenix.data.inference.json_to_feature import SampleDictToFeatures  # noqa: E402
from protenix.data.msa.msa_featurizer import InferenceMSAFeaturizer  # noqa: E402
from protenix.data.utils import make_dummy_feature  # noqa: E402

# ccd binds these at import from the data config, and upstream resets them only inside
# RequestParser, which builds the featuriser for its web path. This check builds one directly, so it
# names the managed files itself rather than inheriting whatever the import happened to choose.
_COMMON = pathlib.Path(_ROOT) / "common"
ccd.COMPONENTS_FILE = str(_COMMON / "components.cif")
ccd.RKDIT_MOL_PKL = _COMMON / "components.cif.rdkit_mol.pkl"

# Protenix's residue codes: the twenty amino acids and unknown, RNA and DNA (21 to 30), then gap (31).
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
print("PROTENIX_MSA_FEATURES_OK")
