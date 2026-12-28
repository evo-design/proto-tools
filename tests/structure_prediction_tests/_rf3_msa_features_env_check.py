"""In-env dump of the MSA row pool RoseTTAFold3 builds, for the feature-parity test.

Run in the rf3 env with a scenarios file (``{name: {"json": <rf3 fold input JSON path>}}``) and an
output path. For each input it builds the pipeline input with RoseTTAFold3's own ``InferenceInput``
and runs the two transforms its inference pipeline runs to build the pool: ``LoadPolymerMSAs`` (each
chain's a3m, at most 10000 sequences) and ``PairAndMergePolymerMSAs`` (dense TaxID pairing across
entities; a homomer stays unpaired). The pool is ``polymer_msas_by_chain_id``: the rows the
per-recycle subsampling later draws from.

It writes ``{name: {"rows": [...], "deletions": [...]}}`` over the protein tokens in component order:
each row's residues as one-letter codes (``-`` for a gap) and its insertion counts, query row first.
A chain with no MSA is its query in the first row and gaps below, as ``FillFullMSAFromEncoded``
leaves it. ``_colabfold_msa_features_env_check.py`` writes the same shape from ``cf-af3``'s featuriser.
"""

from __future__ import annotations

import json
import pathlib
import sys

from atomworks.ml.transforms.msa._msa_constants import AMINO_ACID_ONE_LETTER_TO_INT
from atomworks.ml.transforms.msa.msa import LoadPolymerMSAs, PairAndMergePolymerMSAs
from rf3.utils.inference import InferenceInput

# atomworks' MSA residue codes, as the a3m parser writes them.
_LETTERS = {code: letter for letter, code in AMINO_ACID_ONE_LETTER_TO_INT.items()}


def _rows(path: str) -> dict[str, list]:
    """Return the MSA pool RoseTTAFold3 builds for one input, over its protein tokens."""
    (sample,) = json.loads(pathlib.Path(path).read_text())
    data = InferenceInput.from_json_dict(sample).to_pipeline_input()
    data = LoadPolymerMSAs(max_msa_sequences=10000, use_paths_in_chain_info=True)(data)
    data = PairAndMergePolymerMSAs(dense=True, add_residue_is_paired_feature=True)(data)
    pool = data["polymer_msas_by_chain_id"]
    n_rows = max((chain["msa"].shape[0] for chain in pool.values()), default=1)

    rows = [""] * n_rows
    deletions: list[list[int]] = [[] for _ in range(n_rows)]
    for component in sample["components"]:
        sequence = component["seq"]
        chain = pool.get(component["chain_id"])
        for index in range(n_rows):
            if index == 0:  # the reference overwrites the first row with the query
                rows[index] += sequence
            elif chain is None:
                rows[index] += "-" * len(sequence)
            else:
                rows[index] += "".join(_LETTERS[int(code)] for code in chain["msa"][index])
            if chain is None:
                deletions[index] += [0] * len(sequence)
            else:
                deletions[index] += [int(count) for count in chain["ins"][index]]
    return {"rows": rows, "deletions": deletions}


scenarios = json.loads(pathlib.Path(sys.argv[1]).read_text())
pathlib.Path(sys.argv[2]).write_text(
    json.dumps({name: _rows(scenario["json"]) for name, scenario in scenarios.items()})
)
print("RF3_MSA_FEATURES_OK")
