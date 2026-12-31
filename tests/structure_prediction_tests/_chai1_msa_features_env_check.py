"""In-env dump of the MSA rows chai_lab's featuriser hands Chai-1, for the feature-parity test.

Run in the chai1 env with a scenarios file (``{name: {"fasta": <FASTA path>, "msa_dir": <directory of
``<sha256>.aligned.pqt`` files, or null>}}``) and an output path. For each input it builds the MSA
context the way ``chai_lab.chai1.make_all_atom_feature_context`` does: ``read_inputs``,
``load_chains_from_raw`` and ``AllAtomStructureContext.merge`` for the tokens, then
``get_msa_contexts`` on the directory (each chain's table under its source quotas, pairing by key,
8192 paired and 16384 total rows, duplicates dropped), or ``MSAContext.create_empty`` with no
directory. That is the context before any per-recycle subsampling.

It writes ``{name: {"rows": [...], "deletions": [...], "masks": [...], "paired": [...], "sources":
[...]}}`` over the protein tokens in chain order: each row's residues as one-letter codes (``-`` for a
gap), its deletion counts, its mask, and each cell's IsPairedMSA and MSADataSource features as
chai_lab's ``IsPairedMSAGenerator`` and ``MSADataSourceGenerator`` compute them, query row first. A row is written when its mask is set on any protein token, and a masked cell
is written as a gap with no deletions. With no directory chai_lab masks every row, so nothing is
written.
``_colabfold_msa_features_env_check.py`` writes the same shape from ``cf-af3``'s featuriser.
"""

from __future__ import annotations

import json
import pathlib
import sys

from chai_lab.data.dataset.all_atom_feature_context import MAX_MSA_DEPTH
from chai_lab.data.dataset.inference_dataset import load_chains_from_raw, read_inputs
from chai_lab.data.dataset.msas.load import get_msa_contexts
from chai_lab.data.dataset.msas.msa_context import NO_PAIRING_KEY, MSAContext
from chai_lab.data.dataset.structure.all_atom_structure_context import AllAtomStructureContext
from chai_lab.data.parsing.msas.data_source import MSADataSource, msa_dataset_source_to_int
from chai_lab.data.parsing.structure.entity_type import EntityType
from chai_lab.data.residue_constants import residue_types_with_nucleotides

# chai_lab's MSA token codes: one-letter residues and the gap as they are, nucleotides as "?", and
# its masked filler (":") as a gap.
_LETTERS = ["-" if name == ":" else name if len(name) == 1 else "?" for name in residue_types_with_nucleotides]


def _rows(fasta: str, msa_dir: str | None) -> dict[str, list]:
    """Return the MSA rows chai_lab builds for one input, over its protein tokens."""
    chains = load_chains_from_raw(read_inputs(pathlib.Path(fasta), length_limit=None))
    structure = AllAtomStructureContext.merge([chain.structure_context for chain in chains])
    if msa_dir is None:
        msa = MSAContext.create_empty(n_tokens=structure.num_tokens, depth=MAX_MSA_DEPTH)
    else:
        msa, _profile = get_msa_contexts(chains, msa_directory=pathlib.Path(msa_dir))

    # IsPairedMSAGenerator and MSADataSourceGenerator over the whole row, before the protein columns are taken
    keys, none = msa.pairing_key_hash, msa_dataset_source_to_int[MSADataSource.NONE]
    paired = msa.mask & (keys != NO_PAIRING_KEY) & (keys == keys[:, :1])
    sources = msa.sequence_source.clone()
    sources[sources == msa_dataset_source_to_int[MSADataSource.QUERY]] = none
    sources = sources.masked_fill(~msa.mask, none)

    protein = structure.token_entity_type == EntityType.PROTEIN.value
    tokens, deletions, mask = msa.tokens[:, protein], msa.deletion_matrix[:, protein], msa.mask[:, protein]
    paired, sources = paired[:, protein], sources[:, protein]
    kept = mask.any(dim=1)
    tokens = tokens.masked_fill(~mask, _LETTERS.index("-"))[kept]
    deletions = deletions.masked_fill(~mask, 0)[kept]
    return {
        "rows": ["".join(_LETTERS[code] for code in row) for row in tokens.tolist()],
        "deletions": [[int(count) for count in row] for row in deletions.tolist()],
        "masks": [[int(on) for on in row] for row in mask[kept].tolist()],
        "paired": [[int(on) for on in row] for row in paired[kept].tolist()],
        "sources": [[int(source) for source in row] for row in sources[kept].tolist()],
    }


scenarios = json.loads(pathlib.Path(sys.argv[1]).read_text())
pathlib.Path(sys.argv[2]).write_text(
    json.dumps({name: _rows(scenario["fasta"], scenario["msa_dir"]) for name, scenario in scenarios.items()})
)
print("CHAI1_MSA_FEATURES_OK")
