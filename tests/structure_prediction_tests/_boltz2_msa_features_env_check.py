"""In-env dump of the MSA rows Boltz-2's own featuriser builds, for the feature-parity test.

Run by ``test_boltz2_msa_rows_match_the_reference`` in ``test_boltz2_colabfold.py`` in the reference
boltz2 env, with a scenarios file (``{name: {"yaml": <boltz input>, "max_msa_seqs": <int>}}``) and an
output path. It loads the toolkit's ``standalone/inference.py`` for the cache directory. For each input it
runs boltz's own preprocessing (``process_inputs``) and inference dataset on CPU, and records what
``construct_paired_msa`` returns: the rows the MSA module is given.

It writes ``{name: {"rows": [...], "deletions": [...], "paired": [...]}}`` over the protein tokens: each
row's residues as one-letter codes (``-`` for a gap), its deletion counts, and its paired flags. The
colabfold backend's ``_colabfold_msa_features_env_check.py`` writes the same shape from ``cf-af3``'s
featuriser.
"""

from __future__ import annotations

import importlib.util
import json
import sys
import tempfile
from pathlib import Path

from boltz.data import const
from boltz.data.feature import featurizerv2
from boltz.data.module.inferencev2 import PredictionDataset
from boltz.data.types import Manifest
from boltz.main import process_inputs

# The worker owns the managed cache directory and the data it needs, so the check loads it
# rather than resolving either itself.
_WORKER = Path(__file__).resolve().parents[2] / "proto_tools/tools/structure_prediction/boltz2/standalone/inference.py"
spec = importlib.util.spec_from_file_location("boltz2_inference", _WORKER)
assert spec is not None and spec.loader is not None, _WORKER
inference = importlib.util.module_from_spec(spec)
spec.loader.exec_module(inference)

cache = inference.Boltz2Model().cache_dir
cache.mkdir(parents=True, exist_ok=True)
inference._ensure_boltz_data(cache)

_LETTER = {
    index: const.prot_token_to_letter.get(token, "-" if token == "-" else "X")
    for index, token in enumerate(const.tokens)
}
_PROTEIN = const.chain_type_ids["PROTEIN"]


class _Captured(BaseException):
    """Stops the dataset once the MSA rows are built; not an Exception, which the dataset swallows."""


def _rows(yaml_path: str, max_msa_seqs: int) -> dict[str, list]:
    captured: dict[str, list] = {}
    construct = featurizerv2.construct_paired_msa

    def capture(data, *args, **kwargs):
        msa, deletion, paired = construct(data, *args, **kwargs)
        chains = data.structure.chains
        columns = [index for index, token in enumerate(data.tokens) if chains[token["asym_id"]]["mol_type"] == _PROTEIN]
        for row in range(msa.shape[1]):
            captured.setdefault("rows", []).append("".join(_LETTER[int(msa[column, row])] for column in columns))
            captured.setdefault("deletions", []).append([int(deletion[column, row]) for column in columns])
            captured.setdefault("paired", []).append([int(paired[column, row]) for column in columns])
        raise _Captured

    with tempfile.TemporaryDirectory() as out:
        out_dir = Path(out)
        process_inputs(
            data=[Path(yaml_path)],
            out_dir=out_dir,
            ccd_path=cache / "ccd.pkl",
            mol_dir=cache / "mols",
            msa_server_url="",
            msa_pairing_strategy="greedy",
            max_msa_seqs=max_msa_seqs,
            use_msa_server=False,
            boltz2=True,
        )
        processed = out_dir / "processed"
        manifest = Manifest.load(processed / "manifest.json")
        dataset = PredictionDataset(
            manifest=manifest,
            target_dir=processed / "structures",
            msa_dir=processed / "msa",
            mol_dir=cache / "mols",
            constraints_dir=processed / "constraints",
            template_dir=processed / "templates",
            extra_mols_dir=processed / "mols",
        )
        featurizerv2.construct_paired_msa = capture
        try:
            dataset[0]
        except _Captured:
            pass
        finally:
            featurizerv2.construct_paired_msa = construct
    assert captured, f"boltz built no MSA rows for {yaml_path}"
    return captured


scenarios = json.loads(Path(sys.argv[1]).read_text())
result = {name: _rows(scenario["yaml"], scenario["max_msa_seqs"]) for name, scenario in scenarios.items()}
Path(sys.argv[2]).write_text(json.dumps(result))
print("BOLTZ2_MSA_FEATURES_OK")
