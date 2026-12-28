"""tests/structure_prediction_tests/test_af3.py.

Tests for AlphaFold3.
"""

import importlib.util
import json
import sys
from pathlib import Path
from unittest.mock import patch

import pytest

from proto_tools.entities.ligands import Fragment, Ligands
from proto_tools.entities.msa import MSA
from proto_tools.entities.structures import is_valid_structure
from proto_tools.tools.structure_prediction import (
    AlphaFold3Config,
    AlphaFold3Input,
    Chain,
    Complex,
    run_alphafold3,
)
from proto_tools.tools.structure_prediction.alphafold3.alphafold3 import OUTPUT_DIR_ENV_VAR
from proto_tools.tools.structure_prediction.shared_data_models import ComplexMSAs
from tests._structure_fixtures import synthetic_cif
from tests.conftest import benchmark_twice, make_persistent_fixture
from tests.structure_prediction_tests._fasta_helpers import load_benchmark_complex
from tests.tool_infra_tests._metric_helpers import assert_metrics_in_spec

_persistent_tool = make_persistent_fixture("alphafold3")


def _load_af3_standalone_module(monkeypatch):
    """Load the AF3 worker module without running its worker loop."""
    standalone_dir = Path(__file__).parents[2] / "proto_tools/tools/structure_prediction/alphafold3/standalone"
    monkeypatch.syspath_prepend(str(standalone_dir))
    module_path = standalone_dir / "inference.py"
    spec = importlib.util.spec_from_file_location("_test_alphafold3_standalone", module_path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def test_af3_command_normalizes_relative_paths(tmp_path, monkeypatch):
    """run_alphafold.py runs as a subprocess, so a caller's relative paths are resolved first."""
    module = _load_af3_standalone_module(monkeypatch)

    monkeypatch.chdir(tmp_path)
    model = module.AlphaFold3Model()
    model.model_dir = "weights"
    model.repo_path = str(tmp_path / "repo")
    command = model._build_cmd("inputs/job.json", "outputs", 2, 1)

    assert f"--json_path={tmp_path / 'inputs/job.json'}" in command
    assert f"--output_dir={tmp_path / 'outputs'}" in command
    assert f"--model_dir={tmp_path / 'weights'}" in command


# ── Module-level constants ────────────────────────────────────────────────────

_EPINEPHRINE_SMILES = "CNC[C@@H](c1ccc(c(c1)O)O)O"  # L-epinephrine → ALE
_ATP_SMILES = "c1nc(c2c(n1)n(cn2)[C@H]3[C@@H]([C@@H]([C@H](O3)CO[P@@](=O)(O)O[P@](=O)(O)OP(=O)(O)O)O)O)N"  # ATP → ATP


# ── Fixtures ──────────────────────────────────────────────────────────────────


@pytest.fixture
def mock_af3_inference(tmp_path, monkeypatch):
    """Patch ToolInstance.dispatch to capture the input JSON the reference backend writes to disk.

    The mock runs synchronously inside run_alphafold3's tempfile.TemporaryDirectory
    context, so input_json_path is still live when mock_dispatch reads it.
    """
    monkeypatch.setenv("PROTO_BACKEND", "reference")  # a Mac's default is colabfold, which takes its job inline
    dummy_cif_file = tmp_path / "dummy_model.cif"
    dummy_cif_file.write_text(synthetic_cif(["A"]))
    mock_metrics = {"avg_plddt": 0.95, "ptm": 0.8}

    captured_data = {"dispatches": []}

    def mock_dispatch(toolkit, input_data, **kwargs):
        with open(input_data["input_json_path"]) as f:
            captured_data["input_json"] = json.load(f)
        captured_data["input_data"] = input_data
        captured_data["dispatches"].append((input_data["output_dir"], Path(input_data["output_dir"]).exists()))
        return {
            "structure_cif": str(dummy_cif_file),
            "metrics": mock_metrics,
        }

    with patch("proto_tools.tools.structure_prediction.alphafold3.alphafold3.ToolInstance") as mock_ti:
        mock_ti.dispatch = mock_dispatch
        yield captured_data


# ── JSON structure tests ──────────────────────────────────────────────────────


def test_af3_ligand_and_nucleic_acids(mock_af3_inference):
    """DNA, RNA, and ligands are correctly formatted in the AF3 JSON dialect."""
    chains = [
        Chain(sequence="MVLSPADKTN", entity_type="protein"),
        Chain(sequence="ACGT", entity_type="dna"),
        Chain(sequence="CCO", entity_type="ligand"),
    ]
    complexes = [Complex(chains=chains)]
    inputs = AlphaFold3Input(complexes=complexes)
    config = AlphaFold3Config(name="test_entities", use_msa=False)

    result = run_alphafold3(inputs, config)
    assert result.success

    sequences = mock_af3_inference["input_json"]["sequences"]
    assert len(sequences) == 3

    assert sequences[0]["protein"]["id"] == "A"
    assert sequences[0]["protein"]["sequence"] == "MVLSPADKTN"

    assert sequences[1]["dna"]["id"] == "B"
    assert sequences[1]["dna"]["sequence"] == "ACGT"
    assert "unpairedMsa" not in sequences[1]["dna"]

    assert sequences[2]["ligand"]["id"] == "C"
    assert sequences[2]["ligand"]["ccdCodes"] == ["EOH"]


def test_the_kept_root_gets_one_run_folder_per_complex(mock_af3_inference, tmp_path, monkeypatch):
    """Set, the override roots every run folder, and the index in the name keeps complexes apart."""
    kept = tmp_path / "kept"
    monkeypatch.setenv(OUTPUT_DIR_ENV_VAR, str(kept))
    complexes = [Complex(chains=[Chain(sequence="MVLSPADKTN", entity_type="protein")])] * 2

    result = run_alphafold3(AlphaFold3Input(complexes=complexes), AlphaFold3Config(name="af3_job", use_msa=False))
    assert result.success

    run_folders = [folder for folder, _existed in mock_af3_inference["dispatches"]]
    assert run_folders == [str(kept / "af3_job_0_af3_results"), str(kept / "af3_job_1_af3_results")]
    # The worker bumps a run folder that already exists to .1, so the host must pre-create none of them.
    assert not any(existed for _folder, existed in mock_af3_inference["dispatches"]), (
        "the host created a run folder before dispatch, so the worker writes to af3_job_0_af3_results.1 instead"
    )


@pytest.mark.parametrize("raw_root", ["~/af3_out", "af3_out", "  ~/af3_out  "])
def test_the_kept_root_is_resolved_on_the_host(mock_af3_inference, tmp_path, monkeypatch, raw_root):
    """A tilde or a relative root resolves here, so the worker never resolves one against its own cwd."""
    home = tmp_path / "home"
    home.mkdir()
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.chdir(home)  # cwd is HOME, so the relative and tilde forms name one directory
    monkeypatch.setenv(OUTPUT_DIR_ENV_VAR, raw_root)
    complexes = [Complex(chains=[Chain(sequence="MVLSPADKTN", entity_type="protein")])]

    result = run_alphafold3(AlphaFold3Input(complexes=complexes), AlphaFold3Config(name="af3_job", use_msa=False))
    assert result.success

    assert mock_af3_inference["dispatches"][0][0] == str(home / "af3_out" / "af3_job_0_af3_results")


@pytest.mark.parametrize("raw_root", [None, "   "])
def test_without_the_override_the_run_folder_does_not_outlive_the_call(mock_af3_inference, monkeypatch, raw_root):
    """Unset or blank, the run folder sits in a temp dir that is cleaned up once the metrics are read."""
    if raw_root is None:
        monkeypatch.delenv(OUTPUT_DIR_ENV_VAR, raising=False)
    else:
        monkeypatch.setenv(OUTPUT_DIR_ENV_VAR, raw_root)
    complexes = [Complex(chains=[Chain(sequence="MVLSPADKTN", entity_type="protein")])]

    result = run_alphafold3(AlphaFold3Input(complexes=complexes), AlphaFold3Config(use_msa=False))
    assert result.success

    run_folder = Path(mock_af3_inference["input_data"]["output_dir"])
    # A blank value is not a root: joining it would hand the worker a path relative to its own cwd.
    assert run_folder.is_absolute()
    assert not run_folder.exists()


def test_af3_common_seed_overrides_model_seeds(mock_af3_inference):
    """The common BaseConfig.seed drives AlphaFold3 modelSeeds when supplied."""
    complexes = [Complex(chains=[Chain(sequence="MVLSPADKTN", entity_type="protein")])]
    inputs = AlphaFold3Input(complexes=complexes)
    config = AlphaFold3Config(name="test_seed", use_msa=False, seed=123, seeds=[0, 1])

    result = run_alphafold3(inputs, config)
    assert result.success
    assert mock_af3_inference["input_json"]["modelSeeds"] == [123]


def test_af3_rejects_msa_keyed_to_wrong_chain(mock_af3_inference):
    """Precomputed MSAs must have the matching chain sequence in their first row."""
    expected = "MVLSPADKTN"
    wrong = "MKTAYIAKQR"
    complexes = [Complex(chains=[Chain(sequence=expected, entity_type="protein")])]
    inputs = AlphaFold3Input(
        complexes=complexes,
        msas=[ComplexMSAs(per_chain={0: MSA(aligned_sequences=[wrong, wrong])})],
    )
    config = AlphaFold3Config(name="test_msa_guard", use_msa=False)

    with pytest.raises(ValueError, match="has query row"):
        run_alphafold3(inputs, config)


def test_af3_unpaired_msa_path_gets_deep_per_chain_unpaired(tmp_path):
    """The unpaired slot receives each chain's deep unpaired MSA; the paired slot the shallow paired set."""
    from proto_tools.entities.complex import Chain, Complex
    from proto_tools.tools.structure_prediction.alphafold3.alphafold3 import _assign_msas_to_input_json

    seq_a, seq_b = "MKTAYIAKQR", "GSHMEELLSK"
    cx = Complex(chains=[Chain(sequence=seq_a, entity_type="protein"), Chain(sequence=seq_b, entity_type="protein")])
    paired = {i: MSA(aligned_sequences=[s, s]) for i, s in enumerate([seq_a, seq_b])}  # 2 rows
    unpaired = {i: MSA(aligned_sequences=[s, s, s, s, s]) for i, s in enumerate([seq_a, seq_b])}  # 5 rows
    input_json = {"sequences": [{"protein": {"id": "A"}}, {"protein": {"id": "B"}}]}

    out, sent = _assign_msas_to_input_json(input_json, paired, unpaired, True, cx, str(tmp_path), verbose=0)

    for entry in out["sequences"]:
        prot = entry["protein"]
        unpaired_rows = (tmp_path / prot["unpairedMsaPath"]).read_text().count(">")
        paired_rows = (tmp_path / prot["pairedMsaPath"]).read_text().count(">")
        assert unpaired_rows == 5, f"unpairedMsaPath should carry the deep unpaired MSA, got {unpaired_rows} rows"
        assert paired_rows == 2, f"pairedMsaPath should carry the paired set, got {paired_rows} rows"
    assert {(record.rows, record.unpaired_rows) for record in sent.values()} == {(2, 4)}


def test_af3_unpaired_falls_back_to_paired_when_no_separate_unpaired(tmp_path):
    """With no separate unpaired MSA, unpairedMsaPath falls back to the primary MSA (prior behavior)."""
    from proto_tools.entities.complex import Chain, Complex
    from proto_tools.tools.structure_prediction.alphafold3.alphafold3 import _assign_msas_to_input_json

    seq_a, seq_b = "MKTAYIAKQR", "GSHMEELLSK"
    cx = Complex(chains=[Chain(sequence=seq_a, entity_type="protein"), Chain(sequence=seq_b, entity_type="protein")])
    paired = {i: MSA(aligned_sequences=[s, s, s]) for i, s in enumerate([seq_a, seq_b])}  # 3 rows
    input_json = {"sequences": [{"protein": {"id": "A"}}, {"protein": {"id": "B"}}]}

    out, sent = _assign_msas_to_input_json(input_json, paired, None, True, cx, str(tmp_path), verbose=0)

    for entry in out["sequences"]:
        prot = entry["protein"]
        unpaired_rows = (tmp_path / prot["unpairedMsaPath"]).read_text().count(">")
        paired_rows = (tmp_path / prot["pairedMsaPath"]).read_text().count(">")
        assert unpaired_rows == 3 and paired_rows == 3  # both slots from the same set
    # The unpaired slot only repeats the paired rows, so it adds no reported depth.
    assert {(record.rows, record.unpaired_rows) for record in sent.values()} == {(3, 0)}


def test_af3_rna_entity(mock_af3_inference):
    """RNA chains are correctly formatted in the AF3 JSON dialect."""
    chains = [
        Chain(sequence="AUGC", entity_type="rna"),
    ]
    complexes = [Complex(chains=chains)]
    inputs = AlphaFold3Input(complexes=complexes)
    config = AlphaFold3Config(name="test_rna", use_msa=False)

    result = run_alphafold3(inputs, config)
    assert result.success

    sequences = mock_af3_inference["input_json"]["sequences"]
    assert len(sequences) == 1
    assert sequences[0]["rna"]["id"] == "A"
    assert sequences[0]["rna"]["sequence"] == "AUGC"
    assert sequences[0]["rna"]["unpairedMsa"] == "", (
        "AF3 rejects RNA chains without unpairedMsa under --norun_data_pipeline"
    )


def test_af3_protein_modifications_in_json(mock_af3_inference):
    """Protein PTMs are serialised as ptmType/ptmPosition in the AF3 JSON."""
    chains = [
        Chain(
            sequence="MVLSPADKTN",
            entity_type="protein",
            modifications=[(4, "SEP")],  # position 4 is 'S' (serine)
        ),
    ]
    complexes = [Complex(chains=chains)]
    inputs = AlphaFold3Input(complexes=complexes)
    config = AlphaFold3Config(name="test_ptm", use_msa=False)

    result = run_alphafold3(inputs, config)
    assert result.success

    protein_entry = mock_af3_inference["input_json"]["sequences"][0]["protein"]
    assert "modifications" in protein_entry
    assert len(protein_entry["modifications"]) == 1
    mod = protein_entry["modifications"][0]
    assert mod["ptmType"] == "SEP"
    assert mod["ptmPosition"] == 4


def test_af3_nucleic_acid_modifications_in_json(mock_af3_inference):
    """RNA modifications are serialised as modificationType/basePosition in the AF3 JSON."""
    chains = [
        Chain(
            sequence="AUGCAUGC",
            entity_type="rna",
            modifications=[(3, "2MG")],  # position 3 is 'G' (guanosine)
        ),
    ]
    complexes = [Complex(chains=chains)]
    inputs = AlphaFold3Input(complexes=complexes)
    config = AlphaFold3Config(name="test_rna_mod", use_msa=False)

    result = run_alphafold3(inputs, config)
    assert result.success

    rna_entry = mock_af3_inference["input_json"]["sequences"][0]["rna"]
    assert "modifications" in rna_entry
    assert len(rna_entry["modifications"]) == 1
    mod = rna_entry["modifications"][0]
    assert mod["modificationType"] == "2MG"
    assert mod["basePosition"] == 3


# ── SMILES-to-CCD conversion tests ───────────────────────────────────────────


def test_af3_ligand_smile_to_ccd_conversion(mock_af3_inference):
    """Known SMILES strings are automatically mapped to their CCD codes."""
    chains = [
        Chain(sequence=_EPINEPHRINE_SMILES, entity_type="ligand"),
        Chain(sequence=_ATP_SMILES, entity_type="ligand"),
    ]
    complexes = [Complex(chains=chains)]
    inputs = AlphaFold3Input(complexes=complexes)
    config = AlphaFold3Config(name="test_entities", use_msa=False)

    result = run_alphafold3(inputs, config)
    assert result.success

    sequences = mock_af3_inference["input_json"]["sequences"]
    assert len(sequences) == 2

    assert sequences[0]["ligand"]["id"] == "A"
    assert sequences[0]["ligand"]["ccdCodes"] == ["ALE"]

    assert sequences[1]["ligand"]["id"] == "B"
    assert sequences[1]["ligand"]["ccdCodes"] == ["ATP"]


def test_af3_accepts_fragment_directly(mock_af3_inference):
    """Fragment objects in chains list flow through AF3 with their CCD code."""
    complexes = [
        Complex(
            chains=["MVLSPADKTN", Fragment(ccd_code="ATP")],
        )
    ]
    inputs = AlphaFold3Input(complexes=complexes)
    config = AlphaFold3Config(name="test_fragment", use_msa=False)

    result = run_alphafold3(inputs, config)
    assert result.success

    sequences = mock_af3_inference["input_json"]["sequences"]
    assert len(sequences) == 2
    assert sequences[1]["ligand"]["ccdCodes"] == ["ATP"]


def test_af3_accepts_ligands_collection_expanded(mock_af3_inference):
    """A Ligands collection in chains list expands to one AF3 ligand entry per fragment."""
    complexes = [
        Complex(
            chains=["MVLSPADKTN", Ligands(ccd_codes=["ATP", "MG"])],
        )
    ]
    inputs = AlphaFold3Input(complexes=complexes)
    config = AlphaFold3Config(name="test_ligands_collection", use_msa=False)

    result = run_alphafold3(inputs, config)
    assert result.success

    sequences = mock_af3_inference["input_json"]["sequences"]
    assert len(sequences) == 3
    assert sequences[1]["ligand"]["ccdCodes"] == ["ATP"]
    assert sequences[2]["ligand"]["ccdCodes"] == ["MG"]


# We enforce CCD-only ligand input even though AF3 accepts SMILES: AF3+SMILES empirically scatters
# heavy atoms across the box. Trade-off: novel ligands without a CCD entry are unsupported here.


# ── Benchmark ─────────────────────────────────────────────────────────────────


@pytest.mark.benchmark("alphafold3-prediction")
@pytest.mark.slow
@pytest.mark.uses_gpu
def test_alphafold3_benchmark(request):
    """Benchmark alphafold3-prediction on the MfnG protein + L-tyrosine ligand (cold + warm).

    Single ~390-residue protein-ligand complex without MSA — a representative
    AF3 workload. Cold pass measures weight load + first inference; warm pass
    measures inference only.
    """
    complex_ = load_benchmark_complex("MfnG_and_ligand")
    inputs = AlphaFold3Input(complexes=[complex_])
    config = AlphaFold3Config(use_msa=False, verbose=True)

    result = benchmark_twice(request, "alphafold3", lambda: run_alphafold3(inputs=inputs, config=config))

    assert result.success, "AlphaFold3 benchmark run failed"
    assert len(result.structures) == 1
    assert is_valid_structure(result.structures[0].structure_cif)
    assert_metrics_in_spec(result)


@pytest.mark.uses_env
@pytest.mark.pins_backend("reference")
def test_alphafold3_reported_msa_depth_matches_evoformer():
    """The report's 1024-row cap is the installed Evoformer's num_msa."""
    from proto_tools.tools.structure_prediction.alphafold3.alphafold3 import ALPHAFOLD3_NUM_MSA
    from proto_tools.utils import run_in_env

    code = "from alphafold3.model.network.evoformer import Evoformer\nprint(Evoformer.Config().num_msa)"
    assert int(run_in_env("alphafold3", code=code, timeout=1800).strip().splitlines()[-1]) == ALPHAFOLD3_NUM_MSA
