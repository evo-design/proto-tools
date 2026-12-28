"""tests/structure_prediction_tests/test_opendde.py.

Tests for OpenDDE all-atom structure prediction (``opendde-prediction``).
"""

import contextlib
import importlib.util
import json
import logging
import re
import sys
import types
from pathlib import Path

import pytest

from proto_tools.entities.ligands import Fragment
from proto_tools.entities.msa import MSA
from proto_tools.entities.structures import BFactorType, is_valid_structure
from proto_tools.tools import (
    Chain,
    OpenDDEConfig,
    OpenDDEInput,
    run_opendde,
)
from proto_tools.tools.structure_prediction import Complex, ComplexMSAs
from proto_tools.tools.structure_prediction.opendde.helpers import build_chain_msa_paths, complex_to_opendde_json
from tests._structure_fixtures import synthetic_cif
from tests.conftest import benchmark_twice, make_persistent_fixture
from tests.structure_prediction_tests._fasta_helpers import load_benchmark_complex
from tests.tool_infra_tests._metric_helpers import assert_metrics_in_spec

_persistent_tool = make_persistent_fixture("opendde")

# Cro repressor from bacteriophage lambda — short, well-folded test protein.
_CRO_SEQUENCE = "MQTQNNSREKQAAALERLFLSCFLKDPVPKPLQEGTCDDVLCRELLNESETHLVQSIFRKESKVPGA"
# A short, foldable peptide for GPU smoke tests.
_TINY_PEPTIDE = "MKTAYIAKQRQISFVKSHFSRQLEERLGLIEVQ"

# OpenDDE pairs paired rows by a species id from the header (_UNIPROT_REGEX); our paired A3M must match it.
_OPENDDE_UNIPROT_REGEX = re.compile(
    r"(?:tr|sp)\|[A-Z0-9]{6,10}(?:_\d+)?\|(?:[A-Z0-9]{1,10}_)(?P<SpeciesId>[A-Z0-9]{1,5})"
)


# ── OpenDDE JSON shape: entity mapping ───────────────────────────────────────


def test_opendde_json_top_level_and_protein_entry():
    """The job dict carries name/modelSeeds/sequences and a protein → proteinChain entry."""
    chains = [Chain(sequence="MVLSPADKTN", entity_type="protein")]
    job = complex_to_opendde_json(chains, "myjob", [7])

    assert set(job) == {"name", "modelSeeds", "sequences"}
    assert job["name"] == "myjob"
    assert job["modelSeeds"] == [7]

    [entry] = job["sequences"]
    assert set(entry) == {"proteinChain"}
    protein = entry["proteinChain"]
    assert protein["sequence"] == "MVLSPADKTN"
    assert protein["count"] == 1
    assert protein["id"] == ["A"]
    # No MSA supplied → single-sequence, no unpairedMsaPath key.
    assert "unpairedMsaPath" not in protein


def test_opendde_ligand_uses_ccd_code_when_available():
    """A Fragment with a resolved ccd_code serializes to CCD_-prefixed ``ligand`` (CCD preferred).

    OpenDDE parses a ligand string as SMILES unless it carries the ``CCD_`` prefix,
    so bare CCD codes must be prefixed.
    """
    atp = Fragment(ccd_code="ATP")
    assert atp.ccd_code == "ATP"  # invariant guard

    job = complex_to_opendde_json([Chain(sequence="MKTLPGCDA", entity_type="protein"), atp], "j", [0])
    ligand_entries = [e["ligand"] for e in job["sequences"] if "ligand" in e]
    assert ligand_entries == [{"ligand": "CCD_ATP", "count": 1, "id": ["B"]}]


def test_opendde_ligand_falls_back_to_smiles_when_no_ccd_match():
    """A ligand with no CCD match serializes with its raw SMILES in the ``ligand`` field."""
    # Synthetic perfluorinated terphenyl — not in the wwPDB CCD database.
    novel_smiles = "FC(F)(F)C(F)(F)C(F)(F)C(F)(F)C(F)(F)C(F)(F)C(F)(F)C(F)(F)c1ccc(-c2ccc(-c3ccccc3)cc2)cc1"
    novel = Fragment(smiles=novel_smiles)
    assert novel.ccd_code is None  # invariant guard

    job = complex_to_opendde_json([Chain(sequence="MKTLPGCDA", entity_type="protein"), novel], "j", [0])
    [ligand] = [e["ligand"] for e in job["sequences"] if "ligand" in e]
    assert ligand == {"ligand": novel_smiles, "count": 1, "id": ["B"]}


def test_opendde_dna_maps_to_dna_sequence():
    """A DNA chain maps to a ``dnaSequence`` entry carrying the raw nucleotide sequence."""
    chains = [Chain(sequence="ACGTACGT", entity_type="dna")]
    job = complex_to_opendde_json(chains, "j", [0])

    [entry] = job["sequences"]
    assert set(entry) == {"dnaSequence"}
    assert entry["dnaSequence"] == {"sequence": "ACGTACGT", "count": 1, "id": ["A"]}


def test_opendde_chain_msa_paths_set_unpaired_msa_path_on_protein():
    """A supplied chain_msa_paths entry populates ``unpairedMsaPath`` on the protein entry."""
    chains = [Chain(sequence="MVLSPADKTN", entity_type="protein")]
    job = complex_to_opendde_json(chains, "j", [0], chain_msa_paths={"A": "/scratch/chain_A.a3m"})

    assert job["sequences"][0]["proteinChain"]["unpairedMsaPath"] == "/scratch/chain_A.a3m"


def test_opendde_json_emits_paired_msa_path():
    """A supplied chain_paired_msa_paths entry populates ``pairedMsaPath`` alongside the unpaired one."""
    chains = [Chain(sequence="MVLSPADKTN", entity_type="protein")]
    job = complex_to_opendde_json(
        chains,
        "j",
        [0],
        chain_msa_paths={"A": "/scratch/chain_A.a3m"},
        chain_paired_msa_paths={"A": "/scratch/chain_A.paired.a3m"},
    )
    entry = job["sequences"][0]["proteinChain"]
    assert entry["unpairedMsaPath"] == "/scratch/chain_A.a3m"
    assert entry["pairedMsaPath"] == "/scratch/chain_A.paired.a3m"


def test_opendde_build_chain_msa_paths_emits_species_paired_headers(tmp_path):
    """For paired MSAs, a pairedMsaPath is written whose headers OpenDDE's species regex pairs by row."""
    query_a, query_b = "MKTAYIAKQR", "GSHMEELLSK"
    cx = Complex(
        chains=[
            Chain(id="A", sequence=query_a, entity_type="protein"),
            Chain(id="B", sequence=query_b, entity_type="protein"),
        ]
    )
    # Paired set: row i of A and row i of B are the same species (taxonomy-aligned).
    paired = {
        0: MSA(aligned_sequences=[query_a, "MKTAYIAKQA", "MKTAYIAKQE"]),
        1: MSA(aligned_sequences=[query_b, "GSHMEELLSA", "GSHMEELLSE"]),
    }
    complex_msas = ComplexMSAs(per_chain=paired, paired=True)

    unpaired_paths, paired_paths, _sent = build_chain_msa_paths(cx, complex_msas, str(tmp_path))

    # Both chains get an unpaired AND a paired A3M.
    assert set(unpaired_paths) == {"A", "B"}
    assert set(paired_paths) == {"A", "B"}

    def _species_by_row(a3m_path):
        headers = [ln[1:] for ln in Path(a3m_path).read_text().splitlines() if ln.startswith(">")]
        # Row 0 is the inert query; non-query rows must match OpenDDE's UniProt regex.
        ids = []
        for h in headers[1:]:
            m = _OPENDDE_UNIPROT_REGEX.match(h)
            assert m is not None, f"header {h!r} does not match OpenDDE's species regex"
            ids.append(m.group("SpeciesId"))
        return ids

    species_a = _species_by_row(paired_paths["A"])
    species_b = _species_by_row(paired_paths["B"])
    # Same species token at each row index across chains -> OpenDDE pairs those rows.
    assert species_a == species_b
    assert len(set(species_a)) == len(species_a)  # distinct per row (row-index encoded)


def test_opendde_partial_supplied_bundle_gives_every_chain_an_msa_path(tmp_path):
    """A chain without a path makes OpenDDE search its own server and overwrite the supplied MSAs."""
    target, binder = "MKTAYIAKQR", "GSHMLEDPVD"
    cx = Complex(chains=[Chain(sequence=target, entity_type="protein"), Chain(sequence=binder, entity_type="protein")])
    msas = ComplexMSAs(per_chain={0: MSA(aligned_sequences=[target, "MKTAYIAKQA", "MKTAYIAKQE"])})

    unpaired_paths, _paired, _sent = build_chain_msa_paths(cx, msas, str(tmp_path))

    assert {chain_id: Path(path).read_text().count(">") for chain_id, path in unpaired_paths.items()} == {
        "A": 3,
        "B": 1,
    }
    assert Path(unpaired_paths["B"]).read_text() == f">query\n{binder}\n"


@pytest.mark.uses_env
@pytest.mark.pins_backend("reference")
def test_opendde_does_not_search_for_a_partial_supplied_bundle(tmp_path):
    """OpenDDE's own need_msa_search stays False on the JSON we write for a target-only MSA."""
    from proto_tools.utils import run_in_env

    target, binder = "MKTAYIAKQR", "GSHMLEDPVD"
    cx = Complex(chains=[Chain(sequence=target, entity_type="protein"), Chain(sequence=binder, entity_type="protein")])
    msas = ComplexMSAs(per_chain={0: MSA(aligned_sequences=[target, "MKTAYIAKQA"])})
    unpaired_paths, paired_paths, _sent = build_chain_msa_paths(cx, msas, str(tmp_path))
    job_path = tmp_path / "job.json"
    job_path.write_text(json.dumps(complex_to_opendde_json(cx.chains, "job", [0], unpaired_paths, paired_paths)))

    code = "import json, sys\nfrom runner.msa_search import need_msa_search\nprint(need_msa_search(json.load(open(sys.argv[1]))))"
    assert run_in_env("opendde", code=code, args=[str(job_path)], timeout=1800).strip().splitlines()[-1] == "False"


def test_opendde_protein_modifications_prefixed_ptm():
    """Protein PTMs serialize as CCD_-prefixed ptmType / ptmPosition."""
    chains = [Chain(sequence="MVLSPADKTN", entity_type="protein", modifications=[(4, "SEP")])]
    job = complex_to_opendde_json(chains, "j", [0])

    mods = job["sequences"][0]["proteinChain"]["modifications"]
    assert mods == [{"ptmType": "CCD_SEP", "ptmPosition": 4}]


def test_opendde_dna_modifications_prefixed_base():
    """Nucleic-acid modifications serialize as CCD_-prefixed modificationType / basePosition."""
    chains = [Chain(sequence="ACGT", entity_type="dna", modifications=[(2, "5CM")])]
    job = complex_to_opendde_json(chains, "j", [0])

    mods = job["sequences"][0]["dnaSequence"]["modifications"]
    assert mods == [{"modificationType": "CCD_5CM", "basePosition": 2}]


# ── Checkpoint selection (standalone argv) ───────────────────────────────────


def _load_standalone_inference():
    """Import the standalone ``inference.py`` with a stubbed ``standalone_helpers``."""
    _sh = sys.modules.setdefault("standalone_helpers", types.SimpleNamespace())
    if not hasattr(_sh, "get_logger"):
        _sh.get_logger = logging.getLogger
    standalone_dir = (
        Path(__file__).resolve().parents[2]
        / "proto_tools"
        / "tools"
        / "structure_prediction"
        / "opendde"
        / "standalone"
    )
    spec = importlib.util.spec_from_file_location("_opendde_si_for_tests", standalone_dir / "inference.py")
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _runner_kwargs(model, **overrides):
    """Call ``OpenDDEModel._runner_kwargs`` with defaults for the args under test."""
    kwargs = {
        "model_checkpoint": "opendde_v1",
        "num_samples": 1,
        "num_steps": 200,
        "num_cycles": 10,
        "use_msa": False,
        "use_template": False,
        "use_rna_msa": False,
        "device": "cuda",
    }
    kwargs.update(overrides)
    return model._runner_kwargs(**kwargs)


def test_opendde_requests_atom_confidence_by_default(tmp_path):
    """need_atom_confidence is on by default: without it OpenDDE writes zero B-factors instead of pLDDT."""
    mod = _load_standalone_inference()
    model = mod.OpenDDEModel()
    model.root_dir = str(tmp_path)
    model._loaded = True

    assert _runner_kwargs(model)["need_atom_confidence"] is True
    assert _runner_kwargs(model, need_atom_confidence=False)["need_atom_confidence"] is False


def test_opendde_bundled_abag_routes_via_checkpoint_path(tmp_path):
    """The ``opendde_abag`` name routes to its bundled checkpoint via load_checkpoint_path (model_name stays opendde_v1)."""
    mod = _load_standalone_inference()
    model = mod.OpenDDEModel()
    model.root_dir = str(tmp_path)
    model._loaded = True
    ckpt_dir = tmp_path / "checkpoint"
    ckpt_dir.mkdir()
    (ckpt_dir / "opendde_abag.pt").write_bytes(b"")

    kwargs = _runner_kwargs(model, model_checkpoint="opendde_abag")

    assert kwargs["model_name"] == "opendde_v1"
    assert kwargs["load_checkpoint_path"] == str(ckpt_dir / "opendde_abag.pt")


def test_opendde_default_model_sends_no_checkpoint_override(tmp_path):
    """``opendde_v1`` lets OpenDDE load its own default weights (no checkpoint override)."""
    mod = _load_standalone_inference()
    model = mod.OpenDDEModel()
    model.root_dir = str(tmp_path)
    model._loaded = True

    assert _runner_kwargs(model, model_checkpoint="opendde_v1")["load_checkpoint_path"] == ""


def test_opendde_imports_upstream_only_after_resolving_its_root(tmp_path, monkeypatch):
    """OpenDDE reads OPENDDE_ROOT_DIR into module constants at import, so the root must be set first.

    With the managed weights cache (no OPENDDE_ROOT_DIR in the worker env), importing OpenDDE before
    ``load()`` binds its own fallback root, where it would download the checkpoint again.
    """
    root = tmp_path / "weights"
    (root / "checkpoint").mkdir(parents=True)
    (root / "checkpoint" / "opendde.pt").write_bytes(b"")
    fake = tmp_path / "fake_upstream" / "runner"
    fake.mkdir(parents=True)
    (fake / "__init__.py").write_text("")
    (fake / "inference.py").write_text("def infer_predict(runner, configs):\n    pass\n")
    (fake / "batch_inference.py").write_text(
        "import os\n"
        "ROOT_AT_IMPORT = os.environ.get('OPENDDE_ROOT_DIR')\n"
        "def get_default_runner(**kwargs):\n"
        "    raise RuntimeError('stop after import')\n"
        "def preprocess_input(*args, **kwargs):\n"
        "    raise AssertionError('not reached')\n"
    )
    monkeypatch.syspath_prepend(str(fake.parent))
    for name in ("runner", "runner.batch_inference", "runner.inference"):
        monkeypatch.delitem(sys.modules, name, raising=False)
    # load() sets OPENDDE_ROOT_DIR in this process. Setting it first records an undo, so teardown removes
    # it; delenv of an unset variable records none, and the leaked root would send every later OpenDDE
    # worker to this tmp dir's empty checkpoint, which upstream then downloads again.
    monkeypatch.setenv("OPENDDE_ROOT_DIR", "")
    monkeypatch.delenv("OPENDDE_ROOT_DIR")
    mod = _load_standalone_inference()
    helpers = sys.modules["standalone_helpers"]
    monkeypatch.setattr(helpers, "resolve_weights_dir", lambda toolkit: str(root), raising=False)
    monkeypatch.setattr(helpers, "oom_guard", lambda *args, **kwargs: contextlib.nullcontext(), raising=False)

    with pytest.raises(RuntimeError, match="stop after import"):
        mod.OpenDDEModel()(
            input_json_path=str(tmp_path / "in.json"),
            output_dir=str(tmp_path / "out"),
            job_name="j",
            model_checkpoint="opendde_v1",
            num_samples=1,
            num_steps=1,
            num_cycles=1,
            use_msa=False,
            use_template=False,
            use_rna_msa=False,
            seed=0,
            device="cpu",
        )

    assert str(root) == sys.modules["runner.batch_inference"].ROOT_AT_IMPORT


def test_opendde_missing_bundled_checkpoint_fails_before_dispatch(tmp_path):
    """A bundled checkpoint that hasn't been downloaded fails before the model is built."""
    mod = _load_standalone_inference()
    model = mod.OpenDDEModel()
    model.root_dir = str(tmp_path)
    model._loaded = True
    (tmp_path / "checkpoint").mkdir()

    with pytest.raises(FileNotFoundError, match="checkpoint not found"):
        _runner_kwargs(model, model_checkpoint="opendde_abag")


def test_opendde_explicit_checkpoint_path_is_passed_through(tmp_path):
    """A model_checkpoint that isn't a bundled name is used as an explicit path."""
    mod = _load_standalone_inference()
    model = mod.OpenDDEModel()
    model.root_dir = str(tmp_path)
    model._loaded = True
    custom = tmp_path / "custom.pt"
    custom.write_bytes(b"")

    assert _runner_kwargs(model, model_checkpoint=str(custom))["load_checkpoint_path"] == str(custom)


def test_opendde_unknown_checkpoint_value_raises(tmp_path):
    """A value that is neither a bundled name nor an existing path fails clearly (typo guard)."""
    mod = _load_standalone_inference()
    model = mod.OpenDDEModel()
    model.root_dir = str(tmp_path)
    model._loaded = True

    with pytest.raises(FileNotFoundError, match="checkpoint not found"):
        _runner_kwargs(model, model_checkpoint="opendde_v2")


def test_opendde_bundled_checkpoints_are_downloaded_by_setup():
    """Every bundled checkpoint the resolver can select must be fetched by setup.sh."""
    mod = _load_standalone_inference()
    standalone_dir = Path(mod.__file__).resolve().parent
    setup = (standalone_dir / "setup.sh").read_text()
    assert "opendde.pt" in setup  # opendde_v1 default weights
    for rel in mod._BUNDLED_CHECKPOINTS.values():
        if rel:
            assert Path(rel).name in setup, f"setup.sh does not download bundled checkpoint {rel}"


# ── Config: cloud support gate ───────────────────────────────────────────────


def test_opendde_local_checkpoint_is_unavailable_on_any_remote():
    """A local file exists only on this machine, so no remote worker can read it."""
    assert OpenDDEConfig(use_msa=False).remote_unsupported_reason("modal") is None
    assert OpenDDEConfig(use_msa=False, model_checkpoint="opendde_abag").remote_unsupported_reason("modal") is None
    assert (
        OpenDDEConfig(use_msa=False, model_checkpoint="/local/ckpt.pt").remote_unsupported_reason("modal") is not None
    )


# ── Dispatch / metric assembly (mocked worker) ───────────────────────────────


def _fake_dispatch_factory(captured, *, metrics):
    """Build a ToolInstance.dispatch stand-in that records each call into ``captured``."""

    def fake_dispatch(toolkit, input_data, **kwargs):
        captured.setdefault("toolkits", []).append(toolkit)
        captured.setdefault("input_data", []).append(input_data)
        return {"structure_cif_output": synthetic_cif(["A"]), "metrics": dict(metrics)}

    return fake_dispatch


def test_opendde_run_builds_structure_with_metrics(monkeypatch):
    """run_opendde threads config through dispatch and assembles OpenDDEMetrics (monomer iptm=0.0)."""
    captured: dict = {}
    metrics = {
        "avg_plddt": 91.2,
        "ptm": 0.85,
        "iptm": 0.0,
        "gpde": 1.2,
        "ranking_score": 0.77,
        "has_clash": False,
    }
    monkeypatch.setenv("PROTO_BACKEND", "reference")  # a Mac's default is colabfold
    monkeypatch.setattr(
        "proto_tools.tools.structure_prediction.opendde.opendde.ToolInstance.dispatch",
        _fake_dispatch_factory(captured, metrics=metrics),
    )

    result = run_opendde(
        OpenDDEInput(complexes=[_CRO_SEQUENCE]),
        OpenDDEConfig(
            use_msa=False,
            num_samples=2,
            num_steps=33,
            num_cycles=4,
            model_checkpoint="opendde_abag",
        ),
    )

    assert result.success
    assert result.tool_id == "opendde-prediction"
    assert len(result.structures) == 1

    structure = result.structures[0]
    assert structure.source == "opendde-prediction"
    assert is_valid_structure(structure.structure_cif)

    m = structure.metrics
    assert m["avg_plddt"] == pytest.approx(91.2)
    assert m["ptm"] == pytest.approx(0.85)
    assert m["gpde"] == pytest.approx(1.2)
    assert m["ranking_score"] == pytest.approx(0.77)
    assert m["has_clash"] is False
    # OpenDDE always reports iptm (0.0 for a single-chain input).
    assert m["iptm"] == pytest.approx(0.0)
    assert_metrics_in_spec(result)

    # Config sampling params must reach the worker payload, not just the config object.
    assert captured["toolkits"] == ["opendde"]
    [input_data] = captured["input_data"]
    assert input_data["operation"] == "predict"
    assert input_data["num_samples"] == 2
    assert input_data["num_steps"] == 33
    assert input_data["num_cycles"] == 4
    assert input_data["model_checkpoint"] == "opendde_abag"


def test_opendde_iptm_surfaced_when_present(monkeypatch):
    """A non-None iptm from the worker is carried onto OpenDDEMetrics."""
    captured: dict = {}
    metrics = {
        "avg_plddt": 80.0,
        "ptm": 0.7,
        "iptm": 0.62,
        "gpde": 2.0,
        "ranking_score": 0.5,
        "has_clash": False,
    }
    monkeypatch.setenv("PROTO_BACKEND", "reference")  # a Mac's default is colabfold
    monkeypatch.setattr(
        "proto_tools.tools.structure_prediction.opendde.opendde.ToolInstance.dispatch",
        _fake_dispatch_factory(captured, metrics=metrics),
    )

    result = run_opendde(OpenDDEInput(complexes=[_CRO_SEQUENCE]), OpenDDEConfig(use_msa=False))

    assert result.structures[0].metrics["iptm"] == pytest.approx(0.62)
    # Runs emit full confidence data by default, so B-factors carry pLDDT even without the PAE matrix.
    assert captured["input_data"][0]["atom_confidence"] is True
    assert result.structures[0].b_factor_type == BFactorType.PLDDT


@pytest.mark.parametrize(
    ("include_pae_matrix", "b_factor_type"), [(False, BFactorType.UNKNOWN), (True, BFactorType.PLDDT)]
)
def test_opendde_atom_confidence_opt_out(monkeypatch, include_pae_matrix, b_factor_type):
    """atom_confidence=False skips per-atom pLDDT (zero B-factors, UNKNOWN) unless the PAE matrix needs it."""
    captured: dict = {}
    metrics = {"avg_plddt": 80.0, "ptm": 0.7, "iptm": 0.0, "gpde": 2.0, "ranking_score": 0.5, "has_clash": False}
    if include_pae_matrix:
        metrics.update(avg_pae=0.75, pae=[[0.0, 1.5], [1.5, 0.0]])
    monkeypatch.setenv("PROTO_BACKEND", "reference")  # a Mac's default is colabfold
    monkeypatch.setattr(
        "proto_tools.tools.structure_prediction.opendde.opendde.ToolInstance.dispatch",
        _fake_dispatch_factory(captured, metrics=metrics),
    )

    result = run_opendde(
        OpenDDEInput(complexes=[_CRO_SEQUENCE]),
        OpenDDEConfig(use_msa=False, atom_confidence=False, include_pae_matrix=include_pae_matrix),
    )

    assert captured["input_data"][0]["atom_confidence"] is False
    assert result.structures[0].b_factor_type == b_factor_type


def test_opendde_pae_attached_when_requested(monkeypatch):
    """include_pae_matrix=True threads the flag to the worker and attaches pae/avg_pae."""
    captured: dict = {}
    pae = [[0.0, 1.5], [1.5, 0.0]]
    metrics = {
        "avg_plddt": 90.0,
        "ptm": 0.8,
        "iptm": 0.0,
        "gpde": 1.0,
        "ranking_score": 0.7,
        "has_clash": False,
        "avg_pae": 0.75,
        "pae": pae,
    }
    monkeypatch.setenv("PROTO_BACKEND", "reference")  # a Mac's default is colabfold
    monkeypatch.setattr(
        "proto_tools.tools.structure_prediction.opendde.opendde.ToolInstance.dispatch",
        _fake_dispatch_factory(captured, metrics=metrics),
    )

    result = run_opendde(
        OpenDDEInput(complexes=[_CRO_SEQUENCE]),
        OpenDDEConfig(use_msa=False, include_pae_matrix=True),
    )

    assert captured["input_data"][0]["include_pae_matrix"] is True
    m = result.structures[0].metrics
    assert m["avg_pae"] == pytest.approx(0.75)
    assert m["pae"] == pae
    # The full-confidence run writes per-atom pLDDT as B-factors.
    assert result.structures[0].b_factor_type == BFactorType.PLDDT
    assert_metrics_in_spec(result)


def test_opendde_pae_absent_by_default(monkeypatch):
    """Without include_pae_matrix the worker gets False and no pae/avg_pae is attached."""
    captured: dict = {}
    metrics = {
        "avg_plddt": 90.0,
        "ptm": 0.8,
        "iptm": 0.0,
        "gpde": 1.0,
        "ranking_score": 0.7,
        "has_clash": False,
    }
    monkeypatch.setenv("PROTO_BACKEND", "reference")  # a Mac's default is colabfold
    monkeypatch.setattr(
        "proto_tools.tools.structure_prediction.opendde.opendde.ToolInstance.dispatch",
        _fake_dispatch_factory(captured, metrics=metrics),
    )

    result = run_opendde(OpenDDEInput(complexes=[_CRO_SEQUENCE]), OpenDDEConfig(use_msa=False))

    assert captured["input_data"][0]["include_pae_matrix"] is False
    m = result.structures[0].metrics
    assert "pae" not in m
    assert "avg_pae" not in m


def test_opendde_supplied_msas_force_use_msa_true(monkeypatch, tmp_path):
    """Supplied MSAs must set OpenDDE --use_msa=true; otherwise its featurizer ignores them.

    OpenDDE's infer_dataloader skips MSA featurization entirely when use_msa is false,
    so passing false with supplied paths silently folds single-sequence.
    """
    monkeypatch.setenv("PROTO_BACKEND", "reference")  # a Mac's default is colabfold
    captured: dict = {}
    metrics = {
        "avg_plddt": 90.0,
        "ptm": 0.8,
        "iptm": 0.5,
        "gpde": 1.0,
        "ranking_score": 0.7,
        "has_clash": False,
    }
    monkeypatch.setattr(
        "proto_tools.tools.structure_prediction.opendde.opendde.ToolInstance.dispatch",
        _fake_dispatch_factory(captured, metrics=metrics),
    )
    seq_a, seq_b = "MKTAYIAKQR", "GSHMEELLSK"
    cx = Complex(
        chains=[
            Chain(id="A", sequence=seq_a, entity_type="protein"),
            Chain(id="B", sequence=seq_b, entity_type="protein"),
        ]
    )
    cx_msas = ComplexMSAs(
        per_chain={0: MSA(aligned_sequences=[seq_a, seq_a]), 1: MSA(aligned_sequences=[seq_b, seq_b])}
    )

    # use_msa=False on the config, but MSAs are supplied → OpenDDE must still load them.
    run_opendde(OpenDDEInput(complexes=[cx], msas=[cx_msas]), OpenDDEConfig(use_msa=False))
    assert captured["input_data"][0]["use_msa"] is True


def test_opendde_no_msa_single_sequence_sets_use_msa_false(monkeypatch):
    """No supplied MSAs and use_msa=False → OpenDDE folds single-sequence (--use_msa false)."""
    monkeypatch.setenv("PROTO_BACKEND", "reference")  # a Mac's default is colabfold
    captured: dict = {}
    metrics = {
        "avg_plddt": 90.0,
        "ptm": 0.8,
        "iptm": 0.0,
        "gpde": 1.0,
        "ranking_score": 0.7,
        "has_clash": False,
    }
    monkeypatch.setattr(
        "proto_tools.tools.structure_prediction.opendde.opendde.ToolInstance.dispatch",
        _fake_dispatch_factory(captured, metrics=metrics),
    )
    run_opendde(OpenDDEInput(complexes=[_CRO_SEQUENCE]), OpenDDEConfig(use_msa=False))
    assert captured["input_data"][0]["use_msa"] is False


# ── GPU tests ────────────────────────────────────────────────────────────────


@pytest.mark.uses_gpu
def test_opendde_default_run_carries_per_residue_plddt():
    """Without the PAE matrix, B-factors still carry pLDDT matching the summary's avg_plddt."""
    result = run_opendde(
        OpenDDEInput(complexes=[_TINY_PEPTIDE]),
        OpenDDEConfig(use_msa=False, num_samples=1, num_steps=50, num_cycles=3, seed=42),
    )
    assert result.success
    s = result.structures[0]
    assert "pae" not in s.metrics
    per_residue = s.per_residue_plddt
    assert per_residue is not None
    assert sum(per_residue) / len(per_residue) == pytest.approx(s.metrics["avg_plddt"] / 100.0, abs=0.05)


@pytest.mark.uses_gpu
def test_opendde_pae_matrix_end_to_end():
    """Fold a tiny peptide end-to-end; include_pae_matrix=True yields a square per-token PAE matrix + avg_pae in Å."""
    result = run_opendde(
        OpenDDEInput(complexes=[_TINY_PEPTIDE]),
        OpenDDEConfig(use_msa=False, num_samples=1, num_steps=50, num_cycles=3, seed=42, include_pae_matrix=True),
    )
    assert result.success
    assert result.tool_id == "opendde-prediction"
    assert len(result.structures) == 1
    assert is_valid_structure(result.structures[0].structure_cif)
    m = result.structures[0].metrics
    assert m["avg_plddt"] is not None
    pae = m["pae"]
    assert isinstance(pae, list) and len(pae) > 0
    assert all(len(row) == len(pae) for row in pae), "PAE matrix must be square (n_token x n_token)"
    assert 0.0 <= m["avg_pae"] <= 32.0
    # B-factors carry the same pLDDT the summary reports (0-100 there, normalized here).
    per_residue = result.structures[0].per_residue_plddt
    assert per_residue is not None
    assert sum(per_residue) / len(per_residue) == pytest.approx(m["avg_plddt"] / 100.0, abs=0.05)
    assert_metrics_in_spec(result)


# ── Benchmark ────────────────────────────────────────────────────────────────


@pytest.mark.benchmark("opendde-prediction")
@pytest.mark.slow
@pytest.mark.uses_gpu
def test_opendde_benchmark(request):
    """Benchmark opendde-prediction on the MfnG protein + L-tyrosine ligand with MSA (cold + warm).

    Single ~390-residue protein-ligand complex — a co-folding workload shared with the other
    AF3-family predictors. The MSA search is included because it is usually the dominant cost of a
    real fold, and because nothing else exercises that path. Cold pass measures weight load + first
    inference; warm pass measures inference only.
    """
    complex_ = load_benchmark_complex("MfnG_and_ligand")
    inputs = OpenDDEInput(complexes=[complex_])
    config = OpenDDEConfig(use_msa=True, verbose=True)

    result = benchmark_twice(request, "opendde", lambda: run_opendde(inputs=inputs, config=config))

    assert result.success, "OpenDDE benchmark run failed"
    assert len(result.structures) == 1
    assert is_valid_structure(result.structures[0].structure_cif)
    assert_metrics_in_spec(result)


@pytest.mark.uses_env
@pytest.mark.pins_backend("reference")
def test_opendde_reported_msa_depth_matches_data_config():
    from proto_tools.tools.structure_prediction.opendde.opendde import OPENDDE_MSA_DEPTH
    from proto_tools.utils import run_in_env

    code = "from opendde.config.data import data_configs\nprint(data_configs['msa']['msa_depth'])"
    assert int(run_in_env("opendde", code=code, timeout=1800).strip().splitlines()[-1]) == OPENDDE_MSA_DEPTH
