"""tests/structure_prediction_tests/test_boltz2.py.

Tests for Boltz2 (both ``boltz2-prediction`` and ``boltz2-affinity``).
"""

from pathlib import Path
from unittest.mock import patch

import pytest
import yaml
from pydantic import ValidationError

from proto_tools.entities.ligands import Fragment
from proto_tools.entities.msa import MSA
from proto_tools.entities.structures import SingleChainSelection, is_valid_structure
from proto_tools.tools.structure_prediction import (
    Boltz2AffinityConfig,
    Boltz2AffinityInput,
    Boltz2Config,
    Boltz2Input,
    Chain,
    Complex,
    ComplexMSAs,
    run_boltz2,
    run_boltz2_affinity,
)
from proto_tools.tools.structure_prediction.boltz2.boltz2 import run_boltz2_on_complex
from proto_tools.tools.structure_prediction.boltz2.boltz2_affinity import run_boltz2_affinity_on_complex
from proto_tools.tools.structure_prediction.boltz2.helpers import build_chain_msa_paths, complex_to_yaml
from tests._structure_fixtures import synthetic_cif
from tests.conftest import benchmark_twice, make_persistent_fixture
from tests.structure_prediction_tests._fasta_helpers import load_benchmark_complex
from tests.tool_infra_tests._metric_helpers import assert_metrics_in_spec

_persistent_tool = make_persistent_fixture("boltz2")

# Cro repressor from bacteriophage lambda. Short, well-folded test protein.
_CRO_SEQUENCE = "MQTQNNSREKQAAALERLFLSCFLKDPVPKPLQEGTCDDVLCRELLNESETHLVQSIFRKESKVPGA"
# L-tyrosine SMILES; resolves to CCD "TYR".
_TYR_SMILES = "c1cc(ccc1C[C@@H](C(=O)O)N)O"


# ── Ligand YAML shape: CCD-prefer dispatch ─────────────────────────────────


def _boltz2_ligand_entries(chains):
    """Build a Boltz2 YAML payload from ``chains`` and return its ligand entries (parsed)."""
    parsed = yaml.safe_load(complex_to_yaml(chains))
    return [entry["ligand"] for entry in parsed["sequences"] if "ligand" in entry]


def test_boltz2_ligand_uses_ccd_code_when_available():
    """Fragment with a resolved ccd_code serializes to ``ccd: <code>``, not raw SMILES."""
    atp = Fragment(ccd_code="ATP")
    assert atp.ccd_code == "ATP"  # invariant guard

    [ligand_entry] = _boltz2_ligand_entries([Chain(sequence="MKTLPGCDA", entity_type="protein"), atp])
    assert ligand_entry == {"id": "B", "ccd": "ATP"}


def test_boltz2_ligand_falls_back_to_smiles_when_no_ccd_match():
    """Novel ligand (SMILES with no wwPDB CCD entry) serializes as raw SMILES."""
    # Synthetic perfluorinated terphenyl chain — not in the wwPDB CCD database.
    novel_smiles = "FC(F)(F)C(F)(F)C(F)(F)C(F)(F)C(F)(F)C(F)(F)C(F)(F)C(F)(F)c1ccc(-c2ccc(-c3ccccc3)cc2)cc1"
    novel = Fragment(smiles=novel_smiles)
    assert novel.ccd_code is None  # invariant guard

    [ligand_entry] = _boltz2_ligand_entries([Chain(sequence="MKTLPGCDA", entity_type="protein"), novel])
    assert ligand_entry == {"id": "B", "smiles": novel.smiles}


# ── MSA file assignment: identical chains share one MSA ──────────────────────


class _StopAfterDispatch(Exception):
    """Short-circuit run_boltz2_on_complex once the input YAML + MSAs are written."""


@pytest.mark.parametrize(
    ("seqs", "n_files"),
    [
        pytest.param((_CRO_SEQUENCE, _CRO_SEQUENCE), 1, id="homodimer_shares_one_msa"),
        pytest.param((_CRO_SEQUENCE, "MKTAYIAKQRQISFVKSHFSRQLEERLGLIEVQ"), 2, id="heterodimer_keeps_distinct"),
    ],
)
def test_boltz2_writes_one_msa_per_unique_sequence(seqs, n_files):
    """Identical chains share one MSA file (boltz rejects per-chain MSAs); distinct sequences stay separate."""
    import yaml

    complex_ = Complex(chains=[Chain(sequence=s, entity_type="protein") for s in seqs])
    complex_msas = ComplexMSAs(per_chain={ch_idx: MSA(aligned_sequences=[s, s]) for ch_idx, s in enumerate(seqs)})
    captured: dict = {}

    def fake_dispatch(_name, input_data, **_kwargs):
        yaml_path = Path(input_data["input_yaml_path"])
        captured["yaml"] = yaml.safe_load(yaml_path.read_text())
        captured["csv_files"] = sorted(p.name for p in (yaml_path.parent / "msas").iterdir())
        raise _StopAfterDispatch

    with (
        patch(
            "proto_tools.tools.structure_prediction.boltz2.boltz2.ToolInstance.dispatch",
            side_effect=fake_dispatch,
        ),
        pytest.raises(_StopAfterDispatch),
    ):
        run_boltz2_on_complex(Boltz2Config(use_msa=True), complex_, complex_msas=complex_msas)

    msa_paths = [e["protein"]["msa"] for e in captured["yaml"]["sequences"] if "protein" in e]
    assert len(captured["csv_files"]) == n_files
    assert len(set(msa_paths)) == n_files
    assert "empty" not in msa_paths


def test_build_chain_msa_paths_appends_deep_unpaired_with_key_minus_one(tmp_path):
    """Paired rows keep row-index keys; the query and deep unpaired rows get key=-1.

    Boltz excludes ``key == -1`` rows from taxonomy pairing but keeps them as MSA depth; it always
    places the query first, so a query key would only add a duplicate query row.
    """
    import csv as _csv

    query_a, query_b = "MKTAYIAKQR", "GSHMEELLSK"
    cx = Complex(
        chains=[
            Chain(id="A", sequence=query_a, entity_type="protein"),
            Chain(id="B", sequence=query_b, entity_type="protein"),
        ]
    )
    paired = {
        0: MSA(aligned_sequences=[query_a, "MKTAYIAKQA", "MKTAYIAKQE"]),  # query + 2 paired
        1: MSA(aligned_sequences=[query_b, "GSHMEELLSA", "GSHMEELLSE"]),
    }
    unpaired = {
        0: MSA(aligned_sequences=[query_a, "MKTAYIAKQA", "MKTAYIAKQW", "MKTAYIAKQY"]),  # 1 overlap, 2 new
        1: MSA(aligned_sequences=[query_b, "GSHMEELLSW"]),  # 1 new
    }
    complex_msas = ComplexMSAs(per_chain=paired, paired=True, unpaired_per_chain=unpaired)

    paths, _sent = build_chain_msa_paths(cx, complex_msas, str(tmp_path))

    rows_a = list(_csv.DictReader(Path(paths["A"]).read_text().splitlines()))
    assert [r["key"] for r in rows_a] == ["-1", "1", "2", "-1", "-1"]  # query, 2 paired, 2 new unpaired
    seqs_a = [r["sequence"] for r in rows_a]
    assert "MKTAYIAKQW" in seqs_a and "MKTAYIAKQY" in seqs_a  # new depth present, overlap deduped

    rows_b = list(_csv.DictReader(Path(paths["B"]).read_text().splitlines()))
    assert [r["key"] for r in rows_b] == ["-1", "1", "2", "-1"]


def test_build_chain_msa_paths_leaves_out_a_paired_row_the_chain_has_no_partner_in(tmp_path):
    """Boltz-2's own MSA step drops a chain's all-gap paired rows, so the row pairs only the chains that have it."""
    import csv as _csv

    query_a, query_b = "MKTAYIAKQR", "GSHMEELLSK"
    cx = Complex(
        chains=[
            Chain(id="A", sequence=query_a, entity_type="protein"),
            Chain(id="B", sequence=query_b, entity_type="protein"),
        ]
    )
    msas = ComplexMSAs(
        per_chain={
            0: MSA(aligned_sequences=[query_a, "MKTAYIAKQA", "MKTAYIAKQE"]),
            1: MSA(aligned_sequences=[query_b, "-" * len(query_b), "GSHMEELLSE"]),
        },
        paired=True,
    )

    paths, sent = build_chain_msa_paths(cx, msas, str(tmp_path))

    rows_a = list(_csv.DictReader(Path(paths["A"]).read_text().splitlines()))
    rows_b = list(_csv.DictReader(Path(paths["B"]).read_text().splitlines()))
    assert [r["key"] for r in rows_a] == ["-1", "1", "2"]
    assert [(r["sequence"], r["key"]) for r in rows_b] == [(query_b, "-1"), ("GSHMEELLSE", "2")]
    assert (sent[0].rows, sent[1].rows) == (3, 2)


def test_build_chain_msa_paths_never_pairs_an_unpaired_bundle(tmp_path):
    """Unpaired heterocomplex rows get key=-1: row-index keys would make boltz pair unrelated rows."""
    import csv as _csv

    query_a, query_b = "MKTAYIAKQR", "GSHMEELLSK"
    cx = Complex(
        chains=[
            Chain(id="A", sequence=query_a, entity_type="protein"),
            Chain(id="B", sequence=query_b, entity_type="protein"),
        ]
    )
    msas = ComplexMSAs(
        per_chain={
            0: MSA(aligned_sequences=[query_a, "MKTAYIAKQA", "MKTAYIAKQE"]),
            1: MSA(aligned_sequences=[query_b, "GSHMEELLSA"]),
        },
        paired=False,
    )

    paths, _sent = build_chain_msa_paths(cx, msas, str(tmp_path))

    for chain_id, n_rows in (("A", 3), ("B", 2)):
        rows = list(_csv.DictReader(Path(paths[chain_id]).read_text().splitlines()))
        assert [r["key"] for r in rows] == ["-1"] * n_rows


# ── Affinity: YAML emission & validator ─────────────────────────────────────


def test_complex_to_yaml_emits_affinity_block():
    """A binder chain ID triggers the ``properties: [{affinity: {binder: ...}}]`` block."""
    chains = [Chain(sequence="MKTLPGCDA", entity_type="protein"), Fragment(ccd_code="ATP")]
    parsed = yaml.safe_load(complex_to_yaml(chains, affinity_binder_chain_id="B"))
    assert parsed["properties"] == [{"affinity": {"binder": "B"}}]


def test_complex_to_yaml_omits_affinity_block_by_default():
    """Without a binder chain ID, the YAML has no ``properties`` key."""
    chains = [Chain(sequence="MKTLPGCDA", entity_type="protein"), Fragment(ccd_code="ATP")]
    parsed = yaml.safe_load(complex_to_yaml(chains))
    assert "properties" not in parsed


def test_affinity_auto_detects_single_ligand_binder():
    """A complex with exactly one ligand resolves the binder automatically."""
    inputs = Boltz2AffinityInput(complexes=[[_CRO_SEQUENCE, _TYR_SMILES]])
    assert inputs.resolved_binder_chain_ids == ["B"]


def test_affinity_explicit_binder_chain_selects_named_ligand():
    """A single explicit ``binder_chain`` naming a ligand broadcasts to every complex."""
    inputs = Boltz2AffinityInput(complexes=[[_CRO_SEQUENCE, _TYR_SMILES]], binder_chain=["B"])
    assert inputs.resolved_binder_chain_ids == ["B"]


def test_affinity_binder_chain_broadcasts_to_all_complexes():
    """A length-1 ``binder_chain`` is broadcast across multiple complexes (one → N)."""
    inputs = Boltz2AffinityInput(
        complexes=[[_CRO_SEQUENCE, _TYR_SMILES], [_CRO_SEQUENCE, _TYR_SMILES]], binder_chain=["B"]
    )
    assert inputs.binder_chain == [SingleChainSelection(chain="B"), SingleChainSelection(chain="B")]
    assert inputs.resolved_binder_chain_ids == ["B", "B"]


def test_affinity_binder_chain_per_complex_one_to_one():
    """An N-length ``binder_chain`` is matched 1:1 with the complexes (no broadcast)."""
    inputs = Boltz2AffinityInput(
        complexes=[[_CRO_SEQUENCE, _TYR_SMILES], [_CRO_SEQUENCE, _TYR_SMILES]], binder_chain=["B", None]
    )
    assert inputs.resolved_binder_chain_ids == ["B", "B"]


def test_affinity_binder_chain_length_mismatch_raises():
    """A ``binder_chain`` length that is neither 1 nor N is rejected at construction."""
    with pytest.raises(ValidationError, match="expected 1"):
        Boltz2AffinityInput(
            complexes=[[_CRO_SEQUENCE, _TYR_SMILES], [_CRO_SEQUENCE, _TYR_SMILES]],
            binder_chain=["B", "B", "B"],
        )


def test_affinity_binder_ids_track_model_copy_partition():
    """resolved_binder_chain_ids re-resolves under model_copy so ToolPool partitions stay aligned."""
    inputs = Boltz2AffinityInput(complexes=[[_CRO_SEQUENCE, _TYR_SMILES], [_CRO_SEQUENCE, _TYR_SMILES]])
    partition = inputs.model_copy(update={"complexes": [inputs.complexes[0]]})
    assert partition.resolved_binder_chain_ids == ["B"]


def _two_ligand_complex():
    return Complex(
        chains=[
            Chain(sequence=_CRO_SEQUENCE, entity_type="protein"),
            Fragment(ccd_code="ATP"),
            Fragment(ccd_code="MG"),
        ]
    )


def _ligand_only_complex():
    return Complex(chains=[Fragment(ccd_code="ATP")])


def _oversized_ligand_complex():
    return Complex(chains=[Chain(sequence=_CRO_SEQUENCE, entity_type="protein"), Fragment(smiles="C" + "C" * 150)])


@pytest.mark.parametrize(
    ("kwargs", "match"),
    [
        ({"complexes": [[_CRO_SEQUENCE, _TYR_SMILES]], "binder_chain": ["A"]}, r"not a ligand chain"),
        ({"complexes": [[_CRO_SEQUENCE, _TYR_SMILES]], "binder_chain": ["Z"]}, r"not a chain in complex"),
        ({"complexes": [[_CRO_SEQUENCE]]}, r"exactly one"),
        ({"complexes": [_two_ligand_complex()]}, r"exactly one"),
        ({"complexes": [_ligand_only_complex()]}, r"at least one protein chain"),
        ({"complexes": [_oversized_ligand_complex()]}, r"heavy atoms"),
    ],
    ids=[
        "non-ligand binder",
        "unknown chain ID",
        "zero ligands",
        "multiple ligands without explicit binder",
        "no protein target",
        "ligand exceeds 128 heavy atoms",
    ],
)
def test_affinity_validator_rejects_invalid_input(kwargs, match):
    """The affinity validator rejects each upstream-enforced constraint with a clear error."""
    with pytest.raises(ValueError, match=match):
        Boltz2AffinityInput(**kwargs)


def test_boltz2_prediction_reports_msa_subsampling(monkeypatch):
    """Prediction exposes requested rows and the configured stochastic row cap."""
    sequence = "MKTAYIAKQR"
    complex_ = Complex(chains=[Chain(sequence=sequence, entity_type="protein")])
    complex_msas = ComplexMSAs(per_chain={0: MSA(aligned_sequences=[sequence, sequence, sequence])})

    def fake_dispatch(*args, **kwargs):
        return {
            "structure_cif_output": synthetic_cif(["A"]),
            "metrics": {
                "confidence_score": 0.8,
                "ptm": 0.7,
                "iptm": 0.0,
                "chains_ptm": [0.7],
                "pair_chains_iptm": [[0.0]],
                "avg_pae": 1.0,
                "pae": None,
            },
        }

    monkeypatch.setattr("proto_tools.tools.structure_prediction.boltz2.boltz2.ToolInstance.dispatch", fake_dispatch)
    structure = run_boltz2_on_complex(
        Boltz2Config(use_msa=True, max_msa_seqs=64, subsample_msa=True),
        complex_,
        complex_msas=complex_msas,
    )

    report = structure.msa_conditioning
    assert report.chains[0].status == "consumed"
    assert report.chains[0].rows == 3
    assert report.subsampling.mode == "stochastic"
    assert report.subsampling.max_rows == 64


def test_boltz2_affinity_reports_msa_conditioning(monkeypatch):
    """Affinity attaches the same MSA conditioning report as structure prediction."""
    sequence = "MKTAYIAKQR"
    complex_ = Complex(chains=[Chain(sequence=sequence, entity_type="protein"), Fragment(ccd_code="ATP")])
    complex_msas = ComplexMSAs(per_chain={0: MSA(aligned_sequences=[sequence, sequence])})

    def fake_dispatch(*args, **kwargs):
        return {
            "structure_cif_output": synthetic_cif(["A"]),
            "affinity_metrics": {
                "affinity_pred_value": -1.2,
                "affinity_probability_binary": 0.75,
            },
        }

    monkeypatch.setattr(
        "proto_tools.tools.structure_prediction.boltz2.boltz2_affinity.ToolInstance.dispatch",
        fake_dispatch,
    )
    structure = run_boltz2_affinity_on_complex(
        Boltz2AffinityConfig(use_msa=True, max_msa_seqs=32, subsample_msa=False),
        complex_,
        binder_chain_id="B",
        complex_msas=complex_msas,
    )

    report = structure.msa_conditioning
    assert report.coverage == "full"
    assert report.chains[0].status == "consumed"
    assert report.subsampling.mode == "deterministic"
    assert report.subsampling.max_rows == 32


# ── PAE matrix surfacing ────────────────────────────────────────────────────


@pytest.mark.uses_gpu
def test_boltz2_pae_surface():
    """avg_pae always emitted; pae square + self-consistent only when flag set."""
    inputs = Boltz2Input(complexes=[_CRO_SEQUENCE])
    base = {"use_msa": False, "sampling_steps": 50, "diffusion_samples": 1, "seed": 42}

    off = run_boltz2(inputs, Boltz2Config(**base))
    on = run_boltz2(inputs, Boltz2Config(**base, include_pae_matrix=True))

    off_m, on_m = off.structures[0].metrics, on.structures[0].metrics
    # avg_pae is "always" availability — must be present in both runs and inside [0, 32).
    for m in (off_m, on_m):
        assert m["avg_pae"] is not None and 0.0 <= m["avg_pae"] < 32.0
    # pae is gated; default-off must not appear in the dump.
    assert "pae" not in off_m.model_dump(exclude_none=True)

    pae = on_m["pae"]
    n = len(_CRO_SEQUENCE)
    assert pae is not None and len(pae) == n and all(len(row) == n for row in pae)
    # avg_pae must equal the matrix mean when both come from the same call.
    expected = sum(sum(row) for row in pae) / (n * n)
    assert on_m["avg_pae"] == pytest.approx(expected, abs=1e-3)
    assert_metrics_in_spec(on)
    # The B-factor column is labelled pLDDT, so it holds 0 to 100 values, not 0 to 1.
    structure = on.structures[0]
    b_factors = [atom.b_iso for model in structure.gemmi_struct for chain in model for res in chain for atom in res]
    assert structure.b_factor_type.value == "pLDDT"
    assert min(b_factors) >= 0.0 and 1.0 < max(b_factors) <= 100.0


_T4_LYSOZYME_MSA = Path(__file__).parents[1] / "dummy_data" / "t4_lysozyme_64.a3m"


@pytest.mark.uses_gpu
def test_boltz2_folds_with_the_msa_it_is_given():
    """T4 lysozyme folds to a confident global fold only from its alignment, so the model must be reading the rows.

    Sixty-four homolog rows lift pTM from about 0.4 to about 0.9. A backend that dropped the rows, or
    fed them misaligned, would leave the two folds alike.
    """
    msa = MSA.from_file(_T4_LYSOZYME_MSA)
    sequence = msa.aligned_sequences[0]
    config = Boltz2Config(device="gpu", seed=1)
    alone = run_boltz2(Boltz2Input(complexes=[sequence]), config.model_copy(update={"use_msa": False}))
    aligned = run_boltz2(Boltz2Input(complexes=[sequence], msas=[ComplexMSAs(per_chain={0: msa})]), config)

    (chain,) = aligned.structures[0].msa_conditioning.chains
    assert (chain.status, chain.rows, chain.requested_source) == ("consumed", 64, "supplied")
    assert alone.structures[0].msa_conditioning.chains[0].status == "not_requested"
    assert aligned.structures[0].metrics["ptm"] - alone.structures[0].metrics["ptm"] > 0.3


@pytest.mark.uses_gpu
@pytest.mark.slow
@pytest.mark.parametrize(
    "change",
    [{"seed": 2}, {"recycling_steps": 1}, {"sampling_steps": 20}, {"step_scale": 1.0}],
    ids=lambda change: next(iter(change)),
)
def test_boltz2_each_setting_changes_the_fold(change):
    """Every sampling setting reaches the model: changing one changes the structure, on any backend."""
    inputs = Boltz2Input(complexes=[_CRO_SEQUENCE])
    base = {"device": "gpu", "use_msa": False, "sampling_steps": 40, "seed": 1}
    baseline = run_boltz2(inputs, Boltz2Config(**base)).structures[0].structure
    assert run_boltz2(inputs, Boltz2Config(**{**base, **change})).structures[0].structure != baseline


# ── Benchmark ───────────────────────────────────────────────────────────────


@pytest.mark.benchmark("boltz2-prediction")
@pytest.mark.slow
@pytest.mark.uses_gpu
def test_boltz2_benchmark(request):
    """Benchmark boltz2-prediction on the MfnG protein + L-tyrosine ligand with MSA (cold + warm).

    Single ~390-residue protein-ligand complex. The MSA search is included because it is usually
    the dominant cost of a real fold, and because nothing else exercises that path. Cold pass
    measures weight load + first inference; warm pass measures inference only.
    """
    complex_ = load_benchmark_complex("MfnG_and_ligand")
    inputs = Boltz2Input(complexes=[complex_])
    config = Boltz2Config(use_msa=True, verbose=True)

    result = benchmark_twice(request, "boltz2", lambda: run_boltz2(inputs=inputs, config=config))

    assert result.success, "Boltz2 benchmark run failed"
    assert len(result.structures) == 1
    assert is_valid_structure(result.structures[0].structure_cif)
    assert_metrics_in_spec(result)


# ── Affinity: GPU smoke ──────────────────────────────────────────────────────


@pytest.mark.uses_gpu
def test_boltz2_affinity_end_to_end():
    """End-to-end smoke: affinity scores are well-formed and the CIF is valid."""
    inputs = Boltz2AffinityInput(complexes=[[_CRO_SEQUENCE, _TYR_SMILES]])
    config = Boltz2AffinityConfig(
        use_msa=False,
        sampling_steps=50,
        diffusion_samples=1,
        sampling_steps_affinity=50,
        diffusion_samples_affinity=2,
        seed=42,
    )

    result = run_boltz2_affinity(inputs, config)

    assert result.success
    structure = result.structures[0]
    assert is_valid_structure(structure.structure_cif)
    assert isinstance(structure.metrics["affinity_pred_value"], float)
    assert 0.0 <= structure.metrics["affinity_probability_binary"] <= 1.0
    assert_metrics_in_spec(result)


# ── Affinity: Benchmark ──────────────────────────────────────────────────────


@pytest.mark.benchmark("boltz2-affinity")
@pytest.mark.slow
@pytest.mark.uses_gpu
def test_boltz2_affinity_benchmark(request):
    """Benchmark boltz2-affinity: virtual-screen 8 small molecules against Cro repressor, with MSA (cold + warm)."""
    ligands = [
        _TYR_SMILES,  # L-tyrosine
        "CC(=O)Oc1ccccc1C(=O)O",  # aspirin
        "Cn1cnc2c1c(=O)n(C)c(=O)n2C",  # caffeine
        "CC(=O)Nc1ccc(O)cc1",  # acetaminophen
        "CC(C)Cc1ccc(cc1)C(C)C(=O)O",  # ibuprofen
        "O=C(O)c1ccccc1O",  # salicylic acid
        "O=C(O)c1cccnc1",  # nicotinic acid
        "N[C@@H](Cc1ccccc1)C(=O)O",  # L-phenylalanine
    ]
    inputs = Boltz2AffinityInput(complexes=[[_CRO_SEQUENCE, smiles] for smiles in ligands])
    config = Boltz2AffinityConfig(
        use_msa=True,
        sampling_steps=50,
        diffusion_samples=1,
        sampling_steps_affinity=50,
        diffusion_samples_affinity=2,
        seed=42,
        verbose=True,
    )

    result = benchmark_twice(request, "boltz2", lambda: run_boltz2_affinity(inputs, config))

    assert result.success, "Boltz2 affinity benchmark run failed"
    assert result.tool_id == "boltz2-affinity"
    assert len(result.structures) == len(ligands)
    for structure in result.structures:
        assert is_valid_structure(structure.structure_cif)
        assert isinstance(structure.metrics["affinity_pred_value"], float)
        assert 0.0 <= structure.metrics["affinity_probability_binary"] <= 1.0
    assert_metrics_in_spec(result)


# ── Resident-checkpoint cache: reload_on_change invariant ───────────────────


def test_boltz2_reload_on_change_covers_load_threaded_fields():
    """Lock the ``reload_on_change`` set against the fields boltz threads into ``load_from_checkpoint``.

    The standalone keys the resident-checkpoint cache by path alone, so it no longer self-corrects on a
    changed load arg: every field baked into the load must be marked, or a same-path entry serves a
    stale model (wrong output, no error). These are the boltz 2.2.1 load-threaded fields. max_msa_seqs
    (MSA-depth preprocessing), num_workers (dataloader), and seed (per-call RNG) are predict-time and
    must stay unmarked — seed in particular must, so the seed-reproducibility test can vary it.
    """
    assert Boltz2Config.reload_fields() == {
        "recycling_steps",
        "sampling_steps",
        "diffusion_samples",
        "step_scale",
        "subsample_msa",
    }
    assert Boltz2AffinityConfig.reload_fields() == Boltz2Config.reload_fields() | {
        "sampling_steps_affinity",
        "diffusion_samples_affinity",
        "affinity_mw_correction",
    }
    assert {"max_msa_seqs", "num_workers", "seed"}.isdisjoint(Boltz2AffinityConfig.reload_fields())
    # cf-af3 takes every one of them per fold, so none restarts the colabfold worker.
    assert Boltz2Config.reload_fields("colabfold") == set()


@pytest.mark.uses_gpu
@pytest.mark.slow
@pytest.mark.pins_backend("reference")
def test_boltz2_reload_on_change_restarts_worker_only_for_load_fields(caplog):
    """A marked load field restarts the persistent worker; a predict-time field does not.

    Behavioral guard for the path-keyed checkpoint cache: only a worker restart swaps the resident
    model, so a load-affecting field that failed to restart would silently serve a stale one. Varying a
    marked field (step_scale) must restart; varying a predict-time field (max_msa_seqs) must not.
    """
    import logging

    from proto_tools.utils.tool_instance import ToolInstance

    inputs = Boltz2Input(complexes=[_CRO_SEQUENCE])
    base = {"backend": "reference", "use_msa": False, "sampling_steps": 25, "diffusion_samples": 1, "seed": 42}

    with ToolInstance.persist_tool("boltz2"):
        assert run_boltz2(inputs, Boltz2Config(**base, step_scale=1.5)).success

        # Marked field change → worker restarts and reloads the checkpoint.
        with caplog.at_level(logging.INFO, logger="proto_tools.utils.tool_instance"):
            assert run_boltz2(inputs, Boltz2Config(**base, step_scale=1.0)).success
        assert "restarting worker" in caplog.text.lower()
        assert "step_scale" in caplog.text

        # Predict-time field change → same resident model reused, no restart.
        caplog.clear()
        with caplog.at_level(logging.INFO, logger="proto_tools.utils.tool_instance"):
            assert run_boltz2(inputs, Boltz2Config(**base, step_scale=1.0, max_msa_seqs=64)).success
        assert "restarting worker" not in caplog.text.lower()


@pytest.mark.uses_env
@pytest.mark.pins_backend("reference")
def test_boltz2_reported_msa_caps_match_boltz():
    """Boltz accepts the pinned num_subsampled_msa, and its featurizer caps rows where we report."""
    from proto_tools.tools.structure_prediction.boltz2.helpers import BOLTZ2_FEATURIZER_MAX_ROWS
    from proto_tools.utils import run_in_env

    code = (
        "import inspect\n"
        "from boltz.data.feature.featurizerv2 import construct_paired_msa\n"
        "from boltz.main import predict\n"
        "print('num_subsampled_msa' in inspect.signature(predict.callback).parameters)\n"
        "print(inspect.signature(construct_paired_msa).parameters['max_total'].default)\n"
    )
    accepts_pin, max_total = run_in_env("boltz2", code=code, timeout=1800).strip().splitlines()[-2:]
    assert accepts_pin == "True"
    assert int(max_total) == BOLTZ2_FEATURIZER_MAX_ROWS


# ── Purged CCD molecules ─────────────────────────────────────────────────────


@pytest.fixture
def boltz_cache(tmp_path: Path, monkeypatch):
    """A boltz cache plus a stand-in ``download_boltz2`` that, like boltz's, extracts only when ``mols/`` is absent."""
    import io
    import sys
    import tarfile
    import types

    source = io.BytesIO()
    with tarfile.open(fileobj=source, mode="w") as tar:
        for name in ("ALA.pkl", "GLY.pkl"):
            info = tarfile.TarInfo(f"mols/{name}")
            info.size = 1
            tar.addfile(info, io.BytesIO(b"m"))
    cache = tmp_path / "boltz2"
    cache.mkdir()
    downloads: list[str] = []

    def download_boltz2(cache: Path) -> None:
        if not (cache / "mols.tar").exists():
            downloads.append("mols.tar")
            (cache / "mols.tar").write_bytes(source.getvalue())
        if not (cache / "mols").exists():
            with tarfile.open(cache / "mols.tar") as tar:
                tar.extractall(cache)

    monkeypatch.setitem(sys.modules, "boltz.main", types.SimpleNamespace(download_boltz2=download_boltz2))
    return cache, downloads


def test_boltz2_purged_ccd_molecules_are_extracted_again(boltz_cache):
    """Boltz trusts an existing mols/ folder, so the worker drops one that lost files."""
    from proto_tools.tools.structure_prediction.boltz2.standalone.inference import _ensure_boltz_data

    cache, _ = boltz_cache
    _ensure_boltz_data(cache)
    (cache / "mols" / "GLY.pkl").unlink()

    _ensure_boltz_data(cache)

    assert sorted(p.name for p in (cache / "mols").iterdir() if not p.name.startswith(".")) == ["ALA.pkl", "GLY.pkl"]


def test_boltz2_complete_ccd_molecules_are_kept(boltz_cache):
    from proto_tools.tools.structure_prediction.boltz2.standalone.inference import _ensure_boltz_data

    cache, downloads = boltz_cache
    _ensure_boltz_data(cache)
    (cache / "mols" / ".kept-marker").write_text("x")

    _ensure_boltz_data(cache)

    assert (cache / "mols" / ".kept-marker").exists()
    assert downloads == ["mols.tar"]


def test_boltz2_purged_ccd_without_its_tar_is_downloaded_again(boltz_cache):
    """With mols.tar purged too there is nothing to check mols/ against, so both come back."""
    from proto_tools.tools.structure_prediction.boltz2.standalone.inference import _ensure_boltz_data

    cache, downloads = boltz_cache
    (cache / "mols").mkdir()

    _ensure_boltz_data(cache)

    assert sorted(p.name for p in (cache / "mols").iterdir() if not p.name.startswith(".")) == ["ALA.pkl", "GLY.pkl"]
    assert downloads == ["mols.tar"]


def test_boltz2_truncated_ccd_tar_is_downloaded_again(boltz_cache):
    from proto_tools.tools.structure_prediction.boltz2.standalone.inference import _ensure_boltz_data

    cache, downloads = boltz_cache
    (cache / "mols.tar").write_bytes(b"truncated")

    _ensure_boltz_data(cache)

    assert sorted(p.name for p in (cache / "mols").iterdir() if not p.name.startswith(".")) == ["ALA.pkl", "GLY.pkl"]
    assert downloads == ["mols.tar"]


@pytest.mark.parametrize(
    ("system", "machine", "expected"),
    [("linux", "aarch64", 0), ("linux", "x86_64", 4), ("darwin", "arm64", 4)],
)
def test_boltz2_forks_no_dataloader_workers_on_linux_aarch64(monkeypatch, system, machine, expected):
    """Forked DataLoader workers deadlock in libgomp on linux-aarch64, so featurization stays in-process there only."""
    from proto_tools.tools.structure_prediction.boltz2.standalone import inference

    monkeypatch.setattr(inference.sys, "platform", system)
    monkeypatch.setattr(inference.platform, "machine", lambda: machine)

    assert inference._dataloader_workers(4) == expected
