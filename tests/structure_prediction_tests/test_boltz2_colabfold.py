"""tests/structure_prediction_tests/test_boltz2_colabfold.py.

Tests for Boltz-2 on the ``colabfold`` backend: the job the host builds, the ``cf-af3`` flags the
worker turns its settings into, and Boltz-2's metrics read back from the fold's confidences. A real
fold is the ``uses_gpu`` test at the end.
"""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import pytest

from proto_tools.entities.msa import MSA
from proto_tools.entities.structures import is_valid_structure
from proto_tools.tools.structure_prediction import Boltz2Config, Boltz2Input, Chain, Complex, ComplexMSAs, run_boltz2
from proto_tools.tools.structure_prediction.boltz2.boltz2 import _colabfold_msas, run_boltz2_on_complex
from proto_tools.tools.structure_prediction.boltz2.helpers import (
    boltz2_chain_rows,
    build_chain_msa_paths,
    complex_to_yaml,
)
from proto_tools.tools.structure_prediction.prediction_job import colabfold_job
from proto_tools.utils import run_in_env
from tests._structure_fixtures import synthetic_cif

_A, _B = "GWSTELEKHREELKEFLKK", "MKTAYIAKQRQ"

# Tokens 0-1 are chain A, token 2 chain B; uniform contact probabilities make each PDE mean a plain one.
_CONFIDENCES = {
    "pae": [[1.0, 2.0, 3.0]] * 3,
    "pde": [[0.0, 1.0, 2.0], [1.0, 0.0, 3.0], [2.0, 3.0, 0.0]],
    "contact_probs": [[1.0] * 3] * 3,
    "token_chain_ids": ["A", "A", "B"],
}
_SUMMARY = {
    "ptm": 0.7,
    "iptm": 0.6,
    "ranking_score": 0.65,
    "mean_plddt": 80.0,
    "fraction_disordered": 0.1,
    "has_clash": 0.0,
    "chain_ptm": [0.9, 0.7],
    "chain_plddt": [85.0, 70.0],
    "chain_pair_iptm": [[0.9, 0.6], [0.6, 0.7]],
}


def _rows(query: str, tag: str, count: int) -> list[str]:
    """``count`` distinct homolog rows of ``query``, each traceable to its position by ``tag``."""
    return [query[:index] + tag + query[index + 1 :] for index in range(count)]


@pytest.fixture
def sent(monkeypatch):
    """Answer every dispatch with one fold of two chains, and record what was sent."""
    calls: list[dict] = []

    def fake_dispatch(toolkit, input_data, **kwargs):
        calls.append(input_data)
        samples = [{"structure": synthetic_cif(["A", "B"]), "confidences": _CONFIDENCES, "summary": _SUMMARY}]
        if input_data["diffusion_samples"] > 1:  # a second sample cf-af3 would rank lower, Boltz-2 higher
            better = {**_SUMMARY, "mean_plddt": 90.0, "ranking_score": 0.1}
            samples.append({"structure": synthetic_cif(["A", "B"]), "confidences": _CONFIDENCES, "summary": better})
        return {"samples": samples}

    monkeypatch.setattr("proto_tools.tools.structure_prediction.boltz2.boltz2.ToolInstance.dispatch", fake_dispatch)
    return calls


def _fold(config: Boltz2Config, msas: ComplexMSAs | None = None, chains: tuple[str, str] = (_A, _B)):
    complex_ = Complex(chains=[Chain(sequence=sequence, entity_type="protein") for sequence in chains])
    return run_boltz2_on_complex(config, complex_, complex_msas=msas, seed=7)


def _slots(call: dict) -> list[tuple[list[str], list[str]]]:
    """Each chain's (unpaired, paired) sequence rows in a sent job."""
    entries = [next(iter(entry.values())) for entry in call["job"]["sequences"]]
    return [(entry["unpairedMsa"].splitlines()[1::2], entry["pairedMsa"].splitlines()[1::2]) for entry in entries]


def test_paired_rows_pair_and_depth_rows_stay_unpaired(sent):
    """The chains get the rows the reference CSV holds: paired base rows, then the unpaired depth beneath the query."""
    paired_a, paired_b = [_A, *_rows(_A, "C", 3)], [_B, *_rows(_B, "C", 3)]
    deep_a = [_A, *_rows(_A, "P", 5)]
    msas = ComplexMSAs(
        per_chain={0: MSA(aligned_sequences=paired_a), 1: MSA(aligned_sequences=paired_b)},
        unpaired_per_chain={0: MSA(aligned_sequences=deep_a)},
        paired=True,
    )
    structure = _fold(Boltz2Config(backend="colabfold"), msas)
    (call,) = sent
    assert _slots(call) == [([_A, *deep_a[1:]], paired_a), ([_B], paired_b)]
    assert (call["job"]["modelSeeds"], call["seed"]) == ([7], 7)
    report = {chain.chain_index: chain for chain in structure.msa_conditioning.chains}
    assert (report[0].rows, report[0].unpaired_rows, report[0].mode) == (4, 5, "paired")


def test_identical_chains_pair_as_the_reference_pairs_them(sent):
    """Boltz-2 pairs a homodimer's paired rows, where AlphaFold 3 would not."""
    rows = [_A, *_rows(_A, "C", 2)]
    msas = ComplexMSAs(per_chain={0: MSA(aligned_sequences=rows), 1: MSA(aligned_sequences=rows)}, paired=True)
    _fold(Boltz2Config(backend="colabfold"), msas, chains=(_A, _A))
    assert _slots(sent[0]) == [([_A], rows), ([_A], rows)]


def test_unpaired_rows_never_pair_and_a_short_chains_rows_are_used(sent):
    short = "MKTL"
    msas = ComplexMSAs(
        per_chain={0: MSA(aligned_sequences=[_A, *_rows(_A, "C", 2)]), 1: MSA(aligned_sequences=[short, "MRTL"])}
    )
    structure = _fold(Boltz2Config(backend="colabfold"), msas, chains=(_A, short))
    assert _slots(sent[0]) == [([_A, *_rows(_A, "C", 2)], []), ([short, "MRTL"], [])]
    assert all(chain.ignored_reason is None for chain in structure.msa_conditioning.chains)


def test_max_msa_seqs_keeps_the_first_distinct_rows(sent):
    """Boltz-2 keeps a chain's first ``max_msa_seqs`` distinct rows, base rows before depth rows."""
    paired_a = [_A, *_rows(_A, "C", 2)]
    deep_a = [_A, *_rows(_A, "P", 5)]
    msas = ComplexMSAs(
        per_chain={0: MSA(aligned_sequences=paired_a), 1: MSA(aligned_sequences=[_B, *_rows(_B, "C", 2)])},
        unpaired_per_chain={0: MSA(aligned_sequences=deep_a)},
        paired=True,
    )
    structure = _fold(Boltz2Config(backend="colabfold", max_msa_seqs=4), msas)
    assert _slots(sent[0])[0] == ([_A, deep_a[1]], paired_a)
    assert structure.msa_conditioning.subsampling.max_rows == 4


def test_colabfold_refuses_more_rows_than_it_reads():
    """cf-af3 reads at most 8,192 rows of a chain, so a higher ``max_msa_seqs`` would not mean what it says."""
    from proto_tools.backends import IncompatibleConfigSettingError, find_backend_error

    with pytest.raises(ValueError, match="max_msa_seqs=8193 is not implemented for backend 'colabfold'") as refusal:
        Boltz2Config(backend="colabfold", max_msa_seqs=8193)
    assert isinstance(find_backend_error(refusal.value), IncompatibleConfigSettingError)


def _worker(monkeypatch):
    """Load ``standalone_colabfold/inference.py`` with its fold recorded instead of run."""
    root = Path(__file__).parents[2]
    monkeypatch.syspath_prepend(str(root / "proto_tools/utils/standalone_helpers_source"))
    path = root / "proto_tools/tools/structure_prediction/boltz2/standalone_colabfold/inference.py"
    spec = importlib.util.spec_from_file_location("_boltz2_colabfold_test_worker", path)
    module = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, spec.name, module)
    spec.loader.exec_module(module)
    folds: list[dict] = []
    monkeypatch.setattr(module, "fold", lambda job, **kwargs: folds.append(kwargs) or [])
    return module, folds


@pytest.mark.parametrize(("subsample", "msa_flags"), [(False, []), (True, ["--max-msa=1024"])])
def test_worker_passes_every_setting_and_boltz2s_own_sampler(monkeypatch, subsample, msa_flags):
    """cf-af3 defaults to another sampler and reads every MSA row a pass; a subsampled run draws 1,024."""
    worker, folds = _worker(monkeypatch)
    worker.dispatch(
        {
            "job": {},
            "device": "mps:0",
            "seed": 7,
            "recycling_steps": 2,
            "sampling_steps": 50,
            "diffusion_samples": 3,
            "step_scale": 1.25,
            "subsample_msa": subsample,
            "num_subsampled_msa": 1024,
        }
    )
    (call,) = folds
    assert call["flags"] == [
        "--seed=7",
        "--recycles=2",
        "--steps=50",
        "--samples=3",
        "--step-scale=1.25",
        "--update=euler",
        "--schedule=karras",
        "--save-pde",
        *msa_flags,
    ]
    assert (call["binary"], call["model"], call["device"]) == ("cf-af3", "boltz2", "mps:0")


def test_metrics_are_boltz2s(sent):
    metrics = _fold(Boltz2Config(backend="colabfold", use_msa=False)).metrics
    assert metrics["confidence_score"] == pytest.approx((4 * 0.8 + 0.6) / 5)
    assert (metrics["complex_plddt"], metrics["iptm"], metrics["ptm"]) == (0.8, 0.6, 0.7)
    assert metrics["complex_pde"] == pytest.approx(2.0)
    assert metrics["complex_ipde"] == pytest.approx(2.5, rel=1e-5)
    assert "pae" not in metrics


def test_the_best_sample_is_boltz2s_not_cf_af3s(sent):
    """The reference keeps the sample with the highest confidence score; cf-af3 ranks by AlphaFold 3's score."""
    metrics = _fold(Boltz2Config(backend="colabfold", use_msa=False, diffusion_samples=2)).metrics
    assert metrics["complex_plddt"] == pytest.approx(0.9)


def test_pae_matrix_on_request(sent):
    assert (
        _fold(Boltz2Config(backend="colabfold", use_msa=False, include_pae_matrix=True)).metrics["pae"]
        == _CONFIDENCES["pae"]
    )


@pytest.mark.uses_gpu
@pytest.mark.pins_backend("colabfold")
def test_real_fold_on_colabfold():
    """One fold on this machine's colabfold build (cuda on Linux, mps on a Mac)."""
    config = Boltz2Config.minimal(backend="colabfold", device="gpu", use_msa=False, seed=1)
    result = run_boltz2(Boltz2Input(complexes=[[_A, _B]]), config)
    (structure,) = result.structures
    assert is_valid_structure(structure.structure)
    assert 0.0 < structure.metrics["confidence_score"] <= 1.0
    assert structure.metrics["complex_pde"] > 0


@pytest.mark.uses_gpu
@pytest.mark.pins_backend("colabfold")
def test_colabfold_writes_nothing_to_home(tmp_path, monkeypatch):
    """A fold keeps every file in the toolkit's weights folder: cf-af3's own defaults are under ``$HOME``.

    The worker starts with an empty ``HOME`` and the real ``PROTO_HOME``. Left to its defaults, cf-af3
    would put its weights, CCD components and kernel cache under ``~/.cache/localfold``, and the CUDA
    driver its JIT cache under ``~/.nv``.
    """
    from proto_tools.utils.proto_home import get_proto_home
    from proto_tools.utils.standalone_helpers_source.standalone_helpers.weights import require_weights_dir
    from proto_tools.utils.tool_instance import ToolInstance

    files = Path(require_weights_dir("boltz2")) / "colabfold"
    home = tmp_path / "home"
    home.mkdir()
    monkeypatch.setenv("PROTO_HOME", str(get_proto_home()))
    monkeypatch.setenv("HOME", str(home))
    config = Boltz2Config.minimal(backend="colabfold", device="gpu", use_msa=False, seed=1)
    with ToolInstance.persist_tool("boltz2", backend="colabfold", instance_name="colabfold_home_check"):
        result = run_boltz2(Boltz2Input(complexes=[[_A, _B, "CCO"]]), config, instance="colabfold_home_check")
    assert result.success, result.errors
    assert sorted(path.relative_to(home).as_posix() for path in home.rglob("*")) == []
    assert (files / "af3am-boltz2").is_dir() and any((files / "ccd").iterdir())


@pytest.mark.uses_gpu
@pytest.mark.pins_backend("colabfold")
def test_colabfold_keeps_its_worker_when_a_fold_setting_changes(caplog):
    """A setting the reference bakes into its loaded model is a per-fold flag here, so the worker stays up."""
    import logging

    from proto_tools.utils.tool_instance import ToolInstance

    inputs = Boltz2Input(complexes=[[_A]])
    base = {"backend": "colabfold", "device": "gpu", "use_msa": False, "sampling_steps": 25, "seed": 42}
    with ToolInstance.persist_tool("boltz2", backend="colabfold", instance_name="colabfold_reload_check"):
        first = run_boltz2(inputs, Boltz2Config(**base, step_scale=1.5), instance="colabfold_reload_check")
        with caplog.at_level(logging.INFO, logger="proto_tools.utils.tool_instance"):
            second = run_boltz2(inputs, Boltz2Config(**base, step_scale=1.0), instance="colabfold_reload_check")
    assert first.success and second.success, (first.errors, second.errors)
    assert "restarting worker" not in caplog.text.lower()
    assert first.structures[0].structure != second.structures[0].structure


# ── Feature parity with the reference ───────────────────────────────────────

_CHECKS = Path(__file__).resolve().parent
_REFERENCE_WORKER = Path(__file__).parents[2] / "proto_tools/tools/structure_prediction/boltz2/standalone/inference.py"
_C, _D = "MKTAYIAKQRQISFVK", "GWSTELEKHREELK"


def _aligned(query: str, tag: str, count: int) -> MSA:
    return MSA(aligned_sequences=[query, *_rows(query, tag, count)])


def _parity_scenarios() -> dict[str, tuple[list[str], ComplexMSAs | None, int]]:
    """Chains, MSAs and ``max_msa_seqs`` per scenario; every homolog row is distinct, so each is traceable."""
    paired = {0: _aligned(_C, "C", 5), 1: _aligned(_D, "C", 5)}
    deep = {0: _aligned(_C, "P", 7), 1: _aligned(_D, "P", 3)}
    gapped = MSA(aligned_sequences=[_D, "-" * len(_D), *_rows(_D, "C", 3)])
    repeated = MSA(aligned_sequences=[_C, *_rows(_C, "C", 3), *_rows(_C, "C", 2), _C])
    return {
        "monomer": ([_C], ComplexMSAs(per_chain={0: _aligned(_C, "C", 6)}), 8192),
        "no_msa": ([_C, _D], None, 8192),
        "heteromer_unpaired": (
            [_C, _D],
            ComplexMSAs(per_chain={0: _aligned(_C, "C", 6), 1: _aligned(_D, "C", 3)}),
            8192,
        ),
        "heteromer_paired": ([_C, _D], ComplexMSAs(per_chain=paired, paired=True), 8192),
        "heteromer_paired_with_depth": (
            [_C, _D],
            ComplexMSAs(per_chain=paired, unpaired_per_chain=deep, paired=True),
            8192,
        ),
        "homodimer_paired": ([_C, _C], ComplexMSAs(per_chain={0: paired[0], 1: paired[0]}, paired=True), 8192),
        "homodimer_unpaired": ([_C, _C], ComplexMSAs(per_chain={0: paired[0], 1: paired[0]}), 8192),
        "one_chain_without_msa": ([_C, _D], ComplexMSAs(per_chain={0: _aligned(_C, "C", 6)}), 8192),
        "short_chain": (
            [_C, "MKTL"],
            ComplexMSAs(per_chain={0: _aligned(_C, "C", 4), 1: _aligned("MKTL", "C", 3)}),
            8192,
        ),
        "repeated_rows": ([_C], ComplexMSAs(per_chain={0: repeated}), 8192),
        "all_gap_paired_row": (
            [_C, _D],
            ComplexMSAs(per_chain={0: _aligned(_C, "C", 4), 1: gapped}, paired=True),
            8192,
        ),
        "max_msa_seqs_below_depth": ([_C, _D], ComplexMSAs(per_chain=paired, unpaired_per_chain=deep, paired=True), 4),
    }


# With no alignment at all cf-af3's featuriser sends no paired flags: its trunk then marks the query row paired, as
# Boltz-2 does. Asserted, so a colabfold-binaries release that sends them fails here and this goes.
_NO_PAIRED_FLAGS_SENT = "no_msa"


@pytest.mark.uses_env
@pytest.mark.pins_backend("reference", "colabfold")
def test_boltz2_msa_rows_match_the_reference(tmp_path):
    """Both backends hand the model the same MSA rows: residues, deletions, order and pairing across chains.

    Each backend's own featuriser runs on the inputs its worker would get, and the rows it builds for
    the MSA module are compared cell for cell, apart from the port's three known differences.
    """
    scenarios = {}
    for name, (sequences, msas, max_msa_seqs) in _parity_scenarios().items():
        folder = tmp_path / name
        folder.mkdir()
        sp_complex = Complex(chains=[Chain(sequence=sequence, entity_type="protein") for sequence in sequences])
        paths, _sent = build_chain_msa_paths(sp_complex, msas, str(folder))
        (folder / f"{name}.yaml").write_text(complex_to_yaml(sp_complex.chains, chain_msa_paths=paths))
        rows = _colabfold_msas(boltz2_chain_rows(sp_complex, msas), max_msa_seqs)
        (folder / "job.json").write_text(json.dumps(colabfold_job(sp_complex, name, [1], rows)))
        scenarios[name] = {
            "yaml": str(folder / f"{name}.yaml"),
            "job": str(folder / "job.json"),
            "max_msa_seqs": max_msa_seqs,
        }
    listing, reference, colabfold = (tmp_path / name for name in ("scenarios.json", "reference.json", "colabfold.json"))
    listing.write_text(json.dumps(scenarios))

    output = run_in_env(
        "boltz2",
        script=str(_CHECKS / "_boltz2_msa_features_env_check.py"),
        args=[str(_REFERENCE_WORKER), str(listing), str(reference)],
        timeout=1800,
    )
    assert "BOLTZ2_MSA_FEATURES_OK" in output, output
    output = run_in_env(
        "boltz2",
        backend="colabfold",
        script=str(_CHECKS / "_colabfold_msa_features_env_check.py"),
        args=[str(listing), str(colabfold)],
    )
    assert "COLABFOLD_MSA_FEATURES_OK" in output, output

    expected, built = json.loads(reference.read_text()), json.loads(colabfold.read_text())
    for name in scenarios:
        theirs, ours = expected[name], built[name]
        if name == _NO_PAIRED_FLAGS_SENT:
            assert (theirs["paired"], ours["paired"]) == ([[1] * len(_C + _D)], [[0] * len(_C + _D)]), name
            ours = {**ours, "paired": theirs["paired"]}
        assert ours == theirs, name
