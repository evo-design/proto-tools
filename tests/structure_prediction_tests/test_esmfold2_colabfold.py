"""tests/structure_prediction_tests/test_esmfold2_colabfold.py.

Tests for ESMFold2 on the ``colabfold`` backend: the ``cf-ef2`` flags the worker turns its settings
into, the alignments the host hands over in files rather than in the job, ESMFold2's metrics read
back from a fold's confidences, and the settings the port refuses. A real fold is the ``uses_gpu``
test at the end.
"""

from __future__ import annotations

import dataclasses
from pathlib import Path

import pytest

from proto_tools.backends.colabfold import COLABFOLD
from proto_tools.entities.msa import MSA
from proto_tools.entities.structures import is_valid_structure
from proto_tools.tools.structure_prediction import (
    Chain,
    Complex,
    ComplexMSAs,
    ESMFold2Config,
    ESMFold2Input,
    run_esmfold2,
)
from proto_tools.tools.structure_prediction.esmfold2.esmfold2 import _run_esmfold2_on_complex
from tests._gpu_mocks import fake_gpus
from tests._structure_fixtures import synthetic_cif
from tests.structure_prediction_tests._colabfold_helpers import homolog_rows, load_colabfold_worker

_A, _B = "GWSTELEKHREELKEFLKK", "MKTAYIAKQRQ"

# cf-ef2 writes AlphaFold 3's confidence layout with a shorter summary: it ranks nothing, so there is
# no ranking_score, fraction_disordered or has_clash.
_CONFIDENCES = {"pae": [[1.0, 2.0, 3.0]] * 3}
_SUMMARY = {
    "ptm": 0.7,
    "iptm": 0.6,
    "mean_plddt": 80.0,
    "chain_ptm": [0.9, 0.7],
    "chain_iptm": [0.6, 0.6],
    "chain_pair_iptm": [[0.9, 0.6], [0.6, 0.7]],
}


@pytest.fixture
def sent(monkeypatch):
    """Answer every dispatch with one fold of two chains, and record what was sent."""
    calls: list[dict] = []

    def fake_dispatch(toolkit, input_data, **kwargs):
        calls.append(input_data)
        samples = [{"structure": synthetic_cif(["A", "B"]), "confidences": _CONFIDENCES, "summary": _SUMMARY}]
        if input_data["diffusion_samples"] > 1:
            # A second sample the port's own --out pick would rank lower, mean pLDDT higher.
            better = {**_SUMMARY, "mean_plddt": 90.0, "ptm": 0.1, "iptm": 0.1}
            samples.append({"structure": synthetic_cif(["A", "B"]), "confidences": _CONFIDENCES, "summary": better})
        return {"samples": samples}

    monkeypatch.setattr("proto_tools.tools.structure_prediction.esmfold2.esmfold2.ToolInstance.dispatch", fake_dispatch)
    return calls


def _fold(config: ESMFold2Config, msas: ComplexMSAs | None = None, chains: tuple[str, ...] = (_A, _B)):
    complex_ = Complex(chains=[Chain(sequence=sequence, entity_type="protein") for sequence in chains])
    return _run_esmfold2_on_complex(config, complex_, complex_msas=msas, seed=7)


def _rows(a3m: str) -> list[str]:
    """The sequence rows of an A3M text."""
    return a3m.splitlines()[1::2]


def _headers(a3m: str) -> list[str]:
    return a3m.splitlines()[::2]


# ── The flags the worker builds ─────────────────────────────────────────────


@pytest.mark.parametrize(
    ("checkpoint", "a3m", "model", "msa_flags"),
    [
        ("esmfold2-fast", [], "ef2-fast", []),
        ("esmfold2", [">query\nAA\n"], "ef2", ["--msa-max-depth=1024", "--msa-column-mask-rate=0.1"]),
        # The MSA knobs need an MSA encoder and rows to apply to, so a single-sequence fold sends neither.
        ("esmfold2", [], "ef2", []),
    ],
)
def test_worker_passes_every_setting_as_a_flag(monkeypatch, checkpoint, a3m, model, msa_flags):
    """Every setting reaches cf-ef2 explicitly, so each means what it means on the reference."""
    worker, folds = load_colabfold_worker(monkeypatch, "esmfold2")
    worker.dispatch(
        {
            "job": {},
            "device": "mps:0",
            "seed": 7,
            "model_checkpoint": checkpoint,
            "num_loops": 20,
            "num_sampling_steps": 50,
            "diffusion_samples": 3,
            "msa_max_depth": 1024,
            "a3m": a3m,
        }
    )
    (call,) = folds
    assert call["flags"] == [
        "--seed=7",
        # num_loops counts the reference's refinement loops; the trunk makes one pass more.
        "--passes=21",
        "--steps=50",
        "--samples=3",
        "--msa-draw=native",
        "--lm-dropout=0",
        *msa_flags,
    ]
    assert (call["binary"], call["model"], call["device"]) == ("cf-ef2", model, "mps:0")
    # cf-ef2 has no mmCIF writer on Apple silicon, so both builds write PDB.
    assert call["suffix"] == ".pdb"
    assert call["input_files"] == {"a3m": a3m}


def test_worker_counts_loops_from_the_setting(monkeypatch):
    """``--passes`` tracks ``num_loops``, rather than being pinned to the reference's default."""
    worker, folds = load_colabfold_worker(monkeypatch, "esmfold2")
    for loops in (1, 10):
        worker.dispatch(
            {
                "job": {},
                "device": "cuda:0",
                "seed": 1,
                "model_checkpoint": "esmfold2-fast",
                "num_loops": loops,
                "num_sampling_steps": 20,
                "diffusion_samples": 1,
                "msa_max_depth": 1024,
                "a3m": [],
            }
        )
    assert [flag for call in folds for flag in call["flags"] if flag.startswith("--passes=")] == [
        "--passes=2",
        "--passes=11",
    ]


# ── The alignments the host hands over ──────────────────────────────────────


def test_each_protein_chain_gets_one_alignment_file(sent):
    """One ``--a3m`` a protein chain, in chain order: the base rows with the unpaired depth beneath."""
    # Paired rows are row-aligned across chains, so both chains carry the same count.
    base_a, base_b = [_A, *homolog_rows(_A, "C", 3)], [_B, *homolog_rows(_B, "C", 3)]
    deep_a = [_A, *homolog_rows(_A, "P", 4)]
    msas = ComplexMSAs(
        per_chain={0: MSA(aligned_sequences=base_a), 1: MSA(aligned_sequences=base_b)},
        unpaired_per_chain={0: MSA(aligned_sequences=deep_a)},
        paired=True,
    )
    structure = _fold(ESMFold2Config(backend="colabfold", model_checkpoint="esmfold2"), msas)
    (call,) = sent
    assert [_rows(text) for text in call["a3m"]] == [[*base_a, *deep_a[1:]], base_b]
    # Row numbers, not species, so the port pairs by position.
    assert _headers(call["a3m"][0])[:2] == [">query", ">1"]
    report = {chain.chain_index: chain for chain in structure.msa_conditioning.chains}
    assert (report[0].rows, report[0].unpaired_rows, report[0].mode) == (4, 4, "paired")


def test_the_job_carries_no_alignments_of_its_own(sent):
    """Metal's cf-ef2 refuses a job that carries its own alignments, so every slot it reads is empty.

    The job always holds the two slots; what matters is that both stay empty, since the port counts a
    job as carrying alignments only when a slot has text in it.
    """
    msas = ComplexMSAs(per_chain={0: MSA(aligned_sequences=[_A, *homolog_rows(_A, "C", 2)])})
    _fold(ESMFold2Config(backend="colabfold", model_checkpoint="esmfold2"), msas)
    entries = [next(iter(entry.values())) for entry in sent[0]["job"]["sequences"]]
    assert [(entry["unpairedMsa"], entry["pairedMsa"]) for entry in entries] == [("", "")] * len(entries)
    # The rows went over as files instead.
    assert sent[0]["a3m"]


def test_a_chain_without_an_alignment_still_gets_its_file(sent):
    """The port reads one path a protein chain, so a chain with no rows sends its own sequence alone."""
    msas = ComplexMSAs(per_chain={1: MSA(aligned_sequences=[_B, *homolog_rows(_B, "C", 2)])})
    _fold(ESMFold2Config(backend="colabfold", model_checkpoint="esmfold2"), msas)
    assert [_rows(text) for text in sent[0]["a3m"]] == [[_A], [_B, *homolog_rows(_B, "C", 2)]]


def test_the_single_sequence_checkpoint_is_sent_no_alignment(sent):
    """esmfold2-fast has no MSA encoder, and the reference sends it no rows either."""
    msas = ComplexMSAs(per_chain={0: MSA(aligned_sequences=[_A, *homolog_rows(_A, "C", 3)])})
    structure = _fold(ESMFold2Config(backend="colabfold", model_checkpoint="esmfold2-fast"), msas)
    assert sent[0]["a3m"] == []
    reasons = [chain.ignored_reason for chain in structure.msa_conditioning.chains]
    assert any(reason is not None for reason in reasons), reasons


# ── The metrics the host reports ────────────────────────────────────────────


def test_metrics_are_esmfold2s(sent):
    """Read through ``colabfold_fold_metrics``: pLDDT on the 0-1 scale this toolkit reports."""
    metrics = _fold(ESMFold2Config(backend="colabfold")).metrics
    assert (metrics["plddt"], metrics["ptm"], metrics["iptm"]) == (0.8, 0.7, 0.6)
    assert metrics["avg_pae"] == pytest.approx(2.0)
    assert "pae" not in metrics


def test_pae_matrix_on_request(sent):
    metrics = _fold(ESMFold2Config(backend="colabfold", include_pae_matrix=True)).metrics
    assert metrics["pae"] == _CONFIDENCES["pae"]


def test_the_best_sample_is_the_highest_plddt_not_the_ports_own_pick(sent):
    """The reference keeps the highest mean pLDDT; cf-ef2's own --out pick weighs ipTM and pTM."""
    metrics = _fold(ESMFold2Config(backend="colabfold", diffusion_samples=2)).metrics
    assert metrics["plddt"] == pytest.approx(0.9)
    assert metrics["ptm"] == pytest.approx(0.1)


# ── What the port refuses ───────────────────────────────────────────────────


@pytest.mark.parametrize(
    ("settings", "match"),
    [
        ({"step_scale": 1.5}, "step_scale=1.5 is not implemented for backend 'colabfold'"),
        ({"noise_scale": 1.0}, "noise_scale=1.0 is not implemented for backend 'colabfold'"),
        ({"max_inference_sigma": 128.0}, "max_inference_sigma=128.0 is not implemented for backend 'colabfold'"),
        ({"early_exit": True}, "early_exit=True is not implemented for backend 'colabfold'"),
        ({"diffusion_samples": 65}, "diffusion_samples=65 is not implemented for backend 'colabfold'"),
    ],
)
def test_colabfold_refuses_what_no_flag_carries(settings, match):
    """No cf-ef2 flag carries the sampler's scales or an early exit, and it folds at most 64 samples."""
    from proto_tools.backends import find_backend_error
    from proto_tools.backends.errors import BackendUnavailableError

    with pytest.raises(ValueError, match=match) as refusal:
        ESMFold2Config(backend="colabfold", **settings)
    assert isinstance(find_backend_error(refusal.value), BackendUnavailableError)
    # The reference implements every one of them.
    assert ESMFold2Config(backend="reference", device="cuda", **settings).backend == "reference"


def test_colabfold_folds_up_to_sixty_four_samples():
    """The cap is the port's own limit, so the value at it must still be accepted."""
    assert ESMFold2Config(backend="colabfold", diffusion_samples=64).diffusion_samples == 64


@pytest.fixture
def colabfold_runs_mps_here(monkeypatch):
    """Make colabfold's Metal build a candidate that passes the hardware check, on any host.

    ``fake_gpus`` fakes the GPU inventory but not the platform, and two things then read the real
    ``platform_key()``: ``colabfold_hardware_reason``, which off a Mac refuses ``mps`` before any
    input rule is consulted, and ``preferred_on``, which off a Mac keeps colabfold out of
    ``_candidates()`` altogether so an unnamed backend never reaches it. Both are answered here, as
    ``_prefer_mockbe_here`` does in ``test_backend_config.py``. These tests are about the input
    rule, not about which machines carry the Metal build, so the backend's spec is answered rather
    than the platform faked, which would fail on the real macOS version lookup instead.
    """
    import proto_tools.backends as backends

    spec = backends.get_backend(COLABFOLD)
    monkeypatch.setitem(
        backends._BACKENDS,
        COLABFOLD,
        dataclasses.replace(
            spec, hardware_reason=lambda _device: None, preferred_on=spec.preferred_on | {backends.platform_key()}
        ),
    )


def _batch(bad_last: bool = False, modification_last: tuple[int, str] | None = None) -> ESMFold2Input:
    """Four complexes, the last of which carries an X or a modification when asked for one."""
    chains = [Chain(sequence=_A, entity_type="protein") for _ in range(3)]
    if modification_last:
        # _A carries no methionine, and Chain checks a modification against the residue it names.
        chains.append(Chain(sequence=_B, entity_type="protein", modifications=[modification_last]))
    else:
        chains.append(Chain(sequence="MKVX" + _A if bad_last else _A, entity_type="protein"))
    return ESMFold2Input(complexes=[Complex(chains=[chain]) for chain in chains])


@fake_gpus(0, mps=1)
def test_a_non_canonical_residue_refuses_the_whole_batch_on_mps(sent, colabfold_runs_mps_here):
    """The Metal build maps any non-canonical residue to the wrong token, and the reference needs CUDA.

    The port does not single out X: ``esmfold2Aatype`` returns its UNKNOWN code for every residue
    outside the twenty canonical amino acids, and the Metal build sends that code to ESM token 3
    where CUDA and the reference send it to 24. X is the one such residue ``ESMFold2Input`` accepts,
    since its alphabet refuses the rest before a backend is chosen.

    The refusal is the config's input rule, so it is made once for the call rather than per complex:
    a batch whose *last* complex breaks the rule folds none of the three before it.
    """
    from proto_tools.backends.errors import BackendUnavailableError

    with pytest.raises(BackendUnavailableError, match="canonical amino acids") as refusal:
        run_esmfold2(_batch(bad_last=True), ESMFold2Config(backend="colabfold", device="mps", seed=7))
    assert "complex 3" in refusal.value.reason
    assert "mps" in refusal.value.reason
    assert sent == []
    # The same batch without the X folds every complex, so the refusal above is the rule's doing.
    run_esmfold2(_batch(bad_last=False), ESMFold2Config(backend="colabfold", device="mps", seed=7))
    assert len(sent) == 4


def test_a_non_canonical_residue_is_accepted_on_the_cuda_build():
    """Only the Metal build tokenises it wrongly, so the rule must not fire anywhere else.

    Asked of the rule rather than through a call, since ``colabfold``'s hardware check refuses
    ``cuda`` outright on a Mac, which would refuse this call for an unrelated reason.
    """
    config = ESMFold2Config(backend="colabfold", device="cuda")
    assert config.incompatible_input_reason(_batch(bad_last=True), "colabfold", "cuda:0") is None
    assert config.incompatible_input_reason(_batch(bad_last=True), "reference", "cuda:0") is None


@fake_gpus(0, mps=1)
def test_an_mse_modification_refuses_the_whole_batch_on_mps(sent, colabfold_runs_mps_here):
    """The Metal job reader refuses MSE outright, and only after loading the model's weight shards.

    Same shape as the non-canonical residue rule above, and for the same reason: the refusal is the
    config's, so a batch whose *last* complex carries the modification folds none of the three
    before it, where the port's own error would land part-way through.
    """
    from proto_tools.backends.errors import BackendUnavailableError

    with pytest.raises(BackendUnavailableError, match="MSE modification") as refusal:
        run_esmfold2(_batch(modification_last=(1, "MSE")), ESMFold2Config(backend="colabfold", device="mps", seed=7))
    assert "complex 3" in refusal.value.reason
    assert "position 1" in refusal.value.reason
    assert sent == []


def test_only_mse_is_refused_and_only_on_the_metal_build():
    """The reader refuses MSE alone, so neither another modification nor another build may trip it.

    Asked of the rule rather than through a call, as the non-canonical residue case above is:
    ``colabfold``'s hardware check refuses ``cuda`` outright on a Mac.
    """
    config = ESMFold2Config(backend="colabfold", device="cuda")
    mse = _batch(modification_last=(1, "MSE"))
    assert config.incompatible_input_reason(mse, "colabfold", "cuda:0") is None
    assert config.incompatible_input_reason(mse, "reference", "cuda:0") is None
    # A phosphothreonine is not the reader's problem, so the rule must name MSE rather than any modification.
    assert config.incompatible_input_reason(_batch(modification_last=(3, "TPO")), "colabfold", "mps") is None


@fake_gpus(0, mps=1)
def test_with_no_backend_named_on_apple_silicon_no_backend_can_run_it(sent, colabfold_runs_mps_here):
    """The port refuses the residue and the reference needs CUDA, so the call names both reasons."""
    from proto_tools.backends import NoCompatibleBackendError

    with pytest.raises(NoCompatibleBackendError) as refusal:
        run_esmfold2(_batch(bad_last=True), ESMFold2Config(device="mps", seed=7))
    assert set(refusal.value.errors) == {"colabfold", "reference"}
    assert "canonical amino acids" in refusal.value.errors["colabfold"].reason
    assert sent == []


@fake_gpus(0, mps=1)
def test_default_device_explicit_colabfold_raises_incompatible_input_not_device(sent, colabfold_runs_mps_here):
    """Omitting ``device`` (``cpu_fallback=True``) must still raise ``IncompatibleInputError``, not retry CPU."""
    from proto_tools.backends import IncompatibleInputError

    with pytest.raises(IncompatibleInputError, match="canonical amino acids") as refusal:
        run_esmfold2(_batch(bad_last=True), ESMFold2Config(backend="colabfold", seed=7))
    assert "complex 3" in refusal.value.reason
    assert sent == []


@fake_gpus(0, mps=1)
def test_default_device_unnamed_backend_on_apple_silicon_does_not_fall_back_to_cpu(sent, colabfold_runs_mps_here):
    """Omitting both ``backend`` and ``device`` on Apple silicon refuses with ``NoCompatibleBackendError``, not reference:cpu."""
    from proto_tools.backends import IncompatibleInputError, NoCompatibleBackendError, NoVisibleDeviceError

    with pytest.raises(NoCompatibleBackendError) as refusal:
        run_esmfold2(_batch(bad_last=True), ESMFold2Config(seed=7))
    assert isinstance(refusal.value.errors["colabfold"], IncompatibleInputError)
    assert isinstance(refusal.value.errors["reference"], NoVisibleDeviceError)
    assert sent == []


# ── On the hardware ─────────────────────────────────────────────────────────


@pytest.mark.uses_gpu
@pytest.mark.pins_backend("colabfold")
def test_real_fold_on_colabfold():
    """One fold on this machine's colabfold build (cuda on Linux, mps on a Mac)."""
    config = ESMFold2Config.minimal(backend="colabfold", device="gpu", seed=1)
    result = run_esmfold2(ESMFold2Input(complexes=[[_A, _B]]), config)
    assert result.success, result.errors
    (structure,) = result.structures
    assert is_valid_structure(structure.structure)
    assert 0.0 < structure.metrics["plddt"] <= 1.0
    assert structure.metrics["avg_pae"] > 0


@pytest.mark.uses_gpu
@pytest.mark.pins_backend("colabfold")
def test_colabfold_writes_nothing_to_home(tmp_path, monkeypatch):
    """A fold keeps every file in the toolkit's weights folder: cf-ef2's own defaults are under ``$HOME``.

    The worker starts with an empty ``HOME`` and the real ``PROTO_HOME``. Left to its defaults, cf-ef2
    would put its weights and kernel cache under ``~/.cache/localfold``, and the CUDA driver its JIT
    cache under ``~/.nv``.
    """
    from proto_tools.utils.proto_home import get_proto_home
    from proto_tools.utils.standalone_helpers_source.standalone_helpers.weights import require_weights_dir
    from proto_tools.utils.tool_instance import ToolInstance

    files = Path(require_weights_dir("esmfold2")) / "colabfold"
    home = tmp_path / "home"
    home.mkdir()
    monkeypatch.setenv("PROTO_HOME", str(get_proto_home()))
    monkeypatch.setenv("HOME", str(home))
    config = ESMFold2Config.minimal(backend="colabfold", device="gpu", seed=1)
    with ToolInstance.persist_tool("esmfold2", backend="colabfold", instance_name="colabfold_home_check"):
        result = run_esmfold2(ESMFold2Input(complexes=[[_A]]), config, instance="colabfold_home_check")
    assert result.success, result.errors
    assert sorted(path.relative_to(home).as_posix() for path in home.rglob("*")) == []
    assert files.is_dir()


@pytest.mark.uses_gpu
@pytest.mark.pins_backend("colabfold")
def test_colabfold_keeps_its_worker_when_a_fold_setting_changes(caplog):
    """A setting the reference bakes into its loaded model is a per-fold flag here, so the worker stays up."""
    import logging

    from proto_tools.utils.tool_instance import ToolInstance

    inputs = ESMFold2Input(complexes=[[_A]])
    base = {"backend": "colabfold", "device": "gpu", "seed": 42}
    with ToolInstance.persist_tool("esmfold2", backend="colabfold", instance_name="colabfold_reload_check"):
        first = run_esmfold2(inputs, ESMFold2Config(**base, num_sampling_steps=20), instance="colabfold_reload_check")
        with caplog.at_level(logging.INFO, logger="proto_tools.utils.tool_instance"):
            second = run_esmfold2(
                inputs, ESMFold2Config(**base, num_sampling_steps=25), instance="colabfold_reload_check"
            )
    assert first.success and second.success, (first.errors, second.errors)
    assert "restarting worker" not in caplog.text.lower()
    assert first.structures[0].structure != second.structures[0].structure
