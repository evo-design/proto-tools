"""Tests for the DeepFRI sequence function prediction tool."""

from pathlib import Path

import pytest

from proto_tools.tools.protein_property.deepfri import (
    DeepFRISequenceConfig,
    DeepFRISequenceInput,
    run_deepfri_sequence,
)
from proto_tools.tools.protein_property.deepfri.deepfri_sequence import example_input
from tests.conftest import benchmark_twice
from tests.tool_infra_tests.test_export_functionality import validate_output

_STANDALONE = (
    Path(__file__).resolve().parents[2] / "proto_tools" / "tools" / "protein_property" / "deepfri" / "standalone"
)

# Parvalbumin alpha (PDB 1S3P), upstream's README example; its top MF term is GO:0005509 (calcium ion binding).
_PARVALBUMIN = example_input().sequences[0]

# Human trypsin-1 precursor (UniProt P07477, CLEAN split100), a serine endopeptidase (EC 3.4.21.4).
_TRYPSIN = (
    "MNPLLILTFVAAALAAPFDDDDKIVGGYNCEENSVPYQVSLNSGYHFCGGSLINEQWVVSAGHCYKSRIQVRLGEHNIEVLEGNEQFINAAKIIRHPQYDRKTL"
    "NNDIMLIKLSSRAVINARVSTISLPTAPPATGTKCLISGWGNTASSGADYPDELQCLDAPVLSQAKCEASYPGKITSNMFCVGFLEGGKDSCQGDSGGPVVCNGQL"
    "QGVVSWGDGCAQKNKPGVYTKVYNYVKWIKNTIAANS"
)


def _fake_heads(num_sequences: int) -> dict:
    """A worker payload with a three-term MF head and a two-term EC head."""
    return {
        "heads": {
            "mf": {
                "terms": ["GO:0005509", "GO:0003677", "GO:0005524"],
                "names": ["calcium ion binding", "DNA binding", "ATP binding"],
                "scores": [[0.95, 0.05, 0.2]] * num_sequences,
            },
            "ec": {
                "terms": ["3.4.21.4", "2.7.11.1"],
                "names": ["3.4.21.4", "2.7.11.1"],
                "scores": [[0.5, 0.1]] * num_sequences,
            },
        }
    }


# ── Validation ────────────────────────────────────────────────────────────────


def test_deepfri_input_normalizes_single_lowercase_sequence():
    assert DeepFRISequenceInput(sequences=" mktayx ").sequences == ["MKTAYX"]


def test_deepfri_input_rejects_unencodable_residues():
    with pytest.raises(ValueError, match="invalid residue"):
        DeepFRISequenceInput(sequences=["MKT-AY"])
    with pytest.raises(ValueError, match="cannot be empty"):
        DeepFRISequenceInput(sequences=["MKT", "  "])


def test_deepfri_config_deduplicates_ontologies():
    assert DeepFRISequenceConfig(ontologies=["ec", "mf", "ec"]).ontologies == ["ec", "mf"]


def test_deepfri_local_checkpoint_is_unavailable_remotely():
    assert DeepFRISequenceConfig().remote_unsupported_reason("modal") is None
    reason = DeepFRISequenceConfig(model_checkpoint="/data/my_models").remote_unsupported_reason("modal")
    assert reason is not None and "local directory" in reason


def test_deepfri_setup_downloads_bundled_checkpoint():
    """The directory the worker reads for the bundled 'newest' checkpoint is the one setup.sh extracts into."""
    setup = (_STANDALONE / "setup.sh").read_text()
    inference = (_STANDALONE / "inference.py").read_text()
    assert '{"newest": "newest_trained_models"}' in inference
    assert 'DEST="${WEIGHTS_DIR}/newest_trained_models"' in setup
    assert "newest_trained_models.tar.gz" in setup


# ── Output assembly (worker mocked) ──────────────────────────────────────────


def test_deepfri_reports_terms_at_cutoff_sorted_across_heads(monkeypatch):
    import proto_tools.tools.protein_property.deepfri.deepfri_sequence as module

    captured: dict = {}

    def fake_dispatch(toolkit, payload, *, instance=None, config=None):
        captured.update(toolkit=toolkit, payload=payload)
        return _fake_heads(len(payload["sequences"]))

    monkeypatch.setattr(module.ToolInstance, "dispatch", staticmethod(fake_dispatch))
    output = run_deepfri_sequence(
        DeepFRISequenceInput(sequences=["MKTAY", "GGSGG"]), DeepFRISequenceConfig(ontologies=["mf", "ec"])
    )

    assert captured["toolkit"] == "deepfri"
    assert captured["payload"]["ontologies"] == ["mf", "ec"]
    first = output.predictions[0]
    # 0.1 is reported (>= cutoff), 0.05 is not; order is by score across both heads.
    assert [(a.ontology, a.term) for a in first.annotations] == [
        ("mf", "GO:0005509"),
        ("ec", "3.4.21.4"),
        ("mf", "GO:0005524"),
        ("ec", "2.7.11.1"),
    ]
    assert first.top("ec").term == "3.4.21.4"
    assert first.all_scores is None
    assert len(output) == 2


def test_deepfri_include_all_scores_returns_full_vocabulary(monkeypatch):
    import proto_tools.tools.protein_property.deepfri.deepfri_sequence as module

    monkeypatch.setattr(
        module.ToolInstance, "dispatch", staticmethod(lambda *a, **k: _fake_heads(len(a[1]["sequences"])))
    )
    output = run_deepfri_sequence(
        DeepFRISequenceInput(sequences="MKTAY"), DeepFRISequenceConfig(ontologies=["mf"], include_all_scores=True)
    )

    assert output.predictions[0].all_scores == {"mf": {"GO:0005509": 0.95, "GO:0003677": 0.05, "GO:0005524": 0.2}}
    assert output.predictions[0].top("ec") is None


def test_deepfri_rejects_score_vocabulary_mismatch(monkeypatch):
    import proto_tools.tools.protein_property.deepfri.deepfri_sequence as module

    payload = _fake_heads(1)
    payload["heads"]["mf"]["scores"] = [[0.9]]
    monkeypatch.setattr(module.ToolInstance, "dispatch", staticmethod(lambda *a, **k: payload))
    with pytest.raises(ValueError, match="returned 1 scores for 3 terms"):
        run_deepfri_sequence(DeepFRISequenceInput(sequences="MKTAY"), DeepFRISequenceConfig())


def test_deepfri_export_csv(tmp_path, monkeypatch):
    import proto_tools.tools.protein_property.deepfri.deepfri_sequence as module

    monkeypatch.setattr(module.ToolInstance, "dispatch", staticmethod(lambda *a, **k: _fake_heads(1)))
    output = run_deepfri_sequence(DeepFRISequenceInput(sequences="MKTAY"), DeepFRISequenceConfig())
    output.export(name="preds", export_path=tmp_path, file_format="csv")
    rows = (tmp_path / "preds.csv").read_text().splitlines()
    assert rows[0] == "sequence_index,ontology,term,name,score"
    assert rows[1].startswith("0,mf,GO:0005509,calcium ion binding,0.95")


# ---------------------------------------------------------------------------
# Integration tests


@pytest.mark.uses_env
def test_deepfri_sequence_reproduces_upstream_parvalbumin_example():
    """Upstream's README example: parvalbumin's top MF term is calcium ion binding.

    The README's 0.99769 comes from the GPU model release. The bundled "newest" (CPU) release scores
    it 0.137356, matching upstream ``Predictor`` run on the same release to within 1e-5.
    """
    result = run_deepfri_sequence(example_input(), DeepFRISequenceConfig())

    validate_output(result)
    assert result.success
    assert result.tool_id == "deepfri-sequence"
    top = result.predictions[0].top("mf")
    assert top is not None
    assert top.term == "GO:0005509"
    assert top.score == pytest.approx(0.137356, abs=1e-4)


@pytest.mark.uses_env
def test_deepfri_sequence_ec_head_and_all_scores():
    """The EC head ranks trypsin's own EC class above parvalbumin's, and all_scores spans the vocabulary."""
    result = run_deepfri_sequence(
        DeepFRISequenceInput(sequences=[_TRYPSIN, _PARVALBUMIN]),
        DeepFRISequenceConfig(ontologies=["ec", "cc"], include_all_scores=True),
    )

    validate_output(result)
    trypsin, parvalbumin = result.predictions
    assert trypsin.all_scores is not None and parvalbumin.all_scores is not None
    assert len(trypsin.all_scores["ec"]) == 1376
    assert len(trypsin.all_scores["cc"]) == 555
    assert trypsin.all_scores["ec"]["3.4.21.4"] > parvalbumin.all_scores["ec"]["3.4.21.4"]
    for prediction in result.predictions:
        assert all(0.0 <= a.score <= 1.0 and a.score >= 0.1 for a in prediction.annotations)


@pytest.mark.benchmark("deepfri-sequence")
@pytest.mark.slow
def test_deepfri_sequence_benchmark(request: pytest.FixtureRequest) -> None:
    """Benchmark the MF head on 200 distinct protein sequences."""
    sequences = [(_TRYPSIN if index % 2 else _PARVALBUMIN)[index // 2 :] for index in range(200)]
    inputs = DeepFRISequenceInput(sequences=sequences)
    result = benchmark_twice(request, "deepfri", lambda: run_deepfri_sequence(inputs, DeepFRISequenceConfig()))

    validate_output(result)
    assert len(result.predictions) == len(sequences)
