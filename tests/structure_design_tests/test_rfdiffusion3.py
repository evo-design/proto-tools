"""tests/structure_design_tests/test_rfdiffusion3.py.

Tests for RFdiffusion3.
"""

import json
import logging
import subprocess
from importlib import util
from pathlib import Path

import pytest

from proto_tools.entities.structures import Structure
from proto_tools.tools.structure_design import (
    RFdiffusion3Config,
    RFdiffusion3DesignSpec,
    RFdiffusion3Input,
    run_rfdiffusion3,
)
from proto_tools.tools.structure_design.rfdiffusion3.rfdiffusion3_sample import _unguided_cfg_specs
from tests._structure_fixtures import single_chain_pdb, synthetic_cif
from tests.conftest import benchmark_twice, make_persistent_fixture
from tests.tool_infra_tests.test_export_functionality import validate_output

_persistent_tool = make_persistent_fixture("rfdiffusion3")
# Cropped PD-L1 target shipped as an RFD4 example: 924 atoms, 15 unresolved sidechain atoms written as nan.
_PDL1_CROPPED_CIF = (
    Path(__file__).resolve().parents[2]
    / "proto_tools/tools/structure_design/rfd4/examples/inputs/pdl1_target_5o45_cropped.cif"
)
_PDL1_UNRESOLVED = (
    "A17 ASN CG,OD1,ND2; A45 GLU OE2; A46 LYS CD,NZ; A82 ARG CZ,NH1,NH2; A125 ARG CZ,NH1,NH2; A129 LYS CD,CE,NZ"
)


def _atom_site_rows(cif_text: str) -> list[tuple[str, str, str, str]]:
    """(chain, residue, atom name, Cartn_x) for every _atom_site row, read with gemmi."""
    import gemmi

    table = (
        gemmi.cif.read_string(cif_text)
        .sole_block()
        .find("_atom_site.", ["auth_asym_id", "auth_seq_id", "label_atom_id", "Cartn_x"])
    )
    return [tuple(row[i] for i in range(4)) for row in table]  # type: ignore[misc]


# ── Validation tests ────────────────────────────────────────────────────────


def test_rfdiffusion3_input_rejects_empty():
    """Must provide either design_specs or raw_json."""
    with pytest.raises(ValueError, match=r"Either 'design_specs'.*or 'raw_json'"):
        RFdiffusion3Input()


def test_rfdiffusion3_design_spec_rejects_empty():
    """Each spec needs at least one design parameter (contig, length, symmetry, ...)."""
    with pytest.raises(ValueError, match=r"At least one design parameter"):
        RFdiffusion3Input(design_specs=[RFdiffusion3DesignSpec()])


def test_rfdiffusion3_design_spec_selections_require_input_structure():
    """contig, unindex, and select_* fields all require ``input_structure``."""
    pattern = r"require 'input_structure'"

    # select_* with only length → reject (length doesn't establish an atom array).
    with pytest.raises(ValueError, match=pattern):
        RFdiffusion3DesignSpec(length="100", select_hotspots="A24,A35")
    with pytest.raises(ValueError, match=pattern):
        RFdiffusion3DesignSpec(length="100", select_hbond_donor={"A40": ["NE2"]})

    # contig alone → reject (upstream rfd3 needs atoms to resolve contig against).
    with pytest.raises(ValueError, match=pattern):
        RFdiffusion3DesignSpec(contig="A1-100")
    with pytest.raises(ValueError, match=pattern):
        RFdiffusion3DesignSpec(contig="50-80")

    # contig + select_* without input → reject (contig is not an atom source).
    with pytest.raises(ValueError, match=pattern):
        RFdiffusion3DesignSpec(contig="A1-100", select_hotspots="A24")
    with pytest.raises(ValueError, match=pattern):
        RFdiffusion3DesignSpec(contig="50-80", select_hbond_donor={"A40": ["NE2"]})

    # unindex without input → reject (same upstream rule as contig and select_*).
    with pytest.raises(ValueError, match=pattern):
        RFdiffusion3DesignSpec(unindex="A244,A274")

    # Happy path 1: input_structure + select_* with no contig, using 'ligand' to consume the
    # input (a select_* field cannot consume it -- see test_rfdiffusion3_rejects_unused_input).
    spec = RFdiffusion3DesignSpec(input_structure=synthetic_cif(["A"]), ligand="HAX", select_buried="A24,A35,A50")
    assert spec.select_buried == "A24,A35,A50"

    # Happy path 2: input_structure + contig + select_* (full motif scaffolding shape)
    spec = RFdiffusion3DesignSpec(
        input_structure=synthetic_cif(["A"]),
        contig="A1-100",
        select_hbond_donor={"A40": ["NE2"]},
    )
    assert spec.contig == "A1-100"
    assert spec.select_hbond_donor == {"A40": ["NE2"]}


@pytest.mark.parametrize(
    ("spec_fields", "expected_unguided"),
    [
        # No selector at all: the spec conditions on nothing CFG can guide.
        ({"length": "100"}, True),
        # select_hotspots places a binder epitope but supplies no CFG feature tensor.
        ({"input_structure": synthetic_cif(["A"]), "contig": "A1-100", "select_hotspots": "A24"}, True),
        # An explicit False switches the feature off, so it cannot enable CFG either.
        ({"input_structure": synthetic_cif(["A"]), "contig": "A1-100", "select_buried": False}, True),
        # Any truthy native CFG feature makes guidance meaningful.
        ({"input_structure": synthetic_cif(["A"]), "contig": "A1-100", "select_buried": "A24,A35"}, False),
        ({"input_structure": synthetic_cif(["A"]), "contig": "A1-100", "select_exposed": True}, False),
        (
            {"input_structure": synthetic_cif(["A"]), "contig": "A1-100", "select_hbond_donor": {"A40": ["NE2"]}},
            False,
        ),
        # unindex carries no feature tensor, but upstream crops those atoms from the reference
        # pass, so guidance still has something to guide away from.
        ({"input_structure": synthetic_cif(["A"]), "contig": "A1-100", "unindex": "A24,A35"}, False),
    ],
)
def test_rfdiffusion3_cfg_detects_specs_guidance_cannot_affect(spec_fields, expected_unguided):
    """CFG needs a truthy feature selector or unindex; hotspots alone leave it a no-op."""
    inputs = RFdiffusion3Input(design_specs=[RFdiffusion3DesignSpec(**spec_fields)])
    assert bool(_unguided_cfg_specs(inputs)) is expected_unguided


def test_rfdiffusion3_cfg_reports_every_unguided_spec():
    """A mixed batch names each unguided spec, so the caller knows which to fix."""
    inputs = RFdiffusion3Input(
        design_specs=[
            RFdiffusion3DesignSpec(input_structure=synthetic_cif(["A"]), contig="A1-100", select_buried="A24"),
            RFdiffusion3DesignSpec(length="100"),
            RFdiffusion3DesignSpec(length="80"),
        ]
    )
    assert _unguided_cfg_specs(inputs) == ["spec-1", "spec-2"]


def test_rfdiffusion3_cfg_reads_raw_json_spec_keys():
    """raw_json specs are checked under their own keys rather than positional names."""
    raw_json = json.dumps(
        {
            "guided": {"length": "100", "select_exposed": "A10"},
            "unguided": {"length": "100"},
        }
    )
    assert _unguided_cfg_specs(RFdiffusion3Input(raw_json=raw_json)) == ["unguided"]


def test_rfdiffusion3_cfg_rejects_non_object_raw_json():
    """A raw_json payload that is not a mapping of named specs cannot be checked."""
    with pytest.raises(ValueError, match="top-level object of named design specs"):
        _unguided_cfg_specs(RFdiffusion3Input(raw_json=json.dumps([{"length": "100"}])))

    # Happy path 3: length alone (unconditional design — the only no-input path).
    spec = RFdiffusion3DesignSpec(length="40")
    assert spec.length == "40"


def test_rfdiffusion3_design_spec_rejects_contig_with_length():
    """Contig and length are mutually exclusive; a contig already encodes its lengths."""
    with pytest.raises(ValueError, match=r"Pass either 'contig' or 'length'"):
        RFdiffusion3DesignSpec(input_structure=synthetic_cif(["A"]), contig="A1-100", length="100")


def test_rfdiffusion3_rejects_unused_input():
    """An input_structure no composition field consumes is rejected before dispatch.

    Regression: a live binder-design run (hotspots + a free ``length``, no contig) passed our
    validators and was rejected by rfd3's own prevalidation instead, after a GPU dispatch that
    produced nothing. Upstream keys that rule on the four consuming fields rather than on
    hotspots, so the select_* variants below fail the same way and must be caught here too.
    """
    cif = synthetic_cif(["A"])
    pattern = r"'input_structure' is unused"

    with pytest.raises(ValueError, match=pattern):
        RFdiffusion3DesignSpec(input_structure=cif, length="80-120", select_hotspots="A24,A35,A50")
    with pytest.raises(ValueError, match=pattern):
        RFdiffusion3DesignSpec(input_structure=cif, length="80-120", select_buried="A24")
    with pytest.raises(ValueError, match=pattern):
        RFdiffusion3DesignSpec(input_structure=cif, select_buried="A24")

    # Each of the four consuming fields makes the same hotspot spec valid.
    spec = RFdiffusion3DesignSpec(input_structure=cif, contig="A1-100/0,80-120", select_hotspots="A24")
    assert spec.contig == "A1-100/0,80-120"
    assert (
        RFdiffusion3DesignSpec(
            input_structure=cif, partial_t=10.0, select_fixed_atoms=False, select_hotspots="A24"
        ).partial_t
        == 10.0
    )
    assert RFdiffusion3DesignSpec(input_structure=cif, ligand="HAX", select_hotspots="A24").ligand == "HAX"
    assert RFdiffusion3DesignSpec(input_structure=cif, unindex="A24", length="80-120").unindex == "A24"


def test_rfdiffusion3_rejects_spec_with_no_composition_field():
    """Modifier-only specs (no input_structure, contig, or length) are rejected."""
    pattern = r"at least one of 'input_structure', 'contig', or 'length'"
    with pytest.raises(ValueError, match=pattern):
        RFdiffusion3DesignSpec(symmetry="C3")
    with pytest.raises(ValueError, match=pattern):
        RFdiffusion3DesignSpec(plddt_enhanced=True)


def test_rfdiffusion3_unindex_requires_contig_or_length():
    """Unindexed motifs need a contig or length to size the design they float inside."""
    with pytest.raises(ValueError, match=r"'unindex' requires 'contig' or 'length'"):
        RFdiffusion3DesignSpec(input_structure=synthetic_cif(["A"]), unindex="A24", ligand="HAX")


def test_rfdiffusion3_partial_diffusion_constraints():
    """partial_t re-noises the input, so it forbids length."""
    with pytest.raises(ValueError, match=r"'length' must not be combined with 'partial_t'"):
        RFdiffusion3DesignSpec(input_structure=synthetic_cif(["A"]), length="100", partial_t=10.0)
    # partial_t alone never reaches the partial-diffusion branch: it states no composition,
    # so the first rule rejects it (upstream orders its own checks the same way).
    with pytest.raises(ValueError, match=r"at least one of 'input_structure', 'contig', or 'length'"):
        RFdiffusion3DesignSpec(partial_t=10.0)

    # partial_t == 0.0 is a legal noise level, not an absent one.
    spec = RFdiffusion3DesignSpec(input_structure=synthetic_cif(["A"]), partial_t=0.0, select_fixed_atoms=False)
    assert spec.partial_t == 0.0


def test_rfdiffusion3_partial_diffusion_requires_unfixed_atoms():
    """Upstream fixes every input atom by default, which makes partial diffusion a no-op."""
    with pytest.raises(ValueError, match=r"'partial_t' requires 'select_fixed_atoms'"):
        RFdiffusion3DesignSpec(input_structure=synthetic_cif(["A"]), partial_t=10.0)
    # Holding a target chain (binder optimization) re-noises only the binder.
    spec = RFdiffusion3DesignSpec(input_structure=synthetic_cif(["A", "B"]), partial_t=5.0, select_fixed_atoms="A1")
    assert spec.select_fixed_atoms == "A1"


def test_rfdiffusion3_config_gamma_0_symmetry_constraint():
    """gamma_0 must be > 0.5 when sampler_kind='symmetry' (upstream rfd3 asserts this)."""
    pattern = r"gamma_0 must be > 0\.5 when sampler_kind='symmetry'"

    # Reject: low gamma_0 with symmetry sampler, including the strict boundary at 0.5.
    with pytest.raises(ValueError, match=pattern):
        RFdiffusion3Config(sampler_kind="symmetry", gamma_0=0.35)
    with pytest.raises(ValueError, match=pattern):
        RFdiffusion3Config(sampler_kind="symmetry", gamma_0=0.5)

    # Happy path: default gamma_0=0.6 is fine with symmetry.
    assert RFdiffusion3Config(sampler_kind="symmetry").gamma_0 == 0.6

    # Happy path: low gamma_0 is fine with the default sampler (constraint is symmetry-specific).
    assert RFdiffusion3Config(sampler_kind="default", gamma_0=0.1).gamma_0 == 0.1


def test_rfdiffusion3_sampler_tuning_validates_and_omits_unset():
    """sampler_tuning validates typed settings, drops unset ones, and forwards extras verbatim."""
    # Bad value on a typed setting is rejected (would silently reach Hydra under extra="allow").
    with pytest.raises(ValueError):
        RFdiffusion3Config(sampler_tuning={"noise_scale": "not-a-float"})

    # Unset settings never reach the CLI (preserve checkpoint defaults).
    base = RFdiffusion3Config().get_cli_kwargs()
    assert not any(k.startswith("inference_sampler.noise_scale") for k in base)

    # A set typed setting and an untyped-but-valid extra both emit under inference_sampler.*.
    kwargs = RFdiffusion3Config(sampler_tuning={"gamma_min": 0.9, "s_min": 1e-3}).get_cli_kwargs()
    assert kwargs["inference_sampler.gamma_min"] == 0.9
    assert kwargs["inference_sampler.s_min"] == 1e-3


def test_rfdiffusion3_sampler_tuning_warns_on_untyped_extras(caplog):
    """Untyped sampler_tuning extras are forwarded but warn, so a typo is visible not silent."""
    import logging

    # Untyped extra (a typo here would still reach Hydra) → warning naming the offending key.
    with caplog.at_level(logging.WARNING):
        RFdiffusion3Config(sampler_tuning={"n_recycle": 3}).get_cli_kwargs()
    assert any("n_recycle" in r.message and "unvalidated" in r.message for r in caplog.records)

    # Purely typed settings forward silently (no warning noise on the validated path).
    caplog.clear()
    with caplog.at_level(logging.WARNING):
        RFdiffusion3Config(sampler_tuning={"noise_scale": 1.003}).get_cli_kwargs()
    assert not caplog.records


# ── Config: CLI kwargs assembly ─────────────────────────────────────────────


def test_rfdiffusion3_config_get_cli_kwargs():
    """Typed sampler settings emit under inference_sampler.* dotted paths; top-level toggles stay flat.

    Finer sampler settings (noise schedule, motif noise) are typed under sampler_tuning and emit
    under the same inference_sampler.* paths; niche internals ride the sampler_tuning extras.
    """
    config = RFdiffusion3Config(
        sampler_kind="symmetry",
        cfg_scale=2.0,
        gamma_0=0.7,
        center_option="motif",
        use_classifier_free_guidance=True,
        cfg_t_max=0.8,
        dump_trajectories=True,
        align_trajectory_structures=True,
        prevalidate_inputs=True,
    )
    kwargs = config.get_cli_kwargs()

    # Typed sampler settings use dotted Hydra paths.
    expected_dotted = {
        "inference_sampler.cfg_scale": 2.0,
        "inference_sampler.gamma_0": 0.7,
        "inference_sampler.kind": "symmetry",
        "inference_sampler.center_option": "motif",
        "inference_sampler.use_classifier_free_guidance": True,
        "inference_sampler.cfg_t_max": 0.8,
    }
    for key, value in expected_dotted.items():
        assert kwargs[key] == value, f"{key} not emitted as dotted path"

    # Top-level toggles stay flat.
    assert kwargs["dump_trajectories"] is True
    assert kwargs["align_trajectory_structures"] is True
    assert kwargs["prevalidate_inputs"] is True

    # Typed sampler keys MUST NOT also appear flat — Hydra would silently ignore them.
    for flat in ("cfg_scale", "cfg_t_max", "gamma_0", "kind", "center_option", "use_classifier_free_guidance"):
        assert flat not in kwargs

    # Finer sampler settings go through sampler_tuning and emit under inference_sampler.*.
    tuned = RFdiffusion3Config(sampler_tuning={"noise_scale": 1.003}).get_cli_kwargs()
    assert tuned["inference_sampler.noise_scale"] == 1.003
    # Untyped-but-valid inference_sampler settings ride the sampler_tuning extras passthrough.
    assert "inference_sampler.cfg_t_max" not in RFdiffusion3Config().get_cli_kwargs()

    with pytest.raises(ValueError, match="greater than or equal to 0"):
        RFdiffusion3Config(cfg_t_max=-0.1)


def test_rfdiffusion3_headline_field_overrides_sampler_tuning_on_collision():
    """A headline top-level sampler field wins over the same key set in sampler_tuning extras."""
    config = RFdiffusion3Config(
        cfg_scale=2.0,
        cfg_t_max=0.8,
        sampler_tuning={"cfg_scale": 99.0, "cfg_t_max": 99.0},
    )
    kwargs = config.get_cli_kwargs()
    assert kwargs["inference_sampler.cfg_scale"] == 2.0
    assert kwargs["inference_sampler.cfg_t_max"] == 0.8


# ── DesignSpec: JSON spec emission ──────────────────────────────────────────


def test_rfdiffusion3_design_spec_typed_fields_propagate_to_json():
    """Every typed InputSpecification field lands in to_dict() under its upstream key."""
    pdb_content = "ATOM      1  N   ALA A   1       0.000   0.000   0.000\nEND\n"

    spec = RFdiffusion3DesignSpec(
        input_structure=pdb_content,
        contig="A1-100",
        symmetry="c3",
        select_buried="A1-50",
        select_partially_buried="A51-70",
        select_exposed="A71-100",
        select_hbond_donor={"A40": ["NE2"]},
        select_hbond_acceptor={"A45": ["OD1"]},
        redesign_motif_sidechains=True,
        plddt_enhanced=False,
        infer_ori_strategy="hotspots",
        ori_token=[1.0, 2.0, 3.0],
        is_non_loopy=True,
    )
    d = spec.to_dict()
    assert "input" not in d  # input_structure is materialized to a path by to_json_spec, not inlined in to_dict
    assert d["symmetry"] == {"id": "C3"}  # string normalized to SymmetryConfig dict
    assert d["select_buried"] == "A1-50"
    assert d["select_partially_buried"] == "A51-70"
    assert d["select_exposed"] == "A71-100"
    assert d["select_hbond_donor"] == {"A40": ["NE2"]}
    assert d["select_hbond_acceptor"] == {"A45": ["OD1"]}
    assert d["redesign_motif_sidechains"] is True
    assert d["plddt_enhanced"] is False
    assert d["infer_ori_strategy"] == "hotspots"
    assert d["ori_token"] == [1.0, 2.0, 3.0]
    assert d["is_non_loopy"] is True


def test_rfdiffusion3_design_spec_omits_unset_typed_fields():
    """None-valued typed fields must NOT leak into the JSON spec (preserve upstream defaults)."""
    d = RFdiffusion3DesignSpec(length="100").to_dict()
    for key in (
        "symmetry",
        "select_buried",
        "select_partially_buried",
        "select_exposed",
        "select_hbond_donor",
        "select_hbond_acceptor",
        "redesign_motif_sidechains",
        "plddt_enhanced",
        "infer_ori_strategy",
        "ori_token",
        "is_non_loopy",
    ):
        assert key not in d, f"{key} leaked into spec when None"


def test_rfdiffusion3_design_spec_ori_token_must_be_xyz():
    """ori_token is a 3-element [x, y, z] override — length 2 or 4 must fail."""
    RFdiffusion3DesignSpec(length="100", ori_token=[1.0, 2.0, 3.0])
    with pytest.raises(ValueError):
        RFdiffusion3DesignSpec(length="100", ori_token=[1.0, 2.0])
    with pytest.raises(ValueError):
        RFdiffusion3DesignSpec(length="100", ori_token=[1.0, 2.0, 3.0, 4.0])


def test_rfdiffusion3_design_spec_rejects_literal_nul_chain_break():
    """RFdiffusion3 chain breaks use /0, never a Python literal NUL byte."""
    with pytest.raises(ValueError, match="/0"):
        RFdiffusion3DesignSpec(input_structure=synthetic_cif(["A"]), contig="50,\0,A1-10")


def test_rfdiffusion3_design_spec_rejects_backslash_zero_chain_break():
    r"""RFdiffusion3 chain breaks use /0, not the text token "\\0"."""
    with pytest.raises(ValueError, match="/0"):
        RFdiffusion3DesignSpec(input_structure=synthetic_cif(["A"]), contig=r"50,\0,A1-10")


def test_rfdiffusion3_design_spec_symmetry_serializes_to_id_dict():
    """A group-id str wraps to {"id": "<UPPER>"} (the rfd3 SymmetryConfig); a dict passes through."""
    assert RFdiffusion3DesignSpec(length="100", symmetry="c3").to_dict()["symmetry"] == {"id": "C3"}
    assert RFdiffusion3DesignSpec(length="100", symmetry="D2").to_dict()["symmetry"] == {"id": "D2"}
    # dict passes through unchanged (advanced SymmetryConfig)
    assert RFdiffusion3DesignSpec(length="100", symmetry={"id": "C3"}).to_dict()["symmetry"] == {"id": "C3"}
    rich = {"id": "C5", "extra": 1}
    assert RFdiffusion3DesignSpec(length="100", symmetry=rich).to_dict()["symmetry"] == rich


# ── Cache-key invariants ────────────────────────────────────────────────────


def test_rfdiffusion3_config_cache_key_invariants():
    """Path / debug-output fields are excluded; sampler settings are included (change outputs)."""
    base = RFdiffusion3Config().cache_key()

    # Excluded — purely IO / debug settings
    assert (
        RFdiffusion3Config(
            input_dir="in",
            output_dir="out",
            dump_trajectories=True,
            align_trajectory_structures=True,
            prevalidate_inputs=True,
        ).cache_key()
        == base
    )

    # Included — num_timesteps changes the model output
    assert RFdiffusion3Config(num_timesteps=50).cache_key() != base


# ── JSON spec generation ────────────────────────────────────────────────────


def test_rfdiffusion3_json_spec_generation(tmp_path, monkeypatch):
    """Multiple design specs produce keyed JSON with correct fields."""
    target = tmp_path / "target.pdb"
    target.write_text("ATOM      1  N   ALA A   1       0.000   0.000   0.000\n", encoding="utf-8")
    monkeypatch.chdir(tmp_path)

    inputs = RFdiffusion3Input(
        design_specs=[
            RFdiffusion3DesignSpec(length="100"),
            RFdiffusion3DesignSpec(input_structure="target.pdb", contig="50-80"),
        ]
    )

    spec = json.loads(inputs.to_json_spec(input_dir=tmp_path))

    assert "spec-0" in spec
    assert "spec-1" in spec
    assert spec["spec-0"]["length"] == "100"
    assert spec["spec-1"]["contig"] == "50-80"
    # input_structure is written to a real file under input_dir; "input" is that path (rfd3 needs a path).
    input_path = Path(spec["spec-1"]["input"])
    assert input_path.is_file() and input_path.suffix == ".pdb"
    assert input_path.read_text() == target.read_text()
    assert "\n" not in spec["spec-1"]["input"]  # a path, never inline multi-line content


def test_rfdiffusion3_input_structure_accepts_structure_object(tmp_path):
    """A Structure object is materialized to a file; "input" is that path (rfd3 needs a path, not content)."""
    structure = Structure(structure=synthetic_cif(["A"]))
    inputs = RFdiffusion3Input(design_specs=[RFdiffusion3DesignSpec(input_structure=structure, contig="A1-1/0,40")])
    spec = json.loads(inputs.to_json_spec(input_dir=tmp_path))
    input_path = Path(spec["spec-0"]["input"])
    assert input_path.is_file() and input_path.suffix == ".cif"  # synthetic_cif → cif format
    assert input_path.read_text() == structure.structure
    assert spec["spec-0"]["input"] != structure.structure  # a path, not inline content


def test_rfdiffusion3_raw_json_resolves_relative_input_paths(tmp_path, monkeypatch):
    target = tmp_path / "target.cif"
    target.write_text("data_target\n", encoding="utf-8")
    monkeypatch.chdir(tmp_path)

    inputs = RFdiffusion3Input(raw_json=json.dumps({"spec-0": {"input": "target.cif", "contig": "50-80"}}))

    spec = json.loads(inputs.to_json_spec())

    assert spec["spec-0"]["input"] == str(target)


# ── Input staging: atoms without coordinates ────────────────────────────────


def test_rfdiffusion3_input_structure_drops_atoms_without_coordinates(tmp_path, caplog):
    """The cropped PD-L1 target is staged without its 15 nan atoms; every resolved row is kept verbatim.

    rfd3 has no inference-time representation for an unresolved input atom, so a nan
    coordinate reaches the denoiser ("Tensor contains NaNs!"); upstream expects the atom absent.
    """
    original = _PDL1_CROPPED_CIF.read_text()
    inputs = RFdiffusion3Input(
        design_specs=[
            RFdiffusion3DesignSpec(
                input_structure=Structure(structure=original), contig="A17-131,/0,70-80", select_hotspots="A56"
            )
        ]
    )

    with caplog.at_level(logging.WARNING):
        spec = json.loads(inputs.to_json_spec(input_dir=tmp_path))

    staged = Path(spec["spec-0"]["input"]).read_text()
    before, after = _atom_site_rows(original), _atom_site_rows(staged)
    assert len(before) == 924
    assert after == [row for row in before if row[3] != "nan"]
    assert len(after) == 909
    assert (
        f"removing 15 input atoms without coordinates, which rfd3 cannot condition on (it reads every input atom as fixed context): {_PDL1_UNRESOLVED}"
        in caplog.text
    )
    assert "spec-0" in caplog.text


@pytest.mark.parametrize("missing", ["?", ".", "nan"])
def test_rfdiffusion3_input_structure_drops_cif_atoms_with_null_coordinates(tmp_path, missing):
    """The mmCIF null markers ``?`` and ``.`` count as no coordinate, like ``nan``."""
    cif = synthetic_cif(["A"]).replace("1.300 2.500 0.000", f"{missing} {missing} {missing}")
    inputs = RFdiffusion3Input(design_specs=[RFdiffusion3DesignSpec(input_structure=cif, contig="A1-1/0,40")])

    spec = json.loads(inputs.to_json_spec(input_dir=tmp_path))

    assert [row[2] for row in _atom_site_rows(Path(spec["spec-0"]["input"]).read_text())] == ["N", "CA", "C"]


def test_rfdiffusion3_input_structure_drops_pdb_atoms_without_coordinates(tmp_path, caplog):
    """A PDB atom with nan coordinates is removed with its ANISOU record; every other line is kept."""
    lines = single_chain_pdb(2).splitlines(keepends=True)
    atom_lines = [i for i, line in enumerate(lines) if line.startswith("ATOM")]
    unresolved = atom_lines[5]  # residue 2 CA
    lines[unresolved] = lines[unresolved][:30] + f"{'nan':>8}{'nan':>8}{'nan':>8}" + lines[unresolved][54:]
    anisou = "ANISOU" + lines[unresolved][6:28] + "  100    100    100      0      0      0       C\n"
    lines.insert(unresolved + 1, anisou)
    pdb = "".join(lines)
    inputs = RFdiffusion3Input(design_specs=[RFdiffusion3DesignSpec(input_structure=pdb, contig="A1-2/0,40")])

    with caplog.at_level(logging.WARNING):
        spec = json.loads(inputs.to_json_spec(input_dir=tmp_path))

    expected = "".join(line for i, line in enumerate(lines) if i not in (unresolved, unresolved + 1))
    assert Path(spec["spec-0"]["input"]).read_text() == expected
    assert "removing 1 input atoms without coordinates" in caplog.text
    assert "A2 GLY CA" in caplog.text


def test_rfdiffusion3_input_structure_rejects_structure_with_no_coordinates(tmp_path):
    """Dropping every atom would leave rfd3 nothing to condition on, so staging refuses."""
    cif = synthetic_cif(["A"])
    for coords in ("0.000 0.000 0.000", "1.500 0.000 0.000", "2.000 1.500 0.000", "1.300 2.500 0.000"):
        cif = cif.replace(coords, "nan nan nan")
    inputs = RFdiffusion3Input(design_specs=[RFdiffusion3DesignSpec(input_structure=cif, contig="A1-1/0,40")])

    with pytest.raises(ValueError, match="spec-0: no atom in the input structure has coordinates"):
        inputs.to_json_spec(input_dir=tmp_path)


def test_rfdiffusion3_raw_json_stages_file_with_unresolved_atoms_as_a_copy(tmp_path, caplog):
    """A raw_json input file with nan atoms is staged as a cleaned copy; the caller's file is untouched."""
    original = _PDL1_CROPPED_CIF.read_text()
    target = tmp_path / "target.cif"
    target.write_text(original)
    staging = tmp_path / "staging"
    inputs = RFdiffusion3Input(raw_json=json.dumps({"binder": {"input": str(target), "contig": "A17-131,/0,70-80"}}))

    with caplog.at_level(logging.WARNING):
        spec = json.loads(inputs.to_json_spec(input_dir=staging))

    staged = Path(spec["binder"]["input"])
    assert staged == staging / "raw-0_input.cif"
    assert len(_atom_site_rows(staged.read_text())) == 909
    assert target.read_text() == original
    assert "binder: removing 15 input atoms" in caplog.text


@pytest.mark.uses_env
def test_rfdiffusion3_staged_input_loads_without_nan_in_rfd3(tmp_path):
    """rfd3's own inference loader reads the staged PD-L1 target with no NaN coordinates.

    The check also loads the original as a control, which must still carry NaN atoms.
    """
    from proto_tools.utils import run_in_env

    inputs = RFdiffusion3Input(
        design_specs=[
            RFdiffusion3DesignSpec(
                input_structure=Structure(structure=_PDL1_CROPPED_CIF.read_text()), contig="A17-131,/0,70-80"
            )
        ]
    )
    staged = json.loads(inputs.to_json_spec(input_dir=tmp_path))["spec-0"]["input"]

    check = Path(__file__).resolve().parent / "_rfdiffusion3_unresolved_atoms_env_check.py"
    output = run_in_env("rfdiffusion3", script=str(check), args=[str(_PDL1_CROPPED_CIF), staged], timeout=900)

    assert "CONTROL original keeps 15 NaN-coordinate atoms" in output, output
    assert "PASS staged input has 909 atoms" in output, output


def test_rfdiffusion3_output_chain_ids_canonicalized(monkeypatch):
    """Symmetric outputs carry transformation-suffixed chain IDs; normalize to positional.

    rfd3 suffixes chain IDs with the transformation index for multi-transformation
    (symmetric) designs (``A1, A2, A3`` for a C3 trimer); the wrapper remaps these
    to positional labels by emission order.
    """
    from proto_tools.tools.structure_design.rfdiffusion3 import rfdiffusion3_sample as mod

    def fake(tool_id, input_data, **kw):
        return {
            "designs": [
                {
                    "structure_content": synthetic_cif(["A1", "A2", "A3"]),
                    "spec_key": "spec-0",
                    "design_index": 0,
                    "metadata": {},
                }
            ]
        }

    monkeypatch.setattr(mod.ToolInstance, "dispatch", fake)
    output = run_rfdiffusion3(
        RFdiffusion3Input(design_specs=[RFdiffusion3DesignSpec(length="40")]), RFdiffusion3Config()
    )

    design = output.designed_structures[0].structures[0]
    assert design.structure.get_chain_ids() == ["A", "B", "C"]
    # complex is the primary downstream interface — it must carry the canonicalized IDs too.
    assert [c.id for c in design.complex.chains] == ["A", "B", "C"]


def test_rfdiffusion3_standalone_failure_reports_full_subprocess_output(monkeypatch, tmp_path):
    """Subprocess failures should preserve the full captured error, not only a tail."""
    standalone_dir = Path(__file__).resolve().parents[2] / "proto_tools/tools/structure_design/rfdiffusion3/standalone"
    monkeypatch.syspath_prepend(str(standalone_dir))
    spec = util.spec_from_file_location("rfdiffusion3_standalone_inference", standalone_dir / "inference.py")
    mod = util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(mod)

    model = mod.RFdiffusion3Model()
    model._loaded = True
    model.rfd3_executable = "rfd3"
    stderr = "\n".join(f"stderr line {i}" for i in range(20))
    stdout = "\n".join(f"stdout line {i}" for i in range(20))

    def fake_run(*args, **kwargs):
        assert args[0][:2] == ["rfd3", "design"]
        pythonpath_entries = kwargs["env"]["PYTHONPATH"].split(":")
        precision_site = Path(pythonpath_entries[0])
        assert precision_site.name == "rfd3_precision_site"
        assert (precision_site / "sitecustomize.py").is_file()
        assert pythonpath_entries.count(str(precision_site)) == 1
        raise subprocess.CalledProcessError(
            returncode=2,
            cmd=args[0],
            stderr=stderr,
            output=stdout,
        )

    monkeypatch.setattr(mod.subprocess, "run", fake_run)

    with pytest.raises(RuntimeError) as excinfo:
        model(
            input_json_path=str(tmp_path / "input.json"),
            output_dir=str(tmp_path / "out"),
            device="cpu",
        )

    message = str(excinfo.value)
    assert "stderr line 0" in message
    assert "stderr line 19" in message
    assert "stdout line 0" in message
    assert "stdout line 19" in message


@pytest.mark.uses_gpu(kind="cuda")
def test_rfdiffusion3_precision_site_runs_alignment_under_bf16_autocast():
    """The real sitecustomize, in the rfdiffusion3 env, lets Foundry's rigid alignment run under bf16 autocast.

    rfd3's ``bf16-mixed`` inference hands the alignment float32 coordinates inside a bfloat16 autocast
    region, where the covariance einsum runs in bfloat16 and CUDA's SVD has no bfloat16 kernel. The
    in-env checks confirm the unpatched alignment fails there, that an unaudited Foundry release is
    left alone, and that the patched one returns the correct alignment with autocast restored.
    """
    from proto_tools.utils import run_in_env

    checks = Path(__file__).resolve().parent / "_rfd3_precision_site_env_checks.py"
    site = (
        Path(__file__).resolve().parents[2]
        / "proto_tools/tools/structure_design/rfdiffusion3/standalone/rfd3_precision_site/sitecustomize.py"
    )
    output = run_in_env("rfdiffusion3", script=str(checks), args=[str(site)], device="cuda", timeout=1800)
    assert output.strip().splitlines()[-1] == "ok", output


@pytest.mark.uses_env
@pytest.mark.slow
@pytest.mark.uses_gpu
def test_rfdiffusion3_two_timestep_boundary_executes():
    """The intentional minimum accepted schedule completes one real denoising transition."""
    output = run_rfdiffusion3(
        RFdiffusion3Input(design_specs=[RFdiffusion3DesignSpec(length="40")]),
        RFdiffusion3Config(n_batches=1, diffusion_batch_size=1, num_timesteps=2, seed=42),
    )

    assert len(output.designed_structures) == 1
    assert len(output[0].structures) == 1
    assert len(output[0][0].complex.chains[0].sequence) == 40


@pytest.mark.uses_env
@pytest.mark.slow
@pytest.mark.uses_gpu
def test_rfdiffusion3_motif_realignment_executes():
    """The version-scoped precision path supports a real motif-realignment sampling run."""
    output = run_rfdiffusion3(
        RFdiffusion3Input(
            design_specs=[
                RFdiffusion3DesignSpec(
                    input_structure=synthetic_cif(["A"]),
                    contig="A1-1/0,20",
                    select_fixed_atoms="A1",
                )
            ]
        ),
        RFdiffusion3Config(
            n_batches=1,
            diffusion_batch_size=1,
            num_timesteps=2,
            center_option="motif",
            sampler_tuning={"allow_realignment": True},
            seed=42,
        ),
    )

    assert len(output.designed_structures) == 1
    assert len(output[0].structures) == 1
    assert output[0][0].structure.get_chain_ids()


# ---------------------------------------------------------------------------
# Integration tests
# ---------------------------------------------------------------------------


@pytest.mark.uses_gpu
def test_rfdiffusion3_unconditional_design():
    """Basic unconditional design produces a valid 2-chain structure (C2 symmetry)."""
    # C2 symmetry yields 2 chains, exercising the per-chain list[str] output shape.
    # sampler_kind="symmetry" is required upstream when the spec sets a symmetry group.
    inputs = RFdiffusion3Input(design_specs=[RFdiffusion3DesignSpec(length="40", symmetry="c2")])
    config = RFdiffusion3Config(
        n_batches=1,
        diffusion_batch_size=1,
        num_timesteps=50,
        sampler_kind="symmetry",
    )

    output = run_rfdiffusion3(inputs, config)

    # One bundle per input spec (this test passes a single spec).
    assert len(output.designed_structures) == 1
    bundle = output[0]
    assert bundle.spec_key == "spec-0"
    assert len(bundle.structures) > 0
    first_design = bundle[0]
    assert first_design.structure is not None
    # C2 symmetry → 2 designed chains of 40 residues each.
    assert len(first_design.complex.chains) == 2
    assert all(len(c.sequence) == 40 for c in first_design.complex.chains)


# ── Benchmark ─────────────────────────────────────────────────────────────────


@pytest.mark.benchmark("rfdiffusion3-design")
@pytest.mark.slow
@pytest.mark.uses_gpu
def test_rfdiffusion3_design_benchmark(request: pytest.FixtureRequest) -> None:
    """Benchmark rfdiffusion3-design: 8 unconditional 128-aa designs in one diffusion batch, 200 timesteps (cold + warm)."""
    inputs = RFdiffusion3Input(design_specs=[RFdiffusion3DesignSpec(length="128")])
    config = RFdiffusion3Config(
        n_batches=1,
        diffusion_batch_size=8,
        num_timesteps=200,
    )

    result = benchmark_twice(request, "rfdiffusion3", lambda: run_rfdiffusion3(inputs, config))
    validate_output(result)

    assert result.tool_id == "rfdiffusion3-design"
    assert len(result.designed_structures) == 1
    bundle = result[0]
    assert len(bundle.structures) == 8
    for design in bundle.structures:
        assert design.structure is not None
        assert len(design.complex.chains) == 1
        assert len(design.complex.chains[0].sequence) == 128
