"""Tests for AutoDock Vina rigid-receptor molecular docking."""

import csv
import json
import logging
import math
from pathlib import Path
from typing import Any
from unittest.mock import patch

import pytest
from pydantic import ValidationError
from rdkit import Chem
from rdkit.Chem import AllChem, rdMolAlign

from proto_tools.tools import ToolRegistry
from proto_tools.tools.molecular_docking.vina import (
    VinaDockingConfig,
    VinaDockingInput,
    VinaDockingOutput,
    VinaDockingPose,
    VinaDockingPoseMetrics,
    VinaLigandResult,
    VinaReferenceLigandBox,
    VinaSearchBox,
    run_vina_docking,
)
from proto_tools.tools.molecular_docking.vina.standalone import run as standalone
from proto_tools.utils import ToolInstance
from tests.conftest import benchmark_twice
from tests.tool_infra_tests._metric_helpers import assert_metrics_in_spec
from tests.tool_infra_tests.test_export_functionality import validate_output

_TOOLKIT_DIR = Path(__file__).resolve().parents[2] / "proto_tools" / "tools" / "molecular_docking" / "vina"
_RECEPTOR_PATH = _TOOLKIT_DIR / "example_receptor_1iep.pdb"
_REFERENCE_LIGAND_PATH = _TOOLKIT_DIR / "example_reference_imatinib.pdb"
_IMATINIB_SMILES = "Cc1ccc(NC(=O)c2ccc(CN3CC[NH+](C)CC3)cc2)cc1Nc1nccc(-c2cccnc2)n1"
_CANONICAL_BOX = VinaSearchBox(
    center=(15.190, 53.903, 16.917),
    size=(20.0, 20.0, 20.0),
)

_POSE_PDBQT = """MODEL 1
REMARK VINA RESULT:    -8.250      0.000      0.000
ATOM      1  C1  LIG     1      15.000  54.000  17.000  1.00  0.00     0.000 C
ENDMDL
"""
_POSE_SDF = """ligand
  proto-tools

  1  0  0  0  0  0  0  0  0  0999 V2000
   15.0000   54.0000   17.0000 C   0  0  0  0  0  0  0  0  0  0  0  0
M  END
$$$$
"""


def _example_input() -> VinaDockingInput:
    """Build the bundled c-Abl/imatinib input."""
    return VinaDockingInput(
        receptor=_RECEPTOR_PATH,  # type: ignore[arg-type]
        ligands=[_IMATINIB_SMILES],  # type: ignore[arg-type]
        search_box=_CANONICAL_BOX,
    )


def _fake_output(seed: int = 7) -> dict[str, Any]:
    """Return a valid one-pose standalone payload."""
    return {
        "results": [
            {
                "smiles": _IMATINIB_SMILES,
                "seed": seed,
                "poses": [
                    {
                        "rank": 1,
                        "affinity": -8.25,
                        "rmsd_lower_bound": 0.0,
                        "rmsd_upper_bound": 0.0,
                        "sdf": _POSE_SDF,
                        "pdbqt": _POSE_PDBQT,
                    }
                ],
                "poses_sdf": _POSE_SDF,
                "poses_pdbqt": _POSE_PDBQT,
                "ligand_preparation": {
                    "optimization_method": "MMFF94",
                    "optimization_converged": True,
                    "optimization_status": 0,
                    "optimization_attempts": 2,
                    "optimization_iteration_limits": [200, 500],
                },
                "warnings": [],
            }
        ],
        "seed": seed,
        "vina_version": "1.2.7",
        "meeko_version": "0.7.1",
        "rdkit_version": "2025.09.6",
        "grid_point_count": 166375,
        "receptor_preparation": {
            "ignored_residue_ids": [],
            "template_assignments": [
                {
                    "residue_id": "A:246",
                    "input_residue_name": "HIS",
                    "assigned_template": "HIE",
                }
            ],
        },
        "warnings": [],
    }


def _crystallographic_heavy_atom_rmsd(pose_sdf: str) -> float:
    """Calculate symmetry-aware pose RMSD in the receptor frame without superposition."""
    template = Chem.MolFromSmiles(_IMATINIB_SMILES)
    reference_raw = Chem.MolFromPDBFile(
        str(_REFERENCE_LIGAND_PATH),
        sanitize=False,
        removeHs=True,
        proximityBonding=False,
    )
    pose = Chem.MolFromMolBlock(pose_sdf, removeHs=True)
    assert template is not None
    assert reference_raw is not None
    assert pose is not None

    reference = AllChem.AssignBondOrdersFromTemplate(template, reference_raw)
    Chem.SanitizeMol(reference)
    return float(
        rdMolAlign.CalcRMS(
            pose,
            reference,
            maxMatches=1_000_000,
            symmetrizeConjugatedTerminalGroups=True,
        )
    )


# Validation and registry


def test_vina_tool_is_registered_with_expected_contract() -> None:
    """The registry exposes Vina as a cacheable stochastic CPU tool."""
    spec = ToolRegistry.get("vina-docking")

    assert spec.key == "vina-docking"
    assert spec.category == "molecular_docking"
    assert spec.input_model is VinaDockingInput
    assert spec.config_model is VinaDockingConfig
    assert spec.output_model is VinaDockingOutput
    assert spec.metrics_model is VinaDockingPoseMetrics
    assert spec.uses_gpu is False
    assert spec.cacheable is True
    assert spec.stochastic is True
    assert isinstance(ToolRegistry.get_example_input("vina-docking"), VinaDockingInput)
    assert ToolRegistry.get_links("vina-docking") == {
        "github": "https://github.com/ccsb-scripps/AutoDock-Vina",
        "website": "https://vina.scripps.edu",
        "paper": "https://doi.org/10.1021/acs.jcim.1c00203",
        "organizations": ["Scripps Research", "Forli Lab"],
    }
    assert VinaDockingPoseMetrics.metric_spec["rmsd_lower_bound"]["better_values_are"] == "context-dependent"
    assert VinaDockingPoseMetrics.metric_spec["rmsd_upper_bound"]["better_values_are"] == "context-dependent"


def test_vina_input_accepts_bare_smiles() -> None:
    """A bare SMILES ligand is normalized to a single Fragment."""
    inputs = _example_input()

    assert len(inputs.ligands) == 1
    assert inputs.ligands[0].smiles is not None
    assert inputs.ligands[0].heavy_atom_count == 37
    assert inputs.search_box == _CANONICAL_BOX


@pytest.mark.parametrize("ligand", ["not-a-smiles", "CC.C"])
def test_vina_input_rejects_invalid_or_multicomponent_smiles(ligand: str) -> None:
    """Ligands must be one parseable molecular graph."""
    with pytest.raises(ValidationError):
        VinaDockingInput(
            receptor=_RECEPTOR_PATH,  # type: ignore[arg-type]
            ligands=[ligand],  # type: ignore[arg-type]
            search_box=_CANONICAL_BOX,
        )


@pytest.mark.parametrize(
    "kwargs",
    [
        {"center": (math.inf, 0.0, 0.0), "size": (20.0, 20.0, 20.0)},
        {"center": (0.0, 0.0, 0.0), "size": (20.0, 0.0, 20.0)},
        {"center": (0.0, 0.0, 0.0), "size": (20.0, math.nan, 20.0)},
        {"center": (0.0, 0.0, 0.0), "size": (20.0, 100.1, 20.0)},
    ],
)
def test_vina_search_box_rejects_nonfinite_or_nonpositive_values(kwargs: dict[str, Any]) -> None:
    """Every search-box coordinate must be finite and every dimension positive."""
    with pytest.raises(ValidationError):
        VinaSearchBox(**kwargs)


def test_reference_ligand_box_resolves_bundled_imatinib_coordinates() -> None:
    """Reference-ligand bounds produce the expected center and padded dimensions."""
    search_box = VinaReferenceLigandBox(
        reference_ligand=_REFERENCE_LIGAND_PATH,  # type: ignore[arg-type]
        padding=4.0,
    ).resolve()

    assert search_box.center == pytest.approx((15.190, 53.9025, 16.917))
    assert search_box.size == pytest.approx((16.664, 24.739, 21.526))


@pytest.mark.parametrize(
    "kwargs",
    [
        {"exhaustiveness": 0},  # below the minimum
        {"num_poses": 2**31},  # above Vina's signed 32-bit ceiling
        {"min_rmsd": math.nan},  # non-finite
        {"grid_spacing": 0.099},  # finer than the supported grid
    ],
)
def test_vina_config_rejects_out_of_range_values(kwargs: dict[str, Any]) -> None:
    """Search controls reject values outside Vina's supported ranges."""
    with pytest.raises(ValidationError):
        VinaDockingConfig(**kwargs)


def test_vina_rejects_a_grid_allocation_above_the_safety_limit(monkeypatch: pytest.MonkeyPatch) -> None:
    """A valid box and spacing combination cannot trigger an excessive native allocation."""

    def unexpected_dispatch(*args: Any, **kwargs: Any) -> dict[str, Any]:
        raise AssertionError("dispatch must not run for an oversized grid")

    monkeypatch.setattr(ToolInstance, "dispatch", unexpected_dispatch)
    inputs = VinaDockingInput(
        receptor=_RECEPTOR_PATH,  # type: ignore[arg-type]
        ligands=[_IMATINIB_SMILES],  # type: ignore[arg-type]
        search_box=VinaSearchBox(center=(0.0, 0.0, 0.0), size=(100.0, 100.0, 100.0)),
    )

    with pytest.raises(ValueError, match="grid points"):
        run_vina_docking(inputs, VinaDockingConfig.minimal(grid_spacing=0.1, seed=7))


# Wrapper and export behavior


def test_vina_returns_one_result_per_ligand_in_input_order(monkeypatch: pytest.MonkeyPatch) -> None:
    """Each ligand gets its own result, aligned to input order rather than merged."""
    aspirin = "CC(=O)Oc1ccccc1C(=O)O"

    def fake_dispatch(
        cls: type[ToolInstance],
        toolkit: str,
        input_dict: dict[str, Any],
        **kwargs: Any,
    ) -> dict[str, Any]:
        payload = _fake_output()
        # One element per dispatched SMILES, echoing it back so a mis-zip is visible.
        payload["results"] = [{**payload["results"][0], "smiles": smiles} for smiles in input_dict["ligand_smiles"]]
        return payload

    monkeypatch.setattr(ToolInstance, "dispatch", classmethod(fake_dispatch))
    output = run_vina_docking(
        VinaDockingInput(
            receptor=_RECEPTOR_PATH,  # type: ignore[arg-type]
            ligands=[_IMATINIB_SMILES, aspirin],  # type: ignore[arg-type]
            search_box=_CANONICAL_BOX,
        ),
        VinaDockingConfig(seed=7),
    )

    assert [result.smiles for result in output.results] == [_IMATINIB_SMILES, aspirin]
    assert output.metadata["num_ligands"] == 2
    assert len(output) == 2
    assert output[1].smiles == aspirin


def test_vina_wrapper_dispatches_normalized_payload(monkeypatch: pytest.MonkeyPatch) -> None:
    """The public wrapper serializes receptor, ligand, box, and all search controls."""
    captured: dict[str, Any] = {}

    def fake_dispatch(
        cls: type[ToolInstance],
        toolkit: str,
        input_dict: dict[str, Any],
        **kwargs: Any,
    ) -> dict[str, Any]:
        captured["toolkit"] = toolkit
        captured["input"] = input_dict
        captured["kwargs"] = kwargs
        return _fake_output(seed=input_dict["config"]["seed"])

    monkeypatch.setattr(ToolInstance, "dispatch", classmethod(fake_dispatch))
    inputs = _example_input()
    config = VinaDockingConfig(
        scoring_function="vinardo",
        exhaustiveness=3,
        num_poses=2,
        energy_range=5.0,
        min_rmsd=1.5,
        max_evaluations=500,
        cpu=2,
        grid_spacing=0.5,
        allow_bad_residues=True,
        seed=17,
        verbose=2,
    )

    output = run_vina_docking(inputs, config)
    payload = captured["input"]

    assert captured["toolkit"] == "vina"
    assert "\nATOM" in payload["receptor_pdb"]
    assert payload["receptor_pdb"].endswith("END\n")
    assert payload["ligand_smiles"] == [ligand.smiles for ligand in inputs.ligands]
    assert payload["search_box"] == {
        "mode": "coordinates",
        "center": (15.190, 53.903, 16.917),
        "size": (20.0, 20.0, 20.0),
    }
    assert payload["config"] == {
        "scoring_function": "vinardo",
        "exhaustiveness": 3,
        "num_poses": 2,
        "energy_range": 5.0,
        "min_rmsd": 1.5,
        "max_evaluations": 500,
        "cpu": 2,
        "grid_spacing": 0.5,
        "allow_bad_residues": True,
        "seed": 17,
        "verbose": 2,
    }
    sent = captured["kwargs"]["config"]
    assert sent.backend == "reference"
    assert sent.model_dump(exclude={"backend"}) == config.model_dump(exclude={"backend"})
    assert output.seed == 17
    assert output.scoring_function == "vinardo"
    assert output.metadata["vina_version"] == "1.2.7"
    assert output.metadata["meeko_version"] == "0.7.1"
    assert output.metadata["rdkit_version"] == "2025.09.6"
    assert output.metadata["requested_num_poses"] == 2
    assert len(output.results[0].poses) == 1
    assert output.metadata["energy_range"] == 5.0
    assert output.metadata["min_rmsd"] == 1.5
    assert output.metadata["max_evaluations"] == 500
    assert output.metadata["cpu"] == 2
    assert output.metadata["grid_spacing"] == 0.5
    assert output.metadata["allow_bad_residues"] is True
    assert output.metadata["ignored_receptor_residues"] == []
    assert output.metadata["receptor_template_assignments"] == [
        {
            "residue_id": "A:246",
            "input_residue_name": "HIS",
            "assigned_template": "HIE",
        }
    ]
    assert output.results[0].optimization_method == "MMFF94"
    assert output.results[0].optimization_converged is True
    assert output.results[0].optimization_attempts == 2
    assert output.results[0].optimization_iteration_limits == [200, 500]
    assert output.results[0].poses[0].metrics.affinity == -8.25


def test_vina_wrapper_concretizes_an_omitted_zero_seed(monkeypatch: pytest.MonkeyPatch) -> None:
    """An omitted seed is converted to Vina's positive signed 32-bit range."""
    dispatched_seed: int | None = None

    def fake_dispatch(
        cls: type[ToolInstance],
        toolkit: str,
        input_dict: dict[str, Any],
        **kwargs: Any,
    ) -> dict[str, Any]:
        nonlocal dispatched_seed
        dispatched_seed = input_dict["config"]["seed"]
        return _fake_output(seed=dispatched_seed)

    monkeypatch.setattr(ToolInstance, "dispatch", classmethod(fake_dispatch))
    monkeypatch.setattr(VinaDockingConfig, "get_random_int", staticmethod(lambda: 0))

    output = run_vina_docking(_example_input(), VinaDockingConfig.minimal())

    assert dispatched_seed == 1
    assert output.seed == 1


@pytest.mark.parametrize(
    ("config_seed", "vina_seed"),
    [
        (1, 1),  # in range: unchanged
        (17, 17),
        (2**31 - 1, 2**31 - 1),
        (0, 2**31 - 1),  # below Vina's range: folded in
        (2**31, 1),  # above Vina's range: folded in
        (2**32 - 1, 1),
    ],
)
def test_vina_wrapper_folds_a_base_config_seed_into_vinas_range(
    monkeypatch: pytest.MonkeyPatch, config_seed: int, vina_seed: int
) -> None:
    """Any seed BaseConfig accepts reaches Vina in [1, 2**31), and in-range seeds pass through unchanged."""
    dispatched_seed: int | None = None

    def fake_dispatch(
        cls: type[ToolInstance],
        toolkit: str,
        input_dict: dict[str, Any],
        **kwargs: Any,
    ) -> dict[str, Any]:
        nonlocal dispatched_seed
        dispatched_seed = input_dict["config"]["seed"]
        return _fake_output(seed=dispatched_seed)

    monkeypatch.setattr(ToolInstance, "dispatch", classmethod(fake_dispatch))

    output = run_vina_docking(_example_input(), VinaDockingConfig.minimal(seed=config_seed))

    assert dispatched_seed == vina_seed
    assert output.seed == vina_seed


def test_vina_config_keeps_the_base_seed_bounds() -> None:
    """The seed field accepts BaseConfig's full range and still rejects values outside it."""
    assert VinaDockingConfig(seed=2**32 - 1).seed == 2**32 - 1
    for seed in (-1, 2**32):
        with pytest.raises(ValidationError):
            VinaDockingConfig(seed=seed)


def test_vina_output_exports_all_supported_formats(tmp_path: Path) -> None:
    """SDF, PDBQT, CSV, and JSON exports preserve poses and provenance."""
    output = VinaDockingOutput(
        results=[
            VinaLigandResult(
                smiles=_IMATINIB_SMILES,
                seed=7,
                poses=[
                    VinaDockingPose(
                        rank=1,
                        metrics=VinaDockingPoseMetrics(
                            affinity=-8.25,
                            rmsd_lower_bound=0.0,
                            rmsd_upper_bound=0.0,
                        ),
                        sdf=_POSE_SDF,
                        pdbqt=_POSE_PDBQT,
                    )
                ],
                poses_sdf=_POSE_SDF,
                poses_pdbqt=_POSE_PDBQT,
            )
        ],
        seed=7,
        search_box=_CANONICAL_BOX,
        scoring_function="vina",
    )

    for file_format in output.output_format_options:
        output.export("docking", tmp_path, file_format=file_format)

    assert (tmp_path / "docking.sdf").read_text().rstrip() == _POSE_SDF.rstrip()
    assert (tmp_path / "docking.pdbqt").read_text().rstrip() == _POSE_PDBQT.rstrip()

    with (tmp_path / "docking.csv").open() as handle:
        rows = list(csv.DictReader(handle))
    assert rows == [
        {
            "ligand_index": "0",
            "smiles": _IMATINIB_SMILES,
            "rank": "1",
            "affinity": "-8.25",
            "rmsd_lower_bound": "0.0",
            "rmsd_upper_bound": "0.0",
            "seed": "7",
            "scoring_function": "vina",
            "center_x": "15.19",
            "center_y": "53.903",
            "center_z": "16.917",
            "size_x": "20.0",
            "size_y": "20.0",
            "size_z": "20.0",
        }
    ]
    exported_json = json.loads((tmp_path / "docking.json").read_text())
    assert exported_json["seed"] == 7
    assert exported_json["results"][0]["poses"][0]["metrics"]["affinity"] == -8.25


def test_vina_rejects_a_receptor_with_non_polymer_residues(monkeypatch: pytest.MonkeyPatch) -> None:
    """Waters and co-crystallized ligands are named up front instead of failing inside Meeko."""
    from proto_tools.tools.molecular_docking.vina import vina_docking as module

    monkeypatch.setattr(module, "_non_polymer_residues", lambda receptor: ["A:HOH301", "A:STI1", "A:CL2"])

    with pytest.raises(ValueError, match=r"3 non-polymer residues") as excinfo:
        run_vina_docking(_example_input(), VinaDockingConfig(seed=7))
    message = str(excinfo.value)
    assert "A:HOH301" in message and "allow_bad_residues=True" in message

    # The escape hatch skips the pre-flight entirely and lets Meeko decide.
    captured: dict[str, Any] = {}

    def fake_dispatch(cls, toolkit, input_dict, **kwargs):  # type: ignore[no-untyped-def]
        captured["dispatched"] = True
        return _fake_output()

    monkeypatch.setattr(ToolInstance, "dispatch", classmethod(fake_dispatch))
    run_vina_docking(_example_input(), VinaDockingConfig(seed=7, allow_bad_residues=True))
    assert captured["dispatched"]


def test_vina_non_polymer_scan_ignores_a_clean_receptor() -> None:
    """The bundled fixture is already stripped, so the pre-flight must not fire on it."""
    from proto_tools.tools.molecular_docking.vina.vina_docking import _non_polymer_residues

    assert _non_polymer_residues(_example_input().receptor) == []


# Search-box visualization helper


def test_visualize_search_box_draws_the_resolved_box(monkeypatch: pytest.MonkeyPatch) -> None:
    """The cage is drawn at the resolved coordinates, and only a reference box adds a ligand."""
    import py3Dmol

    from proto_tools.tools.molecular_docking.vina.helpers import visualize_search_box

    class _Recorder:
        def __init__(self) -> None:
            self.cylinders: list[dict[str, Any]] = []
            self.models: list[str] = []

        def addModel(self, data: str, fmt: str) -> None:
            self.models.append(fmt)

        def addCylinder(self, spec: dict[str, Any]) -> None:
            self.cylinders.append(spec)

        def bounds(self) -> tuple[list[float], list[float]]:
            """Min and max corner spanned by the drawn edges."""
            points = [c[end] for c in self.cylinders for end in ("start", "end")]
            return (
                [min(p[axis] for p in points) for axis in "xyz"],
                [max(p[axis] for p in points) for axis in "xyz"],
            )

        def __getattr__(self, _name: str) -> Any:
            return lambda *args, **kwargs: None

    recorders: list[_Recorder] = []

    def fake_view(**kwargs: Any) -> _Recorder:
        recorders.append(_Recorder())
        return recorders[-1]

    monkeypatch.setattr(py3Dmol, "view", fake_view)

    visualize_search_box(_example_input())
    explicit = recorders[-1]
    assert len(explicit.cylinders) == 12, "a box is drawn as its twelve edges"
    lo, hi = explicit.bounds()
    assert [round(v, 3) for v in lo] == [5.19, 43.903, 6.917]
    assert [round(v, 3) for v in hi] == [25.19, 63.903, 26.917]
    assert explicit.models == ["pdb"], "an explicit box has no reference ligand to draw"

    reference_input = VinaDockingInput(
        receptor=_RECEPTOR_PATH,  # type: ignore[arg-type]
        ligands=[_IMATINIB_SMILES],  # type: ignore[arg-type]
        search_box=VinaReferenceLigandBox(reference_ligand=_REFERENCE_LIGAND_PATH),  # type: ignore[arg-type]
    )
    visualize_search_box(reference_input)
    derived = recorders[-1]
    assert derived.models == ["pdb", "pdb"], "a reference box also draws the ligand that defined it"
    # The cage must span the resolved coordinates, not the unresolved reference-ligand form.
    resolved = reference_input.resolved_search_box()
    lo, hi = derived.bounds()
    assert [hi[axis] - lo[axis] for axis in range(3)] == pytest.approx(list(resolved.size))


def test_visualize_search_box_grid_count_matches_the_dispatch_check(caplog) -> None:
    """The pre-flight grid count reproduces the count the tool enforces at dispatch."""
    import py3Dmol

    from proto_tools.tools.molecular_docking.vina.helpers import visualize_search_box
    from proto_tools.tools.molecular_docking.vina.vina_docking import _validated_grid_point_count

    inputs = _example_input()
    config = VinaDockingConfig(grid_spacing=0.375)
    expected = _validated_grid_point_count(inputs.resolved_search_box(), config.grid_spacing)

    with patch.object(py3Dmol, "view"), caplog.at_level(logging.INFO):
        visualize_search_box(inputs, config)

    assert f"{expected:,} points" in caplog.text


# Standalone parsing


def test_split_pdbqt_models_retains_complete_model_blocks() -> None:
    """Multi-pose PDBQT is split without dropping MODEL or ENDMDL records."""
    second_pose = _POSE_PDBQT.replace("MODEL 1", "MODEL 2").replace("-8.250", "-7.500")

    models = standalone._split_pdbqt_models(_POSE_PDBQT + second_pose)

    assert len(models) == 2
    assert models[0].startswith("MODEL 1")
    assert models[0].endswith("ENDMDL\n")
    assert models[1].startswith("MODEL 2")


def test_split_sdf_records_restores_delimiters() -> None:
    """Combined SDF payloads yield one delimiter-terminated string per pose."""
    records = standalone._split_sdf_records(_POSE_SDF + _POSE_SDF.replace("ligand", "ligand-2", 1))

    assert len(records) == 2
    assert all(record.endswith("$$$$\n") for record in records)
    assert all(Chem.MolFromMolBlock(record, removeHs=False) is not None for record in records)


def test_pose_metrics_parses_vina_result_remark() -> None:
    """Affinity and RMSD bounds are parsed from a Vina MODEL remark."""
    assert standalone._pose_metrics(_POSE_PDBQT) == (-8.25, 0.0, 0.0)


def test_pose_metrics_rejects_missing_result_remark() -> None:
    """A pose without score metadata fails instead of returning incomplete metrics."""
    with pytest.raises(ValueError, match="REMARK VINA RESULT"):
        standalone._pose_metrics("MODEL 1\nENDMDL\n")


def test_standalone_grid_validation_rejects_excessive_allocations() -> None:
    """The worker independently guards the native Vina map allocation."""
    with pytest.raises(ValueError, match="grid points"):
        standalone._validated_grid_point_count(
            center=[0.0, 0.0, 0.0],
            size=[100.0, 100.0, 100.0],
            spacing=0.1,
        )


# Real managed execution


@pytest.mark.uses_env
def test_vina_redocks_imatinib_through_tool_instance() -> None:
    """Dock imatinib into the 1IEP c-Abl pocket through the managed worker."""
    output = run_vina_docking(
        _example_input(),
        VinaDockingConfig(
            exhaustiveness=4,
            num_poses=5,
            energy_range=5.0,
            cpu=1,
            seed=7,
        ),
    )

    validate_output(output)
    assert_metrics_in_spec(output)
    assert output.tool_id == "vina-docking"
    assert output.seed == 7
    assert output.search_box == _CANONICAL_BOX
    assert output.scoring_function == "vina"
    assert output.metadata["vina_version"] == "1.2.7"
    assert output.metadata["meeko_version"] == "0.7.1"
    assert output.metadata["rdkit_version"]
    assert output.metadata["ignored_receptor_residues"] == []
    assert output.metadata["receptor_template_assignments"] == [
        {
            "residue_id": residue_id,
            "input_residue_name": "HIS",
            "assigned_template": "HIE",
        }
        for residue_id in ("A:246", "A:295", "A:361", "A:375", "A:396", "A:490")
    ]
    assert output.results[0].optimization_method == "MMFF94"
    assert output.results[0].optimization_converged is True
    assert 1 <= len(output.results[0].poses) <= 5
    assert output.results[0].poses[0].rank == 1
    assert output.results[0].poses[0].metrics.affinity < -8.0
    assert output.results[0].poses[0].metrics.rmsd_lower_bound == 0.0
    assert min(_crystallographic_heavy_atom_rmsd(pose.sdf) for pose in output.results[0].poses) < 2.0
    assert output.results[0].poses[0].sdf.endswith("$$$$\n")
    assert output.results[0].poses[0].pdbqt.startswith("MODEL 1")


@pytest.mark.uses_env
def test_vina_supports_vinardo_with_a_reference_derived_box() -> None:
    """Vinardo docking resolves its search box from the bundled crystal ligand."""
    inputs = VinaDockingInput(
        receptor=_RECEPTOR_PATH,  # type: ignore[arg-type]
        ligands=[_IMATINIB_SMILES],  # type: ignore[arg-type]
        search_box=VinaReferenceLigandBox(
            reference_ligand=_REFERENCE_LIGAND_PATH,  # type: ignore[arg-type]
            padding=4.0,
        ),
    )

    output = run_vina_docking(
        inputs,
        VinaDockingConfig.minimal(scoring_function="vinardo", seed=19),
    )

    validate_output(output)
    assert_metrics_in_spec(output)
    assert output.scoring_function == "vinardo"
    assert output.search_box == inputs.search_box.resolve()
    assert output.seed == 19
    assert output.results[0].poses[0].metrics.affinity < -4.0
    assert output.metadata["scoring_function"] == "vinardo"
    assert output.metadata["requested_num_poses"] == 1
    assert len(output.results[0].poses) == 1


@pytest.mark.benchmark("vina-docking")
@pytest.mark.slow
def test_vina_docking_benchmark(request: pytest.FixtureRequest) -> None:
    """Benchmark vina-docking on drug-like imatinib in the 1IEP pocket (cold + warm)."""
    inputs = _example_input()
    config = VinaDockingConfig(
        exhaustiveness=4,
        num_poses=3,
        energy_range=5.0,
        cpu=1,
        seed=7,
    )

    output = benchmark_twice(request, "vina", lambda: run_vina_docking(inputs, config))

    validate_output(output)
    assert_metrics_in_spec(output)
    assert output.tool_id == "vina-docking"
    assert output.seed == 7
    assert 1 <= len(output.results[0].poses) <= 3
    assert output.results[0].poses[0].metrics.affinity < -8.0
    assert [pose.rank for pose in output.results[0].poses] == list(range(1, len(output.results[0].poses) + 1))
