"""AlphaFold3 Structure Prediction Pipeline.

Invokes ``python run_alphafold.py`` directly from the source clone of AlphaFold3
that setup.sh installs into the tool's micromamba venv.

MSAs are supplied by the caller via the input JSON (proto_tools delegates MSA
generation to the mmseqs2-homology-search tool), so we pass --norun_data_pipeline and
skip the sequence databases entirely.

Worker protocol implementation for ToolInstance integration.
"""

import json
import os
import sys
from typing import Any

import numpy as np

# Import from the published standalone_helpers
from standalone_helpers import (
    get_logger,
    get_subprocess_device_env,
    resolve_weights_dir,
)

logger = get_logger(__name__)


class AlphaFold3ExecutionError(Exception):
    """Raised when AlphaFold3 execution fails."""


AlphaFold3JSON = dict[str, Any]


def _venv_path() -> str:
    """Return the tool's venv directory, resolved from standard env vars."""
    venv_path = os.environ.get("VIRTUAL_ENV") or os.environ.get("TOOL_VENV_PATH") or os.environ.get("VENV_PATH")
    if not venv_path:
        raise FileNotFoundError(
            "alphafold3: cannot locate tool venv — VIRTUAL_ENV / TOOL_VENV_PATH / VENV_PATH not set"
        )
    return venv_path


def _resolve_repo_path() -> str:
    """Locate the AlphaFold3 source clone written by setup.sh.

    Returns:
        str: Absolute path to the local AlphaFold3 repository containing run_alphafold.py.

    Raises:
        FileNotFoundError: If setup.sh has not been run or the marker file is missing.
    """
    venv_path = _venv_path()
    marker = os.path.join(venv_path, "alphafold3_repo_path.txt")
    if not os.path.exists(marker):
        raise FileNotFoundError(f"alphafold3: repo marker not found at {marker}; re-run setup.sh")
    with open(marker) as f:
        repo_path = f.read().strip()
    if not os.path.exists(os.path.join(repo_path, "run_alphafold.py")):
        raise FileNotFoundError(f"alphafold3: run_alphafold.py not found in {repo_path}; re-run setup.sh")
    return repo_path


def _extract_structure_and_scores(
    output_dir: str,
    name: str,
    verbose: bool = False,  # noqa: ARG001 — required by tool interface
    include_pae_matrix: bool = False,
) -> tuple[str, dict[str, Any]]:
    """Extract predicted structure and confidence scores from AlphaFold3 output.

    Args:
        output_dir (str): Directory containing AlphaFold3 output.
        name (str): Name of the prediction job.
        verbose (bool): Whether to print progress messages.
        include_pae_matrix (bool): Attach the full per-residue PAE matrix.

    Returns:
        tuple[str, dict[str, Any]]: Tuple of (path to AlphaFold3's own mmCIF, scores_dict). The
            mmCIF is returned as AlphaFold3 wrote it, entity records included.
    """
    alphafold3_results_folder = os.path.join(output_dir, name)
    cif_path = os.path.join(alphafold3_results_folder, f"{name}_model.cif")

    # Extract confidence scores from AlphaFold3 JSON output files.
    summary_confidences_path = os.path.join(alphafold3_results_folder, f"{name}_summary_confidences.json")
    full_confidences_path = os.path.join(alphafold3_results_folder, f"{name}_confidences.json")

    with open(summary_confidences_path) as f:
        summary_metrics = json.load(f)
    with open(full_confidences_path) as f:
        full_metrics = json.load(f)

    alphafold3_scores: dict[str, Any] = {}
    # AlphaFold 3 writes atom pLDDT on 0-100; proto-tools reports 0-1.
    alphafold3_scores["avg_plddt"] = float(np.mean(full_metrics["atom_plddts"])) / 100.0
    alphafold3_scores["avg_pae"] = float(np.mean(np.array(full_metrics["pae"])))
    if include_pae_matrix:
        alphafold3_scores["pae"] = full_metrics["pae"]
    alphafold3_scores["ptm"] = summary_metrics.get("ptm")
    alphafold3_scores["iptm"] = summary_metrics.get("iptm")
    alphafold3_scores["chain_pair_iptm"] = summary_metrics.get("chain_pair_iptm")
    alphafold3_scores["ranking_score"] = summary_metrics.get("ranking_score")

    return cif_path, alphafold3_scores


# ============================================================================
# Worker Protocol - AlphaFold3 Model Class
# ============================================================================


class AlphaFold3Model:
    """Wrapper for AlphaFold3 CLI execution."""

    def __init__(self) -> None:
        """Initialize model with unresolved paths."""
        self._loaded = False
        self.repo_path: str | None = None
        self.model_dir: str | None = None

    def load(self) -> None:
        """Resolve the repo and weights paths and verify they exist.

        Weights resolve from PROTO_ALPHAFOLD3_WEIGHTS_DIR / PROTO_MODEL_CACHE / PROTO_HOME.
        """
        # 1. Resolve the AlphaFold3 source clone setup.sh wrote.
        self.repo_path = _resolve_repo_path()
        logger.debug("AlphaFold3: repo at %s", self.repo_path)

        # 2. Resolve weights.
        weights_dir = resolve_weights_dir("alphafold3")
        if not weights_dir:
            raise FileNotFoundError(
                "alphafold3: unable to resolve weights directory; "
                "set PROTO_ALPHAFOLD3_WEIGHTS_DIR or configure PROTO_MODEL_CACHE"
            )
        self.model_dir = os.path.abspath(weights_dir)

        has_weights = any(
            f.endswith((".bin", ".bin.zst"))
            for f in os.listdir(self.model_dir)
            if os.path.isfile(os.path.join(self.model_dir, f))
        )
        if not has_weights:
            raise FileNotFoundError(
                f"alphafold3: no weights (.bin / .bin.zst) found in {self.model_dir}. "
                "setup.sh normally downloads them from "
                "https://storage.googleapis.com/alphafold3/af3.bin.zst; re-run the env "
                "setup, or download that file into the directory above yourself (or "
                "point PROTO_ALPHAFOLD3_WEIGHTS_DIR at a copy)"
            )

        self._loaded = True

    def _build_cmd(
        self,
        input_json_path: str,
        output_dir: str,
        num_recycles: int,
        num_diffusion_samples: int,
    ) -> list[str]:
        """Build the AlphaFold3 subprocess argv."""
        assert self.model_dir is not None  # set by load()

        # Callers may pass relative artifact paths; run_alphafold.py wants absolute ones.
        input_json_path = os.path.abspath(input_json_path)
        output_dir = os.path.abspath(output_dir)
        model_dir = os.path.abspath(self.model_dir)

        common_args = [
            f"--json_path={input_json_path}",
            f"--output_dir={output_dir}",
            f"--model_dir={model_dir}",
            f"--num_recycles={num_recycles}",
            f"--num_diffusion_samples={num_diffusion_samples}",
            "--norun_data_pipeline",
        ]

        assert self.repo_path is not None
        return [
            sys.executable,
            os.path.join(self.repo_path, "run_alphafold.py"),
            *common_args,
        ]

    def __call__(
        self,
        input_json_path: str,
        output_dir: str,
        device: str,
        verbose: bool = False,
        include_pae_matrix: bool = False,
        num_recycles: int = 10,
        num_diffusion_samples: int = 5,
    ) -> dict[str, Any]:
        """Run AlphaFold3 prediction.

        MSA generation is handled in the main process before calling this method.
        This method runs AlphaFold3 with --norun_data_pipeline against the source
        clone setup.sh provisioned.

        Args:
            input_json_path (str): Path to AlphaFold3 input JSON file (MSAs already populated).
            output_dir (str): Directory for output files.
            device (str): Device for subprocess environment (e.g., "cuda:0").
            verbose (bool): Whether to print progress messages.
            include_pae_matrix (bool): Attach the full per-residue PAE matrix.
            num_recycles (int): Recycling iterations (AF3 --num_recycles, default 10).
            num_diffusion_samples (int): Diffusion samples per seed (AF3 --num_diffusion_samples, default 5).

        Returns:
            dict[str, Any]: Dict with ``structure_cif`` (path to AlphaFold3's mmCIF) and
                ``metrics`` (confidence scores).

        Raises:
            AlphaFold3ExecutionError: If AlphaFold3 execution fails.
        """
        if not self._loaded:
            self.load()

        input_json_path = os.path.abspath(input_json_path)
        output_dir = os.path.abspath(output_dir)

        # Load input JSON (MSAs already generated by main process)
        with open(input_json_path) as f:
            input_json = json.load(f)

        # Output directory handling: if the dir already exists, append .1, .2, etc.
        original_output_dir = output_dir
        counter = 1
        while os.path.exists(output_dir):
            output_dir = f"{original_output_dir}.{counter}"
            counter += 1
        os.makedirs(output_dir)
        if counter > 1:
            # Loud, because a kept root silently holding results under another name is hard to spot.
            logger.warning(f"Output dir existed, wrote this run to {output_dir} instead of {original_output_dir}")

        run_cmds = self._build_cmd(input_json_path, output_dir, num_recycles, num_diffusion_samples)

        logger.debug("Executing AlphaFold3...")
        logger.debug(f"  Input: {input_json_path}")
        logger.debug(f"  Output: {output_dir}")
        logger.debug(f"  Model dir: {self.model_dir}")

        # Pin the subprocess to the caller-specified GPU via CUDA_VISIBLE_DEVICES
        env = get_subprocess_device_env(device)

        # Always capture stderr (teed to the terminal when verbose) so a CUDA OOM is detected
        # whether or not verbose streaming is on.
        from standalone_helpers import is_gpu_oom, raise_oom, run_teed

        returncode, _stdout, stderr = run_teed(run_cmds, env=env, verbose=verbose)

        if returncode != 0:
            stderr_tail = " | ".join(stderr.strip().splitlines()) or "<no stderr>"
            if is_gpu_oom(stderr_tail):
                raise_oom(
                    "alphafold3", hint="Shorten the sequences / reduce ligand atoms, or use a GPU with more memory."
                )
            raise AlphaFold3ExecutionError(f"alphafold3: failed (exit {returncode}): {stderr_tail}")

        logger.debug("AlphaFold3 execution completed successfully.")

        cif_path, alphafold3_scores = _extract_structure_and_scores(
            output_dir,
            input_json["name"],
            verbose=verbose,
            include_pae_matrix=include_pae_matrix,
        )

        return {
            "structure_cif": cif_path,
            "metrics": alphafold3_scores,
        }


# ============================================================================
# Worker Protocol Entry Points
# ============================================================================

_model: AlphaFold3Model | None = None


def dispatch(input_dict: dict[str, Any]) -> dict[str, Any]:
    """Entry point for ToolInstance worker protocol.

    MSA generation is handled in the main process, so this only runs AlphaFold3.

    Args:
        input_dict (dict[str, Any]): Input parameters from ToolInstance.dispatch().

    Returns:
        dict[str, Any]: Dict with structure_cif and metrics.
    """
    global _model

    if _model is None:
        _model = AlphaFold3Model()

    return _model(
        input_json_path=input_dict["input_json_path"],
        output_dir=input_dict["output_dir"],
        device=input_dict["device"],
        verbose=input_dict["verbose"],
        include_pae_matrix=input_dict["include_pae_matrix"],
        num_recycles=input_dict["num_recycles"],
        num_diffusion_samples=input_dict["num_diffusion_samples"],
    )


def to_device(device: str) -> dict[str, Any]:
    """DeviceManager callback for moving the model to a different device.

    AlphaFold3 runs as a fresh Python subprocess per call (no persistent in-process
    state), so device assignment is a passthrough — CUDA_VISIBLE_DEVICES on the
    subprocess handles allocation.

    Args:
        device (str): Target device (e.g., "cpu", "cuda:0").

    Returns:
        dict[str, Any]: Success status dict.
    """
    return {"success": True, "device": device, "note": "CLI tool, auto-unloads"}


def get_memory_stats() -> dict[str, Any]:
    """CLI tool, no persistent GPU state to report."""
    return {"available": False, "framework": "cli", "reason": "CLI tool, no persistent GPU state"}


# Worker protocol entry point
if __name__ == "__main__":
    if len(sys.argv) != 3:
        raise ValueError("alphafold3: usage: python inference.py <input_json_path> <output_json_path>")
    with open(sys.argv[1]) as f:
        input_data = json.load(f)
    result = dispatch(input_data)
    with open(sys.argv[2], "w") as f:
        json.dump(result, f)
