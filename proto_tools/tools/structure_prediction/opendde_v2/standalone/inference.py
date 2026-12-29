"""OpenDDE-v2 inference implementation."""

import glob
import json
import os
import re
import sys
from typing import Any

from standalone_helpers import get_logger

logger = get_logger(__name__)

# Bundled model name -> checkpoint file under OPENDDE_ROOT_DIR (auto-downloaded by setup.sh).
_BUNDLED_CHECKPOINTS: dict[str, str] = {
    "opendde_v2": "checkpoint/opendde_v2.pt",
    "opendde_v2_co": "checkpoint/opendde_v2_co.pt",
}


def _extract_structure_and_scores(output_dir: str, include_pae_matrix: bool = False) -> dict[str, Any]:
    """Select the best-ranked sample and extract its structure + confidence metrics.

    OpenDDE writes, per diffusion sample under ``<output_dir>/<job_name>/seed_<seed>/predictions/``,
    a ``<job_name>_sample_<rank>.cif`` and a matching ``<job_name>_summary_confidence_sample_<rank>.json``
    whose scalars (``plddt`` on 0-100, ``ptm``, ``iptm``, ``gpde``, ``ranking_score``, ``has_clash``)
    become the metrics. The best sample has the highest ``ranking_score``. With ``include_pae_matrix``,
    the winning sample's ``*_full_data_sample_<rank>.json`` supplies ``token_pair_pae`` as ``pae`` (Å)
    plus a derived ``avg_pae``.

    Args:
        output_dir (str): Directory OpenDDE wrote predictions into.
        include_pae_matrix (bool): Also read the per-token PAE matrix + avg_pae.

    Returns:
        dict[str, Any]: ``{"structure_cif_output": <cif str>, "metrics": {...}}``.

    Raises:
        FileNotFoundError: If no summary/CIF outputs are found (or the full-data
            file is missing when ``include_pae_matrix`` is set).
        KeyError: If the full-data file has no ``token_pair_pae``.
    """
    summary_paths = glob.glob(os.path.join(output_dir, "**", "*_summary_confidence_sample_*.json"), recursive=True)
    if not summary_paths:
        raise FileNotFoundError(
            f"opendde_v2: no '*_summary_confidence_sample_*.json' outputs found under {output_dir}; "
            "the prediction produced no samples"
        )

    # Pick the best sample by ranking score across all seeds
    summaries = []
    for path in summary_paths:
        with open(path) as f:
            summaries.append((path, json.load(f)))
    best_path, best_summary = max(summaries, key=lambda item: float(item[1]["ranking_score"]))

    # <job_name>_summary_confidence_sample_<rank>.json -> <job_name>_sample_<rank>.cif
    pred_dir = os.path.dirname(best_path)
    match = re.search(r"^(?P<prefix>.+)_summary_confidence_sample_(?P<rank>.+)\.json$", os.path.basename(best_path))
    if match is None:
        raise FileNotFoundError(f"opendde_v2: could not parse sample rank from summary filename {best_path!r}")
    cif_path = os.path.join(pred_dir, f"{match.group('prefix')}_sample_{match.group('rank')}.cif")
    if not os.path.exists(cif_path):
        raise FileNotFoundError(f"opendde_v2: structure CIF not found for best sample: {cif_path}")

    metrics: dict[str, Any] = {
        # Upstream writes mean pLDDT on 0-100; proto-tools reports 0-1.
        "avg_plddt": float(best_summary["plddt"]) / 100.0,
        "ptm": float(best_summary["ptm"]),
        "iptm": float(best_summary["iptm"]),
        "gpde": float(best_summary["gpde"]),
        "ranking_score": float(best_summary["ranking_score"]),
        "has_clash": bool(best_summary["has_clash"]),
    }

    if include_pae_matrix:
        # Sibling full-data file for the winning sample, written when full confidence data is on
        full_data_path = os.path.join(pred_dir, f"{match.group('prefix')}_full_data_sample_{match.group('rank')}.json")
        if not os.path.exists(full_data_path):
            raise FileNotFoundError(f"opendde_v2: PAE requested but full-data file not found: {full_data_path}")
        with open(full_data_path) as f:
            full_data = json.load(f)
        pae = full_data.get("token_pair_pae")
        if pae is None:
            raise KeyError(f"opendde_v2: 'token_pair_pae' missing from {full_data_path}")
        import numpy as np

        metrics["pae"] = pae
        metrics["avg_pae"] = float(np.asarray(pae, dtype=float).mean())

    with open(cif_path) as f:
        cif_output = f.read()
    return {"structure_cif_output": cif_output, "metrics": metrics}


def _warn_on_chains_without_msa(input_json_path: str) -> None:
    """Warn when a protein chain lacks an MSA path, since OpenDDE then searches its MSA server.

    That search covers every protein chain and overwrites the paths proto-tools wrote.

    Args:
        input_json_path (str): Path to the OpenDDE input JSON.
    """
    with open(input_json_path) as f:
        jobs = json.load(f)
    for job in jobs if isinstance(jobs, list) else [jobs]:
        missing = [
            str(position)
            for position, entry in enumerate(job["sequences"])
            if "proteinChain" in entry
            and not (entry["proteinChain"].get("unpairedMsaPath") or entry["proteinChain"].get("pairedMsaPath"))
        ]
        if missing:
            logger.warning(
                "opendde_v2: protein chain(s) at position %s have no MSA path; OpenDDE will search its MSA server",
                ", ".join(missing),
            )


# ============================================================================
# Worker Protocol - OpenDDE-v2 Model Class
# ============================================================================


class OpenDDEV2Model:
    """OpenDDE-v2 co-folding model held in-process across calls.

    Builds one upstream ``InferenceRunner`` (model + checkpoint) and reuses it; it is rebuilt
    only when the checkpoint, a sampling setting (cycles, steps, samples) or the device changes.
    Per-call settings (input JSON, output dir, seed, determinism, MSA featurization, full
    confidence output) are set on the held runner, as ``opendde pred`` does for each input file.
    """

    def __init__(self) -> None:
        """Initialize with an unresolved OpenDDE root directory and no runner."""
        self._loaded = False
        self.root_dir: str | None = None
        self.runner: Any = None
        self._cache_key: tuple[Any, ...] | None = None

    def load(self) -> None:
        """Resolve ``OPENDDE_ROOT_DIR`` (checkpoints + common assets) from the managed weights cache.

        Raises:
            FileNotFoundError: If no root can be resolved.
        """
        from standalone_helpers import resolve_weights_dir

        root = resolve_weights_dir("opendde_v2")
        if not root:
            raise FileNotFoundError(
                "opendde_v2: unable to resolve the weights directory; set PROTO_OPENDDE_V2_WEIGHTS_DIR "
                "or configure PROTO_MODEL_CACHE"
            )
        self.root_dir = root
        # OpenDDE reads checkpoints and common assets from OPENDDE_ROOT_DIR when first imported
        os.environ["OPENDDE_ROOT_DIR"] = root
        self._loaded = True

    def _resolve_checkpoint(self, model_checkpoint: str) -> str:
        """Map a bundled name to its file under the root; anything else is an explicit path.

        Args:
            model_checkpoint (str): Bundled model name or a path to a custom checkpoint.

        Returns:
            str: Path to an existing checkpoint file.

        Raises:
            FileNotFoundError: If the checkpoint file does not exist.
        """
        assert self.root_dir is not None  # set by load()
        if model_checkpoint in _BUNDLED_CHECKPOINTS:
            resolved = os.path.join(self.root_dir, _BUNDLED_CHECKPOINTS[model_checkpoint])
        else:
            resolved = model_checkpoint
        if not os.path.exists(resolved):
            known = ", ".join(sorted(_BUNDLED_CHECKPOINTS))
            raise FileNotFoundError(
                f"opendde_v2: checkpoint not found at {resolved!r} (model_checkpoint={model_checkpoint!r}); "
                f"use a bundled model name ({known}) and re-run setup.sh to fetch weights, "
                "or pass a path to an existing OpenDDE-v2 .pt checkpoint"
            )
        return resolved

    def _predict_config_kwargs(
        self,
        model_checkpoint: str,
        num_samples: int,
        num_steps: int,
        num_cycles: int,
        device: str,
    ) -> dict[str, Any]:
        """Build the ``build_predict_config`` arguments; the rest keep the ``opendde pred`` defaults.

        Args:
            model_checkpoint (str): Bundled model name or a path to a custom checkpoint.
            num_samples (int): Independent diffusion samples.
            num_steps (int): Diffusion denoising steps.
            num_cycles (int): Recycling iterations.
            device (str): Device string (e.g. ``"cuda"``, ``"cpu"``).

        Returns:
            dict[str, Any]: Keyword arguments for ``build_predict_config``.
        """
        return {
            "model_name": "opendde_v2",
            "load_checkpoint_path": self._resolve_checkpoint(model_checkpoint),
            "sample": num_samples,
            "step": num_steps,
            "cycle": num_cycles,
            "device": "cpu" if device == "cpu" else "cuda",
        }

    def __call__(
        self,
        input_json_path: str,
        output_dir: str,
        job_name: str,
        model_checkpoint: str,
        num_samples: int,
        num_steps: int,
        num_cycles: int,
        use_msa: bool,
        seed: int,
        deterministic: bool,
        device: str,
        verbose: bool = False,
        include_pae_matrix: bool = False,
    ) -> dict[str, Any]:
        """Run OpenDDE-v2 prediction and return the best sample's structure + metrics.

        Args:
            input_json_path (str): Path to the OpenDDE input JSON (MSAs already populated).
            output_dir (str): Directory for OpenDDE output files.
            job_name (str): Folding job name (drives OpenDDE's output subdirectory).
            model_checkpoint (str): Bundled model name (``opendde_v2``/``opendde_v2_co``) or
                a path to a custom OpenDDE-v2 ``.pt`` checkpoint.
            num_samples (int): Independent diffusion samples.
            num_steps (int): Diffusion denoising steps.
            num_cycles (int): Recycling iterations.
            use_msa (bool): Featurize the supplied MSA files; every chain has one.
            seed (int): Random seed.
            deterministic (bool): Use deterministic GPU algorithms, so the seed reproduces the result.
            device (str): Device string (e.g. ``"cuda"``, ``"cpu"``).
            verbose (bool): Log the prediction parameters at INFO.
            include_pae_matrix (bool): Return the per-token PAE matrix (``pae``) plus a derived
                ``avg_pae`` scalar from the full-data file.

        Returns:
            dict[str, Any]: ``{"structure_cif_output": <cif str>, "metrics": {...}}``.

        Raises:
            GpuOutOfMemoryError: If prediction runs out of GPU memory.
            RuntimeError: If OpenDDE reports a failed prediction.
        """
        if not self._loaded:
            self.load()
        # After load(): OpenDDE binds OPENDDE_ROOT_DIR into module constants when first imported
        from runner.batch_inference import build_predict_config, preprocess_input  # type: ignore[import-not-found]
        from runner.inference import InferenceRunner, load_inference_jobs  # type: ignore[import-not-found]
        from standalone_helpers import oom_guard

        kwargs = self._predict_config_kwargs(
            model_checkpoint=model_checkpoint,
            num_samples=num_samples,
            num_steps=num_steps,
            num_cycles=num_cycles,
            device=device,
        )
        key = tuple(sorted(kwargs.items()))
        os.makedirs(output_dir, exist_ok=True)
        (logger.info if verbose else logger.debug)(
            f"OpenDDE-v2 prediction: {kwargs}, seed={seed}, deterministic={deterministic}, input={input_json_path}"
        )
        if self.runner is None or self._cache_key != key:
            self.close()
            # InferenceRunner builds the model and loads the checkpoint once; later calls reuse it
            logger.update_status("Loading OpenDDE-v2 weights")
            with oom_guard("opendde_v2", hint="Reduce num_samples/num_steps/num_cycles or use a larger GPU."):
                self.runner = InferenceRunner(build_predict_config(out_dir=output_dir, **kwargs))
            self._cache_key = key

        # Point the held runner at this call's output dir, seed, determinism and per-call features
        self.runner.configs.dump_dir = output_dir
        self.runner.configs.seeds = [seed]
        self.runner.configs.deterministic = deterministic
        self.runner.configs.use_msa = self.runner.featurizer.use_msa = use_msa
        # The full-data confidence JSON carries the PAE matrix; the model and dumper read this flag per call
        self.runner.configs.need_atom_confidence = self.runner.dumper.need_atom_confidence = include_pae_matrix
        self.runner.dumper.base_dir = output_dir
        self.runner.error_dir = os.path.join(output_dir, "ERR")

        if use_msa:
            _warn_on_chains_without_msa(input_json_path)
        jobs_path = preprocess_input(input_json_path, out_dir=output_dir, use_msa=use_msa)
        logger.update_status("Folding with OpenDDE-v2")
        with oom_guard(
            "opendde_v2", hint="Reduce num_samples/num_steps/num_cycles, shorten the complex, or use a larger GPU."
        ):
            self.runner.run_jobs(load_inference_jobs(jobs_path))
        if os.path.isdir(os.path.join(output_dir, job_name, "msa")):
            logger.warning("opendde_v2: OpenDDE searched its MSA server, replacing the MSAs proto-tools supplied")
        return _extract_structure_and_scores(output_dir, include_pae_matrix=include_pae_matrix)

    def close(self) -> None:
        """Release the held runner (its model and GPU memory)."""
        from standalone_helpers import release_gpu_memory

        if self.runner is not None:
            self.runner = None
            release_gpu_memory()
        self._cache_key = None


# ============================================================================
# Worker Protocol Entry Points
# ============================================================================

_model: OpenDDEV2Model | None = None


def dispatch(input_dict: dict[str, Any]) -> dict[str, Any]:
    """Entry point for both persistent-worker and one-shot execution.

    Args:
        input_dict (dict[str, Any]): Input parameters from ``ToolInstance.dispatch()``.

    Returns:
        dict[str, Any]: Dict with ``structure_cif_output`` and ``metrics``.

    Raises:
        ValueError: If the requested operation is unknown.
    """
    global _model
    if _model is None:
        _model = OpenDDEV2Model()

    operation = input_dict["operation"]
    if operation == "predict":
        return _model(
            input_json_path=input_dict["input_json_path"],
            output_dir=input_dict["output_dir"],
            job_name=input_dict["job_name"],
            model_checkpoint=input_dict["model_checkpoint"],
            num_samples=input_dict["num_samples"],
            num_steps=input_dict["num_steps"],
            num_cycles=input_dict["num_cycles"],
            use_msa=input_dict["use_msa"],
            seed=input_dict["seed"],
            deterministic=input_dict["deterministic"],
            device=input_dict["device"],
            verbose=input_dict["verbose"],
            include_pae_matrix=input_dict["include_pae_matrix"],
        )
    raise ValueError(f"opendde_v2: unknown operation {operation!r}; valid: ['predict']")


def get_memory_stats() -> dict[str, Any]:
    """Report GPU memory held by the persistent model (the pinned worker's GPU is local cuda:0)."""
    from standalone_helpers import get_pytorch_memory_stats

    return get_pytorch_memory_stats(device=0)  # type: ignore[no-any-return]


# Worker protocol entry point
if __name__ == "__main__":
    if len(sys.argv) != 3:
        raise ValueError("opendde_v2: usage: python inference.py <input_json_path> <output_json_path>")
    with open(sys.argv[1]) as f:
        input_data = json.load(f)
    result = dispatch(input_data)
    with open(sys.argv[2], "w") as f:
        json.dump(result, f)
