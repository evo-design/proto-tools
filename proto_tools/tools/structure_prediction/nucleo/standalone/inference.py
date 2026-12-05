"""Nucleo inference: drives upstream ``scripts/predict_with_chemmap.py`` and reads its outputs."""

import csv
import importlib.util
import json
import sys
from pathlib import Path
from typing import Any

from standalone_helpers import get_logger

logger = get_logger(__name__)

# Bundled checkpoints: name -> file under the weights directory (downloaded and checked by setup.sh).
_BUNDLED_CHECKPOINTS = {"nucleo_post_casp": "nucleo_post_casp.pt"}

# extra_args of fleet_specs/nucleo_post_casp_tplfree.yaml (Nucleo v1.0.1), the post-CASP spec without
# templates: the chemical mapping head runs in 1D and 2D, and the checkpoint must load exactly.
_POST_CASP_ARGS = [
    "--model.contact_map_module.enable", "true",
    "--model.template_embedder.empty_returns_zero", "true",
    "--data.chemical_mapping.enable_1D", "true",
    "--data.chemical_mapping.enable_2D", "true",
    "--data.template.enable_1D", "true",
    "--data.template.enable_2D", "true",
    "--load_strict", "true",
]  # fmt: skip

# Environment of upstream tutorial/scripts/run_tutorial.sh, the reference launcher for predict_rna.py.
_RUN_ENV = {
    "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
    "NUCLEO_FORCE_TORCH_TRIMUL_N": "4096",
    "NUCLEO_EMPTY_CACHE_BETWEEN_BLOCKS": "1",
}

# chemmap profile_1D channels (scripts/predict_with_chemmap.py docstring): 0 = DMS, 1 = 2A3.
_DMS_CHANNEL, _2A3_CHANNEL = 0, 1


def _nucleo_source_dir() -> Path:
    """Root of the editable Nucleo checkout setup.sh installed (the runners read configs relative to it)."""
    spec = importlib.util.find_spec("nucleo")
    if spec is None or spec.origin is None:
        raise ImportError("nucleo: the 'nucleo' package is not installed in this environment")
    return Path(spec.origin).resolve().parent.parent


def _resolve_checkpoint(model_checkpoint: str) -> tuple[Path, str]:
    """Return (checkpoint directory, file stem) for a bundled name or a path to a ``.pt`` file."""
    if model_checkpoint in _BUNDLED_CHECKPOINTS:
        from standalone_helpers import require_weights_dir

        path = Path(require_weights_dir("nucleo")) / _BUNDLED_CHECKPOINTS[model_checkpoint]
    else:
        path = Path(model_checkpoint).expanduser()
    if not path.is_file() or path.suffix != ".pt":
        raise FileNotFoundError(f"nucleo: checkpoint not found or not a .pt file: {path}")
    return path.parent, path.stem


def _token_spans(cif_text: str) -> list[tuple[int, int]]:
    """(first token, token count) per chain of a Nucleo mmCIF, in file order.

    Nucleo tokenizes as AlphaFold 3: one token per standard residue (written as ATOM) and one per
    heavy atom of any other residue (ligands, written as HETATM). The CIF holds every input atom in
    the token order of the model's outputs.
    """
    import gemmi

    block = gemmi.cif.read_string(cif_text).sole_block()
    structure = gemmi.make_structure_from_block(block)
    structure.merge_chain_parts()
    spans = []
    offset = 0
    for chain in structure[0]:
        count = 0
        for residue in chain:
            if residue.het_flag == "H":
                count += sum(1 for atom in residue if atom.element.name != "H")
            else:
                count += 1
        spans.append((offset, count))
        offset += count
    return spans


class NucleoModel:
    """Runs the Nucleo CLI once per dispatch; no model stays loaded between calls."""

    def __call__(
        self,
        input_json_path: str,
        output_dir: str,
        job_names: list[str],
        rna_chain_positions: list[list[int]],
        model_checkpoint: str,
        seeds: list[int],
        num_diffusion_samples: int,
        num_diffusion_steps: int,
        rank_by: str,
        include_pae_matrix: bool,
        device: str,
        verbose: bool,
    ) -> list[dict[str, Any]]:
        """Predict every job in ``input_json_path`` and return the top sample of each.

        Args:
            input_json_path: Nucleo (Protenix-format) input JSON holding one entry per job.
            output_dir: Directory the CLI dumps predictions into.
            job_names: Job names in input order.
            rna_chain_positions: Per job, the indices of its RNA chains among its chains.
            model_checkpoint: Bundled checkpoint name or path to a ``.pt`` file.
            seeds: Diffusion seeds.
            num_diffusion_samples: Samples per seed.
            num_diffusion_steps: Denoising steps.
            rank_by: Upstream ranker used to pick the returned sample.
            include_pae_matrix: Attach the per-token PAE matrix.
            device: ``"cuda"``, ``"cuda:N"`` or ``"cpu"``.
            verbose: Stream the CLI output.

        Returns:
            Per job: ``structure_cif_output``, ``metrics``, ``seed`` and ``sample_index``.
        """
        import os

        from standalone_helpers import get_subprocess_device_env, is_cuda_oom, raise_oom, run_teed

        src = _nucleo_source_dir()
        ckpt_dir, ckpt_stem = _resolve_checkpoint(model_checkpoint)
        cmd = [
            sys.executable,
            str(src / "scripts" / "predict_with_chemmap.py"),
            "--use_wandb", "False",
            "--input_json_path", input_json_path,
            "--dump_dir", output_dir,
            "--load_checkpoint_dir", str(ckpt_dir),
            "--model_name", ckpt_stem,
            "--seeds", ",".join(str(s) for s in seeds),
            "--sample_diffusion.N_sample", str(num_diffusion_samples),
            "--sample_diffusion.N_step", str(num_diffusion_steps),
            "--allow_missing_protein_msa", "True",
            "--num_workers", "0",
            "--need_atom_confidence", "true",
            "--ranking.top_n", "1",
            "--ranking.rank_by", rank_by,
            *_POST_CASP_ARGS,
        ]  # fmt: skip
        if not device.startswith("cuda"):
            # As upstream does on a host without CUDA (run_tutorial.sh, fleet_predict.py).
            cmd += ["--triangle_attention", "torch", "--triangle_multiplicative", "torch"]

        env = {**get_subprocess_device_env(device), **_RUN_ENV}
        env.setdefault("NUCLEO_KERNEL_CACHE", os.path.join(str(ckpt_dir), "kernel_cache"))
        logger.update_status(f"Predicting {len(job_names)} structure{'s' if len(job_names) != 1 else ''}")
        logger.debug("Running Nucleo command: %s", " ".join(cmd))
        sys.stdout.flush()
        previous = os.getcwd()
        os.chdir(src)
        try:
            returncode, stdout, stderr = run_teed(cmd, env=env, verbose=verbose, encoding="utf-8")
        finally:
            os.chdir(previous)
        if returncode != 0:
            tail = " | ".join((stderr or stdout).strip().splitlines()[-20:]) or "<no output>"
            if is_cuda_oom(tail):
                raise_oom("nucleo", hint="Lower num_diffusion_samples or use a GPU with more memory.")
            raise RuntimeError(f"nucleo: predict_with_chemmap.py failed (exit {returncode}): {tail}")

        # predict_rna.py catches per-target errors, writes them to ERR/ and exits 0.
        err_dir = Path(output_dir) / "ERR"
        errors = [f"{p.name}: {p.read_text()}" for p in sorted(err_dir.glob("*.txt"))] if err_dir.is_dir() else []
        if errors:
            raise RuntimeError("nucleo: errors reported:\n" + "\n".join(errors))

        return [
            self._extract_job(Path(output_dir), name, rank_by, positions, include_pae_matrix)
            for name, positions in zip(job_names, rna_chain_positions, strict=True)
        ]

    @staticmethod
    def _extract_job(
        output_dir: Path, job_name: str, rank_by: str, rna_positions: list[int], include_pae_matrix: bool
    ) -> dict[str, Any]:
        """Read the top-1 pick of ``runner/rank_predictions.py`` and its confidence, PAE and reactivity."""
        import numpy as np

        manifest = output_dir / job_name / f"top_1_by_{rank_by}" / "manifest.tsv"
        if not manifest.is_file():
            raise FileNotFoundError(f"nucleo: no ranking manifest for {job_name!r} at {manifest}")
        with open(manifest) as f:
            row = next(csv.DictReader(f, delimiter="\t"))
        seed, sample = int(row["seed"]), int(row["sample_idx"])
        predictions = output_dir / job_name / f"seed_{seed}" / "predictions"

        cif_text = (predictions / f"{job_name}_seed_{seed}_sample_{sample}.cif").read_text()
        summary = json.loads(
            (predictions / f"{job_name}_seed_{seed}_summary_confidence_sample_{sample}.json").read_text()
        )
        full_data = json.loads((predictions / f"{job_name}_full_data_sample_{sample}.json").read_text())
        pae = np.asarray(full_data["token_pair_pae"], dtype=float)

        # Row i of the chemmap arrays is *_sample_<i>.cif of the same seed (predict_with_chemmap.py).
        with np.load(predictions / f"{job_name}_seed_{seed}_chemmap.npz") as chemmap:
            profile = np.asarray(chemmap["profile_1D"][sample], dtype=float)  # [N_token, 10]
        spans = _token_spans(cif_text)
        n_tokens = sum(count for _, count in spans)
        if n_tokens != profile.shape[0] or n_tokens != pae.shape[0]:
            raise RuntimeError(
                f"nucleo: {job_name}: {n_tokens} tokens in the structure, {profile.shape[0]} in the reactivity "
                f"profile and {pae.shape[0]} in the PAE matrix"
            )
        reactivity = {
            name: [profile[spans[i][0] : spans[i][0] + spans[i][1], channel].tolist() for i in rna_positions]
            for name, channel in (("reactivity_dms", _DMS_CHANNEL), ("reactivity_2a3", _2A3_CHANNEL))
        }

        metrics: dict[str, Any] = {
            "avg_plddt": float(summary["plddt"]) / 100.0,
            "ptm": float(summary["ptm"]),
            "iptm": float(summary["iptm"]),
            "gpde": float(summary["gpde"]),
            "ranking_score": float(summary["ranking_score"]),
            "has_clash": bool(summary["has_clash"]),
            "avg_pae": float(pae.mean()),
            "chain_plddt": [float(x) for x in summary["chain_plddt"]],
            "chain_ptm": [float(x) for x in summary["chain_ptm"]],
            "chain_pair_iptm": [[float(x) for x in r] for r in summary["chain_pair_iptm"]],
        }
        if include_pae_matrix:
            metrics["pae"] = pae.tolist()
        if rna_positions:
            metrics["ptm_rna"] = float(summary["ptm_rna"])
            metrics.update(reactivity)
        return {"structure_cif_output": cif_text, "metrics": metrics, "seed": seed, "sample_index": sample}


# ============================================================================
# Dispatch
# ============================================================================
_model: NucleoModel | None = None


def dispatch(input_dict: dict[str, Any]) -> dict[str, Any]:
    """Entry point for both persistent-worker and one-shot execution."""
    global _model
    if _model is None:
        _model = NucleoModel()

    operation = input_dict["operation"]
    if operation == "predict":
        results = _model(
            input_json_path=input_dict["input_json_path"],
            output_dir=input_dict["output_dir"],
            job_names=input_dict["job_names"],
            rna_chain_positions=input_dict["rna_chain_positions"],
            model_checkpoint=input_dict["model_checkpoint"],
            seeds=input_dict["seeds"],
            num_diffusion_samples=input_dict["num_diffusion_samples"],
            num_diffusion_steps=input_dict["num_diffusion_steps"],
            rank_by=input_dict["rank_by"],
            include_pae_matrix=input_dict["include_pae_matrix"],
            device=input_dict["device"],
            verbose=input_dict["verbose"],
        )
        return {"results": results}
    raise ValueError(f"nucleo: unknown operation {operation!r}; valid: ['predict']")


def to_device(device: str) -> dict[str, Any]:
    """CLI passthrough: each call runs the Nucleo CLI in a subprocess that exits afterwards."""
    return {"success": True, "device": device, "note": "CLI tool, auto-unloads"}


def get_memory_stats() -> dict[str, Any]:
    """CLI tool, no persistent GPU state to report."""
    return {"available": False, "framework": "cli", "reason": "CLI tool, no persistent GPU state"}


if __name__ == "__main__":
    if len(sys.argv) != 3:
        raise ValueError("nucleo: usage: python inference.py <input_json_path> <output_json_path>")

    with open(sys.argv[1]) as f:
        input_data = json.load(f)

    result = dispatch(input_data)

    with open(sys.argv[2], "w") as f:
        json.dump(result, f)
