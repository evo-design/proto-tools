"""CLEAN standalone inference: ESM-1b embedding, CLEAN projection, and EC calling.

Follows upstream ``CLEAN_infer_fasta.py`` (``infer_maxsep``) and ``infer_pvalue`` at the commit
pinned in ``setup.sh``. The model, cluster-center, max-separation and GMM-confidence code is
imported from the upstream checkout. The two upstream steps that write intermediate files are
done in memory with the same arithmetic: fair-esm's ``extract.py`` (ESM-1b mean embeddings)
and the ``write_*_choices`` CSV writers.
"""

import json
import os
import pickle
import sys
from typing import Any

from standalone_helpers import StatusCounter, get_logger, move_model_to_device, resolve_weights_dir

logger = get_logger(__name__)

# fair-esm extract.py defaults, which upstream's retrive_esm1b_embedding() runs with.
ESM_MODEL_FILE = "esm1b_t33_650M_UR50S.pt"
ESM_REPR_LAYER = 33
ESM_TRUNCATION_SEQ_LENGTH = 1022
ESM_TOKS_PER_BATCH = 4096

# Upstream file names inside the pretrained archive, per checkpoint: (projection weights,
# precomputed training-protein embeddings, training labels in the repo's app/data/).
CHECKPOINT_FILES = {
    "split100": ("split100.pth", "100.pt", "split100.csv"),
    "split70": ("split70.pth", "70.pt", "split70.csv"),
}
GMM_FILE = "gmm_ensumble.pkl"
NUM_NEAREST = 10


def _repo_src(weights_dir: str) -> str:
    """Put the upstream CLEAN package on ``sys.path`` and return the checkout's ``app`` dir."""
    app_dir = os.path.join(weights_dir, "CLEAN_repo", "app")
    src_dir = os.path.join(app_dir, "src")
    if not os.path.isdir(os.path.join(src_dir, "CLEAN")):
        raise RuntimeError(f"clean: upstream checkout not found at {app_dir!r}; re-run setup.sh")
    if src_dir not in sys.path:
        sys.path.insert(0, src_dir)
    return app_dir


class CLEANModel:
    """Lazy-loaded ESM-1b encoder, CLEAN projection, and EC cluster centers."""

    def __init__(self, model_checkpoint: str) -> None:
        """Record the checkpoint; nothing loads until the first call."""
        if model_checkpoint not in CHECKPOINT_FILES:
            raise ValueError(f"clean: unknown model_checkpoint {model_checkpoint!r}; valid: {sorted(CHECKPOINT_FILES)}")
        self.model_checkpoint = model_checkpoint
        self.device = "cpu"
        self._loaded = False
        self._background: dict[int, tuple[Any, int]] = {}

    def load(self, device: str) -> None:
        """Load ESM-1b, the CLEAN network, the training embeddings, and the GMM ensemble."""
        import torch
        from standalone_helpers import set_current_cuda_device

        weights_dir = resolve_weights_dir("clean")
        if weights_dir is None:
            raise RuntimeError("clean: no weights directory is configured; re-run setup.sh")
        app_dir = _repo_src(weights_dir)
        from CLEAN.distance_map import get_cluster_center  # type: ignore[import-not-found]
        from CLEAN.model import LayerNormNet  # type: ignore[import-not-found]
        from CLEAN.utils import get_ec_id_dict  # type: ignore[import-not-found]

        if device.startswith("cuda"):
            set_current_cuda_device(device)
        pretrained = os.path.join(weights_dir, "pretrained")
        weights_file, train_emb_file, train_csv = CHECKPOINT_FILES[self.model_checkpoint]

        logger.update_status("Loading ESM-1b weights")
        import esm

        # fair-esm's load_model_and_alphabet_local(), with weights_only=False: the checkpoint pickles an
        # argparse.Namespace, which PyTorch 2.6+ refuses to load by default.
        model_path = os.path.join(weights_dir, ESM_MODEL_FILE)
        model_data = torch.load(model_path, map_location="cpu", weights_only=False)
        regression_data = torch.load(model_path[:-3] + "-contact-regression.pt", map_location="cpu", weights_only=False)
        self.esm_model, self.alphabet = esm.pretrained.load_model_and_alphabet_core(
            ESM_MODEL_FILE[:-3], model_data, regression_data
        )
        self.esm_model = self.esm_model.eval().to(device)

        logger.update_status("Loading CLEAN weights")
        dtype = torch.float32
        # Upstream infer_maxsep()/infer_pvalue() build the network with these sizes.
        self.clean_model = LayerNormNet(512, 128, device, dtype)
        self.clean_model.load_state_dict(torch.load(os.path.join(pretrained, weights_file), map_location=device))
        self.clean_model.eval()

        # Training labels, in the order the precomputed embeddings were written.
        self.id_ec_train, self.ec_id_dict_train = get_ec_id_dict(os.path.join(app_dir, "data", train_csv))
        self.emb_train = torch.load(os.path.join(pretrained, train_emb_file), map_location=device)
        centers = get_cluster_center(self.emb_train, self.ec_id_dict_train)
        self.ecs = list(centers.keys())
        self.centers = torch.stack([centers[ec] for ec in self.ecs]).to(device=device, dtype=dtype)

        with open(os.path.join(pretrained, GMM_FILE), "rb") as handle:
            self.gmm_lst = pickle.load(handle)

        self.device = device
        self._loaded = True

    def to_device(self, device: str) -> None:
        """Move every model and cached tensor to ``device``."""
        if not self._loaded:
            raise ValueError("clean: cannot move unloaded model to device; call load() first")
        if device == self.device:
            return
        self.esm_model = move_model_to_device(self.esm_model, self.device, device)
        self.clean_model = move_model_to_device(self.clean_model, self.device, device)
        self.emb_train = move_model_to_device(self.emb_train, self.device, device)
        self.centers = move_model_to_device(self.centers, self.device, device)
        self._background = {
            nk: (move_model_to_device(dists, self.device, device), count)
            for nk, (dists, count) in self._background.items()
        }
        self.device = device

    def _esm_embeddings(self, sequences: list[str]) -> Any:
        """ESM-1b layer-33 mean embeddings, batched and truncated as fair-esm's extract.py does."""
        import torch
        from esm.data import FastaBatchedDataset

        labels = [str(index) for index in range(len(sequences))]
        dataset = FastaBatchedDataset(labels, sequences)
        batches = dataset.get_batch_indices(ESM_TOKS_PER_BATCH, extra_toks_per_seq=1)
        converter = self.alphabet.get_batch_converter(ESM_TRUNCATION_SEQ_LENGTH)
        embeddings: list[Any] = [None] * len(sequences)
        counter = StatusCounter(logger, "Embedding batch %d/%d", total=len(batches))
        with torch.no_grad():
            for batch_number, batch in enumerate(batches, start=1):
                counter(batch_number)
                batch_labels, strs, toks = converter([dataset[i] for i in batch])
                out = self.esm_model(toks.to(self.device), repr_layers=[ESM_REPR_LAYER], return_contacts=False)
                representations = out["representations"][ESM_REPR_LAYER].to(device="cpu")
                for i, label in enumerate(batch_labels):
                    truncate_len = min(ESM_TRUNCATION_SEQ_LENGTH, len(strs[i]))
                    embeddings[int(label)] = representations[i, 1 : truncate_len + 1].mean(0).clone()
        return torch.stack(embeddings)

    def _background_distances(self, nk_random: int) -> tuple[Any, int]:
        """Sorted background distances per EC (``n_ec x nk``) and the background size, as infer_pvalue() draws them."""
        if nk_random in self._background:
            return self._background[nk_random]
        import numpy as np
        import torch
        from CLEAN.evaluate import random_nk_model  # type: ignore[import-not-found]
        from CLEAN.utils import seed_everything

        logger.update_status("Sampling the p-value background")
        seed_everything()
        rand_nk_ids, rand_nk_emb = random_nk_model(
            self.id_ec_train, self.ec_id_dict_train, self.emb_train, n=nk_random, weighted=True
        )
        # Upstream keys the background distance map by protein ID, so a protein drawn more than once
        # counts once; draws are sorted, so the rows kept for a repeated ID are identical.
        _, first = np.unique(np.asarray(rand_nk_ids), return_index=True)
        rows = rand_nk_emb[torch.as_tensor(np.sort(first), device=rand_nk_emb.device)]
        with torch.no_grad():
            dists = torch.cdist(rows, self.centers, compute_mode="donot_use_mm_for_euclid_dist")
        entry = (torch.sort(dists.t().contiguous(), dim=1).values, int(rows.shape[0]))
        self._background[nk_random] = entry
        return entry

    def predict(self, input_dict: dict[str, Any]) -> dict[str, Any]:
        """Call EC numbers for each sequence."""
        device = input_dict["device"]
        if not self._loaded:
            self.load(device)
        elif device != self.device:
            self.to_device(device)

        # The upstream package is importable only once load() has put the checkout on sys.path.
        import numpy as np
        import torch
        from CLEAN.evaluate import infer_confidence_gmm, maximum_separation

        sequences = input_dict["sequences"]
        ec_calling = input_dict["ec_calling"]
        esm_emb = self._esm_embeddings(sequences).to(device=self.device, dtype=torch.float32)
        with torch.no_grad():
            model_emb = self.clean_model(esm_emb)
        background = self._background_distances(int(input_dict["nk_random"])) if ec_calling == "p_value" else None

        predictions = []
        for row in model_emb:
            # Upstream's dist_map_helper(): Euclidean distance to every EC cluster center.
            dist = (row.unsqueeze(0) - self.centers).norm(dim=1, p=2).detach().cpu().numpy()
            # pandas nsmallest(10) keeps the first of tied values, as a stable sort does.
            order = np.argsort(dist, kind="stable")[:NUM_NEAREST]
            dist_lst = [dist[j] for j in order]
            nearest = [
                {
                    "ec_number": self.ecs[j],
                    "distance": float(dist[j]),
                    "confidence": float(infer_confidence_gmm(dist[j], self.gmm_lst)),
                }
                for j in order
            ]
            if ec_calling == "max_separation":
                # write_max_sep_choices() defaults: first_grad=True, use_max_grad=False.
                num_called = int(maximum_separation(dist_lst, True, False)) + 1
            else:
                assert background is not None
                sorted_dists, nk = background
                threshold = float(input_dict["p_value"]) * nk
                num_called = 0
                for i, j in enumerate(order):
                    query = torch.tensor([float(dist[j])], device=sorted_dists.device, dtype=sorted_dists.dtype)
                    rank = int(torch.searchsorted(sorted_dists[j], query).item())
                    if rank <= threshold or i == 0:
                        num_called += 1
                    else:
                        break
            predictions.append({"predicted_ecs": nearest[:num_called], "nearest_ecs": nearest})
        return {"predictions": predictions}


_model: CLEANModel | None = None


def dispatch(input_dict: dict[str, Any]) -> dict[str, Any]:
    """Entry point for both persistent-worker and one-shot execution."""
    global _model
    if _model is None or _model.model_checkpoint != input_dict["model_checkpoint"]:
        _model = CLEANModel(input_dict["model_checkpoint"])
    operation = input_dict["operation"]
    if operation == "predict":
        return _model.predict(input_dict)
    raise ValueError(f"clean: unknown operation {operation!r}; valid: ['predict']")


def to_device(device: str) -> dict[str, Any]:
    """Move the model to the specified device (called by DeviceManager)."""
    if _model is not None and _model._loaded:
        _model.to_device(device)
        return {"success": True, "device": device}
    return {"success": True, "device": device, "note": "model not loaded yet"}


def get_memory_stats() -> dict[str, Any]:
    """Report GPU memory usage (called by DeviceManager)."""
    from standalone_helpers import get_pytorch_memory_stats

    device = _model.device if _model is not None else 0
    return get_pytorch_memory_stats(device)  # type: ignore[no-any-return]


if __name__ == "__main__":
    with open(sys.argv[1]) as f:
        payload = json.load(f)
    result = dispatch(payload)
    with open(sys.argv[2], "w") as f:
        json.dump(result, f)
