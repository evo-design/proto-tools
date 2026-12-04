"""ENCODE ChromBPNet and BPNet model collections, their bundled catalogs, and model-name resolution."""

import csv
import difflib
import functools
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

CHROMBPNET_CONTEXT = 2114
CHROMBPNET_OUTPUT = 1000
CHROMBPNET_OUTPUT_FLANK = (CHROMBPNET_CONTEXT - CHROMBPNET_OUTPUT) // 2
CHROMBPNET_FOLDS = (0, 1, 2, 3, 4)
HF_ORGANIZATION = "kundajelab"

ChromBPNetCollectionKey = Literal["chrombpnet", "bpnet"]
ChromBPNetFold = Literal[0, 1, 2, 3, 4]
ChromBPNetVariant = Literal["chrombpnet_nobias", "chrombpnet", "bias_scaled"]

CATALOG_COLUMNS = [
    "repo",
    "revision",
    "experiment_accession",
    "annotation_accession",
    "assay",
    "target",
    "biosample",
    "qc",
]

_ACCESSION = re.compile(r"^ENCSR\d{3}[A-Z]{3}$")


@dataclass(frozen=True)
class ChromBPNetCollection:
    """One family of ENCODE models, each in its own ``kundajelab`` Hugging Face repository.

    Attributes:
        key (str): Collection name (``"chrombpnet"`` or ``"bpnet"``).
        label (str): Human-readable model family.
        repo_prefix (str): Repository name prefix shared by every model of the collection.
        checkpoint_template (str): Path of one fold's ``.h5`` inside a repository (or a local
            model directory), formatted with ``fold``, ``variant`` and ``accession``.
        variants (tuple[str, ...]): Model variants stored per fold.
        catalog_file (str): Bundled catalog CSV next to this module.
        default_model (str): Repository the tool runs when no model is named.
    """

    key: str
    label: str
    repo_prefix: str
    checkpoint_template: str
    variants: tuple[str, ...]
    catalog_file: str
    default_model: str

    def checkpoint_filename(self, accession: str, fold: int, variant: str) -> str:
        """Return the repository-relative path of one fold's ``.h5`` file."""
        return self.checkpoint_template.format(accession=accession, fold=fold, variant=variant)


CHROMBPNET_COLLECTIONS: dict[str, ChromBPNetCollection] = {
    "chrombpnet": ChromBPNetCollection(
        key="chrombpnet",
        label="ChromBPNet",
        repo_prefix="encode-chrombpnet-",
        checkpoint_template="fold_{fold}/model.{variant}.fold_{fold}.{accession}.h5",
        variants=("chrombpnet_nobias", "chrombpnet", "bias_scaled"),
        catalog_file="chrombpnet_catalog.csv",
        default_model="encode-chrombpnet-DNASE-K562-ENCSR000EOT-ENCSR296UHQ",
    ),
    "bpnet": ChromBPNetCollection(
        key="bpnet",
        label="BPNet",
        repo_prefix="encode-bpnet-",
        checkpoint_template="fold_{fold}/model.h5",
        variants=("bpnet",),
        catalog_file="bpnet_catalog.csv",
        default_model="encode-bpnet-CTCF-ChIP-seq-K562-ENCSR000EGM-ENCSR957ZSR",
    ),
}


class ChromBPNetCatalogEntry(BaseModel):
    """One ENCODE model in a bundled catalog.

    Attributes:
        repo (str): Repository name under ``kundajelab`` on Hugging Face.
        revision (str): Pinned repository commit the toolkit downloads.
        experiment_accession (str): ENCODE experiment the model was trained on.
        annotation_accession (str): ENCODE model annotation of that experiment.
        assay (str): ``"ATAC-seq"``, ``"DNase-seq"`` or ``"ChIP-seq"``.
        target (str): ChIP-seq target (BPNet); empty for accessibility models.
        biosample (str): Biosample as named in the repository.
        qc (str): ``;``-separated QC tags of the repository (BPNet), such as ``passed``.
    """

    # Entries are shared process-wide by the cached catalog.
    model_config = ConfigDict(frozen=True)

    repo: str = Field(title="Repository", description="Repository name under kundajelab on Hugging Face")
    revision: str = Field(title="Revision", description="Pinned repository commit")
    experiment_accession: str = Field(title="Experiment", description="ENCODE experiment accession")
    annotation_accession: str = Field(title="Annotation", description="ENCODE model annotation accession")
    assay: str = Field(title="Assay", description="ATAC-seq, DNase-seq or ChIP-seq")
    target: str = Field(title="Target", description="ChIP-seq target (BPNet); empty for accessibility")
    biosample: str = Field(title="Biosample", description="Biosample as named in the repository")
    qc: str = Field(title="QC", description="QC tags of the repository, if any")

    @property
    def hf_repo(self) -> str:
        """Return the full Hugging Face repository id."""
        return f"{HF_ORGANIZATION}/{self.repo}"


@functools.cache
def load_catalog(collection: str) -> dict[str, ChromBPNetCatalogEntry]:
    """Return the bundled catalog of a collection, keyed by repository name.

    Args:
        collection (str): ``"chrombpnet"`` or ``"bpnet"``.

    Returns:
        dict[str, ChromBPNetCatalogEntry]: Catalog entries keyed by repository name.
    """
    path = Path(__file__).with_name(CHROMBPNET_COLLECTIONS[collection].catalog_file)
    with open(path, newline="") as handle:
        rows = csv.DictReader(line for line in handle if not line.startswith("#"))
        entries = [ChromBPNetCatalogEntry(**row) for row in rows]
    return {entry.repo: entry for entry in entries}


@functools.cache
def _accession_index(collection: str) -> dict[str, str]:
    """Map every experiment and annotation accession of a collection to its repository."""
    index: dict[str, str] = {}
    for entry in load_catalog(collection).values():
        for accession in (entry.experiment_accession, entry.annotation_accession):
            if accession in index and index[accession] != entry.repo:
                raise ValueError(f"accession {accession} names two {collection} models")
            index[accession] = entry.repo
    return index


def catalog_entry(model: str, collection: str) -> ChromBPNetCatalogEntry | None:
    """Return the catalog entry a model name resolves to, or ``None`` for a local path.

    A name is a repository name (with or without the ``kundajelab/`` prefix) or the ENCODE
    experiment or annotation accession of a model in the collection. Anything else is a path.

    Args:
        model (str): ``model_checkpoint`` value.
        collection (str): Collection the name must belong to.

    Returns:
        ChromBPNetCatalogEntry | None: The named model, or ``None`` when ``model`` is a path.

    Raises:
        ValueError: If ``model`` looks like a name but is not a model of the collection.
    """
    name = model.removeprefix(f"{HF_ORGANIZATION}/")
    catalog = load_catalog(collection)
    if name in catalog:
        return catalog[name]
    if _ACCESSION.match(name):
        repo = _accession_index(collection).get(name)
        if repo is None:
            raise ValueError(f"no {collection} model in the bundled catalog has ENCODE accession {name!r}")
        return catalog[repo]
    if "/" in name or not name.startswith("encode-"):
        return None
    for key, spec in CHROMBPNET_COLLECTIONS.items():
        if key != collection and name.startswith(spec.repo_prefix):
            raise ValueError(f"{name!r} is a {spec.label} model; run it with the {spec.label} tool")
    close = difflib.get_close_matches(name, list(catalog), n=3, cutoff=0.8)
    hint = f"; did you mean {', '.join(close)}?" if close else ""
    raise ValueError(f"{name!r} is not a model in the bundled {collection} catalog{hint}")


def resolve_local_model(model: str) -> str:
    """Validate a local model directory or ``.h5`` file and return its absolute path.

    Raises:
        ValueError: If the path does not exist, or is a file other than ``.h5``.
    """
    path = Path(model).expanduser()
    if not path.exists():
        raise ValueError(f"{model!r} is neither a model name in the bundled catalog nor an existing path")
    if path.is_file() and path.suffix != ".h5":
        raise ValueError(f"{model!r} is a file but not a Keras .h5 model")
    return str(path.resolve())


def local_fold_files(model_dir: str, collection: str, folds: list[int], variant: str) -> list[str]:
    """Return one ``.h5`` path per requested fold of a local model directory.

    The directory has the layout of a ``kundajelab`` repository: ``fold_N/model.h5`` (BPNet) or
    ``fold_N/model.<variant>.fold_N.<accession>.h5`` (ChromBPNet).

    Raises:
        ValueError: If a requested fold has no file, or more than one, for the variant.
    """
    spec = CHROMBPNET_COLLECTIONS[collection]
    files = []
    for fold in folds:
        pattern = spec.checkpoint_filename("*", fold, variant)
        matches = sorted(Path(model_dir).glob(pattern))
        if len(matches) != 1:
            raise ValueError(f"expected one {pattern} under {model_dir}, found {len(matches)}")
        files.append(str(matches[0]))
    return files
