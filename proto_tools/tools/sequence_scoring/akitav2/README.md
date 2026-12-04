<a href="https://bio-pro.mintlify.app/tools/sequence-scoring/akitav2"><img align="right" src="https://img.shields.io/badge/View_Docs-046e7a?style=flat-square&logo=readthedocs&logoColor=white" alt="View Docs"></a><a href="examples/example.ipynb"><img align="right" src="https://img.shields.io/badge/Example_Notebook-2e7d32?style=flat-square&logo=data:image/svg+xml;base64,PHN2ZyB4bWxucz0iaHR0cDovL3d3dy53My5vcmcvMjAwMC9zdmciIHZpZXdCb3g9IjAgMCAyNCAyNCIgZmlsbD0ibm9uZSIgc3Ryb2tlPSJ3aGl0ZSIgc3Ryb2tlLXdpZHRoPSIyIiBzdHJva2UtbGluZWNhcD0icm91bmQiIHN0cm9rZS1saW5lam9pbj0icm91bmQiPjxwYXRoIGQ9Ik0yIDNoNmE0IDQgMCAwIDEgNCA0djE0YTMgMyAwIDAgMC0zLTNIMnoiLz48cGF0aCBkPSJNMjIgM2gtNmE0IDQgMCAwIDAtNCA0djE0YTMgMyAwIDAgMSAzLTNoN3oiLz48L3N2Zz4=" alt="Example Notebook"></a>

# AkitaV2

> [!NOTE]
> **License:** AkitaV2 is open source and free for academic and commercial use under an Apache-2.0 license and may require explicit attribution when utilized. Please refer to [the license](https://github.com/calico/basenji/blob/06ce5d387e20b47184d05433b3983163c5f923cd/LICENSE) for full terms.

## Overview

[AkitaV2](https://github.com/calico/basenji/tree/master/manuscripts/akita/v2) from the [Fudenberg Lab](https://github.com/Fudenberg-Research-Group) and [Calico](https://www.calicolabs.com/) predicts 3D genome folding from DNA sequence alone. Given 1,310,720 bp of sequence it predicts Hi-C and Micro-C contact maps of the central 1 Mb at 2,048 bp resolution, for five human or six mouse cell types.

## Background

Chromosomes fold into loops and topologically associating domains (TADs), largely through loop extrusion by cohesin that stalls at convergently oriented CTCF sites. Chromosome conformation capture ([Hi-C](https://en.wikipedia.org/wiki/Chromosome_conformation_capture)) measures this folding as a matrix of contact frequencies between genomic bins. Akita ([Fudenberg et al., 2020](https://doi.org/10.1038/s41592-020-0958-x)) showed that a convolutional network can predict these maps from sequence. AkitaV2 ([Smaruj et al., 2025](https://doi.org/10.1371/journal.pcbi.1012824)) is trained jointly on human and mouse data with a larger input window and a shared trunk with one output head per species. It reproduces CTCF orientation and spacing rules and is used to study how insertions, deletions and motif changes reshape folding.

Each map is the log of observed over distance-expected contacts, so positive values mark enriched contacts (TAD interiors, loop anchors) and negative values depleted ones (across boundaries). The model was trained with eight cross-validation folds, and each fold model (`f0c0` to `f7c0`) held out a different set of genomic regions.

### Learning Resources

- [Basenji akita/v2 manuscript page](https://github.com/calico/basenji/tree/master/manuscripts/akita/v2) (Calico) - model weights, training parameters and data processing.
- [akitaV2-analyses](https://github.com/Fudenberg-Research-Group/akitaV2-analyses) (Fudenberg Lab) - tutorials for in silico disruption and insertion experiments with AkitaV2.

## Tools

### AkitaV2 Contact Map Prediction (`akitav2-predict`)

Predicts contact maps for sequences of exactly 1,310,720 bp. Each `AkitaV2Prediction` holds, per target cell type, the upper triangle of the 512 x 512 map above diagonal offset 2 (130,305 values in `numpy.triu_indices` order). `to_matrix(target)` returns the dense symmetric map.

#### Applications

Use this to predict how a genomic window folds, or to score sequence edits by the change in predicted folding: compare the maps of a reference and a variant sequence, for example after deleting or inverting a CTCF site, inserting a boundary element, or designing a synthetic locus.

#### Usage Tips

- **The map covers the central 1,048,576 bp.** The model crops 64 bins (131,072 bp) from each end, so map bin `i` spans input positions `131072 + 2048*i` to `131072 + 2048*(i+1)`. `metadata["map_start_offset_bp"]` records the offset.
- **Pick the species head that matches your sequence.** `species="human"` predicts HFF, H1hESC, GM12878, IMR90 and HCT116 (hg38 data). `species="mouse"` predicts six mm10 Micro-C and Hi-C targets, listed in `targets`.
- **Average for stabler predictions.** `ensemble_rc=True` and `ensemble_shifts=[-1, 0, 1]` average over reverse-complement and shifted inputs, as in the AkitaV2 analyses, at 2x and 3x compute. Averaging several fold models (`model_checkpoint`) further reduces variance.
- **Score edits as map differences.** For a variant, subtract the reference map and summarise the difference, for example as its mean squared value. [akita_utils](https://github.com/Fudenberg-Research-Group/akita_utils) implements the disruption scores used in the AkitaV2 paper.

## Toolkit Notes

<a href="https://bio-pro.mintlify.app/tools/guides/tool-persistence"><img src="https://img.shields.io/badge/Tool_Persistence_→-046e7a?style=flat-square&logo=readthedocs&logoColor=white" alt="Tool Persistence guide"></a> <a href="https://bio-pro.mintlify.app/tools/guides/device-management"><img src="https://img.shields.io/badge/Device_Management_→-046e7a?style=flat-square&logo=readthedocs&logoColor=white" alt="Device Management guide"></a> <a href="https://bio-pro.mintlify.app/tools/guides/parallel-execution"><img src="https://img.shields.io/badge/Parallel_Execution_→-046e7a?style=flat-square&logo=readthedocs&logoColor=white" alt="Parallel Execution guide"></a> <a href="https://bio-pro.mintlify.app/tools/guides/cloud-inference"><img src="https://img.shields.io/badge/Cloud_Inference_→-046e7a?style=flat-square&logo=readthedocs&logoColor=white" alt="Cloud Inference guide"></a>

These apply to every AkitaV2 tool in this toolkit (`akitav2-predict`).

- **Runs on CPU.** The environment installs the CPU build of TensorFlow 2.15. One 1.3 Mb prediction takes a few seconds on 4 CPU cores, after a model load of about 2 seconds.
- **basenji is pinned and installed from source.** The model is built with calico/basenji at commit `06ce5d38`. basenji's modules have no `__init__.py`, so the environment adds the source tree to the venv with a `.pth` entry, the equivalent of upstream's `python setup.py develop`. TensorFlow 2.15 is the last release that still ships the `tensorflow.python.keras` module basenji imports.
- **All eight folds are downloaded.** Setup fetches each fold's params and human and mouse checkpoints (about 200 MB) from the public `basenji_hic` bucket and verifies their checksums.
- **Outputs are large.** Each sequence returns 5 or 6 x 130,305 floats. Export to `npz` rather than `json` for many sequences.
