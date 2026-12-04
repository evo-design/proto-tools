<a href="https://bio-pro.mintlify.app/tools/sequence-scoring/chrombpnet"><img align="right" src="https://img.shields.io/badge/View_Docs-046e7a?style=flat-square&logo=readthedocs&logoColor=white" alt="View Docs"></a><a href="examples/example.ipynb"><img align="right" src="https://img.shields.io/badge/Example_Notebook-2e7d32?style=flat-square&logo=data:image/svg+xml;base64,PHN2ZyB4bWxucz0iaHR0cDovL3d3dy53My5vcmcvMjAwMC9zdmciIHZpZXdCb3g9IjAgMCAyNCAyNCIgZmlsbD0ibm9uZSIgc3Ryb2tlPSJ3aGl0ZSIgc3Ryb2tlLXdpZHRoPSIyIiBzdHJva2UtbGluZWNhcD0icm91bmQiIHN0cm9rZS1saW5lam9pbj0icm91bmQiPjxwYXRoIGQ9Ik0yIDNoNmE0IDQgMCAwIDEgNCA0djE0YTMgMyAwIDAgMC0zLTNIMnoiLz48cGF0aCBkPSJNMjIgM2gtNmE0IDQgMCAwIDAtNCA0djE0YTMgMyAwIDAgMSAzLTNoN3oiLz48L3N2Zz4=" alt="Example Notebook"></a>

# ChromBPNet

> [!NOTE]
> **License:** ChromBPNet is open source and free for academic and commercial use under an MIT license and may require explicit attribution when utilized. Please refer to [the license](https://github.com/kundajelab/chrombpnet/blob/master/LICENSE) for full terms.

## Overview

This toolkit runs the ENCODE atlas of base-resolution models from the [Kundaje Lab](https://github.com/kundajelab/chrombpnet): 1,512 [ChromBPNet](https://github.com/kundajelab/chrombpnet) models of chromatin accessibility (DNase-seq and ATAC-seq) and 2,339 [BPNet](https://github.com/kundajelab/bpnet-refactor) models of transcription factor ChIP-seq, each trained on one ENCODE experiment with five cross-validation folds. It predicts how many reads a 2,114 bp DNA sequence would receive in that experiment, averaged over folds, and optionally where in the central 1,000 bp they fall.

## Background

BPNet ([Avsec et al., 2021](https://doi.org/10.1038/s41588-021-00782-6)) is a dilated convolutional network that reads one-hot DNA and predicts two things over a central output window: a profile head (the shape of the read distribution, one logit per base and strand) and a count head (the log of the total reads plus one). Multiplying the softmaxed profile by the expected total gives predicted reads per base. ChromBPNet ([Pampari et al., 2024](https://doi.org/10.1101/2024.12.25.630221)) applies the same architecture to ATAC-seq and DNase-seq, and factors out the enzyme's own sequence preference: a small bias model learns Tn5 or DNase I cleavage bias, and a second network trained alongside it explains the rest. That bias-corrected network (`chrombpnet_nobias`) is the one to use for biological questions, such as whether a designed element opens chromatin in a cell type.

As part of ENCODE 4, the Kundaje Lab trained these models across ENCODE's accessibility and TF ChIP-seq experiments on GRCh38 and released them as public Hugging Face repositories (`kundajelab/encode-chrombpnet-*`, `kundajelab/encode-bpnet-*`), described in [Yun et al., 2026](https://doi.org/10.5281/zenodo.17123347). A model reflects one assay in one biosample (and one target, for BPNet), so choose models by experiment.

## Tools

### ChromBPNet Accessibility (`chrombpnet-accessibility`)

Predicts DNase-seq or ATAC-seq read counts for DNA sequences with one ENCODE ChromBPNet model, averaged over its folds.

#### Applications

Use this tool to rank designed regulatory elements by predicted accessibility in a chosen cell type, compare the same sequence across cell types by running several models, or score variants of an element in its genomic context.

#### Usage Tips

- **Name the model by experiment.** `model_checkpoint` takes the repository name (`encode-chrombpnet-ATAC-HepG2-ENCSR042AWH-ENCSR616TYK`) or its ENCODE experiment or annotation accession (`ENCSR042AWH`); the bundled `chrombpnet_catalog.csv` lists every model with its assay and biosample.
- **Keep the bias-corrected variant for biology.** The default `model_variant="chrombpnet_nobias"` removes the enzyme's sequence bias; `chrombpnet` predicts the observed signal including bias, and `bias_scaled` predicts the bias alone, which helps check whether a high score comes from Tn5 or DNase I motifs.
- **Short sequences need an explicit padding.** The models read exactly 2,114 bp. With `padding="none"` (default) other lengths are rejected; `"n"` centers the sequence in Ns, and `"repeat"` tiles it. A real genomic flank is usually the better background: embed the design in its 2,114 bp context yourself. `core_counts` reports the reads predicted over the sequence itself.
- **Compare counts within one model.** Read depth differs between experiments, so a log count from one model is not on the scale of another.

### BPNet TF ChIP-seq (`chrombpnet-bpnet`)

Predicts transcription factor ChIP-seq read counts for DNA sequences with one ENCODE BPNet model, averaged over its folds.

#### Applications

Use this tool to score whether a sequence carries binding sites a factor occupies in a cell type, compare designs for gaining or losing a factor's binding, or check a design for off-target factors.

#### Usage Tips

- **Name the model by factor and cell.** `model_checkpoint` takes the repository name (`encode-bpnet-MAFK-ChIP-seq-GM12878-ENCSR000DYV-ENCSR538HRY`) or an ENCODE accession; the bundled `bpnet_catalog.csv` lists every model with its target, biosample and QC tag.
- **The control input is zero.** ENCODE BPNet models take the experiment's input-DNA control as a second input; this tool passes an all-zero control, as the model cards allow, so predictions are the sequence's own contribution.
- **Profiles are stranded.** With `return_profile=True` each result carries plus- and minus-strand probabilities that together sum to 1.

## Toolkit Notes

<a href="https://bio-pro.mintlify.app/tools/guides/tool-persistence"><img src="https://img.shields.io/badge/Tool_Persistence_→-046e7a?style=flat-square&logo=readthedocs&logoColor=white" alt="Tool Persistence guide"></a> <a href="https://bio-pro.mintlify.app/tools/guides/device-management"><img src="https://img.shields.io/badge/Device_Management_→-046e7a?style=flat-square&logo=readthedocs&logoColor=white" alt="Device Management guide"></a> <a href="https://bio-pro.mintlify.app/tools/guides/parallel-execution"><img src="https://img.shields.io/badge/Parallel_Execution_→-046e7a?style=flat-square&logo=readthedocs&logoColor=white" alt="Parallel Execution guide"></a> <a href="https://bio-pro.mintlify.app/tools/guides/cloud-inference"><img src="https://img.shields.io/badge/Cloud_Inference_→-046e7a?style=flat-square&logo=readthedocs&logoColor=white" alt="Cloud Inference guide"></a>

These apply to every tool in this toolkit (`chrombpnet-accessibility`, `chrombpnet-bpnet`).

- **How `model_checkpoint` resolves.** The value is checked in this order: (1) a repository name in the tool's bundled catalog (`chrombpnet_catalog.csv` or `bpnet_catalog.csv`), with or without the `kundajelab/` prefix; (2) an ENCODE accession (`ENCSR...`) matching a catalog row's experiment or annotation accession; (3) otherwise, a value containing `/` or not starting with `encode-` is a local path (a model directory or one `.h5`). A catalog-style name missing from the catalog is an error with close-match suggestions, and a name from the other tool's catalog points you to that tool. No models are bundled; the catalog maps each name to a pinned Hugging Face commit. To refresh the catalogs (new models or new commits), run `python scripts/build_chrombpnet_catalog.py --collection chrombpnet` and `--collection bpnet`, which list the `kundajelab` repositories through the Hugging Face API and rewrite the CSVs.
- **Models download on first use.** A catalog model's fold files are fetched from Hugging Face at the commit pinned in the catalog into the managed model cache, laid out as `<repo>/fold_N/...`; a ChromBPNet variant is about 25 MB per fold, a BPNet model about 0.5 MB. To reuse models you have already downloaded, point `PROTO_CHROMBPNET_WEIGHTS_DIR` at a directory with that layout.
- **Your own models work locally.** `model_checkpoint` also takes a local model directory with the same layout (`fold_N/model.<variant>.fold_N.<accession>.h5` or `fold_N/model.h5`) or a single Keras `.h5` file with a 2,114 bp input and a 1,000 bp output; remote devices reject paths.
- **Fold averaging.** `log_counts` is the mean of the folds' log counts; `counts` and `core_counts` average each fold's `expm1` of its log count; profiles are averaged as probabilities. `fold_log_counts` keeps each fold's value.
- **TensorFlow 2.15.** The ENCODE models are Keras 2 `.h5` files, so the environment pins TensorFlow 2.15 on Python 3.11. A GPU is used when one is visible; CPU works for modest batches.
- **Licenses.** BPNet code is MIT ([bpnet-refactor license](https://github.com/kundajelab/bpnet-refactor/blob/master/LICENSE)); the ENCODE ChromBPNet and BPNet models on Hugging Face are MIT and trained on ENCODE data released without restrictions ([ENCODE data use policy](https://www.encodeproject.org/about/data-use-policy/)). No upstream code or weights are bundled.
- **Human GRCh38 only.** Every model was trained on human ENCODE data.
