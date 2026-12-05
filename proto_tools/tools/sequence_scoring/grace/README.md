<a href="https://bio-pro.mintlify.app/tools/sequence-scoring/grace"><img align="right" src="https://img.shields.io/badge/View_Docs-046e7a?style=flat-square&logo=readthedocs&logoColor=white" alt="View Docs"></a><a href="examples/example.ipynb"><img align="right" src="https://img.shields.io/badge/Example_Notebook-2e7d32?style=flat-square&logo=data:image/svg+xml;base64,PHN2ZyB4bWxucz0iaHR0cDovL3d3dy53My5vcmcvMjAwMC9zdmciIHZpZXdCb3g9IjAgMCAyNCAyNCIgZmlsbD0ibm9uZSIgc3Ryb2tlPSJ3aGl0ZSIgc3Ryb2tlLXdpZHRoPSIyIiBzdHJva2UtbGluZWNhcD0icm91bmQiIHN0cm9rZS1saW5lam9pbj0icm91bmQiPjxwYXRoIGQ9Ik0yIDNoNmE0IDQgMCAwIDEgNCA0djE0YTMgMyAwIDAgMC0zLTNIMnoiLz48cGF0aCBkPSJNMjIgM2gtNmE0IDQgMCAwIDAtNCA0djE0YTMgMyAwIDAgMSAzLTNoN3oiLz48L3N2Zz4=" alt="Example Notebook"></a>

# GRACE

> [!NOTE]
> **License:** GRACE uses MIT for both code and model weights. Please refer to the [license](https://github.com/Jingyu-Fan/GRACE/blob/3e44cd75beaa58758e2e8ea5d1b77326860dfa0e/LICENSE) for full terms. The MPRA tables in the same repository are the paper's supplementary data (CC-BY-NC-ND-4.0); this toolkit does not download them.

## Overview

GRACE (genome regulatory analysis of simple and composite transcriptional elements) predicts the transcriptional activity of 30 bp DNA elements carrying transcription factor (TF) motifs and motif pairs, as measured by a massively parallel reporter assay (MPRA) in the human cell lines K562 and GM12878. It was trained on the TF-motif MPRA of Fan et al. ([2026](https://doi.org/10.1038/s41586-026-11356-z)), which tested composite elements (two motifs at a fixed spacing and orientation), single motifs, and their mutants. Use it to score designed or natural 30-mers for activity, compare motif arrangements, or estimate the effect of single-base changes on a short element.

## Background

A composite element is a pair of TF motifs whose arrangement (orientation and spacing) matters for cooperative binding or activity. Fan et al. found stereospecifically enriched motif pairs in open chromatin with CEseek, then synthesized about 54,000 30 bp elements (the original genomic 30-mer for each candidate, versions with the left, right or both motifs mutated, and single-motif controls) between fixed adapters and measured each element's reporter RNA over plasmid DNA with DESeq2 in K562, GM12878 and Jurkat cells. The activity is a log2 fold change.

GRACE combines convolution filters of widths 1 to 9 (with batch normalization) with a one-layer transformer encoder whose attention is restricted to a local window, and a linear head on the mean-pooled embedding. During training each element was padded with random sequence to 50 bp at a random offset, and the targets were standardized; at prediction time the element sits between 10 bp of each library adapter. One model was released for each of K562 and GM12878 (none for Jurkat). On held-out test sequences the paper reports Pearson r = 0.813 in K562 and 0.802 in GM12878 (Fig. 4b and Extended Data Fig. 4a).

## Tools

### GRACE Composite Element MPRA Activity (`grace-score`)

Predicts the MPRA log2 fold change of each 30 bp element in the requested cell types.

#### Applications

Use this tool to rank candidate composite elements or motif arrangements for activity in K562 or GM12878, to compare the two cell types, or to run in silico mutagenesis on a short element (the paper builds contribution maps this way). It is most reliable close to the library it was trained on: 30-mers of mouse open-chromatin sequence carrying one or two known TF motifs.

#### Usage Tips

- **Pass exactly 30 bp, without adapters.** The worker adds 10 bp of the library's adapters on each side (`CCGCTTGACG` before and `CACTGCGGCT` after, giving the 50 bp window the models expect), as upstream prediction does. Other lengths are rejected because the released models were trained and evaluated only on 30-mers.
- **Values are log2 fold change on each cell type's measured scale.** The model predicts standardized activity; it is mapped back with the mean and standard deviation of that cell type's training table, as GRACE's data module defines them. The two cell types were measured separately and K562 activities span a wider range, so compare cell types by rank rather than raw value.
- **`reverse_complement` (on by default) averages both strands.** Each flanked element is scored together with its reverse complement and the two predictions are averaged, as upstream's predictor does when asked to. Turn it off to score the given strand only.
- **Library sequences were mostly in training.** The paper's split (column `subset` of the GRACE repository tables) holds out about 4,000 sequences per cell type for validation and as many for test; any other library sequence was trained on.

## Toolkit Notes

<a href="https://bio-pro.mintlify.app/tools/guides/tool-persistence"><img src="https://img.shields.io/badge/Tool_Persistence_→-046e7a?style=flat-square&logo=readthedocs&logoColor=white" alt="Tool Persistence guide"></a> <a href="https://bio-pro.mintlify.app/tools/guides/device-management"><img src="https://img.shields.io/badge/Device_Management_→-046e7a?style=flat-square&logo=readthedocs&logoColor=white" alt="Device Management guide"></a> <a href="https://bio-pro.mintlify.app/tools/guides/parallel-execution"><img src="https://img.shields.io/badge/Parallel_Execution_→-046e7a?style=flat-square&logo=readthedocs&logoColor=white" alt="Parallel Execution guide"></a> <a href="https://bio-pro.mintlify.app/tools/guides/cloud-inference"><img src="https://img.shields.io/badge/Cloud_Inference_→-046e7a?style=flat-square&logo=readthedocs&logoColor=white" alt="Cloud Inference guide"></a>

These apply to every GRACE tool in this toolkit (`grace-score`).

- **Small models.** Each checkpoint has about 1.3 million parameters; `device="cpu"` scores thousands of 30-mers in seconds, and a GPU is faster for large batches.
- **Upstream code, legacy model class.** Environment setup installs GRACE from GitHub at a pinned commit and downloads the two checkpoints from the same commit, checking their SHA-256. The checkpoints hold the weights of upstream's `TFMPRAModel` (`grace.model.grace_legacy`: batch normalization and GELU after each convolution), which is what this toolkit loads. The `GraceModel` class shown in the upstream README has no batch normalization and uses ReLU, so loading these checkpoints into it (upstream `load_model` drops the unmatched tensors without an error) gives different predictions.
- **Deterministic.** Prediction uses fixed adapter flanks, so the random flanks used in training play no part.

## References

- Fan, J. et al. Expanding the lexicon of composite elements in the gene regulatory code. *Nature* (2026). DOI: [10.1038/s41586-026-11356-z](https://doi.org/10.1038/s41586-026-11356-z)
- GRACE code and trained models: [Jingyu-Fan/GRACE](https://github.com/Jingyu-Fan/GRACE) (commit `3e44cd75`)
