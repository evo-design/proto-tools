<a href="https://bio-pro.mintlify.app/tools/sequence-scoring/legnet-lentimpra"><img align="right" src="https://img.shields.io/badge/View_Docs-046e7a?style=flat-square&logo=readthedocs&logoColor=white" alt="View Docs"></a><a href="examples/example.ipynb"><img align="right" src="https://img.shields.io/badge/Example_Notebook-2e7d32?style=flat-square&logo=data:image/svg+xml;base64,PHN2ZyB4bWxucz0iaHR0cDovL3d3dy53My5vcmcvMjAwMC9zdmciIHZpZXdCb3g9IjAgMCAyNCAyNCIgZmlsbD0ibm9uZSIgc3Ryb2tlPSJ3aGl0ZSIgc3Ryb2tlLXdpZHRoPSIyIiBzdHJva2UtbGluZWNhcD0icm91bmQiIHN0cm9rZS1saW5lam9pbj0icm91bmQiPjxwYXRoIGQ9Ik0yIDNoNmE0IDQgMCAwIDEgNCA0djE0YTMgMyAwIDAgMC0zLTNIMnoiLz48cGF0aCBkPSJNMjIgM2gtNmE0IDQgMCAwIDAtNCA0djE0YTMgMyAwIDAgMSAzLTNoN3oiLz48L3N2Zz4=" alt="Example Notebook"></a>

# MPRA-LegNet lentiMPRA

> [!NOTE]
> **License:** MPRA-LegNet lentiMPRA uses MIT for code and CC-BY-4.0 for model weights and may require explicit attribution when utilized. Please refer to the [code license](https://github.com/autosome-ru/human_legnet/blob/main/LICENSE) and [model weights license](https://zenodo.org/records/10558183) for full terms. The architecture is re-implemented from [human_legnet](https://github.com/autosome-ru/human_legnet); the checkpoints come from Zenodo [record 10558183](https://zenodo.org/records/10558183).

## Overview

MPRA-LegNet predicts the activity of 200 bp human regulatory elements in a lentiviral massively parallel reporter assay (lentiMPRA) in HepG2, K562 and WTC11 cells. It is the variant of [LegNet](https://github.com/autosome-ru/LegNet) that Agarwal et al. trained on their lentiMPRA of more than 680,000 candidate cis-regulatory elements ([human_legnet](https://github.com/autosome-ru/human_legnet)). Use it to rank candidate enhancers, promoters and silencers by predicted activity in each cell type, or as an independent check on episomal-MPRA models such as Malinois.

## Background

Agarwal et al. ([2025](https://doi.org/10.1038/s41586-024-08430-9)) tested promoters, potential enhancers and controls with lentiMPRA, a [massively parallel reporter assay](https://en.wikipedia.org/wiki/Massively_parallel_reporter_assay) in which each 200 bp element is integrated into the genome upstream of a minimal promoter and a barcoded reporter. The activity of an element is the log2 ratio of its reporter RNA to its integrated DNA. Each element was synthesized in both orientations between fixed 15 nt adapters, so every library sequence is 230 bp, and the libraries were assayed in the hepatocyte line HepG2, the erythroleukemia line K562 and the induced pluripotent stem cell line WTC11 (about 61,000, 98,000 and 23,000 elements respectively).

MPRA-LegNet ([Penzar et al., 2023](https://doi.org/10.1093/bioinformatics/btad457) for the LegNet architecture) is a compact EfficientNet-style convolutional network. For each cell type the authors ran 10-fold cross-validation over elements, training one model for every ordered pair of test and validation folds: 90 models per cell type. Both orientations of an element share a fold, and folds are random over elements, not held-out chromosomes. Averaging the nine models that held out a fold, the published held-out Pearson correlation with measured activity is 0.83 in HepG2, 0.87 in K562 and 0.79 in WTC11 (mean over the 10 test folds, Supplementary Table 8 of the paper). That is above MPRAnn and Sei in HepG2 and K562, level with Enformer in HepG2 and above it in K562, and below Enformer and Sei in WTC11.

## Tools

### MPRA-LegNet lentiMPRA Activity (`legnet_lentimpra-score`)

Predicts the lentiMPRA log2(RNA/DNA) activity of each sequence in the requested cell types, averaging the forward and reverse-complement strands over the cell type's cross-validation models as upstream does.

#### Applications

Use this tool to score designed or natural human regulatory elements for activity, or for cell-type specificity by contrasting cell types, before testing them in a reporter assay. Because it was trained on an integrated (lentiviral) assay and a different library, it is a useful second opinion on models trained on episomal MPRAs.

#### Usage Tips

- **Pass the 200 bp element without adapters.** `add_adapters` (on by default) wraps each sequence in the 15 nt lentiMPRA adapters (`AGGACCGGATCAACT` ... `CATTGCGTGAACCGA`), giving the 230 bp the models were trained on. Turn it off only for sequences that already include them. Other lengths run, since the network ends in global average pooling, but upstream warns that accuracy drops away from 230 bp.
- **`test_fold` gives held-out predictions for the training library.** By default each cell type averages all 90 models, which suits new sequences. For a sequence from the Agarwal library, set `test_fold` to the fold it was assigned to (Supplementary Table 8 of the paper, or the fold column in the human_legnet datasets) so that only the nine models that never trained on it are averaged.
- **Orientation matters.** The assay measures each orientation separately and the prediction is for the sequence as given. The published per-element predictions average both orientations of the element and are recorded as twice that average, so divide them by 2 to compare with this tool.
- **Values are on the measured log2(RNA/DNA) scale of each cell type.** Compare cell types with care: the three libraries were measured separately and their activity distributions differ.

## Toolkit Notes

<a href="https://bio-pro.mintlify.app/tools/guides/tool-persistence"><img src="https://img.shields.io/badge/Tool_Persistence_→-046e7a?style=flat-square&logo=readthedocs&logoColor=white" alt="Tool Persistence guide"></a> <a href="https://bio-pro.mintlify.app/tools/guides/device-management"><img src="https://img.shields.io/badge/Device_Management_→-046e7a?style=flat-square&logo=readthedocs&logoColor=white" alt="Device Management guide"></a> <a href="https://bio-pro.mintlify.app/tools/guides/parallel-execution"><img src="https://img.shields.io/badge/Parallel_Execution_→-046e7a?style=flat-square&logo=readthedocs&logoColor=white" alt="Parallel Execution guide"></a> <a href="https://bio-pro.mintlify.app/tools/guides/cloud-inference"><img src="https://img.shields.io/badge/Cloud_Inference_→-046e7a?style=flat-square&logo=readthedocs&logoColor=white" alt="Cloud Inference guide"></a>

These apply to every MPRA-LegNet tool in this toolkit (`legnet_lentimpra-score`).

- **Small models, many of them.** Each checkpoint has about 1.3 million parameters (0.9 million for WTC11); a call with all three cell types runs 270 models on both strands. A GPU is fastest, and `device="cpu"` is practical for hundreds of sequences.
- **Weights are provisioned automatically.** Environment setup downloads the authors' 3.5 GB `final_dump.zip` from Zenodo once, checks its SHA-256, extracts the 270 checkpoints and three `config.json` files (WTC11 uses smaller kernels than HepG2 and K562) into the managed model cache, and deletes the zip.
- **Full-precision inference.** Upstream's prediction scripts run under 16-bit mixed precision on a GPU; this toolkit runs in float32. On the reference elements the two differ by at most 3e-4.

## References

- Agarwal, V. et al. Massively parallel characterization of transcriptional regulatory elements. *Nature* 639, 411-420 (2025). DOI: [10.1038/s41586-024-08430-9](https://doi.org/10.1038/s41586-024-08430-9)
- Penzar, D. et al. LegNet: a best-in-class deep learning model for short DNA regulatory regions. *Bioinformatics* 39, btad457 (2023). DOI: [10.1093/bioinformatics/btad457](https://doi.org/10.1093/bioinformatics/btad457)
- Trained models, fold assignments and benchmarks: [Zenodo record 10558183](https://zenodo.org/records/10558183)
