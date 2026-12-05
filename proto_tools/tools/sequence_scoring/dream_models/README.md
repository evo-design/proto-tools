<a href="https://bio-pro.mintlify.app/tools/sequence-scoring/dream-models"><img align="right" src="https://img.shields.io/badge/View_Docs-046e7a?style=flat-square&logo=readthedocs&logoColor=white" alt="View Docs"></a><a href="examples/example.ipynb"><img align="right" src="https://img.shields.io/badge/Example_Notebook-2e7d32?style=flat-square&logo=data:image/svg+xml;base64,PHN2ZyB4bWxucz0iaHR0cDovL3d3dy53My5vcmcvMjAwMC9zdmciIHZpZXdCb3g9IjAgMCAyNCAyNCIgZmlsbD0ibm9uZSIgc3Ryb2tlPSJ3aGl0ZSIgc3Ryb2tlLXdpZHRoPSIyIiBzdHJva2UtbGluZWNhcD0icm91bmQiIHN0cm9rZS1saW5lam9pbj0icm91bmQiPjxwYXRoIGQ9Ik0yIDNoNmE0IDQgMCAwIDEgNCA0djE0YTMgMyAwIDAgMC0zLTNIMnoiLz48cGF0aCBkPSJNMjIgM2gtNmE0IDQgMCAwIDAtNCA0djE0YTMgMyAwIDAgMSAzLTNoN3oiLz48L3N2Zz4=" alt="Example Notebook"></a>

# DREAM Challenge Models

> [!NOTE]
> **License:** DREAM Challenge Models is open source and free for academic and commercial use under an MIT license and may require explicit attribution when utilized. Please refer to [the license](https://github.com/autosome-ru/LegNet/blob/main/LICENCE.md) for full terms. The network is re-implemented from [autosome-ru/LegNet](https://github.com/autosome-ru/LegNet), and the weights come from the same repository.

## Overview

This toolkit wraps sequence-to-expression models from the 2022 Random Promoter DREAM Challenge. Its first tool is [LegNet](https://github.com/autosome-ru/LegNet), the autosome.org model that won the challenge: it predicts how strongly an 80 bp random promoter region drives a yellow fluorescent protein reporter in yeast. Use it to rank designed yeast promoters, or as an independent check on other models trained on the same random-promoter data, such as the regLM regression model.

## Background

The Random Promoter DREAM Challenge ([Rafi et al., 2025](https://doi.org/10.1038/s41587-024-02414-w)) asked teams to predict expression from promoter sequence. The training data were about 6.7 million random 80 bp sequences, each cloned into a fixed promoter context upstream of a YFP reporter in *Saccharomyces cerevisiae* grown in chardonnay grape juice. Expression was measured by cell sorting and sequencing into 18 bins (0-17), following the gigantic parallel reporter assay of [de Boer et al. (2020)](https://doi.org/10.1038/s41587-019-0315-8). The 71,103 test sequences were measured separately and more precisely. They include native yeast promoters, random sequences, high- and low-expression designs, single-nucleotide variants, motif perturbations and tilings, and a "challenging" subset chosen to separate convolutional from biophysical models.

LegNet ([Penzar et al., 2023](https://doi.org/10.1093/bioinformatics/btad457)) is an EfficientNet-style convolutional network. It treats expression as soft classification over the 18 bins and predicts the expected bin. Its input is a 150 bp window: the plasmid sequence 5' of the random region, the region itself, and the 3' adapter. Two extra channels mark the reverse strand and integer-valued (singleton) training labels. It took first place in every subchallenge. On the public leaderboard (about 13% of the test set) the submitted model scored a weighted Pearson score of 0.829 and a weighted Spearman score of 0.860, as reported in the [autosome.org submission](https://github.com/de-Boer-Lab/random-promoter-dream-challenge-2022/tree/main/dream_submissions/autosome.org/code).

## Tools

### LegNet Yeast Promoter Expression (`dream-legnet-yeast`)

Predicts the expected expression bin (0-17) of each yeast promoter region. As upstream does, it averages the forward and reverse-complement strands of the 150 bp window.

#### Applications

Use this tool to score designed or natural yeast promoter regions for expression in the DREAM library context, to estimate variant effects as differences between predictions, or as a second opinion next to another model trained on the same data.

#### Usage Tips

- **Pass the 80 bp random region.** With `add_flanks` on (the default), each region is placed in the 150 bp plasmid window the model was trained on. Turn it off to score sequences already written adapter-region-adapter (`TGCATTTTTTTCACATC` ... `GGTTACGGCTGTT`, 110 bp for an 80 bp region), the format of the DREAM data files. Regions of other lengths up to 137 bp run with a warning, because only 80 bp regions were seen in training.
- **The output is in expression-bin units.** Values run from 0 to 17 on the training data's sorting-bin scale. The test-set measurements use a different scale (MAUDE), so compare with them by correlation, not by absolute value.
- **The singleton channel is set to 0.** Upstream sets it from whether a sequence's measured label is a whole number, a property of training reads. New sequences have no label, so the tool scores them as non-singletons; the DREAM test labels are all non-integers, so this matches upstream test-time inference.
- **Expression saturates.** The top and bottom bins compress, and the challenge's high- and low-expression subsets have the lowest per-subset correlations. Treat differences between very strong (or very weak) promoters with caution.

## Toolkit Notes

<a href="https://bio-pro.mintlify.app/tools/guides/tool-persistence"><img src="https://img.shields.io/badge/Tool_Persistence_→-046e7a?style=flat-square&logo=readthedocs&logoColor=white" alt="Tool Persistence guide"></a> <a href="https://bio-pro.mintlify.app/tools/guides/device-management"><img src="https://img.shields.io/badge/Device_Management_→-046e7a?style=flat-square&logo=readthedocs&logoColor=white" alt="Device Management guide"></a> <a href="https://bio-pro.mintlify.app/tools/guides/parallel-execution"><img src="https://img.shields.io/badge/Parallel_Execution_→-046e7a?style=flat-square&logo=readthedocs&logoColor=white" alt="Parallel Execution guide"></a> <a href="https://bio-pro.mintlify.app/tools/guides/cloud-inference"><img src="https://img.shields.io/badge/Cloud_Inference_→-046e7a?style=flat-square&logo=readthedocs&logoColor=white" alt="Cloud Inference guide"></a>

These apply to every tool in this toolkit (`dream-legnet-yeast`).

- **Small model.** LegNet has about 1.9 million parameters. A GPU is fastest, and `device="cpu"` is practical for thousands of sequences.
- **Weights are provisioned automatically.** Environment setup downloads `models/dream2022/model_80.pth` (7.5 MB) from a pinned autosome-ru/LegNet commit, checks its SHA-256, and stores it in the managed model cache.
- **Reproduces upstream.** On all 71,103 DREAM test sequences the tool matches upstream `legnet/test.py` on the same GPU to within 1e-6, and gives the published public-leaderboard scores (Pearson score 0.829, Spearman score 0.860). GPU and CPU predictions differ by up to about 0.01 bins because GPU convolutions use TF32.
- **tensorly-torch dependency.** The squeeze-and-excite blocks use a low-rank bilinear layer from tensorly-torch (`TRL`), as upstream does, so the published state dict loads unchanged.

## References

- Penzar, D. et al. LegNet: a best-in-class deep learning model for short DNA regulatory regions. *Bioinformatics* 39, btad457 (2023). DOI: [10.1093/bioinformatics/btad457](https://doi.org/10.1093/bioinformatics/btad457)
- Rafi, A. M. et al. A community effort to optimize sequence-based deep learning models of gene regulation. *Nature Biotechnology* 43, 1373-1383 (2025). DOI: [10.1038/s41587-024-02414-w](https://doi.org/10.1038/s41587-024-02414-w)
- Challenge data, test subsets and evaluation notebook: [Zenodo record 10633252](https://zenodo.org/records/10633252)
