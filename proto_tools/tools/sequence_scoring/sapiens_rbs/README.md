<a href="https://bio-pro.mintlify.app/tools/sequence-scoring/sapiens-rbs"><img align="right" src="https://img.shields.io/badge/View_Docs-046e7a?style=flat-square&logo=readthedocs&logoColor=white" alt="View Docs"></a><a href="examples/example.ipynb"><img align="right" src="https://img.shields.io/badge/Example_Notebook-2e7d32?style=flat-square&logo=data:image/svg+xml;base64,PHN2ZyB4bWxucz0iaHR0cDovL3d3dy53My5vcmcvMjAwMC9zdmciIHZpZXdCb3g9IjAgMCAyNCAyNCIgZmlsbD0ibm9uZSIgc3Ryb2tlPSJ3aGl0ZSIgc3Ryb2tlLXdpZHRoPSIyIiBzdHJva2UtbGluZWNhcD0icm91bmQiIHN0cm9rZS1saW5lam9pbj0icm91bmQiPjxwYXRoIGQ9Ik0yIDNoNmE0IDQgMCAwIDEgNCA0djE0YTMgMyAwIDAgMC0zLTNIMnoiLz48cGF0aCBkPSJNMjIgM2gtNmE0IDQgMCAwIDAtNCA0djE0YTMgMyAwIDAgMSAzLTNoN3oiLz48L3N2Zz4=" alt="Example Notebook"></a>

# SAPIENs RBS

> [!NOTE]
> **License:** SAPIENs RBS is open source and free for academic and commercial use under a BSD-3-Clause license and may require explicit attribution when utilized. Please refer to [the license](https://github.com/BorgwardtLab/SAPIENs/blob/316a562e85379b03ba3bea8f5149391f59c581ed/code/LICENSE.md) for full terms.

## Overview

[SAPIENs](https://github.com/BorgwardtLab/SAPIENs) (**S**equence-**A**ctivity **P**rediction **I**n **E**nsemble of **N**etwork**s**) from the [Borgwardt](https://bsse.ethz.ch/mlcb) and [Jeschek](https://bsse.ethz.ch/bpl) groups at ETH Zurich predicts the strength of *Escherichia coli* ribosome binding sites (RBSs) from their sequence. It is an ensemble of ten residual convolutional networks trained on about 300,000 RBS variants whose activity was measured with the uASPIre recombinase recording assay. This toolkit is unrelated to BioPhi Sapiens, the antibody humanization model.

## Background

The strength of a bacterial RBS, the region upstream of the start codon that recruits the ribosome, sets how much protein is made from an mRNA. Thermodynamic models such as the RBS Calculator estimate it from mRNA:rRNA pairing energies. SAPIENs instead learns it from data. Höllerer et al. ([2020](https://doi.org/10.1038/s41467-020-17222-4)) built uASPIre (ultradeep Acquisition of Sequence-Phenotype Interrelations), in which each RBS variant drives a recombinase that flips a DNA segment on the same plasmid. Sequencing the plasmid pool over time then reads out the activity of every variant at once. The library randomized 17 nt upstream of the start codon of a fixed reporter, and the activity target is the normalized integral of each variant's flipping profile (IFP480), on a 0 to 1 scale.

Each ensemble member is a ResNet over the one-hot 17 nt sequence that predicts the two parameters of a Beta distribution over the activity. The ensemble mean is the prediction, and the spread of the ensemble's Beta mixture is the uncertainty. On the held-out test split of the paper (27,654 RBSs) the ensemble reaches R² = 0.927.

### Learning Resources

- [SAPIENs repository](https://github.com/BorgwardtLab/SAPIENs) (Borgwardt Lab) - trained weights, training code, and the notebook that reproduces the paper's test-set results.
- [Höllerer et al., 2020](https://doi.org/10.1038/s41467-020-17222-4) (Nature Communications) - the uASPIre assay, the RBS libraries, and the machine learning annex describing SAPIENs.

## Tools

### SAPIENs uASPIre RBS Strength (`sapiens-rbs-score`)

Scores 17 nt RBS sequences and returns, per sequence, a `SapiensRBSPrediction` with the ensemble's predicted `strength` (0 to 1) and its `uncertainty` (predictive standard deviation).

#### Applications

Use this to rank or design RBS variants for *E. coli* expression, or to screen generated 5' UTR sequences for translation initiation strength. For RBSs in other sequence contexts, or to score every start codon of a longer mRNA, use a thermodynamic model such as `ostir`.

#### Usage Tips

- **Give exactly the 17 nt randomized region.** The models only saw 17 nt RBSs, so other lengths are rejected. In the uASPIre construct this region sits directly upstream of the ATG of a fixed reporter gene, and predictions assume that flanking context.
- **`strength` is relative to the uASPIre library.** It is the normalized flipping integral of the assay, useful for ranking and fold-changes, not an absolute translation rate.
- **Check `uncertainty` for unusual sequences.** It grows when the ensemble members disagree, for example for sequences far from the training library.

## Toolkit Notes

<a href="https://bio-pro.mintlify.app/tools/guides/tool-persistence"><img src="https://img.shields.io/badge/Tool_Persistence_→-046e7a?style=flat-square&logo=readthedocs&logoColor=white" alt="Tool Persistence guide"></a> <a href="https://bio-pro.mintlify.app/tools/guides/device-management"><img src="https://img.shields.io/badge/Device_Management_→-046e7a?style=flat-square&logo=readthedocs&logoColor=white" alt="Device Management guide"></a> <a href="https://bio-pro.mintlify.app/tools/guides/parallel-execution"><img src="https://img.shields.io/badge/Parallel_Execution_→-046e7a?style=flat-square&logo=readthedocs&logoColor=white" alt="Parallel Execution guide"></a> <a href="https://bio-pro.mintlify.app/tools/guides/cloud-inference"><img src="https://img.shields.io/badge/Cloud_Inference_→-046e7a?style=flat-square&logo=readthedocs&logoColor=white" alt="Cloud Inference guide"></a>

These apply to every SAPIENs tool in this toolkit (`sapiens-rbs-score`).

- **Runs on CPU.** The ten models are small, and scoring thousands of sequences takes seconds on CPU, so the environment installs the CPU build of TensorFlow.
- **The models are rebuilt, not loaded.** The published Keras 2.2.4 files store Lambda layers as Python 3.6 bytecode, which current Python cannot load. The environment rebuilds the published architecture in TensorFlow 2.15 and reads the weights from the files. This reproduces the paper's test-set R² and MAE to within 2e-10.
- **Weights are fetched from a pinned commit.** The ten weight files (about 450 MB) are downloaded from the SAPIENs repository at commit `316a562e` and checksum-verified. The repository's RBS datasets are CC BY-NC-ND 4.0 and are not downloaded.
