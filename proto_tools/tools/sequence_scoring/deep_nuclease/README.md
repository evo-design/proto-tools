<a href="https://bio-pro.mintlify.app/tools/sequence-scoring/deep-nuclease"><img align="right" src="https://img.shields.io/badge/View_Docs-046e7a?style=flat-square&logo=readthedocs&logoColor=white" alt="View Docs"></a><a href="examples/example.ipynb"><img align="right" src="https://img.shields.io/badge/Example_Notebook-2e7d32?style=flat-square&logo=data:image/svg+xml;base64,PHN2ZyB4bWxucz0iaHR0cDovL3d3dy53My5vcmcvMjAwMC9zdmciIHZpZXdCb3g9IjAgMCAyNCAyNCIgZmlsbD0ibm9uZSIgc3Ryb2tlPSJ3aGl0ZSIgc3Ryb2tlLXdpZHRoPSIyIiBzdHJva2UtbGluZWNhcD0icm91bmQiIHN0cm9rZS1saW5lam9pbj0icm91bmQiPjxwYXRoIGQ9Ik0yIDNoNmE0IDQgMCAwIDEgNCA0djE0YTMgMyAwIDAgMC0zLTNIMnoiLz48cGF0aCBkPSJNMjIgM2gtNmE0IDQgMCAwIDAtNCA0djE0YTMgMyAwIDAgMSAzLTNoN3oiLz48L3N2Zz4=" alt="Example Notebook"></a>

# DeepSpCas9 and Seq-deepCpf1

> [!NOTE]
> **License:** DeepSpCas9 and Seq-deepCpf1 uses MIT for code and Custom (DeepSpCas9 MIT; Seq-deepCpf1 no license declared) for model weights and has restrictions around commercial use and may require explicit attribution when utilized. Please refer to the [code license](https://github.com/evo-design/proto-tools) and [model weights license](https://github.com/MyungjaeSong/Paired-Library/tree/DeepCRISPR.info/DeepCpf1) for full terms.

## Overview

DeepSpCas9 and DeepCpf1 are convolutional models from the [Hyongbum Henry Kim laboratory](https://github.com/Goosang-Yu/genet) that predict how efficiently a guide RNA cuts its target, as the indel frequency measured in large lentiviral target-library screens. This toolkit scores SpCas9 guides with DeepSpCas9 and AsCpf1 (Cas12a) guides with Seq-deepCpf1, the sequence-only DeepCpf1 model, from the target-context sequence alone.

## Background

Guide activity varies widely between target sites, and most of that variation is encoded in the protospacer and its immediate flanks. The Kim laboratory measured indel frequencies at tens of thousands of synthetic target sites integrated into human cells and trained CNNs on them. Seq-deepCpf1 ([Kim et al., 2018](https://doi.org/10.1038/nbt.4061)) learned AsCpf1 activity from about 15,000 targets; the full DeepCpf1 model also takes a binary chromatin-accessibility input. DeepSpCas9 ([Kim et al., 2019](https://doi.org/10.1126/sciadv.aax9249)) learned SpCas9 activity from 12,832 targets and generalized well to independent datasets. The [genet](https://github.com/Goosang-Yu/genet) package distributes DeepSpCas9 with its other models.

### Learning Resources

- [genet documentation](https://github.com/Goosang-Yu/genet) (Goosang Yu) - the maintained package that ships DeepSpCas9, with the expected 30-nt target-context layout and its search helper.
- [Paired-Library DeepCpf1](https://github.com/MyungjaeSong/Paired-Library/tree/DeepCRISPR.info/DeepCpf1) (Myungjae Song) - the original DeepCpf1 script, weights and example input and output.

## Tools

### DeepSpCas9 On-Target Score (`deep-nuclease-spcas9`)

Scores 30-nt SpCas9 target contexts (4-nt upstream flank, 20-nt protospacer, NGG PAM, 3-nt downstream flank) and returns the predicted indel frequency of each, in input order.

#### Applications

Use this to rank candidate SpCas9 guides for a knockout, or as a second on-target opinion beside [`rs3-score`](https://bio-pro.mintlify.app/tools/sequence-scoring/rs3), which was trained on different screens. Combine it with an off-target search such as Cas-OFFinder before choosing guides.

#### Usage Tips

- **The context must be exactly 30 nt with the PAM's GG at positions 26-27.** Extract it from the genome on the guide's strand; guides on the minus strand need the reverse complement of the locus.
- **Scores are on the indel-frequency scale (%), not a probability.** Compare guides within one call or one gene; the absolute value depends on the cell type and delivery of the training screens.

### Seq-deepCpf1 On-Target Score (`deep-nuclease-ascpf1`)

Scores 34-nt AsCpf1 target contexts (4-nt upstream flank, TTTV PAM, 23-nt protospacer, 3-nt downstream flank) with Seq-deepCpf1 and returns the predicted indel frequency of each.

#### Applications

Use this to rank AsCpf1 (Cas12a) guides, which recognize a T-rich PAM 5' of the protospacer and are useful in AT-rich regions where SpCas9 sites are scarce.

#### Usage Tips

- **This is the sequence-only model.** The chromatin-aware DeepCpf1 model is not included, because the published weights did not reproduce the upstream example output; use accessibility separately if it matters for your targets.
- **The model was trained on AsCpf1.** Scores for LbCpf1 or engineered Cas12a variants are an extrapolation.

## Toolkit Notes

<a href="https://bio-pro.mintlify.app/tools/guides/tool-persistence"><img src="https://img.shields.io/badge/Tool_Persistence_→-046e7a?style=flat-square&logo=readthedocs&logoColor=white" alt="Tool Persistence guide"></a> <a href="https://bio-pro.mintlify.app/tools/guides/device-management"><img src="https://img.shields.io/badge/Device_Management_→-046e7a?style=flat-square&logo=readthedocs&logoColor=white" alt="Device Management guide"></a> <a href="https://bio-pro.mintlify.app/tools/guides/parallel-execution"><img src="https://img.shields.io/badge/Parallel_Execution_→-046e7a?style=flat-square&logo=readthedocs&logoColor=white" alt="Parallel Execution guide"></a> <a href="https://bio-pro.mintlify.app/tools/guides/cloud-inference"><img src="https://img.shields.io/badge/Cloud_Inference_→-046e7a?style=flat-square&logo=readthedocs&logoColor=white" alt="Cloud Inference guide"></a>

These apply to every tool in this toolkit (`deep-nuclease-spcas9`, `deep-nuclease-ascpf1`).

- **Runs on CPU.** Both networks are small, so inference is a numpy forward pass over the published weights; TensorFlow is installed only to read the DeepSpCas9 checkpoint.
- **Weights are fetched once.** Setup downloads the DeepSpCas9 checkpoint (~2.8 MB) from genet-models and the Seq-deepCpf1 weights (~0.4 MB) from the authors' repository, both pinned to a commit and SHA-256 checked.
- **Scores match the upstream implementations.** DeepSpCas9 scores are checked against genet 0.17.2 and Seq-deepCpf1 scores against the upstream DeepCpf1 example output.
