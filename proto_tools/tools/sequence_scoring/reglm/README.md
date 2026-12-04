<a href="https://bio-pro.mintlify.app/tools/sequence-scoring/reglm"><img align="right" src="https://img.shields.io/badge/View_Docs-046e7a?style=flat-square&logo=readthedocs&logoColor=white" alt="View Docs"></a><a href="examples/example.ipynb"><img align="right" src="https://img.shields.io/badge/Example_Notebook-2e7d32?style=flat-square&logo=data:image/svg+xml;base64,PHN2ZyB4bWxucz0iaHR0cDovL3d3dy53My5vcmcvMjAwMC9zdmciIHZpZXdCb3g9IjAgMCAyNCAyNCIgZmlsbD0ibm9uZSIgc3Ryb2tlPSJ3aGl0ZSIgc3Ryb2tlLXdpZHRoPSIyIiBzdHJva2UtbGluZWNhcD0icm91bmQiIHN0cm9rZS1saW5lam9pbj0icm91bmQiPjxwYXRoIGQ9Ik0yIDNoNmE0IDQgMCAwIDEgNCA0djE0YTMgMyAwIDAgMC0zLTNIMnoiLz48cGF0aCBkPSJNMjIgM2gtNmE0IDQgMCAwIDAtNCA0djE0YTMgMyAwIDAgMSAzLTNoN3oiLz48L3N2Zz4=" alt="Example Notebook"></a>

# regLM Yeast Promoter Oracle

> [!NOTE]
> **License:** regLM Yeast Promoter Oracle uses MIT for code and CC-BY-4.0 for model weights and may require explicit attribution when utilized. Please refer to the [code license](https://github.com/Genentech/regLM/blob/ad394ceea51da8f9ed34a00d8b7344546a8c46a5/LICENSE.txt) and [model weights license](https://zenodo.org/records/12668907) for full terms.

## Overview

[regLM](https://github.com/Genentech/regLM) (Genentech) trains HyenaDNA language models to generate regulatory DNA, and checks the designs with independent sequence-to-expression regression models. This toolkit wraps the two yeast promoter regression models from that study, one per growth medium, as an expression oracle for 80 bp promoter cores. The regLM language model itself is not wrapped.

## Background

[Vaishnav et al. (2022)](https://doi.org/10.1038/s41586-022-04506-6) measured the expression driven by tens of millions of random 80 bp sequences placed in a fixed promoter scaffold in *Saccharomyces cerevisiae*, grown in a complex glucose medium and in defined SC-Ura medium. [Lal et al. (2024)](https://doi.org/10.1101/gr.279142.124) trained a small Enformer-style regression model on each medium's measurements: three convolution and attention-pooling blocks, one transformer layer, and a linear head averaged over positions. The models use a Poisson loss, so the output is the exponential of the head, on the scale of the measured expression (roughly 0 to 17). The "separate" models wrapped here were trained on sequences measured in only one medium. Those sequences were kept apart from the regLM training data, so the models can score regLM designs independently.

## Tools

### regLM Yeast Promoter Expression (`reglm-score`)

Predicts the expression of each 80 bp yeast promoter core with the complex-medium or the defined-medium model. Returns one value per sequence. To score both media, or to compute a condition specificity, call the tool twice.

#### Applications

Use this tool to rank or filter designed yeast promoter cores by predicted activity in one medium, or as the reward in a design loop that targets an expression level or a medium-specific profile.

#### Usage Tips

- **`model_checkpoint` selects the medium.** `"defined"` (SC-Ura, the default) or `"complex"` (glucose). A path to your own `reglm.regression.EnformerModel` checkpoint also works, but only locally.
- **Pass the 80 bp variable core only.** Strip the constant plasmid flanks: upstream removes the first 17 and last 13 bases of the Vaishnav reads. The models were trained only on 80 bp cores, so other lengths are rejected.
- **`pad_short_sequences` reproduces upstream padding.** When set, sequences shorter than 80 bp are right-padded with `N` (an all-zero one-hot column), as upstream's `SeqDataset` does. Predictions for padded sequences fall outside the training distribution. Sequences longer than 80 bp are always rejected and never truncated.
- **Only A, C, G and T are accepted.** Lowercase is uppercased. `U` and `N` are rejected.

## Toolkit Notes

<a href="https://bio-pro.mintlify.app/tools/guides/tool-persistence"><img src="https://img.shields.io/badge/Tool_Persistence_→-046e7a?style=flat-square&logo=readthedocs&logoColor=white" alt="Tool Persistence guide"></a> <a href="https://bio-pro.mintlify.app/tools/guides/device-management"><img src="https://img.shields.io/badge/Device_Management_→-046e7a?style=flat-square&logo=readthedocs&logoColor=white" alt="Device Management guide"></a> <a href="https://bio-pro.mintlify.app/tools/guides/parallel-execution"><img src="https://img.shields.io/badge/Parallel_Execution_→-046e7a?style=flat-square&logo=readthedocs&logoColor=white" alt="Parallel Execution guide"></a> <a href="https://bio-pro.mintlify.app/tools/guides/cloud-inference"><img src="https://img.shields.io/badge/Cloud_Inference_→-046e7a?style=flat-square&logo=readthedocs&logoColor=white" alt="Cloud Inference guide"></a>

- **Runs on CPU.** Each model has about 8 M parameters and reads 80 bp, so scoring thousands of sequences takes seconds without a GPU.
- **Pinned upstream package.** setup.sh installs `reglm` from GitHub commit `ad394ce` without its dependencies, because upstream pins `torch<2.0` and training-only extras. The pinned `pytorch-lightning` and `enformer-pytorch` load the published checkpoints and match the original training stack's predictions on the same inputs. Sequences are one-hot encoded with `enformer-pytorch`'s own lookup table, as upstream does, but read with `np.frombuffer`, because the `np.fromstring` call upstream uses no longer exists in NumPy 2.
- **Weights are downloaded once.** setup.sh streams the yeast archive from Zenodo record 12668907, keeps only the two regression checkpoints, and checks their SHA-256.
