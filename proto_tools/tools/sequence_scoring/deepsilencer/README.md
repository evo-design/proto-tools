<a href="https://bio-pro.mintlify.app/tools/sequence-scoring/deepsilencer"><img align="right" src="https://img.shields.io/badge/View_Docs-046e7a?style=flat-square&logo=readthedocs&logoColor=white" alt="View Docs"></a><a href="examples/example.ipynb"><img align="right" src="https://img.shields.io/badge/Example_Notebook-2e7d32?style=flat-square&logo=data:image/svg+xml;base64,PHN2ZyB4bWxucz0iaHR0cDovL3d3dy53My5vcmcvMjAwMC9zdmciIHZpZXdCb3g9IjAgMCAyNCAyNCIgZmlsbD0ibm9uZSIgc3Ryb2tlPSJ3aGl0ZSIgc3Ryb2tlLXdpZHRoPSIyIiBzdHJva2UtbGluZWNhcD0icm91bmQiIHN0cm9rZS1saW5lam9pbj0icm91bmQiPjxwYXRoIGQ9Ik0yIDNoNmE0IDQgMCAwIDEgNCA0djE0YTMgMyAwIDAgMC0zLTNIMnoiLz48cGF0aCBkPSJNMjIgM2gtNmE0IDQgMCAwIDAtNCA0djE0YTMgMyAwIDAgMSAzLTNoN3oiLz48L3N2Zz4=" alt="Example Notebook"></a>

# DeepSilencer

> [!NOTE]
> **License:** DeepSilencer is open source and free for academic and commercial use under an Apache-2.0 license and may require explicit attribution when utilized. Please refer to [the license](https://github.com/xy-chen16/DeepSilencer/blob/c4274cdac5eecee8f11eeb5cb5d17b55652fd4bc/LICENSE) for full terms.

## Overview

[DeepSilencer](https://github.com/xy-chen16/DeepSilencer) is a convolutional neural network from Rui Jiang's group at Tsinghua University that classifies a 200 bp DNA sequence as a silencer or a non-silencer. Its authors used it to predict candidate silencers genome-wide for [SilencerDB](https://health.tsinghua.edu.cn/silencerdb/) ([Zeng et al., 2021](https://doi.org/10.1093/nar/gkaa839)). This wrapper runs the published weights and returns a silencer probability and logit per sequence.

## Background

[Silencers](https://en.wikipedia.org/wiki/Silencer_(genetics)) are cis-regulatory elements that repress transcription of their target genes, the counterpart of enhancers. DeepSilencer was trained on K562 MPRA measurements of uncharacterized cis-regulatory elements from [Jayavelu et al., 2020](https://doi.org/10.1038/s41467-020-14853-5): the 2,000 elements with the lowest reporter activity form the silencer class and the 2,000 with the highest form the non-silencer class. The labels therefore contrast repressive with strongly active elements in one cell line; they do not separate silencers from inert sequence.

The network has two branches. A CNN reads the one-hot sequence (A, C, G, T rows by 200 positions), and a small dense network reads the sequence's 5-mer count spectrum (1,024 counts). The branches are concatenated and passed through a dense layer to one sigmoid output. On a held-out 20% split the authors report an ROC AUC of 0.827.

## Tools

### DeepSilencer Silencer Score (`deepsilencer-score`)

Scores 200 bp DNA sequences and returns, per sequence, `silencer_probability` (sigmoid output) and `silencer_logit` (the pre-sigmoid output of the final dense layer). Upstream calls a sequence a silencer when the probability exceeds 0.5.

#### Applications

Use as a single-cell-line (K562) repression check when designing or screening silencer candidates, alongside an MPRA activity model such as `malinois-score`, which predicts activity in more than one cell line.

#### Usage Tips

- **Sequences must be exactly 200 bp of A, C, G and T.** The network's dense layer fixes the input length, and upstream has no encoding for N. Other lengths are rejected, not padded or cropped. For a longer region, score 200 bp windows yourself; upstream's genome-wide predictions averaged every 200 bp window at stride 1.
- **`model_checkpoint` picks the weights.** `kmer_seq` (default) was trained on all 4,000 labeled sequences and is the model upstream used for genome-wide predictions. `kmer_seq_self_projection` was trained on the 80% split behind the reported test AUC; use it to evaluate on upstream's test set without leakage. A path to your own Keras `.h5` weights file for the same architecture also works locally.
- **The probability is a class score, not a calibrated repression strength.** Training contrasted the most repressive with the most active elements, so mid-range probabilities do not map to intermediate repression.

## Toolkit Notes

<a href="https://bio-pro.mintlify.app/tools/guides/tool-persistence"><img src="https://img.shields.io/badge/Tool_Persistence_→-046e7a?style=flat-square&logo=readthedocs&logoColor=white" alt="Tool Persistence guide"></a> <a href="https://bio-pro.mintlify.app/tools/guides/device-management"><img src="https://img.shields.io/badge/Device_Management_→-046e7a?style=flat-square&logo=readthedocs&logoColor=white" alt="Device Management guide"></a> <a href="https://bio-pro.mintlify.app/tools/guides/parallel-execution"><img src="https://img.shields.io/badge/Parallel_Execution_→-046e7a?style=flat-square&logo=readthedocs&logoColor=white" alt="Parallel Execution guide"></a> <a href="https://bio-pro.mintlify.app/tools/guides/cloud-inference"><img src="https://img.shields.io/badge/Cloud_Inference_→-046e7a?style=flat-square&logo=readthedocs&logoColor=white" alt="Cloud Inference guide"></a>

- **Runs on CPU in an isolated Python 3.11 environment with TensorFlow 2.15.** Upstream used Keras 2.3.1 on TensorFlow 1.15; the wrapper rebuilds the same network in `tf.keras` and loads the published HDF5 weights, matching the original stack's predictions on upstream's test set.
- **Weights are small.** Both bundled weight files (about 360 KB each) are downloaded from a pinned upstream commit and checksummed when the environment is built.
