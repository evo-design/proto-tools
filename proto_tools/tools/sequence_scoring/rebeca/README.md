<a href="https://bio-pro.mintlify.app/tools/sequence-scoring/rebeca"><img align="right" src="https://img.shields.io/badge/View_Docs-046e7a?style=flat-square&logo=readthedocs&logoColor=white" alt="View Docs"></a><a href="examples/example.ipynb"><img align="right" src="https://img.shields.io/badge/Example_Notebook-2e7d32?style=flat-square&logo=data:image/svg+xml;base64,PHN2ZyB4bWxucz0iaHR0cDovL3d3dy53My5vcmcvMjAwMC9zdmciIHZpZXdCb3g9IjAgMCAyNCAyNCIgZmlsbD0ibm9uZSIgc3Ryb2tlPSJ3aGl0ZSIgc3Ryb2tlLXdpZHRoPSIyIiBzdHJva2UtbGluZWNhcD0icm91bmQiIHN0cm9rZS1saW5lam9pbj0icm91bmQiPjxwYXRoIGQ9Ik0yIDNoNmE0IDQgMCAwIDEgNCA0djE0YTMgMyAwIDAgMC0zLTNIMnoiLz48cGF0aCBkPSJNMjIgM2gtNmE0IDQgMCAwIDAtNCA0djE0YTMgMyAwIDAgMSAzLTNoN3oiLz48L3N2Zz4=" alt="Example Notebook"></a>

# REBECA

> [!NOTE]
> **License:** REBECA uses MIT for code and CC-BY-4.0 for model weights and may require explicit attribution when utilized. Please refer to the [code license](https://gitlab.com/Pierre-Aurelien/rebeca) and [model weights license](https://doi.org/10.5281/zenodo.11081336) for full terms.

## Overview

REBECA, from the [Gorochowski lab](https://biocomputelab.github.io/) at the University of Bristol, predicts how strongly a 5' untranslated region (5' UTR) drives protein expression in *Escherichia coli*. It is a small convolutional + bidirectional LSTM network (CNN-LSTM, 1.2 million parameters) that reads the 30 nt upstream of a start codon and predicts the mean log-fluorescence of a GFP reporter. It was trained on Flow-seq measurements of Shine-Dalgarno variants and is designed to be fine-tuned for new genetic contexts.

## Background

Translation initiation in bacteria depends on the ribosome binding site (RBS) in the 5' UTR, chiefly the Shine-Dalgarno (SD) sequence that pairs with the 16S rRNA, and on the local sequence context around it. The same RBS can behave very differently in another construct, which limits models trained on a single library. Gilliot and Gorochowski ([2024](https://doi.org/10.1093/nar/gkae491)) trained a CNN-LSTM on the Kuo et al. Flow-seq data, in which a 9 nt SD region is randomized inside three fixed 5' UTR contexts (*fepB*, *arti* and *dmsC*), and showed that fine-tuning on 90 to 200 sequences from a new context recovers most of the accuracy that training from scratch needs thousands of sequences for.

Two pre-trained models from the paper are bundled. `kuo_all` was trained on all three Kuo contexts and is the model the paper fine-tunes for the Bonde and Kosuri datasets. `fepb` was trained on the *fepB* context only and is the model fine-tuned for *arti* and *dmsC*. Before fine-tuning, `fepb` reaches Spearman ρ = 0.73 and 0.62 on the *arti* and *dmsC* test sets, and `kuo_all` has a 95% mean absolute percentage error on the Bonde test set, whose fluorescence units differ.

### Learning Resources

- [Gilliot and Gorochowski, 2024](https://doi.org/10.1093/nar/gkae491) (Nucleic Acids Research) - the model, the hyperparameter search, and the transfer-learning experiments.
- [Zenodo record 11081336](https://doi.org/10.5281/zenodo.11081336) - snapshot of the rebeca package with all trained checkpoints, the compiled datasets, and the analysis notebooks.
- [rebeca repository](https://gitlab.com/Pierre-Aurelien/rebeca) (GitLab) - training and fine-tuning code.

## Tools

### REBECA 5' UTR Expression (`rebeca-score`)

Scores 30 nt 5' UTR sequences and returns, per sequence, a `RebecaPrediction` with the predicted mean `log_fluorescence` of the reporter.

#### Applications

Use this to rank or screen designed 5' UTRs and RBSs for *E. coli* expression, or as a learned second opinion next to a thermodynamic model such as `ostir`. For a new construct with some measured expression data, the bundled models are the starting point the paper fine-tunes from.

#### Usage Tips

- **Give exactly the 30 nt directly upstream of the start codon.** Every training library had a 30 nt 5' UTR, so other lengths are rejected. T and U are both accepted.
- **Predictions are in Kuo et al. Flow-seq units.** `log_fluorescence` is on the scale of the training data (the *fepB* data spans about 1 to 12). Use it to rank sequences; absolute values do not transfer to other constructs or instruments without fine-tuning.
- **Pick the model for your context.** `kuo_all` (the default) saw the most sequence contexts. `fepb` matches the *fepB* reporter construct.
- **Custom checkpoints.** `model_checkpoint` also accepts a path to a fine-tuned `.pth` state dict of the same architecture, for example one produced by the rebeca package's fine-tuning scripts.

## Toolkit Notes

<a href="https://bio-pro.mintlify.app/tools/guides/tool-persistence"><img src="https://img.shields.io/badge/Tool_Persistence_→-046e7a?style=flat-square&logo=readthedocs&logoColor=white" alt="Tool Persistence guide"></a> <a href="https://bio-pro.mintlify.app/tools/guides/device-management"><img src="https://img.shields.io/badge/Device_Management_→-046e7a?style=flat-square&logo=readthedocs&logoColor=white" alt="Device Management guide"></a> <a href="https://bio-pro.mintlify.app/tools/guides/parallel-execution"><img src="https://img.shields.io/badge/Parallel_Execution_→-046e7a?style=flat-square&logo=readthedocs&logoColor=white" alt="Parallel Execution guide"></a> <a href="https://bio-pro.mintlify.app/tools/guides/cloud-inference"><img src="https://img.shields.io/badge/Cloud_Inference_→-046e7a?style=flat-square&logo=readthedocs&logoColor=white" alt="Cloud Inference guide"></a>

These apply to every REBECA tool in this toolkit (`rebeca-score`).

- **Runs on CPU.** The model is small; thousands of sequences score in seconds.
- **The architecture is restated, not imported.** The rebeca package also imports torch_geometric, which inference does not need, so the runner re-declares its `CONVBILSTM` class with the published hyperparameters and loads the checkpoints strictly. On 50,063 test-set sequences it reproduces the predictions saved by the package's own test script.
- **Only the two published checkpoints are downloaded.** They are two 4.7 MB files inside the 12.5 GB `rebeca.zip` on Zenodo; setup reads just those members with HTTP range requests and checks their SHA-256. The archive's other ~2,000 checkpoints are data-efficiency and fine-tuning runs.
