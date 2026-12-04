<a href="https://bio-pro.mintlify.app/tools/protein-property/netsolp"><img align="right" src="https://img.shields.io/badge/View_Docs-046e7a?style=flat-square&logo=readthedocs&logoColor=white" alt="View Docs"></a><a href="examples/example.ipynb"><img align="right" src="https://img.shields.io/badge/Example_Notebook-2e7d32?style=flat-square&logo=data:image/svg+xml;base64,PHN2ZyB4bWxucz0iaHR0cDovL3d3dy53My5vcmcvMjAwMC9zdmciIHZpZXdCb3g9IjAgMCAyNCAyNCIgZmlsbD0ibm9uZSIgc3Ryb2tlPSJ3aGl0ZSIgc3Ryb2tlLXdpZHRoPSIyIiBzdHJva2UtbGluZWNhcD0icm91bmQiIHN0cm9rZS1saW5lam9pbj0icm91bmQiPjxwYXRoIGQ9Ik0yIDNoNmE0IDQgMCAwIDEgNCA0djE0YTMgMyAwIDAgMC0zLTNIMnoiLz48cGF0aCBkPSJNMjIgM2gtNmE0IDQgMCAwIDAtNCA0djE0YTMgMyAwIDAgMSAzLTNoN3oiLz48L3N2Zz4=" alt="Example Notebook"></a>

# NetSolP

> [!NOTE]
> **License:** NetSolP is open source and free for academic and commercial use under a BSD-3-Clause license and may require explicit attribution when utilized. Please refer to [the license](https://services.healthtech.dtu.dk/services/NetSolP-1.0/) for full terms.
>
> proto-tools does not download NetSolP. Download the 5.6 GB `netsolp-1.0.ALL.tar.gz` archive from the [NetSolP-1.0 service page](https://services.healthtech.dtu.dk/services/NetSolP-1.0/) yourself, extract it, and point the tool at it. The archive bundles the ONNX models, so nothing else is fetched. See [SETUP.md](SETUP.md) for setup steps. Please cite Thumuluri et al. (2022).

## Overview

[NetSolP-1.0](https://services.healthtech.dtu.dk/services/NetSolP-1.0/), from DTU Health Tech, predicts from sequence alone whether a protein will be soluble when expressed in *Escherichia coli*, and whether it will be usable, meaning both well expressed and soluble. It fine-tunes the ESM protein language models on structural-genomics expression data and ships them as quantized ONNX networks that run on CPU. This toolkit wraps a local NetSolP install and returns one probability per sequence for each requested property.

## Background

Recombinant expression in *E. coli* is the default first attempt for producing a protein, and a large share of targets fail at it, either by not expressing or by expressing into insoluble inclusion bodies. Structural genomics consortia recorded these outcomes systematically for tens of thousands of constructs, which makes solubility one of the few protein properties with large, consistently measured labels. NetSolP ([Thumuluri et al., 2022](https://doi.org/10.1093/bioinformatics/btab801)) is trained by five-fold cross-validation on the PSI:Biology solubility set (11,226 sequences) and tested on an independent NESG solubility set (1,323 sequences) from Price et al., with sequences partitioned by homology so that test proteins are not near-duplicates of training proteins.

Rather than hand-crafted composition features, NetSolP fine-tunes pretrained [ESM](https://github.com/facebookresearch/esm) transformers: the 12-layer, 84M-parameter ESM12 and the 33-layer, 650M-parameter ESM-1b, each trained on five cross-validation partitions and dynamically quantized, giving two five-model ensembles. The published NetSolP predictor is the ESM-1b ensemble. NetSolP-D distils that ensemble into a single network, which the authors report preserves most of its performance while running five times as fast. The same architectures are trained a second time for usability, a label from the Price et al. data that marks a protein usable when the product of its expression and solubility scores is high (above 11) and unusable when it is low (below 4); intermediate proteins are excluded.

### Learning Resources

- [NetSolP-1.0 service page](https://services.healthtech.dtu.dk/services/NetSolP-1.0/) (DTU Health Tech) - the web server, the training and test data, and the downloadable package.

## Tools

### NetSolP Solubility Prediction (`netsolp-predict`)

Predicts, for each protein sequence, the probability that it is soluble when expressed in *E. coli* and, on request, the probability that it is usable (well expressed and soluble), using the distilled model or one of the five-fold ensembles.

#### Applications

Use it to triage designed or natural sequences before cloning, to rank variants of a target for soluble expression, or as a cheap filter or reward term in a design loop where insoluble designs waste wet-lab rounds.

#### Usage Tips

- **`model_type` defaults to `distilled` for speed, which departs from upstream.** Upstream's `predict.py` defaults its `--MODEL_TYPE` flag to `ESM1b`, the five-fold ESM-1b ensemble, which is several times slower on CPU. `esm12` is the five-fold ESM12 ensemble, and `both` averages the ESM12 and ESM-1b outputs fold by fold. The ensembles also return each fold's probability in `solubility_per_fold` / `usability_per_fold`, and their spread is a rough measure of model disagreement.
- **`prediction_type` selects the label.** `solubility` (the upstream default), `usability`, or `both`. They are separate networks, so `both` costs two runs.
- **Sequences longer than 1022 residues are truncated, not rejected.** Upstream scores only the first 1022 residues, the ESM-1b context length, and this wrapper does the same; `truncated` is set on those results. Score long multidomain proteins by domain if the C-terminal part matters.
- **Scores are probabilities calibrated to the training data.** The labels come from structural genomics expression trials under fixed conditions, so a prediction says little about tags, fusion partners, expression strain or temperature. Treat it as a relative ranking.

## Toolkit Notes

<a href="https://bio-pro.mintlify.app/tools/guides/tool-persistence"><img src="https://img.shields.io/badge/Tool_Persistence_→-046e7a?style=flat-square&logo=readthedocs&logoColor=white" alt="Tool Persistence guide"></a> <a href="https://bio-pro.mintlify.app/tools/guides/device-management"><img src="https://img.shields.io/badge/Device_Management_→-046e7a?style=flat-square&logo=readthedocs&logoColor=white" alt="Device Management guide"></a> <a href="https://bio-pro.mintlify.app/tools/guides/parallel-execution"><img src="https://img.shields.io/badge/Parallel_Execution_→-046e7a?style=flat-square&logo=readthedocs&logoColor=white" alt="Parallel Execution guide"></a> <a href="https://bio-pro.mintlify.app/tools/guides/cloud-inference"><img src="https://img.shields.io/badge/Cloud_Inference_→-046e7a?style=flat-square&logo=readthedocs&logoColor=white" alt="Cloud Inference guide"></a>

These apply to every NetSolP tool in this toolkit (`netsolp-predict`).

- **CPU only, through ONNX Runtime.** The networks ship as quantized ONNX graphs with the ESM encoder inside, so the environment holds ONNX Runtime and NumPy and no deep-learning framework. ONNX Runtime uses as many threads as the process's CPU affinity allows. The worker keeps every model it has loaded for later calls, and the ESM-1b ensemble takes about 3.3 GB of memory per prediction type.
- **User-staged install, local only.** proto-tools never downloads NetSolP. Place the extracted archive in the managed cache so it is found with no environment variable, or point `NETSOLP_HOME` (or `PROTO_NETSOLP_WEIGHTS_DIR`) or the `netsolp_dir` config field at the extracted root. A missing install skips cleanly; a path that is set but wrong fails fast. Because the install lives on local disk, the tool is registered `local_only`.
- **Faithful to upstream `predict.py`.** Tokenization uses the alphabet bundled with the models and one sequence per forward pass, as upstream does. Within a fold the raw outputs of the selected model types are averaged before the sigmoid, and the five fold probabilities are then averaged.
- **Scores depend on the ONNX Runtime version.** The networks are dynamically quantized, and ONNX Runtime's int8 kernels change between releases: the same inputs scored with ONNX Runtime 1.20.1 and 1.32.0 differ by up to about 0.06 in probability, while tokenization is identical. The environment pins `onnxruntime==1.32.0`; compare scores only within one runtime version.
- **Deterministic and cacheable.** No sampling is involved, so the tool declares no seed and is registered `cacheable=True`.
