<a href="https://bio-pro.mintlify.app/tools/sequence-scoring/deepstarr"><img align="right" src="https://img.shields.io/badge/View_Docs-046e7a?style=flat-square&logo=readthedocs&logoColor=white" alt="View Docs"></a><a href="examples/example.ipynb"><img align="right" src="https://img.shields.io/badge/Example_Notebook-2e7d32?style=flat-square&logo=data:image/svg+xml;base64,PHN2ZyB4bWxucz0iaHR0cDovL3d3dy53My5vcmcvMjAwMC9zdmciIHZpZXdCb3g9IjAgMCAyNCAyNCIgZmlsbD0ibm9uZSIgc3Ryb2tlPSJ3aGl0ZSIgc3Ryb2tlLXdpZHRoPSIyIiBzdHJva2UtbGluZWNhcD0icm91bmQiIHN0cm9rZS1saW5lam9pbj0icm91bmQiPjxwYXRoIGQ9Ik0yIDNoNmE0IDQgMCAwIDEgNCA0djE0YTMgMyAwIDAgMC0zLTNIMnoiLz48cGF0aCBkPSJNMjIgM2gtNmE0IDQgMCAwIDAtNCA0djE0YTMgMyAwIDAgMSAzLTNoN3oiLz48L3N2Zz4=" alt="Example Notebook"></a>

# DeepSTARR

> [!NOTE]
> **License:** DeepSTARR uses MIT for code and CC-BY-4.0 for model weights and may require explicit attribution when utilized. Please refer to the [code license](https://github.com/bernardo-de-almeida/DeepSTARR/blob/main/LICENSE) and [model weights license](https://doi.org/10.5281/zenodo.5502060) for full terms.

## Overview

DeepSTARR is a convolutional neural network that predicts enhancer activity from DNA sequence in *Drosophila*. This toolkit scores 249 bp sequences for developmental and housekeeping enhancer activity in S2 cells (DeepSTARR), and 1,001 bp sequences for tissue-specific enhancer activity or DNA accessibility in the embryo (DeepSTARR-embryo ensembles).

## Background

DeepSTARR ([de Almeida et al., 2022](https://doi.org/10.1038/s41588-022-01048-5)) was trained on genome-wide UMI-STARR-seq in *Drosophila melanogaster* S2 cells. It maps a one-hot 249 bp sequence to two log2 enrichment values: activity from a developmental core promoter (`Dev`) and from a housekeeping core promoter (`Hk`). Its predictions guided the de novo design of synthetic S2 enhancers.

DeepSTARR-embryo ([de Almeida et al., 2024](https://doi.org/10.1038/s41586-023-06905-9)) extends the architecture to the stage 15-16 embryo and was used to design tissue-specific synthetic enhancers. Two published ensembles are bundled, each trained with 10-fold chromosome cross-validation and three replicates per fold. The enhancer-activity models are binary classifiers fine-tuned from accessibility models on in vivo enhancer annotations for five tissues: brain and ventral nerve cord (`brain_VNC`), brain only (`brain_spec`), epidermis, gut and muscle. The accessibility models regress normalized ATAC-seq signal in six tissues: brain, CNS, epidermis, midgut, somatic muscle and visceral muscle. Following the authors' recommendation, the toolkit reports the mean prediction over a tissue's fold and replicate models.

## Tools

### DeepSTARR Enhancer Activity (`deepstarr-score`)

Scores one or more 249 bp DNA sequences and returns DeepSTARR's predicted developmental (`Dev`) and housekeeping (`Hk`) enhancer activity in S2 cells.

#### Applications

Use this tool to rank candidate or designed *Drosophila* enhancers by predicted S2 activity, to compare developmental versus housekeeping promoter compatibility, or to screen sequence variants of a 249 bp enhancer before reporter assays.

#### Usage Tips

- **Sequences must be 249 bp.** The published model has a fixed input length; other lengths are rejected rather than padded or cropped.
- **Scores are log2 enrichment.** Values are on the scale of UMI-STARR-seq log2 fold enrichment over input; higher is more active. They are unbounded and not probabilities.
- **No reverse-complement averaging.** Like upstream's `DeepSTARR_pred_new_sequence.py`, each sequence is scored in the orientation given.
- **`N` is allowed.** `N` bases are encoded as an all-zero one-hot row, as upstream does.

### DeepSTARR-embryo Tissue Enhancer Score (`deepstarr-embryo-score`)

Scores one or more 1,001 bp DNA sequences with a DeepSTARR-embryo ensemble and returns the mean prediction per tissue.

#### Applications

Use this tool to predict where in the *Drosophila* embryo a candidate enhancer is active, to rank designed sequences for on-target versus off-target tissue activity, or to predict tissue-specific chromatin accessibility of a 1,001 bp region.

#### Usage Tips

- **Pick the ensemble with `model_checkpoint`.** `enhancer_activity` (default) returns probabilities in [0, 1] for `brain_VNC`, `muscle`, `epidermis`, `Gut` and `brain_spec`. `accessibility` returns unbounded normalized accessibility for `brain`, `CNS`, `epidermis`, `midgut`, `somaticmuscle` and `visceralmuscle`.
- **Restrict `tissues` to save time.** Each tissue averages up to 30 fold and replicate models, so requesting only the tissues you need is proportionally faster.
- **Some published models are skipped.** 50 of the 327 models on Zenodo hold NaN weights and predict NaN even under upstream's own scripts; they are left out of each tissue's mean, and `models_per_tissue` reports how many models were averaged.
- **Check accessibility outputs for outliers.** A few published accessibility models with finite weights predict values in the hundreds or thousands, far outside the range of the others, and dominate the plain fold mean. Treat `accessibility` scores with caution; `enhancer_activity` models stay within [0, 1].
- **Sequences must be 1,001 bp.** The bundled models have a fixed input length; other lengths are rejected.
- **Your own models.** `model_checkpoint` also accepts a directory laid out like the Zenodo archives (`Results_fold<NN>_<tissue>[_DeepSTARR2]_rep<N>/Model.json` and `Model.h5`).

## Toolkit Notes

<a href="https://bio-pro.mintlify.app/tools/guides/tool-persistence"><img src="https://img.shields.io/badge/Tool_Persistence_→-046e7a?style=flat-square&logo=readthedocs&logoColor=white" alt="Tool Persistence guide"></a> <a href="https://bio-pro.mintlify.app/tools/guides/device-management"><img src="https://img.shields.io/badge/Device_Management_→-046e7a?style=flat-square&logo=readthedocs&logoColor=white" alt="Device Management guide"></a> <a href="https://bio-pro.mintlify.app/tools/guides/parallel-execution"><img src="https://img.shields.io/badge/Parallel_Execution_→-046e7a?style=flat-square&logo=readthedocs&logoColor=white" alt="Parallel Execution guide"></a> <a href="https://bio-pro.mintlify.app/tools/guides/cloud-inference"><img src="https://img.shields.io/badge/Cloud_Inference_→-046e7a?style=flat-square&logo=readthedocs&logoColor=white" alt="Cloud Inference guide"></a>

These apply to every tool in this toolkit (`deepstarr-score`, `deepstarr-embryo-score`).

- **CPU only.** The models are small Keras CNNs and run in a CPU TensorFlow 2.15 environment, which still reads the published Keras 2.2.4 JSON and HDF5 files.
- **Weights are provisioned automatically.** `setup.sh` downloads the DeepSTARR model (Zenodo record 5502060) and both DeepSTARR-embryo ensembles (Zenodo record 8011697), about 240 MB, into the managed model cache and verifies each file's SHA-256.
- **Matches upstream.** Predictions agree with upstream's own prediction scripts run under their documented environment (Python 3.7, TensorFlow 1.14, Keras 2.2.4), model by model, to float32 precision.

## References

- de Almeida, B. P., Reiter, F., Pagani, M. & Stark, A. DeepSTARR predicts enhancer activity from DNA sequence and enables the de novo design of synthetic enhancers. *Nature Genetics* 54, 613-624 (2022). DOI: [10.1038/s41588-022-01048-5](https://doi.org/10.1038/s41588-022-01048-5)
- de Almeida, B. P. et al. Targeted design of synthetic enhancers for selected tissues in the *Drosophila* embryo. *Nature* 626, 207-211 (2024). DOI: [10.1038/s41586-023-06905-9](https://doi.org/10.1038/s41586-023-06905-9)
- DeepSTARR repository: [bernardo-de-almeida/DeepSTARR](https://github.com/bernardo-de-almeida/DeepSTARR)
- DeepSTARR-embryo repository: [bernardo-de-almeida/DeepSTARR_embryo](https://github.com/bernardo-de-almeida/DeepSTARR_embryo)
- DeepSTARR data and model: [Zenodo record 5502060](https://doi.org/10.5281/zenodo.5502060)
- DeepSTARR-embryo data and models: [Zenodo record 8011697](https://doi.org/10.5281/zenodo.8011697)
