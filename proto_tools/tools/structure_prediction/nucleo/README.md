<a href="https://bio-pro.mintlify.app/tools/structure-prediction/nucleo"><img align="right" src="https://img.shields.io/badge/View_Docs-046e7a?style=flat-square&logo=readthedocs&logoColor=white" alt="View Docs"></a><a href="examples/example.ipynb"><img align="right" src="https://img.shields.io/badge/Example_Notebook-2e7d32?style=flat-square&logo=data:image/svg+xml;base64,PHN2ZyB4bWxucz0iaHR0cDovL3d3dy53My5vcmcvMjAwMC9zdmciIHZpZXdCb3g9IjAgMCAyNCAyNCIgZmlsbD0ibm9uZSIgc3Ryb2tlPSJ3aGl0ZSIgc3Ryb2tlLXdpZHRoPSIyIiBzdHJva2UtbGluZWNhcD0icm91bmQiIHN0cm9rZS1saW5lam9pbj0icm91bmQiPjxwYXRoIGQ9Ik0yIDNoNmE0IDQgMCAwIDEgNCA0djE0YTMgMyAwIDAgMC0zLTNIMnoiLz48cGF0aCBkPSJNMjIgM2gtNmE0IDQgMCAwIDAtNCA0djE0YTMgMyAwIDAgMSAzLTNoN3oiLz48L3N2Zz4=" alt="Example Notebook"></a>

# Nucleo

> [!NOTE]
> **License:** Nucleo is open source and free for academic and commercial use under an Apache-2.0 license. Please refer to [the license](https://github.com/RNA-Structure-AI-HHMI/nucleo/blob/main/LICENSE) for full terms.

## Overview

[Nucleo](https://github.com/RNA-Structure-AI-HHMI/nucleo) is a co-folding model for RNA and its complexes, built by the Das Lab at Stanford, HHMI, and NVIDIA. This toolkit predicts the 3D structure of an RNA, alone or with proteins, DNA, and ligands. For each complex it returns the top-ranked structure with per-atom pLDDT, pTM, an RNA-specific pTM, and the model's predicted 2A3 and DMS chemical reactivity of every nucleotide.

## Background

Nucleo ([Joshi et al., 2026](https://daslab.stanford.edu/assets/pdfs/Nucleo.pdf)) builds on AlphaFold 3 and its open reproduction Protenix, with design choices for RNA: RNA alignments and templates, modules that condition on 3D templates, contacts, and chemical reactivity, and self-distillation on more than 800,000 predicted RNA structures. A trunk refines pairwise representations of the input; a diffusion module then samples atomic coordinates, and confidence heads score each sample.

Nucleo also predicts chemical mapping profiles. 2A3 is a SHAPE reagent that acylates flexible ribose 2'-hydroxyls, and DMS methylates unpaired A and C bases. Comparing predicted profiles with measured ones is one check of whether a predicted fold is consistent with experiment.

### Learning Resources

- [Nucleo paper](https://daslab.stanford.edu/assets/pdfs/Nucleo.pdf) (Joshi et al., 2026) - architecture, training data, and the evaluation on RNA structures released after the training cutoff.
- [Nucleo tutorial](https://github.com/RNA-Structure-AI-HHMI/nucleo/tree/main/tutorial) (RNA Structure AI) - worked examples with and without MSAs, templates, contacts, and reactivity.
- [Nucleo post-CASP model card](https://github.com/RNA-Structure-AI-HHMI/nucleo/blob/main/release_data/checkpoints/nucleo_post_casp.MODEL_CARD.md) (RNA Structure AI) - training recipe and intended use of the bundled checkpoint.

## Tools

### Nucleo RNA Structure Prediction (`nucleo-prediction`)

`run_nucleo_prediction` accepts `NucleoInput` and an optional `NucleoConfig`, and returns `NucleoOutput` containing the top-ranked `Structure` for each input complex. Each structure carries `NucleoMetrics`.

#### Applications

Predict the tertiary fold of natural or designed RNAs, and of RNA-protein, RNA-DNA, and RNA-ligand complexes. Use the confidence metrics to rank designs, and the predicted reactivity profiles to compare a prediction against chemical mapping data.

#### Usage Tips

- **Defaults follow upstream `predict_rna.py`.** One seed (`seeds=[101]`), five diffusion samples per seed, 200 denoising steps, and selection by pLDDT. The paper's protocol is larger: 15 seeds (101-115) with five samples each, the top five by pLDDT, and OpenMM relaxation. Pass `seeds=list(range(101, 116))` for that sampling depth; it costs about 15 times the runtime, and relaxation is not run here. Setting `seed` replaces `seeds` with that single value.
- **RNA chains run without an MSA.** The wrapper supplies no RNA alignment, the single-sequence mode upstream uses for designed RNAs. In the paper's ablation, an RNA MSA raised the mean best-of-5 TM-score by about 0.06 over the query alone, so expect lower accuracy for natural RNAs with many homologs. Protein chains use MMseqs2 MSAs when `use_msa=True`, or the alignments you supply.
- **Reactivity is per RNA chain.** `reactivity_2a3` and `reactivity_dms` hold one list per RNA chain, in chain order, with one value per nucleotide on a 0-1 sigmoid scale. They come from the same diffusion sample as the returned structure.
- **Confidence scales.** `avg_plddt`, `chain_plddt`, `ptm`, `ptm_rna`, and `iptm` are on a 0-1 scale; B-factors hold per-atom pLDDT (0-100), and `Structure.per_residue_plddt` averages them per residue on a 0-1 scale. `ptm_rna` scores RNA tokens with the RNA-specific TM-score distance scale and is present only when the complex has an RNA chain. `gpde` and `avg_pae` are in angstroms.
- **Score against a target structure with `usalign-alignment`.** pLDDT and pTM are the model's own confidence, not agreement with a known fold. To evaluate or filter predictions against a reference or design target, align the returned structure with the [US-align toolkit](../../structure_alignment/usalign/), which handles RNA and RNA-protein complexes.
- **No base pairs are returned.** Upstream annotates base pairs of predicted structures with DSSR, which is licensed separately and not bundled. Run a secondary-structure annotator on the returned structure if you need pairs.
- **`include_pae_matrix=True` adds the token-level PAE matrix.** Ligands use one token per heavy atom, so the matrix need not have one row per residue; its size grows quadratically with token count.

## Toolkit Notes

<a href="https://bio-pro.mintlify.app/tools/guides/tool-persistence"><img src="https://img.shields.io/badge/Tool_Persistence_→-046e7a?style=flat-square&logo=readthedocs&logoColor=white" alt="Tool Persistence guide"></a> <a href="https://bio-pro.mintlify.app/tools/guides/device-management"><img src="https://img.shields.io/badge/Device_Management_→-046e7a?style=flat-square&logo=readthedocs&logoColor=white" alt="Device Management guide"></a> <a href="https://bio-pro.mintlify.app/tools/guides/parallel-execution"><img src="https://img.shields.io/badge/Parallel_Execution_→-046e7a?style=flat-square&logo=readthedocs&logoColor=white" alt="Parallel Execution guide"></a> <a href="https://bio-pro.mintlify.app/tools/guides/cloud-inference"><img src="https://img.shields.io/badge/Cloud_Inference_→-046e7a?style=flat-square&logo=readthedocs&logoColor=white" alt="Cloud Inference guide"></a>

These apply to every Nucleo tool in this toolkit (`nucleo-prediction`).

- **Managed environment and assets.** First inference builds an isolated environment, installs the upstream v1.0.1 source, and downloads the `nucleo_post_casp` checkpoint and the chemical component dictionary, about 2.2 GB in total. Downloads use the managed model cache (`PROTO_MODEL_CACHE`, or `PROTO_NUCLEO_WEIGHTS_DIR` for this toolkit). Pass a path through `model_checkpoint` to load another checkpoint of the post-CASP architecture on this machine; checkpoint contents are not hashed into the result-cache key.
- **NVIDIA GPU required in practice.** Upstream supports Linux with an NVIDIA GPU. The environment follows upstream `environment.yml` (PyTorch 2.7.1, CUDA 12.8) and, on Blackwell GPUs, `environment-bw.yml`. Each call starts the upstream runner and loads the model once for all complexes in the call.
- **Prediction-only scope.** This wrapper runs the post-CASP checkpoint without templates, contact constraints, reactivity conditioning, or RNA MSAs. The CASP fleet ensemble, the specialist checkpoints, Agentic Folding, chain modifications, and relaxation are outside this toolkit's exposed API.
- **License scope.** Nucleo's code and checkpoints are Apache-2.0. Parts derived from Protenix keep their notices in the upstream [NOTICE](https://github.com/RNA-Structure-AI-HHMI/nucleo/blob/main/NOTICE). The NVIDIA cuEquivariance packages installed into the environment carry NVIDIA's own terms.
