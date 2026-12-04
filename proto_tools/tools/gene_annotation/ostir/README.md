<a href="https://bio-pro.mintlify.app/tools/gene-annotation/ostir"><img align="right" src="https://img.shields.io/badge/View_Docs-046e7a?style=flat-square&logo=readthedocs&logoColor=white" alt="View Docs"></a><a href="examples/example.ipynb"><img align="right" src="https://img.shields.io/badge/Example_Notebook-2e7d32?style=flat-square&logo=data:image/svg+xml;base64,PHN2ZyB4bWxucz0iaHR0cDovL3d3dy53My5vcmcvMjAwMC9zdmciIHZpZXdCb3g9IjAgMCAyNCAyNCIgZmlsbD0ibm9uZSIgc3Ryb2tlPSJ3aGl0ZSIgc3Ryb2tlLXdpZHRoPSIyIiBzdHJva2UtbGluZWNhcD0icm91bmQiIHN0cm9rZS1saW5lam9pbj0icm91bmQiPjxwYXRoIGQ9Ik0yIDNoNmE0IDQgMCAwIDEgNCA0djE0YTMgMyAwIDAgMC0zLTNIMnoiLz48cGF0aCBkPSJNMjIgM2gtNmE0IDQgMCAwIDAtNCA0djE0YTMgMyAwIDAgMSAzLTNoN3oiLz48L3N2Zz4=" alt="Example Notebook"></a>

# OSTIR

> [!NOTE]
> **License:** OSTIR has a GPL-3.0 license. Please refer to [the license](https://github.com/barricklab/ostir/blob/master/LICENSE) for full terms.

## Overview

[OSTIR](https://github.com/barricklab/ostir) (Open Source Translation Initiation Rates) from the [Barrick Lab](https://barricklab.org/) predicts how fast bacterial ribosomes initiate translation at each start codon of an mRNA. It is the maintained open-source successor of the Salis Lab RBS Calculator v1.0, and computes every free energy term with the [ViennaRNA Package](https://www.tbi.univie.ac.at/RNA/).

## Background

Translation initiation in bacteria starts when the 30S ribosomal subunit binds the [ribosome binding site](https://en.wikipedia.org/wiki/Ribosome-binding_site) (RBS): the 3' tail of the 16S rRNA (the anti-Shine-Dalgarno sequence) pairs with the [Shine-Dalgarno](https://en.wikipedia.org/wiki/Shine-Dalgarno_sequence) motif a few nucleotides upstream of the start codon. The RBS Calculator ([Salis et al., 2009](https://doi.org/10.1038/nbt.1568)) models this as an equilibrium between folded mRNA and the assembled 30S complex. The total free energy is a sum of terms: rRNA:mRNA hybridization (`dG_rRNA_mRNA`), start codon pairing with the initiator tRNA (`dG_start_codon`), a penalty for non-optimal spacing between the Shine-Dalgarno pairing and the start codon (`dG_spacing`), the cost of unfolding the standby site (`dG_standby`), and the folding energy of the free mRNA around the start codon (`dG_mRNA`). The initiation rate is proportional to `exp(-beta * dG_total)`.

OSTIR ([Roots et al., 2021](https://doi.org/10.21105/joss.03362)) reimplements that model on current ViennaRNA releases, adds multi-threaded scanning and multi-FASTA/CSV input, and recalibrates the energy model parameters against the Salis et al. 2009 RBS measurements. For each AUG, GUG or UUG it returns the predicted `expression` (arbitrary units, comparable between sequences scored with the same anti-Shine-Dalgarno) along with each energy term.

### Learning Resources

- [OSTIR wiki](https://github.com/barricklab/ostir/wiki) (Barrick Lab) - command-line and Python usage, input formats, and the meaning of each output column.
- [Ribosome-Binding-Site-Calculator-v1.0](https://github.com/hsalis/Ribosome-Binding-Site-Calculator-v1.0) (Salis Lab) - the original open-source RBS Calculator that OSTIR builds on.

## Tools

### OSTIR Translation Initiation Rate (`ostir`)

Scores the start codons of one or more mRNAs and returns, per sequence, one `OstirPrediction` per start codon with its 1-indexed position, predicted initiation rate (`expression`), Shine-Dalgarno spacing, and the free energy terms behind the prediction.

#### Applications

Use this to rank or design ribosome binding sites for bacterial expression constructs, to check that a designed 5' UTR drives the intended start codon rather than an upstream or out-of-frame one, or to estimate the relative translation rate of native genes. Pair it with a promoter model such as `promoter-calculator` when predicting end-to-end expression of a cassette.

#### Usage Tips

- **Set `start_positions` to score one start codon.** Without it OSTIR evaluates every AUG, GUG and UUG in the sequence, which on a full coding sequence returns many internal codons. Give the 1-indexed position of the intended start codon to get exactly one prediction.
- **Include enough 5' UTR and coding sequence.** The model folds roughly 35 nt upstream through 35 nt downstream of the start codon. A start codon closer to either end than that is scored with truncated context.
- **Set `anti_shine_dalgarno` for non-E. coli hosts.** The default `ACCTCCTTA` is the 3' end of the *E. coli* 16S rRNA. Other bacteria need their own 9 nt tail. Values are only comparable between predictions made with the same tail.
- **`expression` is a relative rate.** It is calibrated for ranking and fold-changes, not absolute protein levels. Codon usage, mRNA stability and protein degradation are not modelled.

## Toolkit Notes

<a href="https://bio-pro.mintlify.app/tools/guides/tool-persistence"><img src="https://img.shields.io/badge/Tool_Persistence_→-046e7a?style=flat-square&logo=readthedocs&logoColor=white" alt="Tool Persistence guide"></a> <a href="https://bio-pro.mintlify.app/tools/guides/device-management"><img src="https://img.shields.io/badge/Device_Management_→-046e7a?style=flat-square&logo=readthedocs&logoColor=white" alt="Device Management guide"></a> <a href="https://bio-pro.mintlify.app/tools/guides/parallel-execution"><img src="https://img.shields.io/badge/Parallel_Execution_→-046e7a?style=flat-square&logo=readthedocs&logoColor=white" alt="Parallel Execution guide"></a> <a href="https://bio-pro.mintlify.app/tools/guides/cloud-inference"><img src="https://img.shields.io/badge/Cloud_Inference_→-046e7a?style=flat-square&logo=readthedocs&logoColor=white" alt="Cloud Inference guide"></a>

These apply to every OSTIR tool in this toolkit (`ostir`).

- **Runs on CPU only.** OSTIR is a thermodynamic model evaluated with ViennaRNA. There are no model weights and no GPU acceleration.
- **Pinned to ViennaRNA 2.6.4.** That is the ViennaRNA release OSTIR 1.1.3 pins and validates, so the environment uses Python 3.11, the newest Python with 2.6.4 wheels.
- **`threads` parallelises within one sequence.** It speeds up long inputs with many start codons and does not change predictions. Sequences in one call run one after another.
