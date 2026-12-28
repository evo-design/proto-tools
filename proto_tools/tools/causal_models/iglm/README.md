<a href="https://proto.evodesign.org/docs/tools/causal-models/iglm"><img align="right" src="https://img.shields.io/badge/View_Docs-046e7a?style=flat-square&logo=readthedocs&logoColor=white" alt="View Docs"></a><a href="examples/example.ipynb"><img align="right" src="https://img.shields.io/badge/Example_Notebook-2e7d32?style=flat-square&logo=data:image/svg+xml;base64,PHN2ZyB4bWxucz0iaHR0cDovL3d3dy53My5vcmcvMjAwMC9zdmciIHZpZXdCb3g9IjAgMCAyNCAyNCIgZmlsbD0ibm9uZSIgc3Ryb2tlPSJ3aGl0ZSIgc3Ryb2tlLXdpZHRoPSIyIiBzdHJva2UtbGluZWNhcD0icm91bmQiIHN0cm9rZS1saW5lam9pbj0icm91bmQiPjxwYXRoIGQ9Ik0yIDNoNmE0IDQgMCAwIDEgNCA0djE0YTMgMyAwIDAgMC0zLTNIMnoiLz48cGF0aCBkPSJNMjIgM2gtNmE0IDQgMCAwIDAtNCA0djE0YTMgMyAwIDAgMSAzLTNoN3oiLz48L3N2Zz4=" alt="Example Notebook"></a>

# IgLM

![IgLM](https://proto-bio.github.io/proto-assets/images/tool/iglm/hero.png)

> [!NOTE]
> **License:** IgLM is licensed under Custom (JHU Academic Software License Agreement) and has restrictions around commercial use and may require explicit attribution when utilized. Please refer to [the license](https://github.com/Graylab/IgLM/blob/main/LICENSE.md) for full terms.

## Overview

[IgLM](https://github.com/Graylab/IgLM) is a generative language model developed by the Gray Lab at Johns Hopkins University for antibody sequence design. Trained on 558 million antibody variable-domain sequences, IgLM can generate complete antibody sequences, redesign selected regions, and evaluate sequence likelihood. Generation is conditioned on antibody chain type and species of origin, allowing the model to produce sequences with different repertoire characteristics.

## Background

IgLM ([Shuai et al., 2023](https://doi.org/10.1016/j.cels.2023.10.001)) is a transformer-based language model trained on antibody sequences from the [Observed Antibody Space](https://opig.stats.ox.ac.uk/webapps/oas/) (OAS) database. Its architecture is based on [GPT-2](https://en.wikipedia.org/wiki/GPT-2), with two released checkpoints: `IgLM` (13 million parameters) and `IgLM-S` (1.4 million parameters).

The model's principal innovation is its sequence-infilling objective. During training, a randomly selected span of 10-20 amino acids is masked and appended after the remaining sequence. This allows an autoregressive model to generate replacement residues using information from both sides of the masked region.

This approach is particularly useful for antibody design, where the [complementarity-determining regions](https://en.wikipedia.org/wiki/Complementarity-determining_region) (CDRs) can be modified while retaining the surrounding framework. The authors demonstrated this by generating CDR H3 libraries for 49 therapeutic antibodies. Compared with their parent sequences, the generated libraries showed improvements in computational estimates of solubility, aggregation propensity, and sequence similarity to human antibody repertoires. These results support IgLM's use for antibody library design, although experimental characterization is still required to establish binding, stability, and developability.

IgLM also assigns likelihoods to antibody sequences, providing a quantitative measure of how well they conform to the sequence distributions learned during training. The authors demonstrated that these scores can distinguish human from non-human antibodies, achieving a reported ROC AUC of 0.96 on their evaluation dataset.

### Learning Resources

- [Observed Antibody Space](https://opig.stats.ox.ac.uk/webapps/oas/) - Database of antibody sequences used to train IgLM.
- [OAS95 dataset](https://data.graylab.jhu.edu/OAS95.tar.gz) - Sequence dataset and training/test splits associated with the original publication.

## Tools

<a href="https://proto.evodesign.org/docs/tools/guides/tool-persistence"><img src="https://img.shields.io/badge/Tool_Persistence_→-046e7a?style=flat-square&logo=readthedocs&logoColor=white" alt="Tool Persistence guide"></a> <a href="https://proto.evodesign.org/docs/tools/guides/device-management"><img src="https://img.shields.io/badge/Device_Management_→-046e7a?style=flat-square&logo=readthedocs&logoColor=white" alt="Device Management guide"></a> <a href="https://proto.evodesign.org/docs/tools/guides/parallel-execution"><img src="https://img.shields.io/badge/Parallel_Execution_→-046e7a?style=flat-square&logo=readthedocs&logoColor=white" alt="Parallel Execution guide"></a> <a href="https://proto.evodesign.org/docs/tools/guides/cloud-inference"><img src="https://img.shields.io/badge/Cloud_Inference_→-046e7a?style=flat-square&logo=readthedocs&logoColor=white" alt="Cloud Inference guide"></a>

### IgLM Sequence Generation (`iglm-sample`)

Generates antibody variable-domain sequences conditioned on chain type and species of origin. An optional N-terminal sequence can be provided as a starting prompt. Each input produces `num_sequences_per_input` distinct sequences.

#### Applications

Use `iglm-sample` to generate synthetic antibody sequence libraries or extend an existing N-terminal sequence into a complete variable domain. The original publication demonstrates the generation of human heavy chains beginning with `EVQ` and camelid heavy-chain sequences beginning with `QVQ`.

Generated sequences can be evaluated with `iglm-score` or other methods for assessing structural properties and developability.

### IgLM Span Redesign (`iglm-infill`)

Replaces a specified region of an antibody sequence with newly generated residues while preserving the surrounding sequence. The model uses both flanking regions, together with chain and species conditioning, to generate a replacement of variable length.

Each result includes the redesigned full sequence, the newly generated residues, and their positions within the resulting sequence.

#### Applications

The primary application is diversification of antibody CDR loops while retaining the parent framework. This follows the approach used in the original study, where IgLM generated alternative CDR H3 sequences for therapeutic antibodies.

The resulting libraries can be evaluated using IgLM likelihood scores, developability predictors, and downstream structural or experimental assays.

### IgLM Scoring (`iglm-score`)

Calculates the likelihood of antibody sequences under IgLM, conditioned on chain type and species of origin. The tool returns total log-likelihood, average log-likelihood, and perplexity, with optional per-position logits.

When a span is provided, the model instead evaluates the conditional likelihood of that region given the remainder of the sequence.

#### Applications

Whole-sequence likelihood can be used to assess how closely a sequence resembles the antibody repertoire represented in IgLM's training data. This is useful for comparing candidate antibodies or studying differences between antibody sequence distributions.

Conditional likelihood is particularly useful for evaluating regions generated by `iglm-infill`, allowing candidate CDR loops to be compared in the context of their surrounding framework.

These scores reflect the model's learned sequence distribution and should not be interpreted as direct predictions of binding affinity, stability, or experimental performance.

## Hardware Compatibility

<table>
<tr><th align="left">Platform</th><th>Compatible</th><th align="left" width="100%">Notes</th></tr>
<tr><td>Linux&nbsp;x86_64</td><td align="center">✓</td><td></td></tr>
<tr><td>Linux&nbsp;aarch64</td><td align="center">✓</td><td></td></tr>
<tr><td>macOS&nbsp;arm64</td><td align="center">–</td><td></td></tr>
</table>

– not yet tested on this platform. ✗ incompatible with this platform.
