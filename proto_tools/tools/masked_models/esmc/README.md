<a href="https://proto.evodesign.org/docs/tools/masked-models/esmc"><img align="right" src="https://img.shields.io/badge/View_Docs-046e7a?style=flat-square&logo=readthedocs&logoColor=white" alt="View Docs"></a><a href="examples/example.ipynb"><img align="right" src="https://img.shields.io/badge/Example_Notebook-2e7d32?style=flat-square&logo=data:image/svg+xml;base64,PHN2ZyB4bWxucz0iaHR0cDovL3d3dy53My5vcmcvMjAwMC9zdmciIHZpZXdCb3g9IjAgMCAyNCAyNCIgZmlsbD0ibm9uZSIgc3Ryb2tlPSJ3aGl0ZSIgc3Ryb2tlLXdpZHRoPSIyIiBzdHJva2UtbGluZWNhcD0icm91bmQiIHN0cm9rZS1saW5lam9pbj0icm91bmQiPjxwYXRoIGQ9Ik0yIDNoNmE0IDQgMCAwIDEgNCA0djE0YTMgMyAwIDAgMC0zLTNIMnoiLz48cGF0aCBkPSJNMjIgM2gtNmE0IDQgMCAwIDAtNCA0djE0YTMgMyAwIDAgMSAzLTNoN3oiLz48L3N2Zz4=" alt="Example Notebook"></a>

# ESM C (Cambrian)

![ESM C (Cambrian)](https://proto-bio.github.io/proto-assets/images/tool/esmc/hero.png)

> [!NOTE]
> **License:** ESM C (Cambrian) is open source and free for academic and commercial use under an MIT license. Please refer to [the license](https://github.com/Biohub/esm/blob/main/LICENSE.md) for full terms.

## Overview

ESM C ("Cambrian") is [Biohub](https://biohub.ai)'s embedding-focused protein language model. This toolkit wraps the `esmc_300m`, `esmc_600m`, and `esmc_6b` models to produce per-sequence embeddings and optional per-position scores (logits) from supplied protein sequences, and to decompose those activations with sparse autoencoders (SAEs) into a large, sparsely-active feature space that is easier to interpret than raw embeddings. It does not support sequence sampling or scoring.

## Background

ESM C ([Biohub](https://biohub.ai/papers/esm_protein.pdf)) is a protein language model trained with the masked language modeling objective: during training, residues are hidden at random and the model learns to predict the original amino acid from the surrounding residues on both sides. For each residue it produces a contextual numerical representation (an embedding), along with per-position scores (logits) over the 20 standard amino acids.

ESM C is distributed in the same `esm` software package as ESM3, but does not include ESM3's structure track or sequence-generation capability. It provides only embeddings and per-position scores. Three model sizes are wrapped here, all MIT-licensed: `esmc_300m` (embedding size 960, 30 layers), `esmc_600m` (embedding size 1152, 36 layers), and `esmc_6b` (embedding size 2560, 80 layers). The 6B model is the largest ESM C variant and underpins both the ESM Atlas and the ESMFold2 structure predictor, which is trained on top of a frozen ESM C 6B.

An SAE is trained to reconstruct a language model's internal activations through a bottleneck that permits only `k` active features per position out of a much larger codebook. The sparsity pressure pushes individual features toward single interpretable concepts, so a feature may correspond to a specific structural or functional property such as a zinc-binding site, a beta barrel, or a transmembrane helix. Biohub trained SAEs on ESM C using the TopK approach and used them to organize the ESM Atlas, a map of 6.8 billion proteins ([Biohub](https://www.biorxiv.org/content/10.64898/2026.06.03.729735)).

The SAEs were trained with two structural hyperparameters that set granularity. `k` fixes how many features are allowed to activate per residue, with lower values not able to reconstruct the activation as accurately, but higher values are harder to interpret, since a residue explained by 512 features is barely more legible than the dense embedding the SAE replaced. `k=64` is the balance Biohub trained across every layer. Additionally, the `codebook_size` of each SAE fixes how many features exist in total. Small codebooks group related concepts into one feature, for example a single metal-binding feature. Large codebooks split that into dedicated zinc-finger, iron-sulfur, and calcium-binding features. Every combination of layer, `k`, and `codebook_size` is a separately trained SAE rather than a runtime setting, and not all combinations were published.

## Tools

<a href="https://proto.evodesign.org/docs/tools/guides/tool-persistence"><img src="https://img.shields.io/badge/Tool_Persistence_→-046e7a?style=flat-square&logo=readthedocs&logoColor=white" alt="Tool Persistence guide"></a> <a href="https://proto.evodesign.org/docs/tools/guides/device-management"><img src="https://img.shields.io/badge/Device_Management_→-046e7a?style=flat-square&logo=readthedocs&logoColor=white" alt="Device Management guide"></a> <a href="https://proto.evodesign.org/docs/tools/guides/parallel-execution"><img src="https://img.shields.io/badge/Parallel_Execution_→-046e7a?style=flat-square&logo=readthedocs&logoColor=white" alt="Parallel Execution guide"></a> <a href="https://proto.evodesign.org/docs/tools/guides/cloud-inference"><img src="https://img.shields.io/badge/Cloud_Inference_→-046e7a?style=flat-square&logo=readthedocs&logoColor=white" alt="Cloud Inference guide"></a>

### ESM C Embeddings (`esmc-embedding`)

Runs each input sequence through ESM C once and averages the per-residue representations, excluding the start and end tokens and any padding, into a single fixed-length vector per sequence. Per-position scores (logits) over the 20 standard amino acids are also returned when requested.

#### Applications

The averaged embedding is a learned numerical representation of a protein, suitable for machine-learning tasks such as clustering, classification, and property prediction, and for similarity search by comparing these vectors (for example with cosine similarity). The optional per-position scores give the model's predicted amino-acid preference at each site, useful for conservation analysis and for examining the model's expectations at specific positions. ESM C is embedding-focused, so it is the lighter-weight choice when you need embeddings or per-position scores but not sequence generation or scoring.

### ESM C Gradient (`esmc-gradient`)

Scores a relaxed amino-acid distribution under ESM C's masked pseudo-log-likelihood and returns the derivative of that score with respect to the distribution. Each position is masked in turn and predicted from its bidirectional context, so the objective is the mean negative log-likelihood over all residues. The backward pass reaches the input distribution through the embedding table.

#### Applications

This is the differentiable form of ESM C naturalness, intended as an objective inside a sequence-design loop: an optimizer holds a relaxed distribution over amino acids, asks for the gradient, and steps the distribution toward sequences ESM C considers more plausible. Setting `compute_gradient=False` turns it into a forward-only naturalness score, which is the cheaper call when ranking candidates rather than optimizing them (for example, scoring MCMC proposals).

### ESM C SAE Features (`esmc-sae-features`)

Runs each sequence through the ESM C backbone once with SAEs attached to the requested layers, and returns the active codebook features at each residue, ordered by descending magnitude. Start and end tokens are stripped so positions align with the input sequence: `feature_indices[0]` holds the features for residue 1, and the `position` column of an exported CSV is 1-indexed, matching the rest of proto-tools.

#### Applications

Feature activations show which concepts the model recognizes at each residue, which supports interpreting what drives an embedding, locating functional sites without supervision, and comparing how proteins are represented internally. Because features are sparse and indexed, activations are directly comparable across proteins: within one SAE, a feature index always denotes the same learned concept. Indices are not comparable between different SAEs, including different layers of the same backbone, since each is trained separately and orders its codebook arbitrarily. The `ESMC-6B-sae-layer60-k64-codebook16384` SAE additionally has agent-generated natural-language descriptions for its codebook, available through the ESM Atlas.

## Hardware Compatibility

<table>
<tr><th align="left">Platform</th><th>Compatible</th><th align="left" width="100%">Notes</th></tr>
<tr><td>Linux&nbsp;x86_64</td><td align="center">✓</td><td></td></tr>
<tr><td>Linux&nbsp;aarch64</td><td align="center">✓</td><td></td></tr>
<tr><td>macOS&nbsp;arm64</td><td align="center">–</td><td></td></tr>
</table>

– not yet tested on this platform. ✗ incompatible with this platform.
