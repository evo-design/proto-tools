<a href="https://proto.evodesign.org/docs/tools/causal-models/evo2"><img align="right" src="https://img.shields.io/badge/View_Docs-046e7a?style=flat-square&logo=readthedocs&logoColor=white" alt="View Docs"></a><a href="examples/example.ipynb"><img align="right" src="https://img.shields.io/badge/Example_Notebook-2e7d32?style=flat-square&logo=data:image/svg+xml;base64,PHN2ZyB4bWxucz0iaHR0cDovL3d3dy53My5vcmcvMjAwMC9zdmciIHZpZXdCb3g9IjAgMCAyNCAyNCIgZmlsbD0ibm9uZSIgc3Ryb2tlPSJ3aGl0ZSIgc3Ryb2tlLXdpZHRoPSIyIiBzdHJva2UtbGluZWNhcD0icm91bmQiIHN0cm9rZS1saW5lam9pbj0icm91bmQiPjxwYXRoIGQ9Ik0yIDNoNmE0IDQgMCAwIDEgNCA0djE0YTMgMyAwIDAgMC0zLTNIMnoiLz48cGF0aCBkPSJNMjIgM2gtNmE0IDQgMCAwIDAtNCA0djE0YTMgMyAwIDAgMSAzLTNoN3oiLz48L3N2Zz4=" alt="Example Notebook"></a>

# Evo 2

![Evo 2](https://proto-bio.github.io/proto-assets/images/tool/evo2/hero.png)

> [!NOTE]
> **License:** Evo 2 is open source and free for academic and commercial use under an Apache-2.0 license. Please refer to [the license](https://github.com/arcinstitute/evo2/blob/main/LICENSE) for full terms.

## Overview

Evo 2 is an autoregressive DNA language model from Arc Institute and Stanford, trained at single-nucleotide resolution across all domains of life. This toolkit wraps it to generate new DNA sequences from a prompt, design DNA from a shared set of in-context examples, and score how likely supplied DNA sequences are under the model.

## Background

Evo 2 ([Brixi et al., 2026](https://doi.org/10.1038/s41586-026-10176-5)) is a DNA language model trained with an autoregressive objective: during training the model learns to predict the next nucleotide given all preceding nucleotides. Training used the [OpenGenome2](https://huggingface.co/datasets/arcinstitute/opengenome2) dataset, which spans bacterial, archaeal, eukaryotic, and phage genomes across all domains of life, so the model is not restricted to any single clade. It is available at several scales, the largest being 40 billion parameters, and uses the StripedHyena 2 architecture, a sequence model that combines convolutional state-space layers with a smaller number of attention layers. This design lets the model process very long stretches of DNA, up to roughly one million nucleotides for the long-context checkpoints, without the memory cost a pure attention model would incur at that length. Several checkpoints are also offered with shorter context windows for lower memory use, and one variant is trained specifically on Microviridae phage genomes.

The autoregressive objective yields two capabilities directly. Sampling from the predicted next-nucleotide distributions produces new candidate sequences, and reading off the probabilities the model assigns to an existing sequence gives a likelihood score that reflects how closely the sequence matches the patterns seen during training. Evo 2 is the second model in the Evo family; the earlier [Evo1](https://proto.evodesign.org/docs/tools/causal-models/evo1) was trained only on prokaryotic and phage genomes, whereas Evo 2 extends to eukaryotic genomes and longer context.

### Learning Resources

- [The Illustrated Evo 2](https://research.nvidia.com/labs/dbr/blog/illustrated-evo2/) (NVIDIA Research) - a visual walkthrough of the Evo 2 architecture and how the model processes and generates DNA.
- [Evo 2 Mechanistic Interpretability](https://arcinstitute.org/tools/evo/evo-mech-interp) (Arc Institute) - an interactive look at the internal features Evo 2 learns, built with sparse autoencoders to surface interpretable genomic patterns.

## Tools

### Evo 2 In-context Design (`evo2-icl`)

In-context learning (ICL) conditions pretrained Evo 2 7B on example DNA without retraining. Supply a FASTA-derived pool of DNA or protein sequences. The tool selects examples, composes DNA prompts, and returns designs in the input alphabet for FASTA export.

#### Applications

Use examples of a sequence family, such as regulatory DNA with a shared experimental activity, to condition candidate generation. The ICL study is **Few-shot regulatory sequence design with a genomic language model** (manuscript, paper URL coming soon). The [HepG2 example pool](https://github.com/evo-design/ICL_regulatory/blob/main/inference/data/invitro_cell_activity_seqprop/HepG2.fasta) contains 463 regulatory sequences of 200 bp each.

#### Usage Tips

- **Default run.** Draw up to 16 examples, join them with a single `N` separator, and generate 20 designs of 200 bp. Generation always runs to the requested length. Sampling defaults are temperature `1.0`, top K `4`, and top P `0.9`.
- **Choose the examples.** `n_shots` sets examples per prompt. `n_prompts` sets the number of prompts, each producing `num_sequences` designs. Use `fixed_examples=True` to take the first records in FASTA order instead of sampling.
- **Protein input and output.** Set `sequence_type="protein"` to supply the 20 standard amino acids. Examples are reverse-translated by uniformly sampling synonymous codons from the standard genetic code, using `codon_seed` (default `42`). Length is measured in amino acids. Outputs include protein designs and matching `dna_sequences`. Stop codons remain `*` and ambiguous codons become `X`, with warnings. No start or stop codon is added.
- **Reproduce a run.** `example_seed` controls example selection, `codon_seed` controls reverse translation, and `seed` controls generation. Keep all three seeds and the prompt order fixed to reproduce a run. Change only `seed` to sample new designs from the same prompts.

### Evo 2 Sampling (`evo2-sample`)

Generates DNA sequences by autoregressive sampling. Given one or more prompt sequences in Evo 2's prompt format, the model extends each prompt nucleotide by nucleotide, drawing each new nucleotide from the model's predicted distribution under the configured `temperature`, `top_k`, and `top_p` settings, until `max_new_tokens` new nucleotides have been produced or an end-of-sequence token is sampled. A key-value cache makes long generations efficient and can be carried forward to continue a generation.

#### Applications

This tool produces candidate DNA sequences for downstream design and screening, including genes, regulatory regions, and longer multi-gene segments. Because Evo 2 is trained across all domains of life, it can be prompted with eukaryotic as well as prokaryotic and phage context, unlike the prokaryote-and-phage-only Evo1. The prompt sets the biological context for what follows.

#### Usage Tips

- **Match the checkpoint to the task.** `evo2_7b` (the default), `evo2_20b`, and `evo2_40b` are the 1M-context models in increasing size and capability. The `evo2_7b_base`, `evo2_40b_base`, and `evo2_1b_base` checkpoints are 8K-context counterparts (`evo2_1b_base` is the smallest). `evo2_7b_262k` is a 262K-context variant. `evo2_7b_microviridae` is a 7B model adapted on Microviridae genomes for generating that bacteriophage family.
- **Prompts use Evo 2's prompt format.** Prompt strings follow Evo 2's special tokenization (for example a leading `+~` before DNA). See the upstream [Evo 2 documentation](https://github.com/arcinstitute/evo2) for the conventions.
- **`top_k` defaults to 4, the size of the DNA alphabet.** It exists mainly to keep generation on the four bases rather than other byte tokens, so it is not the diversity parameter. Control diversity with `temperature` (lower stays near the training distribution, higher explores it) and leave `top_p` at its default unless you specifically want nucleus sampling.
- **Output includes the prompt by default.** `prepend_prompt=True` (the default for this toolkit) returns the prompt joined to its continuation. Set it `False` to receive only the newly generated nucleotides.
- **Prompt length plus `max_new_tokens` (default 32) must fit the engine's context window.** vLLM fits the context to the checkpoint and available GPU memory. Requests that exceed it fail before generation.
- **`stop_at_eos` ends generation early** when the model emits an end-of-sequence token. Set it to `False` to always produce the full `max_new_tokens`.
- **Generated sequences are candidates.** Validate them with downstream tools (for example ORF detection, structure prediction, or homology search) before drawing biological conclusions.

### Evo 2 Scoring (`evo2-score`)

Scores existing DNA sequences under the Evo 2 model. For each sequence, it computes the model's predicted probability of every nucleotide given the preceding nucleotides and aggregates these into a log-likelihood, an average log-likelihood per nucleotide, and a perplexity. Optionally returns the per-position logits, alongside the token vocabulary giving their column order.

#### Applications

This tool measures how well a DNA sequence matches the patterns the model learned during training across all domains of life. Lower perplexity means the sequence is more consistent with that distribution. Use it to rank or filter candidate sequences (including the output of `evo2-sample`), to compare variants of a sequence, or to assess sequences from organisms outside the prokaryotic and phage range that Evo1 covers.

#### Usage Tips

- **Compare length-normalized scores within one checkpoint.** Total `log_likelihood` scales with sequence length, so use `perplexity` or `avg_log_likelihood` when comparing sequences of different lengths. Different checkpoints learn different distributions that are not calibrated to a common scale, so scores from different `model_checkpoint` values are hard to compare directly. A lower perplexity means the sequence is more consistent with that checkpoint's training distribution.
- **`return_logits` defaults to `False`.** Leave it off unless you need the per-position distributions, since the logits tensor is large (sequence length by a 512-token vocabulary).
- **`prepend_bos` adds a beginning-of-sequence token** before scoring. Leave it `False` unless matching a specific upstream convention.

## Toolkit Notes

<a href="https://proto.evodesign.org/docs/tools/guides/tool-persistence"><img src="https://img.shields.io/badge/Tool_Persistence_→-046e7a?style=flat-square&logo=readthedocs&logoColor=white" alt="Tool Persistence guide"></a> <a href="https://proto.evodesign.org/docs/tools/guides/device-management"><img src="https://img.shields.io/badge/Device_Management_→-046e7a?style=flat-square&logo=readthedocs&logoColor=white" alt="Device Management guide"></a> <a href="https://proto.evodesign.org/docs/tools/guides/parallel-execution"><img src="https://img.shields.io/badge/Parallel_Execution_→-046e7a?style=flat-square&logo=readthedocs&logoColor=white" alt="Parallel Execution guide"></a> <a href="https://proto.evodesign.org/docs/tools/guides/cloud-inference"><img src="https://img.shields.io/badge/Cloud_Inference_→-046e7a?style=flat-square&logo=readthedocs&logoColor=white" alt="Cloud Inference guide"></a>

These apply to every Evo 2 tool in this toolkit (`evo2-icl`, `evo2-sample`, `evo2-score`).

- **Requires a high-memory GPU. Memory scales with model size and context length.** The 7B checkpoint needs a high-memory NVIDIA GPU. The 20B model needs more. The 40B variants remain unsupported in this wrapper. CPU execution is not supported.
- **Fast inference.** All three tools use [evo2_flash](https://github.com/evo-design/evo2_flash) on vLLM, with continuous batching, chunked prefill, and shared-prefix caching. `batch_size`, `cached_generation`, and `force_prompt_threshold` remain accepted for compatibility. vLLM manages these internally.
- **Trained across all domains of life.** Evo 2 covers prokaryotic, eukaryotic, archaeal, and phage genomes. For prokaryote-and-phage-only generation with a smaller model, [Evo1](https://proto.evodesign.org/docs/tools/causal-models/evo1) is an alternative.

### Inference backend

The managed environment pins evo2_flash to `c71eb6f4`, vLLM to `0.26.0+cu129`, and PyTorch to `2.11.0+cu129` on Python 3.12, plus a tool-local CUDA 12.9 toolkit and GCC 14 that Triton and FlashInfer use to compile kernels at runtime. It requires Linux x86_64 and an NVIDIA GPU. Published Flash checkpoints use the shared Hugging Face cache. Checkpoints that need conversion, including local Vortex weights, are converted once into that cache. Inference uses bfloat16 and the default, unquantized KV cache.

A sampling seed assigns an independent stream to each prompt in input order. Repeated seeded calls are reproducible within this backend. Samples need not match the previous Vortex implementation byte for byte. Scoring uses each sequence's real length, without scoring padding. `return_logits=True` performs an additional prefill to reconstruct full-vocabulary logits.

Persistent-worker continuation handles retain exact token prefixes while vLLM manages their GPU cache. Continue with the full returned sequence as the prompt. Handles may be forked and released as before. Workers are bound to their assigned GPU. Device changes and eviction restart the worker, releasing the engine and invalidating its continuation handles. In-process CPU offload is not supported.

## Hardware Compatibility

<table>
<tr><th align="left">Platform</th><th>Compatible</th><th align="left" width="100%">Notes</th></tr>
<tr><td>Linux&nbsp;x86_64</td><td align="center">✓</td><td></td></tr>
<tr><td>Linux&nbsp;aarch64</td><td align="center">✓</td><td>Compiles FlashInfer kernels on the first run. The first run may take longer on this platform.</td></tr>
<tr><td>macOS&nbsp;arm64</td><td align="center">–</td><td></td></tr>
</table>

– not yet tested on this platform. ✗ incompatible with this platform.
