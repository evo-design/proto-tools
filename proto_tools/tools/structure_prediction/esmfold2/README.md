<a href="https://proto.evodesign.org/docs/tools/structure-prediction/esmfold2"><img align="right" src="https://img.shields.io/badge/View_Docs-046e7a?style=flat-square&logo=readthedocs&logoColor=white" alt="View Docs"></a><a href="examples/example.ipynb"><img align="right" src="https://img.shields.io/badge/Example_Notebook-2e7d32?style=flat-square&logo=data:image/svg+xml;base64,PHN2ZyB4bWxucz0iaHR0cDovL3d3dy53My5vcmcvMjAwMC9zdmciIHZpZXdCb3g9IjAgMCAyNCAyNCIgZmlsbD0ibm9uZSIgc3Ryb2tlPSJ3aGl0ZSIgc3Ryb2tlLXdpZHRoPSIyIiBzdHJva2UtbGluZWNhcD0icm91bmQiIHN0cm9rZS1saW5lam9pbj0icm91bmQiPjxwYXRoIGQ9Ik0yIDNoNmE0IDQgMCAwIDEgNCA0djE0YTMgMyAwIDAgMC0zLTNIMnoiLz48cGF0aCBkPSJNMjIgM2gtNmE0IDQgMCAwIDAtNCA0djE0YTMgMyAwIDAgMSAzLTNoN3oiLz48L3N2Zz4=" alt="Example Notebook"></a>

# ESMFold2

![ESMFold2](https://proto-bio.github.io/proto-assets/images/tool/esmfold2/hero.png)

> [!NOTE]
> **License:** ESMFold2 is open source and free for academic and commercial use under an MIT license and may require explicit attribution when utilized. Please refer to [the license](https://github.com/Biohub/esm/blob/main/LICENSE.md) for full terms.

## Overview

ESMFold2 is [Biohub](https://biohub.ai)'s all-atom biomolecular structure predictor and successor to ESMFold. It folds complexes containing proteins, DNA, RNA, and small-molecule ligands, from sequence alone or with an optional multiple-sequence alignment (MSA). This toolkit runs ESMFold2 on a local GPU, both to predict structures and to differentiate structural objectives with respect to a designed sequence, across the MSA-capable `esmfold2` checkpoint and the inference-optimized single-sequence `esmfold2-fast` checkpoint.

## Background

ESMFold2 ([Candido et al., 2026](https://biohub.ai/papers/esm_protein.pdf)) extends the ESM family from protein-only single-sequence folding to all-atom prediction of biomolecular complexes. Where the original ESMFold ([Lin et al., 2023](https://doi.org/10.1126/science.ade2574)) used the ESM-2 protein language model as a learned substitute for an MSA and folded a single protein chain into a backbone, ESMFold2 supports proteins, DNA, RNA, small-molecule ligands, modified residues, and covalent bonds in a single joint prediction, comparable in scope to AlphaFold3 and Boltz-2. The model can be run in single-sequence mode, or, when an MSA is available for a protein chain, conditioned on the alignment to recover the evolutionary signal that aids prediction of difficult or sparsely-engineered targets.

Architecturally, ESMFold2 conditions on representations from the frozen ESMC 6B language model, pools them into a two-dimensional pair representation refined through a stack of folding layers with a stabilized recurrent update, and concludes with a diffusion transformer that denoises directly into all-atom coordinates. Two inference-time parameters, the number of refinement loops through the folding stack and the number of diffusion sampling steps, trade computation time for accuracy and can materially improve predictions on difficult targets, especially antibody-antigen complexes. Alongside the structure, ESMFold2 reports calibrated confidence: a per-residue predicted local distance difference test (pLDDT), a predicted aligned error (PAE) for the relative placement of any two tokens, and predicted template-modeling (pTM) and interface predicted template-modeling (ipTM) scores that summarize overall and interface accuracy.

Two checkpoints are available. `esmfold2` is the larger, MSA-capable model recommended for difficult or long targets where alignment signal aids prediction; `esmfold2-fast` is an inference-optimized single-sequence variant intended for high-throughput applications. Both are distributed under the MIT license at [Biohub/esm](https://github.com/Biohub/esm), the consolidated package that also distributes ESM3 and ESM C.

Folding a sequence says what a design is likely to do; inverting that prediction says how to change it. The gradient tools take a relaxed, continuous distribution over the designed chain instead of a discrete sequence, which makes the fold differentiable end to end: a derivative taken through the folding trunk says how to move each residue's distribution to improve the predicted complex. The quantities are read off the predicted distogram, the model's distribution over pairwise distances. Contact objectives score how confidently a residue is placed near a partner, globularity compares a chain's radius of gyration against the empirical scaling for a packed protein of the same length, and the epitope objective aims a binder at named target residues. A language-model term scores the designed chain's plausibility as a sequence, which counteracts the tendency of a purely structural objective to drift toward sequences that fold well on paper and not at all in reality.

### Learning Resources

- [ESMFold2 model card](https://huggingface.co/biohub/ESMFold2) (Biohub) - architecture details, training data, benchmark results, and intended-use guidance for the MSA-capable checkpoint.

## Tools

<a href="https://proto.evodesign.org/docs/tools/guides/tool-persistence"><img src="https://img.shields.io/badge/Tool_Persistence_→-046e7a?style=flat-square&logo=readthedocs&logoColor=white" alt="Tool Persistence guide"></a> <a href="https://proto.evodesign.org/docs/tools/guides/device-management"><img src="https://img.shields.io/badge/Device_Management_→-046e7a?style=flat-square&logo=readthedocs&logoColor=white" alt="Device Management guide"></a> <a href="https://proto.evodesign.org/docs/tools/guides/parallel-execution"><img src="https://img.shields.io/badge/Parallel_Execution_→-046e7a?style=flat-square&logo=readthedocs&logoColor=white" alt="Parallel Execution guide"></a> <a href="https://proto.evodesign.org/docs/tools/guides/cloud-inference"><img src="https://img.shields.io/badge/Cloud_Inference_→-046e7a?style=flat-square&logo=readthedocs&logoColor=white" alt="Cloud Inference guide"></a>

### ESMFold2 Structure Prediction (`esmfold2-prediction`)

Predicts the all-atom 3D structure of a biomolecular complex. Each input complex can combine protein, DNA, RNA, and ligand chains (with optional chain-level modifications); the assembly is folded by ESMFold2 and returned as a predicted `Structure` per complex with confidence metrics: pLDDT, pTM, interface pTM (for multi-chain complexes), and predicted aligned error.

#### Applications

This tool predicts the structure of multi-component assemblies such as protein-protein, protein-DNA, protein-RNA, and protein-ligand complexes, including antibody-antigen interfaces where ESMFold2 is reported to be competitive with AlphaFold3. Running it on a multi-chain complex also estimates how confidently the components are placed relative to each other through interface pTM and PAE, which is informative for assessing predicted interfaces.

### ESMFold2 Inversion Gradient (`esmfold2-inversion-gradient`)

General protein-complex inversion. A complex is a list of chains in fold order, each either
**fixed** (a discrete `sequence`) or **designable** (relaxed `logits`). Any number of chains may
be designed at once; fixed chains are folded as context and receive no gradient.

| term | measures | units |
|---|---|---|
| `intra_contact` | self-contact over a chain's two best contacts inside that same chain | — |
| `globularity` | that chain's radius of gyration in excess of a packed protein | angstroms |
| `plm_nll` | ESM C masked pseudo-perplexity of that chain, scored on its own | nats per masked position |

Each term names the chain it evaluates through `chain_id`; with exactly one designable chain the
default resolves on its own.

#### Applications

Hallucinating a monomer, redesigning one chain inside a fixed assembly, or co-designing several
chains of a complex in one optimization.

### ESMFold2 Inversion Binder Gradient (`esmfold2-inversion-binder-gradient`)

Binder design against one fixed target. The two chain roles are part of the model rather than
something to configure, so the input is a target sequence, a relaxed binder, and optional
hotspots.

Offers the three single-chain terms above, applied to the binder, plus two interface terms:

| term | measures | units |
|---|---|---|
| `inter_contact` | interface contact between the target and the binder | — |
| `epitope` | contact surprisal between the binder and named target hotspots | — |

#### Applications

A gradient-based binder design loop: an optimizer holds the relaxed binder, asks for the
gradient, and steps it, weighing interface contact against the binder's own foldability.

## Hardware Compatibility

<table>
<tr><th align="left">Platform</th><th><code>esmfold2-prediction</code></th><th><code>esmfold2-inversion-binder-gradient</code></th><th><code>esmfold2-inversion-gradient</code></th><th align="left" width="100%">Notes</th></tr>
<tr><td>Linux&nbsp;x86_64</td><td align="center" nowrap>✓ reference, colabfold</td><td align="center" nowrap>✓ reference</td><td align="center" nowrap>✓ reference</td><td></td></tr>
<tr><td>Linux&nbsp;aarch64</td><td align="center" nowrap>✓ reference, colabfold</td><td align="center" nowrap>✓ reference</td><td align="center" nowrap>✓ reference</td><td></td></tr>
<tr><td>macOS&nbsp;arm64</td><td align="center" nowrap>✓ colabfold</td><td align="center" nowrap>–</td><td align="center" nowrap>–</td><td></td></tr>
</table>

– not yet tested on this platform. ✗ incompatible with this platform.

## References

- Candido, S. et al. Language Modeling Materializes a World Model of Protein Biology. *Preprint* (2026). [biohub.ai/papers/esm_protein.pdf](https://biohub.ai/papers/esm_protein.pdf)
- Lin, Z. et al. Evolutionary-scale prediction of atomic-level protein structure with a language model. *Science* (2023). [doi.org/10.1126/science.ade2574](https://doi.org/10.1126/science.ade2574)
