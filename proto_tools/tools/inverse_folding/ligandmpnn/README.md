<a href="https://proto.evodesign.org/docs/tools/inverse-folding/ligandmpnn"><img align="right" src="https://img.shields.io/badge/View_Docs-046e7a?style=flat-square&logo=readthedocs&logoColor=white" alt="View Docs"></a><a href="examples/example.ipynb"><img align="right" src="https://img.shields.io/badge/Example_Notebook-2e7d32?style=flat-square&logo=data:image/svg+xml;base64,PHN2ZyB4bWxucz0iaHR0cDovL3d3dy53My5vcmcvMjAwMC9zdmciIHZpZXdCb3g9IjAgMCAyNCAyNCIgZmlsbD0ibm9uZSIgc3Ryb2tlPSJ3aGl0ZSIgc3Ryb2tlLXdpZHRoPSIyIiBzdHJva2UtbGluZWNhcD0icm91bmQiIHN0cm9rZS1saW5lam9pbj0icm91bmQiPjxwYXRoIGQ9Ik0yIDNoNmE0IDQgMCAwIDEgNCA0djE0YTMgMyAwIDAgMC0zLTNIMnoiLz48cGF0aCBkPSJNMjIgM2gtNmE0IDQgMCAwIDAtNCA0djE0YTMgMyAwIDAgMSAzLTNoN3oiLz48L3N2Zz4=" alt="Example Notebook"></a>

# LigandMPNN

![LigandMPNN](https://proto-bio.github.io/proto-assets/images/tool/ligandmpnn/hero.png)

> [!NOTE]
> **License:** LigandMPNN is open source and free for academic and commercial use under an MIT license. Please refer to [the license](https://github.com/dauparas/LigandMPNN/blob/main/LICENSE) for full terms.

## Overview

Released in 2023, LigandMPNN is an inverse-folding model that designs a sequence for a protein backbone while explicitly accounting for the non-protein atoms around it: small-molecule ligands, nucleotides, and metal ions. It extends ProteinMPNN, which ignores those atoms, and substantially improves sequence recovery for residues that contact ligands, nucleic acids, or metals, making it a model of choice for binding-site and cofactor-aware design. It can design sequences for a backbone and score how well a sequence fits a structure.

## Background

LigandMPNN ([Dauparas et al., 2025](https://doi.org/10.1038/s41592-025-02626-1)) solves the inverse-folding problem for biomolecular assemblies: given a protein backbone together with the non-protein atoms around it, it predicts an amino-acid sequence compatible with that environment. It is a direct extension of ProteinMPNN, which sees only protein backbone atoms and is therefore blind to the bound ligands, nucleic acids, and metals that strongly shape which residues fit.

Internally, LigandMPNN keeps ProteinMPNN's message-passing design model and adds a second graph over the non-protein atoms. Residues and nearby ligand atoms exchange messages, and the model reads each atom's chemical element, which is what lets it reason about coordinating a metal or packing against a large or unusual ligand. It generates the sequence autoregressively and can also produce sidechain conformations so binding interactions can be inspected directly. On native backbones it recovers roughly 63% of the native residues that contact small molecules, 51% of those contacting nucleotides, and 78% of those coordinating metals.

The reference implementation is maintained by the [Institute for Protein Design](https://www.ipd.uw.edu/) at [dauparas/LigandMPNN](https://github.com/dauparas/LigandMPNN).

### Learning Resources

- [Introducing LigandMPNN](https://www.ipd.uw.edu/2025/03/introducing-ligandmpnn/) (Institute for Protein Design) - an accessible overview of what LigandMPNN adds over ProteinMPNN and when to use it.

## Tools

### LigandMPNN Sampling (`ligandmpnn-sample`)

Designs new sequences for a backbone in the presence of its non-protein context. Each input structure is encoded once, with any ligand, nucleotide, or metal atoms included, and decoded into one or more candidate sequences with a perplexity and sequence recovery score.

#### Applications

Use this to design or redesign binding sites, enzyme active sites, nucleic-acid-binding interfaces, and metal-coordination sites, where the identity of nearby non-protein atoms determines which residues work. It is the right choice over backbone-only ProteinMPNN whenever a ligand, cofactor, nucleic acid, or metal is part of the target.

#### Usage Tips

- **Keep `use_atom_context` enabled.** It defaults to `True` and is the whole point of LigandMPNN: it encodes the surrounding ligand, nucleotide, and metal atoms. Turning it off makes the model effectively ligand-blind, close to plain ProteinMPNN.
- **Set `use_side_chain_context` to `True` to honor a fixed motif.** It conditions on the sidechain atoms of fixed residues, which helps when redesigning around a preserved catalytic or binding motif. It defaults to `False`.
- **Pick the code with `implementation` and the weights with `model_checkpoint`; any combination works.** The default `implementation="foundry"` runs Foundry's LigandMPNN and emits redesigned-backbone structures. `implementation="original"` runs the upstream LigandMPNN code (fetched on first use), which matches the reference repository and returns packed full-atom structures when sampling. The two prepare the structure differently, so sequences and scores differ between them even with the same weights. `model_checkpoint` picks the published weights trained with 0.10 Å (`"ligandmpnn_v_32_010_25"`, the default) or 0.20 Å (`"ligandmpnn_v_32_020_25"`) backbone noise, or takes a path to your own `.pt` checkpoint.
- **`fixed_positions` is counted from 1, not 0**, to match biological residue selection conventions. Listed positions keep their input residue, and chains or atoms you do not redesign still act as context rather than being removed.

### LigandMPNN Scoring (`ligandmpnn-score`)

Evaluates how well existing sequences fit a structure and its non-protein context, returning log-likelihood-based metrics with optional per-position logits.

#### Applications

Use this to rank designs or assess mutations near ligands, nucleic acids, or metals, where backbone-only scoring would miss the very interactions that matter. Lower perplexity indicates a better fit to the structure and its bound environment.

#### Usage Tips

- **`scoring_mode` changes what the score means.** `single_aa` (the default) scores each position from its own conditional probability and is order-independent, which is what you usually want for ranking. `autoregressive` scores along one seed-determined decoding order, so it depends on the seed.
- **`excluded_positions` leaves residues out of the aggregate score.** Set it per (sequence, structure) input pair as a `{chain: [positions]}` selection counted from 1, not 0, to match biological residue selection conventions, so the score reflects only the residues you care about. The sampling tool uses `fixed_positions`, which holds a residue's identity rather than omitting it from a metric.
- **`return_logits` (default `False`) has a size trade-off.** Enabling it adds a per-position `(sequence length x 20)` logit array per sequence, in the shared amino-acid order `ACDEFGHIKLMNPQRSTVWY` reported as `vocab`. The model scores in its own token order, which is mapped internally. That array dominates output size and memory for long sequences, so leave it off unless you need it.

## Toolkit Notes

<a href="https://proto.evodesign.org/docs/tools/guides/tool-persistence"><img src="https://img.shields.io/badge/Tool_Persistence_→-046e7a?style=flat-square&logo=readthedocs&logoColor=white" alt="Tool Persistence guide"></a> <a href="https://proto.evodesign.org/docs/tools/guides/device-management"><img src="https://img.shields.io/badge/Device_Management_→-046e7a?style=flat-square&logo=readthedocs&logoColor=white" alt="Device Management guide"></a> <a href="https://proto.evodesign.org/docs/tools/guides/parallel-execution"><img src="https://img.shields.io/badge/Parallel_Execution_→-046e7a?style=flat-square&logo=readthedocs&logoColor=white" alt="Parallel Execution guide"></a> <a href="https://proto.evodesign.org/docs/tools/guides/cloud-inference"><img src="https://img.shields.io/badge/Cloud_Inference_→-046e7a?style=flat-square&logo=readthedocs&logoColor=white" alt="Cloud Inference guide"></a>

These apply to every LigandMPNN tool in this toolkit (`ligandmpnn-sample`, `ligandmpnn-score`).

- **Only standard residues hold a design position; everything else is ligand context.** AtomWorks moves each `HETATM` residue into a non-polymer chain, where LigandMPNN reads its atoms as context but designs nothing there. The design still covers the whole chain, with those residues at their input identity and recorded in `chains[].modifications`.
- **Selenomethionine is the exception, and is designed as methionine.** `ligandmpnn-sample` stages `MSE` as an `ATOM` record so AtomWorks' own `MSE`-to-`MET` conversion applies; left as `HETATM` the residue is lost to the chain split before that conversion runs.
- **`fixed_positions` keeps the structure's numbering.** The model matches a fixed position by residue number, so no renumbering is needed. A position naming a residue read only as context is dropped with a warning rather than failing the run, since the model never redesigns it.

- **A GPU is recommended.** LigandMPNN is a small message-passing model that also runs on CPU, but a GPU is much faster when designing or scoring many sequences.
- **The non-protein context must be in the input structure.** LigandMPNN only conditions on ligands, nucleotides, or metals that are present in the supplied structure. If they are absent, it behaves like backbone-only ProteinMPNN.

## Hardware Compatibility

<table>
<tr><th align="left">Platform</th><th>Compatible</th><th align="left" width="100%">Notes</th></tr>
<tr><td>Linux&nbsp;x86_64</td><td align="center">✓</td><td></td></tr>
<tr><td>Linux&nbsp;aarch64</td><td align="center">✓</td><td>Compiles biotite from source. Creating the environment may take longer on this platform.</td></tr>
<tr><td>macOS&nbsp;arm64</td><td align="center">–</td><td></td></tr>
</table>

– not yet tested on this platform. ✗ incompatible with this platform.
