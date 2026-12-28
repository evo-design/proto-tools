# ESMFold2

## Toolkit Notes

These apply to every ESMFold2 tool in this toolkit (`esmfold2-prediction`, `esmfold2-inversion-gradient`, `esmfold2-inversion-binder-gradient`).

- **Requires a GPU.** The reference backend runs ESMFold2 in PyTorch and needs an NVIDIA GPU; CPU execution is not practical. It is the only backend `esmfold2-inversion-gradient` and `esmfold2-inversion-binder-gradient` have.
- **`esmfold2-prediction` also runs on the `colabfold` backend.** It is a native port of ESMFold2, on NVIDIA GPUs and on Apple silicon (`mps`). A default call takes it on a Mac, where the reference does not run. On Linux the reference stays the default; set `backend="colabfold"` to use the port. Every setting means what it means on the reference: the worker passes each one to `cf-ef2`, and the chains get the same MSA rows, apart from the differences listed below. It folds at most 64 samples at once, so it refuses a `diffusion_samples` above that, and it refuses `step_scale`, `noise_scale`, `max_inference_sigma` and `early_exit`, which no flag carries. The gradient tools run on the reference backend only.
- **Shared `biohub_esm` environment.** ESMFold2 is part of the consolidated [Biohub/esm](https://github.com/Biohub/esm) package and shares its standalone environment with the ESM3 and ESM C toolkits, so installing any one of them provisions the others.
- **AlphaFold3-style diffusion with optional MSAs.** Predictions are stochastic, so set `seed` for reproducibility across runs. MSAs are only consumed by the `esmfold2` checkpoint; the `esmfold2-fast` checkpoint is single-sequence by construction.
- **One checkpoint serves folding and gradients.** All three tools share one worker and one loaded copy of the weights, so a prediction and a gradient call at the same `model_checkpoint` do not reload the model. Use `ToolInstance.persist_tool` across the steps of an optimization to keep it loaded.
- **The gradient tools are GPU-only and expensive.** Each call folds a complex and runs one backward per requested term. Measure a single call before choosing how many optimization steps to budget.
- **Gradients read the distogram, not coordinates.** The objectives differentiate ESMFold2's distribution over pairwise distances. They are not gradients through diffusion-generated coordinates, and no coordinates are produced or differentiated.
- **The distogram reaches 22 angstroms.** It is 64 bins dividing 2-22 A, and anything farther is clamped into the top bin, so no objective can distinguish 25 A from 35 A. Short-range quantities are unaffected and are in fact resolved slightly more finely than a wider head would manage; quantities that depend on long distances are compressed. See the per-tool tips.
- **Seeded, but deliberately stochastic.** The seed scopes checkpoint loading, dropout and the pseudo-perplexity mask draws; the reference recipe keeps language-model dropout active, so repeated calls are close rather than bit-identical.
- **Folding only.** This toolkit provides ESMFold2's structure prediction and its differentiable objectives; the broader ESM family's language-model, generation, and embedding capabilities are provided by the sibling ESM3 and ESM C toolkits.

### Provenance

The inversion structure objectives are reimplemented from the MIT-licensed ESMFold2
binder-design recipe published by the Chan Zuckerberg Biohub, at
[`cookbook/tutorials/binder_design.py`](https://github.com/bviggiano/esm/blob/1ad44674ef25f5a783273751ee3261617f4c5504/cookbook/tutorials/binder_design.py).
The "Algorithm N" labels in `standalone/objective.py` refer to that reference. The
recipe is written against `biohub/ESMFold2-Experimental-Fast`; the objectives here are
recalibrated for the production checkpoints' distogram.

The `ESMFold2-Experimental*` checkpoints load from
[provenance mirrors](https://huggingface.co/bviggiano/ESMFold2-Experimental) of Biohub's
[`biohub/ESMFold2-Experimental*`](https://huggingface.co/biohub/ESMFold2-Experimental) repos:
the same MIT-licensed weights, byte for byte, each pinned to a recorded upstream commit, kept
so the inversion configs keep working if Biohub withdraws the experimental release.
<!-- docs:ignore end -->

## Backend Differences

Known differences of the `colabfold` backend, tracked as they are found.

- **PDB, not mmCIF.** Neither build of `cf-ef2` has an mmCIF writer on Apple silicon, so both write PDB where the reference returns mmCIF. PDB cannot carry a chain ID past one character, more than 62 chains, or more than 99,999 atoms.
- **A residue outside the twenty canonical amino acids is refused on `mps`.** The Metal build maps an unrecognised protein residue to ESM token 3 where CUDA and the reference use 24, and 24 is correct. The port has one code for all of them, so the rule covers every such residue; in practice that means X, since `ESMFold2Input` refuses the rest whatever the backend. This is not a disagreement between the builds: the Metal port's `cpp/` pin is an ancestor of the CUDA port's and predates the commit that fixed it, so the refusal can be deleted once that pin moves. It is `ESMFold2Config.incompatible_input_reason`, so the whole call is refused before any complex is folded and before the batch's MSA search; with no backend named on Apple silicon it arrives as "no backend can run this call", naming the port's refusal and the reference's need for CUDA.
- **A modification code of MSE is refused on `mps`.** The Metal build's job reader rejects it, treating it as methionine rather than as a modified residue, where CUDA accepts it. Same cause as the non-canonical residue refusal. The port's own message is clear, so this one is not pre-refused.
- **No automatic retry at a shorter schedule.** The reference halves `num_sampling_steps` on GPU OOM; the port does not.
- **Sampler scales and early exit refused.** `step_scale`, `noise_scale`, `max_inference_sigma` and `early_exit` are refused, since no flag carries them and the port takes the scales from the checkpoint. Leaving them at their defaults is accepted.
- **At most 64 samples.** `diffusion_samples` above 64 is refused.
- **No per-chain confidences.** The two builds disagree about the chain-level summary fields: on Apple silicon `cf-ef2` writes no `chain_plddt` at all, and `chain_iptm` only for a complex, where CUDA writes `chain_plddt` only when its atom and pLDDT arrays agree in length. No tool here reports them, so the shared reader takes neither and the output carries the same whole-complex metrics on both builds.

## Tools

### ESMFold2 Structure Prediction (`esmfold2-prediction`)

- **`model_checkpoint` selects the variant.** `esmfold2-fast` (default) is the inference-optimized single-sequence model and is appropriate for most high-throughput applications; select `esmfold2` (with `use_msa=True`, or by attaching precomputed `msas` on the input) for the larger MSA-capable model on difficult or long targets. Setting `use_msa=True` with `esmfold2-fast` raises a validation error, and `msas` supplied with `esmfold2-fast` are ignored with a logged warning.
- **`num_loops` (default `20`) and `num_sampling_steps` (default `100`) trade computation for accuracy.** Both parameters materially affect prediction quality, with the largest gains on difficult targets such as antibody-antigen complexes. Increasing either improves accuracy but extends runtime; decreasing them accelerates high-throughput screens at some accuracy cost. The ESMfold2 paper uses 20 loops by default, while their folding examples typically use 10 loops to balance speed and accuracy.
- **Multi-modal inputs.** Protein, DNA, RNA, and small-molecule ligand chains are supported; ligands can be specified by CCD code or SMILES, and chain-level modifications are accepted. SMILES-based ligand input is supported but currently has known accuracy issues; CCD codes are recommended.
- **Confidence is reported as pLDDT, pTM, ipTM, and PAE.** Mean pLDDT (0 to 1) is the primary per-structure quality metric; `iptm` is emitted only for multi-chain complexes, and `avg_pae` is in angstroms (0 to about 32). Set `include_pae_matrix=True` to attach the full per-token PAE matrix.

### ESMFold2 Inversion Gradient (`esmfold2-inversion-gradient`)

- **One gradient spans every designable chain.** Rows are those chains' matrices concatenated in
  fold order, and `chain_rows` on each result gives the `[start, stop)` rows per chain. Terms
  therefore share one coordinate space and compose directly.
- **A chain boundary is a real boundary.** `intra_contact` counts only partners inside its own
  chain, `globularity` reads only its own sub-block, and `plm_nll` scores each chain as its own
  sequence rather than reading a boundary as a peptide bond.
- **Several terms on several chains coexist**, so `intra_contact` on chain B and on chain C are
  two separate quantities with two separate gradients.
- **`globularity` is compressed on extended chains.** It infers a radius of gyration from
  expected pairwise distances, and the distogram cannot represent beyond 22 A, so a chain whose
  real pair distances run past that is scored as more compact than it is. It still ranks compact
  against extended, but treat its absolute value as a lower bound rather than an estimate.

### ESMFold2 Inversion Binder Gradient (`esmfold2-inversion-binder-gradient`)

- **Every quantity is lower-is-better**, so composing without naming goals already minimizes
  them. `result.compose(weights={...})` reproduces any fixed weighting.
- **`inter_contact` is deliberately asymmetric.** It is scored over the target and partnered
  against the binder, so it rewards the binder reaching the target rather than the reverse. It
  is not a generic inter-chain objective, which is why the general tool does not offer it.
- **`inter_contact` discriminates weakly.** Its 22 A contact cutoff sits at the edge of what the
  distogram represents, so it admits all but the clamped top bin and separates "in contact" from
  "not" far less sharply than the shorter-range terms do. Weight it against `epitope`, whose
  12 A default cutoff is well inside the range, rather than relying on it alone.
- **`epitope` needs hotspots**, each a residue letter and a 1-indexed position such as `L15`,
  checked against the target sequence so a stale selection is rejected rather than re-aimed.
- **`plm_nll` loads a second model.** Leave it out and ESM C is never loaded.
- **The alphabet is yours.** Give any permutation of the canonical amino acids and the gradient
  comes back in that same column order.
