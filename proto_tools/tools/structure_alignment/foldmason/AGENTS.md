# FoldMason

## Toolkit Notes

These apply to every FoldMason tool in this toolkit (`foldmason-msa`, `foldmason-score-msa`).

- **FoldMason runs on CPU only.** Neither the remote service nor the local program uses a GPU. Local-mode runtime grows with both the number of structures and their lengths, since each progressive merge step performs a pairwise structural alignment.
- **Inputs are normalised to PDB before alignment.** Each `structures` entry may be a `Structure`, a file path, or raw PDB/CIF text. Every entry is serialised to PDB and written to disk as `{structure_id}.pdb` before FoldMason runs.

## Tools

### FoldMason MSA (`foldmason-msa`)

- **`foldmason-msa` supports both remote (`search_mode="remote"`, the default) and local (`search_mode="local"`) execution.** Remote mode targets the Steinegger Lab web service. Local mode runs the bundled FoldMason program and accepts the full set of alignment parameters.
- **The Steinegger Lab web service does not accept alignment parameters.** The configuration fields `gap_open`, `gap_extend`, `refine_iters`, `precluster`, and `guide_tree_newick` therefore require `search_mode="local"`.
- **`refine_iters` controls how many iterative LDDT-maximising refinement passes run after the initial progressive alignment.** Each pass adds runtime, and the default of `0` is appropriate for most workflows. Increase it only when an alignment shows poor quality in difficult regions.
- **The remote service has no authentication and no published rate limit.** `search.foldseek.com/foldmason` is a free public academic resource. High-throughput or batch workloads should be performed in `local` mode to avoid overloading the shared service.

### FoldMason Score MSA (`foldmason-score-msa`)

- **FASTA record headers must match `structure_ids`.** `msa2lddt` resolves each MSA row to its corresponding structure by matching the header against the supplied identifiers. Headers that do not correspond to a supplied structure are not scored, which can produce a misleadingly high score derived from a partial alignment.
- **`only_scoring_cols=True` normalises the average LDDT by the number of scored columns rather than by the total alignment length.** Use this option when comparing alignments with different gap content. Leaving it `False` (the default) includes gap columns in the denominator.
- **This tool runs only in local mode.** The public web service does not provide an `msa2lddt` endpoint, so every `foldmason-score-msa` call requires the local FoldMason program.
