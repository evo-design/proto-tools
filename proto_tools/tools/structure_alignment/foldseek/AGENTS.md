# Foldseek

## Toolkit Notes

These apply to every Foldseek tool in this toolkit (`foldseek-search`, `foldseek-cluster`, `foldseek-multimer-search`, `foldseek-multimercluster`, `foldseek-rbh`).

- **Local memory consumption scales linearly with database size.** The upstream documentation gives a per-residue cost of `(6 + 1 + 1) bytes × num_residues` for Cα coordinates, 3Di letters, and amino-acid letters, and reports that the 54 million entries in AFDB50 require approximately 151 GB of RAM under default settings.
- **Accepted input formats differ by tool.** `foldseek-search`, `foldseek-multimer-search`, and `foldseek-rbh` accept a single query as a `Structure` object, file path, or raw PDB/mmCIF text (normalised to PDB before submission), `foldseek-cluster` accepts PDB, mmCIF, or FASTA, and `foldseek-multimercluster` accepts PDB or mmCIF.
- **Local execution requires a user-supplied target.** Either a prebuilt Foldseek database or a directory of structure files must be provided through the `local_db` field. No reference database is bundled with the toolkit.
- **A directory passed to `structures` caches by file content, not directory path.** Modifying files in place between calls correctly invalidates the cache, so structure-set updates do not produce stale results.
- **Local search can use an NVIDIA GPU.** Set `use_gpu=True` on any local-mode tool. The GPU build auto-installs on Linux x86_64 hosts with a compatible NVIDIA driver (`>= 525.60.13`).

## Tools

### Foldseek Search (`foldseek-search`)

- **The remote service is the default execution mode and provides a hosted set of reference databases.** Selectable databases are `pdb100`, `afdb50`, `afdb-swissprot`, `afdb-proteome`, `mgnify_esm30`, `gmgcl_id`, `BFVD`, `cath50`, and `bfmd`. The remote default queries `pdb100` and `afdb50`. Override the selection through the `databases` configuration field.
- **The alignment algorithm is selected by `mode` in remote execution and by `alignment_type` in local execution.** For `mode`, the default `3diaa` performs 3Di-plus-amino-acid local alignment, `tmalign` runs the global TM-align, and `lolalign` runs the LoL-aligner local alignment. The local-mode equivalent `alignment_type` takes the integer values `0` (3Di), `1` (TM-align), `2` (3Di+AA, the default), and `3` (LoL).
- **Local execution requires a target database.** Provide either a prebuilt Foldseek database or a directory of PDB files via the `local_db` configuration field. Foldseek constructs a temporary database from a directory of files at runtime, but a prebuilt database from `foldseek createdb` is more efficient for repeated queries.
- **`sensitivity` controls the prefilter stage during local execution.** Higher values recover more distant homologues at the cost of additional runtime. The wrapper default of 9.5 matches the upstream `--sensitivity` default.
- **Local execution can be GPU-accelerated.** Set `use_gpu=True` to run with `--gpu 1` on a compatible NVIDIA GPU host (see Toolkit Notes for requirements).

### Foldseek Cluster (`foldseek-cluster`)

- **`structures` takes at least two items, as a list or a directory path.** A list item can be a `Structure`, raw PDB, mmCIF or FASTA text, or a path (`str` or `Path`) to a `.pdb`, `.cif`, `.mmcif`, `.fasta`, `.fa` or `.faa` file (each also accepted gzipped). A string that isn't structure or FASTA text but is clearly a path (it has an extension, a `/`, or a leading `~` or `.`) must name an existing file, or input validation fails with a `ValidationError` naming the item. A directory path reads every file with one of those extensions, skips other files, and uses filename stems as the structure identifiers.
- **A single call must be all structures or all FASTA.** Format is detected per item: text starting with `>` is FASTA, anything else is parsed as PDB or mmCIF. Mixing the two is rejected by input validation. Structures are clustered directly; FASTA sequences are first converted to 3Di by ProstT5.
- **Each FASTA item holds exactly one protein sequence.** An item with more than one `>` record is rejected; pass each sequence as its own list item or file. An item with a header but no sequence is also rejected. The FASTA header is not used: each cluster member is named by its `structure_ids` entry (`structure_0`, `structure_1`, ... by default, or the filename stem for a directory), which cannot contain whitespace or `|` in FASTA mode, since Foldseek names records by the header's first word.
- **`min_seq_id=0.0` is intentional and lets 3Di structural similarity dominate cluster assignment.** Raising it adds a sequence-identity floor to cluster membership. Use a non-zero value only when a sequence-similarity constraint is desired alongside structural similarity.
- **There is no parameter that requests an exact cluster count.** Foldseek clusters by similarity threshold, not by a target count. To approximate a target number of clusters, sweep the `cov` field and select the run whose cluster count is closest to the target.

### Foldseek Multimer Search (`foldseek-multimer-search`)

- **The default remote database is `pdb100`.** Override through the `databases` configuration field with any of the values in the database list documented under `foldseek-search`.
- **The `mode` value is sent to the remote endpoint with a `complex-` prefix internally.** Configure the field as plain `3diaa`, `tmalign`, or `lolalign`. The toolkit applies the multimer wire-format prefix during submission.
- **Local execution requires a target database via `local_db`.** As with single-chain search, either a prebuilt Foldseek database or a directory of multimer files is accepted.

### Foldseek Multimer Cluster (`foldseek-multimercluster`)

- **Structure identifiers must not contain an underscore.** Foldseek emits cluster member identifiers as `{multimer_id}_{chain}`, so an underscore in the multimer identifier would silently corrupt downstream parsing. Both user-supplied and filename-derived identifiers are validated and rejected if they contain an underscore.
- **Three thresholds control cluster membership.** `multimer_tm_threshold` (default `0.65`) sets the multimer-level TM-score required for inclusion. `chain_tm_threshold` (default `0.001`) governs the per-chain TM-score required during chain-pair filtering. `interface_lddt_threshold` (default `0.5`) sets the interface quality required for a chain-pair alignment to contribute to the multimer score.

### Foldseek Reciprocal Best Hits (`foldseek-rbh`)

- **This tool runs only in local execution mode.** No remote endpoint exists for reciprocal best hits, and a `local_db` value pointing at a prebuilt database or a directory of PDB files is required.
- **The output is sparse by construction.** Most queries return zero or one hit, and the absence of a reciprocal best match indicates that no target in the database satisfies the reciprocity criterion.
