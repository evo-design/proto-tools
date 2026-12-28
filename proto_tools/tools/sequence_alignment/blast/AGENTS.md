# BLAST

## Toolkit Notes

These apply to every BLAST tool in this toolkit (`blast-search`, `local-blast-search`, `blast-create-db`).

- **Hits include the standard BLAST tabular fields and alignment detail.** Each `BlastHit` carries the twelve canonical `-outfmt 6` fields plus aligned query (`qseq`), aligned subject (`sseq`), and BTOP traceback operations. Local BLAST returns all three alignment-detail fields. Online XML returns the aligned strings and leaves `btop` null. These fields allow consumers to distinguish terminal from internal mismatches. `pident` is reported on a 0-to-100 scale. CSV export deliberately retains the established twelve-column schema. JSON and the typed Python records retain the additive alignment-detail fields.
- **Online FASTA inputs are searched as one multi-query request.** Every record is submitted under its FASTA identifier, and empty records or duplicate identifiers are rejected. The response must contain exactly one result per submitted identifier, so a missing or unexpected query fails rather than reading as a query with no hits. `metadata["query_ids"]` lists them all. One `timeout` covers the whole request, so split large inputs into batches or search a local database.
- **Online searches identify the caller and follow NCBI's request pacing.** Requests carry a `proto-tools` User-Agent naming the caller rather than Biopython's generic `BiopythonClient`, which NCBI has rejected. Submissions are spaced at least 10 seconds apart within a process, and each search is polled once a minute until it finishes. `timeout` bounds the whole search, every request and wait included, so a slow NCBI response or a cooldown that would run past it ends when it elapses. An NCBI `Cannot accept request, error code: -99` rejection is retried twice on submission (after 60 and 120 seconds). While polling it counts as still pending. A failed, unknown, or non-XML poll response raises instead of returning an empty result.
- **The local installation downloads the platform-specific NCBI BLAST+ distribution on first use.** The standalone setup pulls the appropriate NCBI BLAST+ tarball and extracts the `blastn`, `blastp`, `blastx`, `tblastn`, `tblastx`, and `makeblastdb` executables. No reference database is bundled, so `local-blast-search` requires either a user-built database from `blast-create-db` or a separately downloaded NCBI database.
- **`blast-search` runs in the main process and installs nothing.** It is a client for NCBI's web service and never uses the BLAST+ environment. `local-blast-search` and `blast-create-db` run in that environment, which is built on first use.

## Tools

### BLAST Search (`blast-search`)

- **The `program` field must match the query and database types.** Mismatched combinations return no hits and waste a search. Use `blastn` for nucleotide-against-nucleotide, `blastp` for protein-against-protein, `blastx` for a nucleotide query against a protein database, `tblastn` for a protein query against a nucleotide database, and `tblastx` for translated nucleotide against translated nucleotide.
- **To identify a protein from a short or mutated fragment, try a fast search first.** Online BLAST jobs wait in NCBI's queue, often for several minutes per query. [`pdb-sequence-search`](https://proto.evodesign.org/docs/tools/database-retrieval/pdb) returns MMseqs2 hits over the PDB in about a second, and `mmseqs2-search-proteins` against a local Swiss-Prot or UniRef database covers proteins without structures in seconds. Use online BLAST when those miss or when you need NCBI's `nr` coverage.
- **Searches run on NCBI's servers and are limited by NCBI rate limits.** The `database` field selects from the hosted reference databases (`nt`, `nr`, `refseq_rna`, `refseq_protein`, `swissprot`, `pdb`, `pataa`, `patnt`). High-throughput or batch workloads should use `local-blast-search` against a downloaded database to avoid being throttled or blocked by NCBI.
- **`evalue` is the primary parameter controlling sensitivity.** The BLAST+ default of `10.0` is permissive and returns spurious hits. Set it to `1e-5` or stricter to filter out alignments that would occur by chance, or use a higher value when searching for short or divergent matches.
- **Only the parameters NCBI's web service accepts are available.** Query coverage (`qcov_hsp_perc`), masking and low-complexity filters (`soft_masking`, `dust`, `seg`), strand selection, task presets, `num_threads`, and raw BLAST+ flags (`extra_args`) belong to `local-blast-search`, and passing one here is a validation error.

### Local BLAST Search (`local-blast-search`)

- **The `program` field must match the query and database types.** Mismatched combinations return no hits and waste a search. Use `blastn` for nucleotide-against-nucleotide, `blastp` for protein-against-protein, `blastx` for a nucleotide query against a protein database, `tblastn` for a protein query against a nucleotide database, and `tblastx` for translated nucleotide against translated nucleotide.
- **`database` is required and points at a prebuilt database.** Build one with `blast-create-db` or download a prebuilt NCBI database. The path is the database stem with no file extension, and the configuration validator hard-errors when it is missing. The registered example searches the database that `blast-create-db`'s example builds, so run that example first.
- **`evalue` is the primary parameter controlling sensitivity.** The BLAST+ default of `10.0` is permissive and returns spurious hits. Set it to `1e-5` or stricter to filter out alignments that would occur by chance, or use a higher value when searching for short or divergent matches.
- **`extra_args` accepts verbatim BLAST+ CLI tokens.** Pass any CLI flag not exposed as a typed field through this list (for example `["-max_hsps", "1"]`).
- **`num_threads` sets the BLAST+ thread count.** It defaults to 4, above the BLAST+ default of 1, and does not change results, so it is not part of the cache key.

### Create BLAST Database (`blast-create-db`)

- **`dbtype` must match the input FASTA type.** Use `"nucl"` for nucleotide sequences and `"prot"` for amino-acid sequences. The configuration validator hard-errors on any other value, and a mismatch against the FASTA content will be caught by `makeblastdb` at runtime.
- **`out_prefix` defaults to the input FASTA stem in the same directory.** Set it explicitly when the database should live in a different location or under a different name.
- **`parse_seqids=True` is required for FASTA identifiers to be addressable.** Enable it when downstream calls need to retrieve sequences by identifier through `blastdbcmd` or when building a taxonomy-aware database. Pair it with `hash_index=True` for faster identifier lookups.
- **`extra_args` accepts verbatim `makeblastdb` CLI tokens.** Use it for niche flags not exposed as typed fields, such as `["-mask_data", "/path/to/mask"]` for premasking input or `["-gi_mask", "..."]` for taxonomy-related options.
