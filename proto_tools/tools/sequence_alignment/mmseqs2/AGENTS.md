# MMseqs2

## Toolkit Notes

These apply to every MMseqs2 tool in this toolkit (`mmseqs2-search-proteins`, `mmseqs2-search-genomes`, `mmseqs2-clustering`, `mmseqs2-homology-search`).

- **All four tools share a single MMseqs2 installation.** The local installation downloads the GPU-capable MMseqs2 build, which is a strict superset of the CPU-only build and runs CPU subcommands without enabling GPU code paths.

## Tools

### MMseqs2 Protein Search (`mmseqs2-search-proteins`)

- **Targets are specified on `Mmseqs2SearchProteinsConfig` via either `mmseqs_db` or `target_sequences`, but not both.** Use `mmseqs_db` for a path to a FASTA file or a prebuilt MMseqs2 database when the target set is large or reused across calls. Use `target_sequences` for short inline lists. They live on Config because every query in a run searches against the same target collection.
- **`mmseqs_db` is cached by path, not by contents.** The per-item cache key includes the path string but not the bytes at that path, so mutating the database in place (overwriting `/dbs/uniref90` with a new build at the same path) will silently return stale hits. If you swap a DB at a stable path, either clear the cache or use a versioned filename (`/dbs/uniref90_v2`) so the new path forces a fresh key.
- **`sensitivity=5.7` is the wrapper default and matches upstream `easy-search`.** Higher values recover more distant homologs at the cost of additional runtime. The accepted range is 1.0 to 7.5.
- **`only_top_hits=True` (the default) returns only the best hit per query by percent identity.** Set it to `False` to retain every hit that passes the configured thresholds.
- **A `cuda` device requires a GPU-padded index alongside the target database.** Build the index once with `mmseqs makepaddedseqdb <db> <db>.idx_pad`. The configuration validator hard-errors when the `.idx_pad` companion is missing or when a `cuda` device is combined with inline `target_sequences` (the GPU path does not accept inline targets).
- **`extra_args` accepts verbatim [`mmseqs easy-search`](https://github.com/soedinglab/MMseqs2/wiki#easy-search) CLI tokens.** Pass any flag not exposed as a typed field through this list (for example `["--alignment-mode", "3"]`). Tokens are appended after the typed flags.

### MMseqs2 Genome Search (`mmseqs2-search-genomes`)

- **Targets are specified on `Mmseqs2SearchGenomesConfig` via either `target_db` or `target_genomes`, but not both.** Use `target_db` for a FASTA file or a prebuilt MMseqs2 database. Use `target_genomes` for inline nucleotide sequences. They live on Config because every query in a run scans against the same target collection.
- **`target_db` is cached by path, not by contents.** The per-item cache key includes the path string but not the bytes at that path, so mutating the database in place will silently return stale hits. If you swap a DB at a stable path, either clear the cache or use a versioned filename so the new path forces a fresh key.
- **`sensitivity=7.5` is the wrapper default for nucleotide search.** This is a wrapper bias above the upstream MMseqs2 default of 5.7, chosen because nucleotide searches typically benefit from the higher sensitivity setting. The accepted range is 1.0 to 7.5.
- **`strand=2` (both strands) is the wrapper default.** Upstream defaults to forward strand only. Set `strand=1` to restrict to the forward strand or `strand=0` for reverse only.
- **`extra_args` accepts verbatim [`mmseqs search`](https://github.com/soedinglab/MMseqs2/wiki#search-workflow) CLI tokens.** Tokens are appended after the typed flags.

### MMseqs2 Clustering (`mmseqs2-clustering`)

- **Inputs are specified via either `input_sequences` or `mmseqs_db`, but not both.** Use `input_sequences` for inline sequences. Use `mmseqs_db` for a prebuilt database that may be reused across calls.
- **`mmseqs_db` is cached by path, not by contents.** The cache key includes the path string but not the bytes at that path, so mutating the database in place will silently return stale cluster assignments. If you swap a DB at a stable path, either clear the cache or use a versioned filename so the new path forces a fresh key.
- **`min_seq_id=0.6` is the wrapper default.** This is a wrapper bias above the upstream MMseqs2 default of 0.0, chosen as a reasonable starting point for grouping proteins into functional families. Set it higher (for example `0.95`) to remove near-duplicates, or lower (for example `0.3`) to group remote homologs.
- **`cluster_mode=0` (set-cover) is the default greedy algorithm.** Alternative modes are `1` (connected-component, BLASTclust-style) and `2` or `3` (greedy by length, CD-HIT-style).
- **The cluster representative is the first sequence to cover the cluster during greedy set-cover.** It is not necessarily the longest or most central sequence. Choose an alternative `cluster_mode` if a different representative-selection policy is needed.
- **`extra_args` accepts verbatim [`mmseqs cluster`](https://github.com/soedinglab/MMseqs2/wiki#clustering) CLI tokens.** Tokens are appended after the typed flags.

### MMseqs2 Homology Search (`mmseqs2-homology-search`)

- **The `dataset` field selects one registered reference database.** The default is `uniref30-2302`. It is a scalar enum of the searchable ColabFold-style protein databases; non-searchable or non-protein datasets are rejected by validation.
- **`search_mode="remote"` is the default.** It queries the hosted ColabFold MSA API over the network; `dataset`, `device`, and `sensitivity` are ignored, and no local database or GPU is required. Set `search_mode="local"` to run MMseqs2 against a provisioned on-disk database instead.
- **A remote search waits out a busy or briefly unavailable server.** A queued search is never abandoned on its own; only `timeout` ends that wait. A server that cannot be reached, or answers with an error page, is retried for up to 30 minutes, including while downloading the result. A search the server has been running for 2 hours is treated as stuck, and a ticket the server no longer holds is submitted again. An error status, or a request the server refuses, fails at once.
- **Local mode (`search_mode="local"`) runs on CPU unless `device` names a CUDA device.** Set `device="cuda"` (or a specific `cuda:N`) to run MMseqs2-GPU; the configuration validator hard-errors for a CUDA device on a local search on macOS or Windows, since GPU search is Linux-only.
- **Local mode requires the reference database to be provisioned once before the first call.** Run `python -m proto_tools.tools.sequence_alignment.mmseqs2.setup_databases <dataset>`, where the dataset key matches the value of `Mmseqs2HomologySearchConfig.dataset`. The wrapper does not auto-download databases at call time. (Remote mode skips this entirely.)
- **Local search needs enough RAM to hold the dataset's sequence database.** When available memory (cgroup-aware) is below that file's size, the tool logs a warning and falls back to a disk-paged (mmap) search that completes but is much slower. For a responsive search, allocate more memory or use `search_mode="remote"`.
- **Each query produces an `MSA` object or `None`.** Always check `result.msas[i] is not None` before accessing alignment properties. The `num_homologs_found` list returns `0` for queries that produced no homologs. `MSA` objects serialise to A3M or FASTA through the standard export interface.
