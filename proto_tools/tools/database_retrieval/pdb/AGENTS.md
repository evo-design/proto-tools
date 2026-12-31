# PDB

## Toolkit Notes

These apply to every PDB tool in this toolkit (`pdb-fetch-entry`, `pdb-fetch-fasta`, `pdb-sequence-search`, `pdb-structure-similarity`).

- **Requires network access.** The tools call the live RCSB PDB HTTP endpoints. They do not run offline and keep no local copy of the archive.
- **Subject to RCSB rate limits.** RCSB throttles clients that exceed a few requests per second and returns HTTP 429 when the limit is exceeded. Space out high-volume requests, since no account or API key is available to raise the limit.
- **Runs on CPU.** There is no model and no GPU. Latency is dominated by the network round-trip.

## Tools

### PDB Fetch Entry (`pdb-fetch-entry`)

- **Resolution is absent for some methods.** NMR and fiber-diffraction entries have no resolution value, so `resolution` is `None`. Filter on it before sorting entries by quality.
- **This is metadata only.** The tool returns the title, method, and resolution, not atomic coordinates or a structure file.
- **An unknown accession is not an error.** A missing or obsolete accession returns an empty output rather than raising, so check the populated fields before using the result.

### PDB Fetch FASTA (`pdb-fetch-fasta`)

- **One record can cover several chains.** A single `PdbChain` carries every author-assigned chain identifier that shares its sequence, so a homo-oligomer collapses to one record with multiple `chain_ids`.
- **Protein classification is heuristic.** A chain is called protein only when it contains amino-acid letters absent from nucleotide alphabets. Peptide nucleic acids and other hybrid molecules may be misclassified.
- **An unknown accession is not an error.** A missing or obsolete accession returns an empty `chains` list rather than raising.
- **Exporting to `fasta` writes the original headers.** The `fasta` export emits each record using its stored FASTA header verbatim. `json` and `csv` are also supported, with the `csv` form joining shared chain identifiers with a semicolon.

### PDB Sequence Search (`pdb-sequence-search`)

- **Coverage is the PDB, not all of UniProt.** Only sequences with a deposited structure can match. For proteins without one, search UniProt or NCBI with `blast-search` instead.
- **Identity is over the aligned region.** A short fragment can match at 1.0 identity while covering a small part of the entity. Check `query_beg`/`query_end` and `subject_beg`/`subject_end` before treating a hit as the same protein.
- **`chain_ids` are author chain IDs.** They match what `pdb-fetch-fasta` reports, unlike the `label_asym_id` values `pdb-structure-similarity` uses.
- **No match returns an empty result.** RCSB answers HTTP 204 when nothing passes the cutoffs, which comes back as an empty `hits` list with `total_count` 0. Loosen `evalue_cutoff` or `identity_cutoff` if you expected hits.
- **Queries shorter than 10 residues are rejected.** RCSB does not search shorter sequences, so the input fails validation before any request is sent.
- **Short nucleic-acid queries rarely match, even when the sequence is in the PDB.** A 12-nt Dickerson dodecamer, or the same sequence doubled to 24 nt, returns no hits even at `evalue_cutoff=10`, although hundreds of entries contain it. Use DNA or RNA queries of roughly 50 nt or more, or look up short oligonucleotides by PDB ID with `pdb-fetch-fasta`.
- **RNA queries are converted from T to U.** RCSB rejects T in an RNA query, so a sequence copied from a DNA source is converted automatically and the conversion is logged at INFO.
- **Unsupported characters fail validation.** Gaps (`-`), stops (`*`), and letters RCSB cannot search for the chosen `sequence_type` are rejected before any request. This includes `X` in proteins and `N` in nucleic acids: RCSB accepts them, but its sequence server then fails with HTTP 500. Remove or replace them before searching.
- **Computed models are off by default.** `include_computed_models` adds RCSB's computed structure models to the search, but RCSB's sequence server often times out on that index.
- **Turn off `annotate` for large result sets.** Annotation adds one GraphQL request per query. With `annotate=False`, hits carry only identifiers and alignment statistics.
- **Annotation failures are reported, not hidden.** If the GraphQL request returns only errors, the tool raises. If some hits come back without annotation, those hits keep `None` annotation fields and the output's `warnings` lists their entity IDs.

### PDB Structure Similarity (`pdb-structure-similarity`)

- **This is not Foldseek or an exact TM-align result.** `predicted_tm_score` comes from RCSB's learned embedding model, so treat it as an estimate rather than a measured alignment score.
- **For exact scores, align the retrieved hits yourself.** Fetch hit identifiers with `pdb-fetch-entry` and align them against your query with a `structure_alignment` tool such as `tmalign-alignment` or `usalign-alignment`.
- **`chain_id` is RCSB's `label_asym_id`, not the author chain ID.** The two often match but can differ: in 1EFA, author chains A to C (protein) are label chains C to E, and label chains A and B are DNA. `pdb-fetch-fasta` reports author IDs, so check the label ID on the entry's RCSB page before querying. Chain hit identifiers (`1YCR.A`) use label IDs too.
- **Use `global` for whole-fold similarity and `local` for shared substructures.** Match `target_search_space` to chains (`polymer_entity_instance`) or assemblies (`assembly`).
- **Custom structures leave the local environment.** Their coordinates and embedded sequences are sent to RCSB's public upload service. Public `pdb_id` queries upload nothing.
- **A small result limit can miss hits.** `number_of_candidates` (at most 10,000, RCSB's per-request cap) bounds the approximate search, and `predicted_tm_score_cutoff` filters by score. `total_count` reports how many matches RCSB found in all.
