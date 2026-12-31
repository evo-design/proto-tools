# Ensembl

## Toolkit Notes

These apply to every Ensembl tool in this toolkit (`ensembl-lookup`, `ensembl-sequence`, `ensembl-overlap`, `ensembl-xrefs`, `ensembl-vep`).

- **Requires network access.** Every tool calls the live Ensembl REST API. None runs offline and no local copy of the database is kept.
- **Subject to the Ensembl REST rate limit.** Ensembl REST enforces a uniform per-IP limit of roughly 55,000 requests per hour, returning HTTP 429 with a `Retry-After` header when exceeded. There is no account or API key that raises this limit.

## Tools

### Ensembl Lookup (`ensembl-lookup`)

- **Provide exactly one of `ensembl_id` or `symbol`.** Supplying both or neither raises a validation error. A symbol lookup also requires `config.species` to disambiguate.
- **Nested transcripts and exons are absent unless `expand` is set.** The default matches Ensembl REST and returns the gene record only, so request expansion explicitly when you need the transcript or exon hierarchy.
- **`phenotypes` and `utr` apply only to ID-based lookup.** They are sent only on the `/lookup/id` path and are ignored for a symbol lookup. `utr` additionally requires `expand`.
- **`mane` adds MANE annotations to each transcript and requires `expand`.** It works for both ID and symbol lookup on GRCh38.
- **`transcripts` keeps only the `canonical` or `mane_select` transcript.** Use it when downstream design needs one reproducible isoform. `canonical` requires `expand`, `mane_select` also requires `mane` on GRCh38, and a gene with no matching transcript comes back with an empty `Transcript` list and a message in `warnings`.

### Ensembl Sequence (`ensembl-sequence`)

- **The returned `id` may differ from the input ID.** Requesting a protein sequence for a transcript ID resolves to the corresponding protein ID, so read the record's `id` rather than assuming it echoes the input.
- **`mask` and `mask_feature` are mutually exclusive, as are the expand and trim pairs.** Setting both masks, or both `expand_5prime` and `start`, or both `expand_3prime` and `end`, raises a validation error.
- **Repeat masking and span expansion apply to genomic sequence only.** They have no effect on `cdna`, `cds`, or `protein` requests.
- **Set `multiple_sequences` when an ID maps to more than one record.** Without it, IDs that resolve to multiple sequences (patches, alternative haplotypes) return only the first.

### Ensembl Overlap (`ensembl-overlap`)

- **Records are typed only on the common fields. Feature-specific keys live in `raw`.** Different feature classes return divergent payload shapes, so read per-feature attributes from each record's `raw` dict.
- **`biotype` is most meaningful for gene and transcript features.** It filters those classes. Pairing it with unrelated feature types is unlikely to narrow results.
- **`so_term` and `variant_set` apply to variation features.** They have no effect when the feature class is not a variation type.

### Ensembl Xrefs (`ensembl-xrefs`)

- **Filter on `dbname` in the result, not just `external_db`.** A single query can return several UniProt-related and RefSeq-related entries, so select the row by its `dbname` rather than assuming one record per database.
- **`all_levels` changes result scope on gene queries.** It fans cross-references out to child transcripts and translations, which can substantially enlarge the result.
- **Set `object_type` when a stable ID resolves ambiguously.** It restricts results to one feature type when the ID could map to a gene, transcript, or translation.

### Ensembl VEP (`ensembl-vep`)

- **`transcript_consequences` and `colocated_variants` are returned as raw dicts.** Their field sets vary by consequence type and annotation toggles, so read them defensively rather than expecting a fixed shape.
- **`pick` and `per_gene` cannot be combined.** Setting both raises a validation error. Choose one collapse strategy.
- **Several annotations are species- or assembly-restricted.** MANE applies to GRCh38 only. AlphaMissense, REVEL, and CADD are human only. APPRIS, TSL, and CCDS are human and mouse only. Enabling a restricted annotation outside its scope simply yields no extra data.
- **A coding or genomic HGVS form is more reliable than a protein form.** A protein-level notation can map to multiple transcripts ambiguously, so prefer coding or genomic notation when available.
