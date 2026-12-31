# NCBI Entrez

## Toolkit Notes

These apply to every NCBI tool in this toolkit (`ncbi-esearch`, `ncbi-esummary`, `ncbi-efetch`, `ncbi-reference-bundle`).

- **Requires network access.** The Entrez tools call the live NCBI E-utilities, and `ncbi-reference-bundle` calls the NCBI Datasets API.
- **An NCBI API key raises the rate limit.** Without credentials, NCBI E-utilities permits 3 requests per second per IP. Setting credentials raises this to 10 requests per second. A key is obtained at no cost from the Settings page of a free NCBI account (https://www.ncbi.nlm.nih.gov/account/). NCBI also asks that a contact email be set. It uses the email for abuse handling and IP-block recovery. Provide credentials either via the `ncbi_api_key` / `ncbi_email` config attributes or via the `NCBI_API_KEY` / `NCBI_EMAIL` environment variables. An explicit config value overrides the env var.

## Tools

### NCBI Entrez ESearch (`ncbi-esearch`)

- **The returned IDs are Entrez UIDs, not always accessions.** Depending on the database they may be numeric GI numbers (GenInfo Identifiers). Resolve them through `ncbi-esummary` or `ncbi-efetch` to obtain accession-bearing records.
- **Date bounds need a date axis.** Setting `mindate`, `maxdate`, or `reldate` without `datetype` is rejected, because NCBI silently ignores date filters that lack an axis.
- **`sort` and `field` are database-specific.** A key valid on `pubmed` may be invalid on `protein`. Consult the Entrez help for the database being queried.

### NCBI Entrez ESummary (`ncbi-esummary`)

- **The summary shape depends on the database.** A `gene` summary nests fields under the UID key while `protein` and `nuccore` summaries expose record fields directly. Read the structure for the database queried rather than assuming a fixed schema.
- **Multiple identifiers can be summarized in one call.** Passing a comma-joined list of UIDs returns one entry per UID, which is the efficient way to screen a full `ncbi-esearch` hit set.
- **A missing record raises rather than returning empty.** An unresolved database-and-identifier pair raises an error, so guard identifiers that may be obsolete or suppressed.

### NCBI Entrez EFetch (`ncbi-efetch`)

- **Restricted to sequence databases.** Only `protein`, `nuccore`, and `nucleotide` return sequence bodies. Metadata databases require `ncbi-esummary` instead.
- **`fasta_cds_na` requires a nucleotide database.** This return format extracts coding DNA and is rejected for `db="protein"`, since CDS extraction has no meaning on a protein record.
- **Subsequence coordinates are 1-indexed and inclusive on both ends, to match biological residue selection conventions.** Position 1 is the first residue, and `seq_stop` is included in the returned span.
- **Strand `"-"` returns the reverse complement.** Antisense retrieval applies to nucleotide databases. It returns the reverse complement of the requested region.

### NCBI Reference Bundle (`ncbi-reference-bundle`)

- **Pin a version.** `accession` needs a versioned `GCA_` or `GCF_` accession such as `GCF_000005845.2`. An NCBI Datasets page link works too. An unversioned accession is rejected, since its content can change.
- **Pick formats with `annotation_types`.** NCBI serves each format natively, so there is no conversion: `GENOME_FASTA`, `GENOME_GFF`, `RNA_FASTA` and `PROT_FASTA` by default, plus `GENOME_GBFF` (GenBank flat file), `GENOME_GTF`, and `CDS_FASTA` on request. Only the requested files are downloaded and stored.
- **Not every assembly has every file.** A path is `None` when the assembly has no such file. For example, E. coli K-12 has no transcript FASTA.
- **Bundles are reused.** A second call for the same accession returns the existing bundle without a download, as long as it was fetched with at least the requested `annotation_types`. Pass `destination_dir` to extract somewhere else. It must be empty or hold an earlier bundle.
- **Runs only where you can read its files.** The bundle is written to the disk of the machine running the tool, so it works with the CLI or Python, and the hosted service refuses it.
- **Size is checked before downloading.** NCBI's size estimate is compared with `max_download_bytes` (5 GB by default. The human assembly is about 1.2 GB), and the download stops if it runs past the limit. A failed download never leaves a partial bundle.
