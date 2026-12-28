<a href="https://proto.evodesign.org/docs/tools/database-retrieval/ncbi"><img align="right" src="https://img.shields.io/badge/View_Docs-046e7a?style=flat-square&logo=readthedocs&logoColor=white" alt="View Docs"></a><a href="examples/example.ipynb"><img align="right" src="https://img.shields.io/badge/Example_Notebook-2e7d32?style=flat-square&logo=data:image/svg+xml;base64,PHN2ZyB4bWxucz0iaHR0cDovL3d3dy53My5vcmcvMjAwMC9zdmciIHZpZXdCb3g9IjAgMCAyNCAyNCIgZmlsbD0ibm9uZSIgc3Ryb2tlPSJ3aGl0ZSIgc3Ryb2tlLXdpZHRoPSIyIiBzdHJva2UtbGluZWNhcD0icm91bmQiIHN0cm9rZS1saW5lam9pbj0icm91bmQiPjxwYXRoIGQ9Ik0yIDNoNmE0IDQgMCAwIDEgNCA0djE0YTMgMyAwIDAgMC0zLTNIMnoiLz48cGF0aCBkPSJNMjIgM2gtNmE0IDQgMCAwIDAtNCA0djE0YTMgMyAwIDAgMSAzLTNoN3oiLz48L3N2Zz4=" alt="Example Notebook"></a>

# NCBI Entrez

![NCBI Entrez](https://proto-bio.github.io/proto-assets/images/tool/ncbi/hero.png)

> [!NOTE]
> **License:** NCBI Entrez retrieves data from NCBI's Entrez databases, in the public domain (U.S. Government public domain). The client wrapper code is MIT-licensed. Please refer to [the data terms](https://www.ncbi.nlm.nih.gov/home/about/policies/) for full terms.

## Overview

[NCBI Entrez](https://www.ncbi.nlm.nih.gov/search/) is the [National Center for Biotechnology Information](https://www.ncbi.nlm.nih.gov/)'s search and retrieval system over its biological sequence databases, accessed through the Entrez Programming Utilities (E-utilities). This toolkit wraps three E-utilities endpoints: `ncbi-esearch` (query term to matching record UIDs), `ncbi-esummary` (document-summary metadata for a UID or accession), and `ncbi-efetch` (full sequence records as parsed FASTA for the protein and nucleotide databases). A fourth tool, `ncbi-reference-bundle`, downloads whole genome assemblies from the separate [NCBI Datasets](https://www.ncbi.nlm.nih.gov/datasets/) service.

## Background

[NCBI Entrez](https://www.ncbi.nlm.nih.gov/search/) and its underlying sequence archive are described in the GenBank report ([Sayers et al., 2022](https://doi.org/10.1093/nar/gkab1135)), published in *Nucleic Acids Research*. The Entrez system and the [E-utilities](https://www.ncbi.nlm.nih.gov/books/NBK25501/) are operated by the [National Center for Biotechnology Information](https://www.ncbi.nlm.nih.gov/) (NCBI), part of the [U.S. National Library of Medicine](https://www.nlm.nih.gov/) (NLM). Entrez unifies search and retrieval across more than forty interconnected databases, including the protein, nucleotide, and gene databases used here, with records drawn from sources such as [RefSeq](https://www.ncbi.nlm.nih.gov/refseq/) and [GenBank](https://www.ncbi.nlm.nih.gov/genbank/).

Internally, each tool issues an HTTP GET to the E-utilities base endpoint `https://eutils.ncbi.nlm.nih.gov/entrez/eutils`. `ncbi-esearch` calls `esearch.fcgi` and returns the JSON `idlist`. `ncbi-esummary` calls `esummary.fcgi` and returns the JSON result map. `ncbi-efetch` calls `efetch.fcgi` with a FASTA `rettype` and parses the response into records. Every request carries a fixed `tool=` identifier. The `email=` and `api_key=` parameters are sent only when `ncbi_email` and `ncbi_api_key` are configured. The request URL surfaced on outputs is sanitized so the API key and email are stripped before it is returned. Records and their provenance come directly from NCBI's live E-utilities, so results reflect the database state at query time rather than a fixed release snapshot. `ncbi-reference-bundle` instead calls the NCBI Datasets v2 API ([O'Leary et al., 2024](https://doi.org/10.1038/s41597-024-03571-y)), whose versioned assembly accessions name fixed sequence content.

### Learning Resources

- [Entrez Programming Utilities Help](https://www.ncbi.nlm.nih.gov/books/NBK25501/) (NCBI) - the official E-utilities reference covering each endpoint, parameters, and response formats.
- [General usage guidelines and API key information](https://www.ncbi.nlm.nih.gov/books/NBK25497/) (NCBI) - the official guidance on rate limits, the `tool` and `email` parameters, and obtaining an API key.
- [Entrez Help](https://www.ncbi.nlm.nih.gov/books/NBK3837/) (NCBI) - introduction to Entrez databases, search field tags, and query syntax.

## Tools

### NCBI Entrez ESearch (`ncbi-esearch`)

Runs a query term against a chosen Entrez database and returns the list of matching record UIDs, with optional pagination, sort key, single-field restriction, and date filtering on a modification, publication, or Entrez date axis.

#### Applications

Use this as the entry point of an Entrez retrieval pipeline: resolve a gene symbol and organism to candidate protein or nucleotide UIDs, page through a large hit set with `retstart` and `max_results`, or restrict a literature query by date before downstream processing. The returned UIDs feed directly into [`ncbi-esummary`](https://proto.evodesign.org/docs/tools/database-retrieval/ncbi) for metadata screening and [`ncbi-efetch`](https://proto.evodesign.org/docs/tools/database-retrieval/ncbi) for sequence retrieval, and a resolved accession pairs naturally with the [UniProt](https://proto.evodesign.org/docs/tools/database-retrieval/uniprot) and [sequence-fetch](https://proto.evodesign.org/docs/tools/database-retrieval/sequence-fetch) tools.

#### Usage Tips

- **The returned IDs are Entrez UIDs, not always accessions.** Depending on the database they may be numeric GI numbers (GenInfo Identifiers). Resolve them through `ncbi-esummary` or `ncbi-efetch` to obtain accession-bearing records.
- **Date bounds need a date axis.** Setting `mindate`, `maxdate`, or `reldate` without `datetype` is rejected, because NCBI silently ignores date filters that lack an axis.
- **`sort` and `field` are database-specific.** A key valid on `pubmed` may be invalid on `protein`. Consult the Entrez help for the database being queried.

### NCBI Entrez ESummary (`ncbi-esummary`)

Retrieves the document summary for a UID or accession from a chosen Entrez database and returns the summary as a database-specific mapping alongside the sanitized request URL.

#### Applications

Use this to screen candidates cheaply before fetching full records: take the UIDs from [`ncbi-esearch`](https://proto.evodesign.org/docs/tools/database-retrieval/ncbi), inspect titles, lengths, or organism fields in the summary, and select the canonical record before paying the cost of a sequence download with [`ncbi-efetch`](https://proto.evodesign.org/docs/tools/database-retrieval/ncbi). A `gene`-database summary also bridges organism-level data to protein-centric records in the [UniProt](https://proto.evodesign.org/docs/tools/database-retrieval/uniprot) tool by resolving the canonical gene symbol.

#### Usage Tips

- **The summary shape depends on the database.** A `gene` summary nests fields under the UID key while `protein` and `nuccore` summaries expose record fields directly. Read the structure for the database queried rather than assuming a fixed schema.
- **Multiple identifiers can be summarized in one call.** Passing a comma-joined list of UIDs returns one entry per UID, which is the efficient way to screen a full `ncbi-esearch` hit set.
- **A missing record raises rather than returning empty.** An unresolved database-and-identifier pair raises an error, so guard identifiers that may be obsolete or suppressed.

### NCBI Entrez EFetch (`ncbi-efetch`)

Fetches full sequence records by UID or accession from the protein, nuccore, or nucleotide databases, returning parsed FASTA records and the sanitized request URL, with optional subsequence and strand selection.

#### Applications

Use this to pull reference sequences into a design or analysis pipeline: retrieve a wild-type protein before sequence design, fetch a coding DNA sequence with `return_format="fasta_cds_na"` for codon-usage analysis, or extract a defined genomic region for regulatory-element work. It is the final stage of the canonical Entrez chain, consuming UIDs produced by [`ncbi-esearch`](https://proto.evodesign.org/docs/tools/database-retrieval/ncbi) and screened with [`ncbi-esummary`](https://proto.evodesign.org/docs/tools/database-retrieval/ncbi), and complements the [UniProt](https://proto.evodesign.org/docs/tools/database-retrieval/uniprot) and [sequence-fetch](https://proto.evodesign.org/docs/tools/database-retrieval/sequence-fetch) tools for cross-source retrieval.

#### Usage Tips

- **Restricted to sequence databases.** Only `protein`, `nuccore`, and `nucleotide` return sequence bodies. Metadata databases require `ncbi-esummary` instead.
- **`fasta_cds_na` requires a nucleotide database.** This return format extracts coding DNA and is rejected for `db="protein"`, since CDS extraction has no meaning on a protein record.
- **Subsequence coordinates are 1-indexed and inclusive on both ends, to match biological residue selection conventions.** Position 1 is the first residue, and `seq_stop` is included in the returned span.
- **Strand `"-"` returns the reverse complement.** Antisense retrieval applies to nucleotide databases. It returns the reverse complement of the requested region.

### NCBI Reference Bundle (`ncbi-reference-bundle`)

Downloads the NCBI Datasets bundle for a versioned assembly accession and returns an `assembly` summary (organism, taxonomy ID, assembly name and level, total length, contig count, GC content) with typed paths to each file NCBI provides in the requested formats. Bundles go to `$PROTO_DATABASES_DIR/ncbi/<accession>/` by default, the same shared root as the other reference databases, and a later call reuses a bundle already there instead of downloading it again.

#### Applications

Use this to materialize a fixed genome, transcript, protein, and annotation reference for reproducible specificity searches and sequence design, such as the genome FASTA an off-target search scans.

#### Usage Tips

- **Pin a version.** `accession` needs a versioned `GCA_` or `GCF_` accession such as `GCF_000005845.2`. An NCBI Datasets page link works too. An unversioned accession is rejected, since its content can change.
- **Pick formats with `annotation_types`.** NCBI serves each format natively, so there is no conversion: `GENOME_FASTA`, `GENOME_GFF`, `RNA_FASTA` and `PROT_FASTA` by default, plus `GENOME_GBFF` (GenBank flat file), `GENOME_GTF`, and `CDS_FASTA` on request. Only the requested files are downloaded and stored.
- **Not every assembly has every file.** A path is `None` when the assembly has no such file. For example, E. coli K-12 has no transcript FASTA.
- **Bundles are reused.** A second call for the same accession returns the existing bundle without a download, as long as it was fetched with at least the requested `annotation_types`. Pass `destination_dir` to extract somewhere else. It must be empty or hold an earlier bundle.
- **Runs only where you can read its files.** The bundle is written to the disk of the machine running the tool, so it works with the CLI or Python, and the hosted service refuses it.
- **Size is checked before downloading.** NCBI's size estimate is compared with `max_download_bytes` (5 GB by default. The human assembly is about 1.2 GB), and the download stops if it runs past the limit. A failed download never leaves a partial bundle.

## Toolkit Notes

<a href="https://proto.evodesign.org/docs/tools/guides/tool-persistence"><img src="https://img.shields.io/badge/Tool_Persistence_→-046e7a?style=flat-square&logo=readthedocs&logoColor=white" alt="Tool Persistence guide"></a> <a href="https://proto.evodesign.org/docs/tools/guides/device-management"><img src="https://img.shields.io/badge/Device_Management_→-046e7a?style=flat-square&logo=readthedocs&logoColor=white" alt="Device Management guide"></a> <a href="https://proto.evodesign.org/docs/tools/guides/parallel-execution"><img src="https://img.shields.io/badge/Parallel_Execution_→-046e7a?style=flat-square&logo=readthedocs&logoColor=white" alt="Parallel Execution guide"></a> <a href="https://proto.evodesign.org/docs/tools/guides/cloud-inference"><img src="https://img.shields.io/badge/Cloud_Inference_→-046e7a?style=flat-square&logo=readthedocs&logoColor=white" alt="Cloud Inference guide"></a>

These apply to every NCBI tool in this toolkit (`ncbi-esearch`, `ncbi-esummary`, `ncbi-efetch`, `ncbi-reference-bundle`).

- **Requires network access.** The Entrez tools call the live NCBI E-utilities, and `ncbi-reference-bundle` calls the NCBI Datasets API.
- **An NCBI API key raises the rate limit.** Without credentials, NCBI E-utilities permits 3 requests per second per IP. Setting credentials raises this to 10 requests per second. A key is obtained at no cost from the Settings page of a free NCBI account (https://www.ncbi.nlm.nih.gov/account/). NCBI also asks that a contact email be set. It uses the email for abuse handling and IP-block recovery. Provide credentials either via the `ncbi_api_key` / `ncbi_email` config attributes or via the `NCBI_API_KEY` / `NCBI_EMAIL` environment variables. An explicit config value overrides the env var.

## Hardware Compatibility

<table>
<tr><th align="left">Platform</th><th>Compatible</th><th align="left" width="100%">Notes</th></tr>
<tr><td>Linux&nbsp;x86_64</td><td align="center">✓</td><td></td></tr>
<tr><td>Linux&nbsp;aarch64</td><td align="center">✓</td><td></td></tr>
<tr><td>macOS&nbsp;arm64</td><td align="center">✓</td><td></td></tr>
</table>

– not yet tested on this platform. ✗ incompatible with this platform.
