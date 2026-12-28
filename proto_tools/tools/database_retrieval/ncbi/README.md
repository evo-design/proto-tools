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

<a href="https://proto.evodesign.org/docs/tools/guides/tool-persistence"><img src="https://img.shields.io/badge/Tool_Persistence_→-046e7a?style=flat-square&logo=readthedocs&logoColor=white" alt="Tool Persistence guide"></a> <a href="https://proto.evodesign.org/docs/tools/guides/device-management"><img src="https://img.shields.io/badge/Device_Management_→-046e7a?style=flat-square&logo=readthedocs&logoColor=white" alt="Device Management guide"></a> <a href="https://proto.evodesign.org/docs/tools/guides/parallel-execution"><img src="https://img.shields.io/badge/Parallel_Execution_→-046e7a?style=flat-square&logo=readthedocs&logoColor=white" alt="Parallel Execution guide"></a> <a href="https://proto.evodesign.org/docs/tools/guides/cloud-inference"><img src="https://img.shields.io/badge/Cloud_Inference_→-046e7a?style=flat-square&logo=readthedocs&logoColor=white" alt="Cloud Inference guide"></a>

### NCBI Entrez ESearch (`ncbi-esearch`)

Runs a query term against a chosen Entrez database and returns the list of matching record UIDs, with optional pagination, sort key, single-field restriction, and date filtering on a modification, publication, or Entrez date axis.

#### Applications

Use this as the entry point of an Entrez retrieval pipeline: resolve a gene symbol and organism to candidate protein or nucleotide UIDs, page through a large hit set with `retstart` and `max_results`, or restrict a literature query by date before downstream processing. The returned UIDs feed directly into [`ncbi-esummary`](https://proto.evodesign.org/docs/tools/database-retrieval/ncbi) for metadata screening and [`ncbi-efetch`](https://proto.evodesign.org/docs/tools/database-retrieval/ncbi) for sequence retrieval, and a resolved accession pairs naturally with the [UniProt](https://proto.evodesign.org/docs/tools/database-retrieval/uniprot) and [sequence-fetch](https://proto.evodesign.org/docs/tools/database-retrieval/sequence-fetch) tools.

### NCBI Entrez ESummary (`ncbi-esummary`)

Retrieves the document summary for a UID or accession from a chosen Entrez database and returns the summary as a database-specific mapping alongside the sanitized request URL.

#### Applications

Use this to screen candidates cheaply before fetching full records: take the UIDs from [`ncbi-esearch`](https://proto.evodesign.org/docs/tools/database-retrieval/ncbi), inspect titles, lengths, or organism fields in the summary, and select the canonical record before paying the cost of a sequence download with [`ncbi-efetch`](https://proto.evodesign.org/docs/tools/database-retrieval/ncbi). A `gene`-database summary also bridges organism-level data to protein-centric records in the [UniProt](https://proto.evodesign.org/docs/tools/database-retrieval/uniprot) tool by resolving the canonical gene symbol.

### NCBI Entrez EFetch (`ncbi-efetch`)

Fetches full sequence records by UID or accession from the protein, nuccore, or nucleotide databases, returning parsed FASTA records and the sanitized request URL, with optional subsequence and strand selection.

#### Applications

Use this to pull reference sequences into a design or analysis pipeline: retrieve a wild-type protein before sequence design, fetch a coding DNA sequence with `return_format="fasta_cds_na"` for codon-usage analysis, or extract a defined genomic region for regulatory-element work. It is the final stage of the canonical Entrez chain, consuming UIDs produced by [`ncbi-esearch`](https://proto.evodesign.org/docs/tools/database-retrieval/ncbi) and screened with [`ncbi-esummary`](https://proto.evodesign.org/docs/tools/database-retrieval/ncbi), and complements the [UniProt](https://proto.evodesign.org/docs/tools/database-retrieval/uniprot) and [sequence-fetch](https://proto.evodesign.org/docs/tools/database-retrieval/sequence-fetch) tools for cross-source retrieval.

### NCBI Reference Bundle (`ncbi-reference-bundle`)

Downloads the NCBI Datasets bundle for a versioned assembly accession and returns an `assembly` summary (organism, taxonomy ID, assembly name and level, total length, contig count, GC content) with typed paths to each file NCBI provides in the requested formats. Bundles go to `$PROTO_DATABASES_DIR/ncbi/<accession>/` by default, the same shared root as the other reference databases, and a later call reuses a bundle already there instead of downloading it again.

#### Applications

Use this to materialize a fixed genome, transcript, protein, and annotation reference for reproducible specificity searches and sequence design, such as the genome FASTA an off-target search scans.

## Hardware Compatibility

<table>
<tr><th align="left">Platform</th><th>Compatible</th><th align="left" width="100%">Notes</th></tr>
<tr><td>Linux&nbsp;x86_64</td><td align="center">✓</td><td></td></tr>
<tr><td>Linux&nbsp;aarch64</td><td align="center">✓</td><td></td></tr>
<tr><td>macOS&nbsp;arm64</td><td align="center">✓</td><td></td></tr>
</table>

– not yet tested on this platform. ✗ incompatible with this platform.
