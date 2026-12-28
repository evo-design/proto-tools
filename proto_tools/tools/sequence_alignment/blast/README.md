<a href="https://proto.evodesign.org/docs/tools/sequence-alignment/blast"><img align="right" src="https://img.shields.io/badge/View_Docs-046e7a?style=flat-square&logo=readthedocs&logoColor=white" alt="View Docs"></a><a href="examples/example.ipynb"><img align="right" src="https://img.shields.io/badge/Example_Notebook-2e7d32?style=flat-square&logo=data:image/svg+xml;base64,PHN2ZyB4bWxucz0iaHR0cDovL3d3dy53My5vcmcvMjAwMC9zdmciIHZpZXdCb3g9IjAgMCAyNCAyNCIgZmlsbD0ibm9uZSIgc3Ryb2tlPSJ3aGl0ZSIgc3Ryb2tlLXdpZHRoPSIyIiBzdHJva2UtbGluZWNhcD0icm91bmQiIHN0cm9rZS1saW5lam9pbj0icm91bmQiPjxwYXRoIGQ9Ik0yIDNoNmE0IDQgMCAwIDEgNCA0djE0YTMgMyAwIDAgMC0zLTNIMnoiLz48cGF0aCBkPSJNMjIgM2gtNmE0IDQgMCAwIDAtNCA0djE0YTMgMyAwIDAgMSAzLTNoN3oiLz48L3N2Zz4=" alt="Example Notebook"></a>

# BLAST

![BLAST](https://proto-bio.github.io/proto-assets/images/tool/blast/hero.png)

> [!NOTE]
> **License:** BLAST is licensed under Custom (NCBI BLAST+ public domain). Please refer to [the license](https://www.ncbi.nlm.nih.gov/IEB/ToolBox/CPP_DOC/lxr/source/scripts/projects/blast/LICENSE) for full terms.

## Overview

[BLAST](https://blast.ncbi.nlm.nih.gov/Blast.cgi) (Basic Local Alignment Search Tool) is a sequence-similarity search method maintained by the [National Center for Biotechnology Information (NCBI)](https://www.ncbi.nlm.nih.gov/). It finds regions of local similarity between a query nucleotide or protein sequence and entries in a reference database, returning ranked alignments with statistical significance scores. This toolkit offers one tool that searches NCBI's databases through the public BLAST web service, and one that searches a local database with the NCBI BLAST+ command-line tools.

## Background

BLAST ([Altschul et al., 1990](https://doi.org/10.1016/S0022-2836(05)80360-2)) performs sequence-similarity search through a heuristic algorithm that approximates the exhaustive [Smith-Waterman](https://en.wikipedia.org/wiki/Smith%E2%80%93Waterman_algorithm) local alignment at a fraction of its computational cost. The query is first broken into short fixed-length words, exact word matches are located in the database, and each match is extended in both directions until the running alignment score drops below a threshold. The statistical significance of each surviving alignment is expressed as an E-value derived from the Karlin-Altschul statistics, which represents the number of alignments with at least the observed score that would be expected to occur by chance for a database of the given size.

BLAST supports five program variants that pair query and database types appropriately. `blastn` aligns a nucleotide query against a nucleotide database. `blastp` aligns a protein query against a protein database. `blastx` translates a nucleotide query and aligns the translations against a protein database. `tblastn` aligns a protein query against a database of translated nucleotide sequences. `tblastx` translates both query and database. `local-blast-search` and `blast-create-db` use the [NCBI BLAST+](https://www.ncbi.nlm.nih.gov/books/NBK279690/) command-line distribution ([Camacho et al., 2009](https://doi.org/10.1186/1471-2105-10-421)), which provides the `blastn`, `blastp`, `blastx`, `tblastn`, `tblastx`, and `makeblastdb` command-line programs that this toolkit invokes. `blast-search` submits to the public [NCBI BLAST web service](https://blast.ncbi.nlm.nih.gov/Blast.cgi) through its URL API.

### Learning Resources

- [NCBI BLAST web service](https://blast.ncbi.nlm.nih.gov/Blast.cgi) (NCBI). The public hosted interface that `blast-search` queries, useful for an interactive run before scripting against the tool.
- [NCBI BLAST+ User Manual](https://www.ncbi.nlm.nih.gov/books/NBK279690/) (NCBI Bookshelf). The reference manual for the command-line distribution that `local-blast-search` and `blast-create-db` run.

## Tools

### BLAST Search (`blast-search`)

Aligns a query sequence against one of NCBI's hosted reference databases and returns the resulting hits. The query is submitted to the NCBI BLAST web service, which runs the search on NCBI's servers, so nothing is installed locally. The query field accepts either a raw nucleotide or protein sequence string or a path to a FASTA file, and the input form is detected automatically.

#### Applications

This tool is the standard first step in any analysis that begins with an unknown sequence and asks what it resembles. Representative applications include functional annotation of a newly assembled gene through homology to characterised proteins, taxonomic identification of an environmental DNA fragment, off-target screening of a PCR primer or CRISPR guide against a reference genome, and tracing the evolutionary distribution of a gene across species.

#### Usage Tips

- **The `program` field must match the query and database types.** Mismatched combinations return no hits and waste a search. Use `blastn` for nucleotide-against-nucleotide, `blastp` for protein-against-protein, `blastx` for a nucleotide query against a protein database, `tblastn` for a protein query against a nucleotide database, and `tblastx` for translated nucleotide against translated nucleotide.
- **To identify a protein from a short or mutated fragment, try a fast search first.** Online BLAST jobs wait in NCBI's queue, often for several minutes per query. [`pdb-sequence-search`](https://proto.evodesign.org/docs/tools/database-retrieval/pdb) returns MMseqs2 hits over the PDB in about a second, and `mmseqs2-search-proteins` against a local Swiss-Prot or UniRef database covers proteins without structures in seconds. Use online BLAST when those miss or when you need NCBI's `nr` coverage.
- **Searches run on NCBI's servers and are limited by NCBI rate limits.** The `database` field selects from the hosted reference databases (`nt`, `nr`, `refseq_rna`, `refseq_protein`, `swissprot`, `pdb`, `pataa`, `patnt`). High-throughput or batch workloads should use `local-blast-search` against a downloaded database to avoid being throttled or blocked by NCBI.
- **`evalue` is the primary parameter controlling sensitivity.** The BLAST+ default of `10.0` is permissive and returns spurious hits. Set it to `1e-5` or stricter to filter out alignments that would occur by chance, or use a higher value when searching for short or divergent matches.
- **Only the parameters NCBI's web service accepts are available.** Query coverage (`qcov_hsp_perc`), masking and low-complexity filters (`soft_masking`, `dust`, `seg`), strand selection, task presets, `num_threads`, and raw BLAST+ flags (`extra_args`) belong to `local-blast-search`, and passing one here is a validation error.

### Local BLAST Search (`local-blast-search`)

Aligns a query sequence against a BLAST database on this machine using the NCBI BLAST+ command-line programs (`blastn`, `blastp`, `blastx`, `tblastn`, or `tblastx`). The database is a user-built one from `blast-create-db` or a prebuilt NCBI database downloaded locally. The query field accepts either a raw nucleotide or protein sequence string or a path to a FASTA file, and the input form is detected automatically.

#### Applications

This tool suits searches that are too many, too large, or too private for NCBI's web service: screening a panel of designed sequences against an in-house reference, repeated off-target checks of primers or guides against a local genome, or annotating an assembly against a downloaded copy of `swissprot` or `nr` without waiting in NCBI's queue.

#### Usage Tips

- **The `program` field must match the query and database types.** Mismatched combinations return no hits and waste a search. Use `blastn` for nucleotide-against-nucleotide, `blastp` for protein-against-protein, `blastx` for a nucleotide query against a protein database, `tblastn` for a protein query against a nucleotide database, and `tblastx` for translated nucleotide against translated nucleotide.
- **`database` is required and points at a prebuilt database.** Build one with `blast-create-db` or download a prebuilt NCBI database. The path is the database stem with no file extension, and the configuration validator hard-errors when it is missing. The registered example searches the database that `blast-create-db`'s example builds, so run that example first.
- **`evalue` is the primary parameter controlling sensitivity.** The BLAST+ default of `10.0` is permissive and returns spurious hits. Set it to `1e-5` or stricter to filter out alignments that would occur by chance, or use a higher value when searching for short or divergent matches.
- **`extra_args` accepts verbatim BLAST+ CLI tokens.** Pass any CLI flag not exposed as a typed field through this list (for example `["-max_hsps", "1"]`).
- **`num_threads` sets the BLAST+ thread count.** It defaults to 4, above the BLAST+ default of 1, and does not change results, so it is not part of the cache key.

### Create BLAST Database (`blast-create-db`)

Builds a local BLAST database from a FASTA file using the BLAST+ `makeblastdb` program. The output is a set of indexed files referenced by a common stem path. The stem path is returned as `db_path` and can be passed directly as the `database` of `local-blast-search`.

#### Applications

This tool is the prerequisite for any local BLAST workflow that searches against a custom reference set, such as an in-house genome assembly, a curated subset of a public database, or a panel of designed sequences. Building a local database once and reusing it across many queries avoids repeated network traffic to NCBI and gives full control over the reference content.

#### Usage Tips

- **`dbtype` must match the input FASTA type.** Use `"nucl"` for nucleotide sequences and `"prot"` for amino-acid sequences. The configuration validator hard-errors on any other value, and a mismatch against the FASTA content will be caught by `makeblastdb` at runtime.
- **`out_prefix` defaults to the input FASTA stem in the same directory.** Set it explicitly when the database should live in a different location or under a different name.
- **`parse_seqids=True` is required for FASTA identifiers to be addressable.** Enable it when downstream calls need to retrieve sequences by identifier through `blastdbcmd` or when building a taxonomy-aware database. Pair it with `hash_index=True` for faster identifier lookups.
- **`extra_args` accepts verbatim `makeblastdb` CLI tokens.** Use it for niche flags not exposed as typed fields, such as `["-mask_data", "/path/to/mask"]` for premasking input or `["-gi_mask", "..."]` for taxonomy-related options.

## Toolkit Notes

<a href="https://proto.evodesign.org/docs/tools/guides/tool-persistence"><img src="https://img.shields.io/badge/Tool_Persistence_→-046e7a?style=flat-square&logo=readthedocs&logoColor=white" alt="Tool Persistence guide"></a> <a href="https://proto.evodesign.org/docs/tools/guides/device-management"><img src="https://img.shields.io/badge/Device_Management_→-046e7a?style=flat-square&logo=readthedocs&logoColor=white" alt="Device Management guide"></a> <a href="https://proto.evodesign.org/docs/tools/guides/parallel-execution"><img src="https://img.shields.io/badge/Parallel_Execution_→-046e7a?style=flat-square&logo=readthedocs&logoColor=white" alt="Parallel Execution guide"></a> <a href="https://proto.evodesign.org/docs/tools/guides/cloud-inference"><img src="https://img.shields.io/badge/Cloud_Inference_→-046e7a?style=flat-square&logo=readthedocs&logoColor=white" alt="Cloud Inference guide"></a>

These apply to every BLAST tool in this toolkit (`blast-search`, `local-blast-search`, `blast-create-db`).

- **Hits include the standard BLAST tabular fields and alignment detail.** Each `BlastHit` carries the twelve canonical `-outfmt 6` fields plus aligned query (`qseq`), aligned subject (`sseq`), and BTOP traceback operations. Local BLAST returns all three alignment-detail fields. Online XML returns the aligned strings and leaves `btop` null. These fields allow consumers to distinguish terminal from internal mismatches. `pident` is reported on a 0-to-100 scale. CSV export deliberately retains the established twelve-column schema. JSON and the typed Python records retain the additive alignment-detail fields.
- **Online FASTA inputs are searched as one multi-query request.** Every record is submitted under its FASTA identifier, and empty records or duplicate identifiers are rejected. The response must contain exactly one result per submitted identifier, so a missing or unexpected query fails rather than reading as a query with no hits. `metadata["query_ids"]` lists them all. One `timeout` covers the whole request, so split large inputs into batches or search a local database.
- **Online searches identify the caller and follow NCBI's request pacing.** Requests carry a `proto-tools` User-Agent naming the caller rather than Biopython's generic `BiopythonClient`, which NCBI has rejected. Submissions are spaced at least 10 seconds apart within a process, and each search is polled once a minute until it finishes. `timeout` bounds the whole search, every request and wait included, so a slow NCBI response or a cooldown that would run past it ends when it elapses. An NCBI `Cannot accept request, error code: -99` rejection is retried twice on submission (after 60 and 120 seconds). While polling it counts as still pending. A failed, unknown, or non-XML poll response raises instead of returning an empty result.
- **The local installation downloads the platform-specific NCBI BLAST+ distribution on first use.** The standalone setup pulls the appropriate NCBI BLAST+ tarball and extracts the `blastn`, `blastp`, `blastx`, `tblastn`, `tblastx`, and `makeblastdb` executables. No reference database is bundled, so `local-blast-search` requires either a user-built database from `blast-create-db` or a separately downloaded NCBI database.
- **`blast-search` runs in the main process and installs nothing.** It is a client for NCBI's web service and never uses the BLAST+ environment. `local-blast-search` and `blast-create-db` run in that environment, which is built on first use.

## Hardware Compatibility

<table>
<tr><th align="left">Platform</th><th>Compatible</th><th align="left" width="100%">Notes</th></tr>
<tr><td>Linux&nbsp;x86_64</td><td align="center">✓</td><td></td></tr>
<tr><td>Linux&nbsp;aarch64</td><td align="center">✓</td><td></td></tr>
<tr><td>macOS&nbsp;arm64</td><td align="center">–</td><td></td></tr>
</table>

– not yet tested on this platform. ✗ incompatible with this platform.
