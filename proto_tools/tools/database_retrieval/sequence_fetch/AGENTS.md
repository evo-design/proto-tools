# Unified Sequence Fetch

## Toolkit Notes

These apply to every Sequence Fetch tool in this toolkit (`sequence-fetch`).

- **Requires network access.** The tool federates the live NCBI, UniProt, and RCSB PDB endpoints. It does not run offline and keeps no local copy of any database.
- **An NCBI API key raises the rate limit for NCBI-backed requests.** Requests routed to NCBI E-utilities are limited to 3 requests per second per IP without credentials. Setting credentials raises this to 10 requests per second. A key is obtained at no cost from the Settings page of a free NCBI account (https://www.ncbi.nlm.nih.gov/account/). NCBI also asks that a contact email be set. It uses the email for abuse handling and IP-block recovery. Provide credentials either via the `ncbi_api_key` / `ncbi_email` config attributes or via the `NCBI_API_KEY` / `NCBI_EMAIL` environment variables. An explicit config value overrides the env var. The UniProt and RCSB PDB backends are keyless and have no equivalent mechanism.

## Tools

### Multi-source Sequence Fetch (`sequence-fetch`)

- **Provide accessions whenever possible.** Put UniProt, PDB, RefSeq or GenBank accessions or NCBI Gene IDs in `accessions` (e.g. `["P04637", "1TSR"]`); each one's kind is read from its format, and a prefix such as `pdb:1234` (an all-digit PDB ID, which would otherwise read as a Gene ID) names it outright. Accessions route by kind: a genomic RefSeq accession (`NC_`, `NG_`, `NZ_`, ...) to genomic DNA, an RNA one (`NM_`, `NR_`, `XM_`, `XR_`) to the transcript and its CDS, a protein one or a GenBank protein accession to the protein, and a GenBank nucleotide accession to whichever is asked for. A request takes one accession of each kind, so a genomic and a transcript accession can go together. Genomic DNA for a gene name or Gene ID comes from the gene's own locus. Accessions route directly and are far more reliable than a name-and-organism search, which selects a single top-ranked candidate that may be ambiguous. An accession alone is enough: `target_name` and `organism` are needed only for a molecule type that has no accession to route on and falls back to a search by name.
- **The strand in `genomic_coordinates` changes the returned sequence.** Coordinates are interpreted as 1-indexed, inclusive intervals to match biological residue selection conventions, and an explicit `+` or `-` strand controls whether the forward or reverse-complement sequence is returned. Omitting the strand can yield the wrong-orientation sequence for genes on the minus strand.
- **A protein hit does not guarantee a structure exists.** Structure retrieval requires a linked PDB entry. A UniProt or NCBI protein match with no PDB cross-reference produces a not-found error for the `structure` type while the protein sequence still returns.
- **`type_check_mode` defaults to `"error"`, the right setting for production.** It rejects obvious molecule-type mismatches early, such as requesting `protein` for a name that looks like a non-coding RNA (ncRNA) gene or for an `NR_` or `XR_` RefSeq transcript. `"warn"` records the mismatch and continues, and `"off"` skips the check entirely.
- **`rna_premrna` is inferred, not curated.** It is transcribed from the genomic DNA sequence and includes introns where present, so it is annotation-dependent and not a directly curated transcript.
