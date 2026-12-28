<a href="https://proto.evodesign.org/docs/tools/database-retrieval/pdb"><img align="right" src="https://img.shields.io/badge/View_Docs-046e7a?style=flat-square&logo=readthedocs&logoColor=white" alt="View Docs"></a><a href="examples/example.ipynb"><img align="right" src="https://img.shields.io/badge/Example_Notebook-2e7d32?style=flat-square&logo=data:image/svg+xml;base64,PHN2ZyB4bWxucz0iaHR0cDovL3d3dy53My5vcmcvMjAwMC9zdmciIHZpZXdCb3g9IjAgMCAyNCAyNCIgZmlsbD0ibm9uZSIgc3Ryb2tlPSJ3aGl0ZSIgc3Ryb2tlLXdpZHRoPSIyIiBzdHJva2UtbGluZWNhcD0icm91bmQiIHN0cm9rZS1saW5lam9pbj0icm91bmQiPjxwYXRoIGQ9Ik0yIDNoNmE0IDQgMCAwIDEgNCA0djE0YTMgMyAwIDAgMC0zLTNIMnoiLz48cGF0aCBkPSJNMjIgM2gtNmE0IDQgMCAwIDAtNCA0djE0YTMgMyAwIDAgMSAzLTNoN3oiLz48L3N2Zz4=" alt="Example Notebook"></a>

# PDB

![PDB](https://proto-bio.github.io/proto-assets/images/tool/pdb/hero.png)

> [!NOTE]
> **License:** PDB retrieves data from the RCSB Protein Data Bank, distributed under CC0-1.0 (public domain; no attribution required). The client wrapper code is MIT-licensed. Please refer to [the data terms](https://www.rcsb.org/pages/policies) for full terms.

## Overview

The RCSB Protein Data Bank is a database of experimentally determined three-dimensional structures of proteins, nucleic acids, and their complexes. This toolkit provides four CPU-only tools: `pdb-fetch-entry` retrieves structure metadata (title, experimental method, and resolution), `pdb-fetch-fasta` retrieves chain sequences, `pdb-sequence-search` finds polymer entities whose sequences resemble a query, and `pdb-structure-similarity` searches experimental PDB chains or assemblies with RCSB's learned structure embedding. They require network access.

## Background

The Protein Data Bank ([Berman et al., 2000](https://doi.org/10.1093/nar/28.1.235)) is the single worldwide archive of experimentally determined macromolecular structures, served here through the RCSB PDB. It is operated by the Research Collaboratory for Structural Bioinformatics (RCSB) at Rutgers University and the University of California San Diego, with funding from the National Science Foundation, the National Institutes of Health, and the Department of Energy. Entries are solved by X-ray crystallography, cryo-electron microscopy, nuclear magnetic resonance spectroscopy, and other experimental methods.

The tools call two RCSB HTTP endpoints directly. `pdb-fetch-entry` issues a GET request to the RCSB Data API core entry endpoint (`https://data.rcsb.org/rest/v1/core/entry/{pdb_id}`) and reads the structure title from `struct.title`, the experimental method from the first `exptl` record, and the resolution from `rcsb_entry_info.resolution_combined`, which covers both X-ray and cryo-EM entries. Entries solved by NMR have no resolution value. `pdb-fetch-fasta` requests the FASTA endpoint (`https://www.rcsb.org/fasta/entry/{pdb_id}`), parses each record, extracts the author-assigned chain identifiers from the header, and classifies a sequence as protein when it contains amino-acid letters that do not also occur in nucleotide alphabets. Both tools uppercase the supplied accession, retry transient HTTP failures with backoff, and return an empty result when the accession is not found (HTTP 404). Results reflect the live archive at query time rather than a fixed release snapshot.

`pdb-structure-similarity` calls the RCSB Search API's structure service. The service represents structures with ESM3 residue embeddings followed by a learned aggregator whose cosine similarity was trained to approximate maximum TM-score ([Segura et al., 2026](https://doi.org/10.1093/bioinformatics/btag058)). It is an independent approximate-nearest-neighbor search, not Foldseek or an exact structural alignment. Public PDB references are queried by entry and chain/assembly ID. Custom structures are converted to PDB format and sent to RCSB's public upload service.

`pdb-sequence-search` calls the same Search API's sequence service, which aligns the query against every polymer entity in the archive with MMseqs2 ([Steinegger and Söding, 2017](https://doi.org/10.1038/nbt.3988)) and returns ranked entities with their alignment statistics, typically in under a second. Hits are then annotated with one request to the RCSB Data API GraphQL endpoint (`https://data.rcsb.org/graphql`), which supplies each entity's description, source organism, UniProt accessions, author chain identifiers, and canonical sequence.

### Learning Resources

- [RCSB PDB Data API documentation](https://www.rcsb.org/docs/programmatic-access/web-apis-overview) (RCSB PDB) - reference for the REST endpoints, query syntax, and rate limits.
- [RCSB PDB sequence search](https://www.rcsb.org/docs/search-and-browse/advanced-search/sequence-similarity-search) (RCSB PDB) - MMseqs2 sequence-similarity search semantics, cutoffs, and limits.
- [RCSB PDB 3D similarity search](https://www.rcsb.org/docs/search-and-browse/advanced-search/3d-similarity-search) (RCSB PDB) - structure-embedding search semantics and query modes.
- [PDB-101 training and education](https://pdb101.rcsb.org/) (RCSB PDB) - guided material on PDB data, structure determination methods, and how to interpret entries.

## Tools

<a href="https://proto.evodesign.org/docs/tools/guides/tool-persistence"><img src="https://img.shields.io/badge/Tool_Persistence_→-046e7a?style=flat-square&logo=readthedocs&logoColor=white" alt="Tool Persistence guide"></a> <a href="https://proto.evodesign.org/docs/tools/guides/device-management"><img src="https://img.shields.io/badge/Device_Management_→-046e7a?style=flat-square&logo=readthedocs&logoColor=white" alt="Device Management guide"></a> <a href="https://proto.evodesign.org/docs/tools/guides/parallel-execution"><img src="https://img.shields.io/badge/Parallel_Execution_→-046e7a?style=flat-square&logo=readthedocs&logoColor=white" alt="Parallel Execution guide"></a> <a href="https://proto.evodesign.org/docs/tools/guides/cloud-inference"><img src="https://img.shields.io/badge/Cloud_Inference_→-046e7a?style=flat-square&logo=readthedocs&logoColor=white" alt="Cloud Inference guide"></a>

### PDB Fetch Entry (`pdb-fetch-entry`)

Retrieves structure metadata for a PDB accession from the RCSB Data API core entry endpoint, returning the structure title, the experimental method, the resolution in angstroms, and the request URL.

#### Applications

Use this to assess whether an experimental structure is suitable as a reference before structure-based design or benchmarking: check the experimental method and resolution, then decide whether to use the entry. It pairs with [UniProt](https://proto.evodesign.org/docs/tools/database-retrieval/uniprot), whose returned PDB cross-references can be ranked by resolution, and with [PDB Fetch FASTA](https://proto.evodesign.org/docs/tools/database-retrieval/pdb) to pull the chain sequences once a suitable entry is selected.

### PDB Fetch FASTA (`pdb-fetch-fasta`)

Retrieves the chain sequences of a PDB entry from the RCSB FASTA endpoint, returning one record per unique sequence with the author-assigned chain identifiers that share it, the FASTA header, the sequence, and a protein/nucleic-acid classification, plus the request URL.

#### Applications

Use this to extract reference sequences from an experimental structure for sequence design, alignment, or comparison against computational predictions. Filter `chains` by `is_protein` to separate protein subunits from nucleic-acid chains in a complex, and deduplicate identical sequences to recover the unique entities of a homo-oligomer. It follows [PDB Fetch Entry](https://proto.evodesign.org/docs/tools/database-retrieval/pdb) once a suitable entry is chosen and consumes PDB identifiers surfaced by [UniProt](https://proto.evodesign.org/docs/tools/database-retrieval/uniprot).

### PDB Sequence Search (`pdb-sequence-search`)

Searches the PDB's polymer entities for sequences similar to each query using RCSB's MMseqs2 sequence service. A query is a protein, DNA, or RNA sequence of at least 10 residues. Each result lists ranked entity identifiers (`1BM7_1`) with the best alignment's identity, E-value, bit score, aligned ranges, and aligned strings, and, by default, the entity's description, source organism, UniProt accessions, author chain identifiers, and canonical sequence.

#### Applications

Use this to identify which protein a fragment or design comes from, to find experimental structures of a sequence or its homologs before structure-based work, or to check a designed sequence for close experimental neighbors. Because it tolerates mismatches and returns in about a second, it is a fast first pass before a slower whole-database search. Chain identifiers feed directly into [PDB Fetch FASTA](https://proto.evodesign.org/docs/tools/database-retrieval/pdb), and UniProt accessions into [UniProt](https://proto.evodesign.org/docs/tools/database-retrieval/uniprot).

### PDB Structure Similarity (`pdb-structure-similarity`)

Searches the experimental PDB structure index for chains or assemblies similar to each query. A query is either a public PDB chain or assembly, or a custom `Structure`. Each result lists ranked hit identifiers with RCSB's normalized ranking score and the structure service's predicted TM-score.

#### Applications

Use this to find experimental structures related to a design or a known protein: screen de novo structures for close experimental neighbors, identify remote structural analogs, or compare assemblies at whole-complex scale. Pass several queries in one call to search a shortlist. Results come back in input order.

## Hardware Compatibility

<table>
<tr><th align="left">Platform</th><th>Compatible</th><th align="left" width="100%">Notes</th></tr>
<tr><td>Linux&nbsp;x86_64</td><td align="center">✓</td><td></td></tr>
<tr><td>Linux&nbsp;aarch64</td><td align="center">✓</td><td></td></tr>
<tr><td>macOS&nbsp;arm64</td><td align="center">✓</td><td></td></tr>
</table>

– not yet tested on this platform. ✗ incompatible with this platform.
