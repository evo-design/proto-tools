# UniProt

## Toolkit Notes

These apply to every UniProt tool in this toolkit (`uniprot-fetch`, `uniprot-search`).

- **Requires network access.** The tool calls the live UniProt REST API. It does not run offline and keeps no local copy of the database.
- **Subject to UniProt rate limits.** Large or rapid batches may be throttled by the UniProt API. Space out high-volume requests.
- **Runs on CPU.** There is no model and no GPU. Latency is dominated by the network round-trip.

## Tools

### UniProt Fetch (`uniprot-fetch`)

- **Provide either `uniprot_id` or both `target_name` and `organism`.** An accession does a direct lookup. A name requires the organism to disambiguate, and the search returns the single best-ranked entry, not a list.
- **`prefer_pdb_crossref` only affects search ranking.** It biases the name-and-organism search toward entries with linked PDB structures. It has no effect on a direct accession lookup and never filters out entries that lack structures.
- **`fields` narrows the response but can blank typed outputs.** Restricting `fields` shrinks large entries substantially, but the typed outputs are only populated when their source fields are kept, so include `accession`, `sequence`, `reviewed`, `gene_names`, and `xref_pdb` if you read those.
- **Results track the live database.** The same call can return updated annotation as UniProt releases change. It is not pinned to a fixed release.

### UniProt Search (`uniprot-search`)

- **Read past the first hit.** Results follow UniProt's relevance ranking, which does not always put the intended entry first. "firefly luciferase", for example, returns the *Luciola mingrelica* enzyme before the common eastern firefly's (P08659). Check organism and protein name before choosing.
- **`reviewed_only` defaults to True.** Reviewed Swiss-Prot entries are curated and far fewer. Set it to False to include unreviewed TrEMBL entries, for example for poorly studied organisms.
- **`taxon_id` includes descendant taxa. `organism` matches by name.** Use `taxon_id=40674` for all mammals or `taxon_id=9606` for human. Both filters are combined with the query using AND. Double quotes in `organism` are stripped, because the name is sent inside quotes.
- **Query syntax errors raise.** Field queries follow [UniProt's query syntax](https://www.uniprot.org/help/query-fields). An invalid query raises an HTTP 400 error with UniProt's message.
- **`gene_names` holds primary symbols. `gene_synonyms` holds the rest.** Check `gene_synonyms` when a paper uses an older or alternative symbol, or search it directly with `gene:<symbol>`. Ordered locus and ORF names (e.g. `b3295`) are not included in either.
- **Sequences are off by default** to keep responses small. Set `include_sequence=True` to export hits as FASTA.
