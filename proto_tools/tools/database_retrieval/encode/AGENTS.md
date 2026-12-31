# ENCODE

## Toolkit Notes

These apply to every ENCODE tool in this toolkit (`encode-search`).

- **Requires network access.** The tool calls the live ENCODE portal over HTTPS and runs in the current Python process.
- **Results follow the live portal.** New releases and reprocessing can add, archive or change default files. Keep the accessions and MD5 checksums with exported results for provenance.

## Tools

### ENCODE Search (`encode-search`)

- **Filter values must match portal terms exactly.** Facets match exact, case-sensitive strings, e.g. `"TF ChIP-seq"`, `"IDR thresholded peaks"`, `"HepG2"`. Copy terms from the facet lists on the [portal search page](https://www.encodeproject.org/search/?type=File).
- **A list matches any of its values.** `{"target.label": ["CTCF", "RAD21"]}` returns files for either target in one search and one ranked result, and lists combine across filters, e.g. several cell lines for one target. A negated list such as `{"assembly!": ["hg19", "GRCh37"]}` excludes every value.
- **Filters that match nothing are reported in `warnings`.** The portal accepts a misspelled value or unknown facet name without error and simply returns no hits. When a search returns nothing, the tool counts each filter on its own and warns about any that match no item, with suggestions such as `'k562'` → `'K562'` or `target.lable` → `target.label`. A search with no hits and no warning means the filters are valid but no item matches all of them. Negated filters and list values are always checked, since a misspelled `key!` silently excludes nothing and a misspelled list value silently adds nothing.
- **Use `default_only` for the canonical file.** `default_only=True` adds `preferred_default=true`, which usually leaves one file per experiment, output type and assembly. Leave it off to see per-replicate and superseded outputs.
- **`released_only` drops archived and revoked items.** It adds `status=released` unless the query sets its own `status` filter. A key ending in `!`, e.g. `"assembly!": "hg19"`, negates a filter.
- **`organism` is exact for experiments and inferred for files.** Experiments report their biosamples' species. Files have no organism field, so it comes from the donor (human or mouse) or the assembly (`dm6`, `ce11`, ...), and is `None` when neither identifies the species. To restrict files to a species, filter on `assembly`. For experiments, filter on `replicates.library.biosample.donor.organism.scientific_name`.
- **Free text is fuzzy.** `search_term` matches across descriptions and metadata, which helps when facet terms are unknown. Combine it with filters to narrow the hits.
- **The tool returns metadata, not files.** Call `output.download(directory)` to fetch the file hits. It verifies each file's MD5, skips files already downloaded, and refuses before starting when the total exceeds `max_total_bytes` (1 GB by default). Peak and quantification files are a few MB. Signal tracks, alignments and reads are often hundreds of MB to several GB. Pass `accessions` to fetch only some hits. Results export as JSON (full output) or CSV (one row per hit).
