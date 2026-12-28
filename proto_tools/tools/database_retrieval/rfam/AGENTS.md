# Rfam

## Toolkit Notes

These apply to every Rfam tool in this toolkit (`rfam-family`, `rfam-regions`).

- **Requires network access.** Both tools retrieve data from the Rfam website using HTTPS requests and execute in the current Python process.
- **Results depend on the Rfam release.** The tools query the live website rather than selecting a fixed database release. Retain the reported release information with exported results for provenance.

## Tools

### Rfam Family (`rfam-family`)

- **Families can be identified by accession or ID.** For example, `RF01731` and `TwoAYGGAY` identify the same [Rfam family](https://rfam.org/family/RF01731). The output reports both identifiers.
- **Consensus annotations use alignment coordinates.** `consensus_structure` contains the Stockholm `SS_cons` annotation in [WUSS notation](https://docs.rfam.org/en/latest/glossary.html#wuss-format). `consensus_sequence` contains the `RF` reference annotation. These strings include alignment columns and should not be interpreted as an unaligned nucleotide sequence or genomic coordinates.
- **Structural annotations have different sources.** Rfam includes both experimentally supported and computationally predicted structures. The `structure_source` field records provenance when available. The [Rfam documentation](https://docs.rfam.org/en/latest/building-families.html) explains why an underlying publication may be needed to establish the type of evidence.
- **The seed alignment is optional in the output.** Set `include_seed_alignment=True` to retain it and enable `sto` export. The tool downloads the alignment to extract the consensus annotations even when this option is disabled. Family records can also be exported as JSON.

### Rfam Regions (`rfam-regions`)

- **Coordinates are 1-indexed and inclusive.** The tool normalizes each region to `start <= end` and reports orientation separately as `+` or `-`. These values correspond to `ncbi-efetch`'s `seq_start`, `seq_stop`, and `strand` inputs.
- **Filters are applied after download.** `taxid` matches an exact taxonomy ID, `species` matches a case-insensitive substring, and `sequence_accession` accepts either a versioned or an unversioned accession. When several filters are provided, a region must satisfy all of them.
- **The return limit applies after filtering.** `max_regions` defaults to 500. `total_regions` reports the family-wide count, `matched_regions` counts all regions satisfying the filters, and `truncated` indicates that some matching regions were omitted. The limit does not reduce the size of the download.
- **Some families are too large for the endpoint.** The [Rfam API documentation](https://docs.rfam.org/en/latest/api.html#sequence-regions) states that the server can refuse region downloads for very large families. Local filters cannot bypass this restriction.
- **Region tables can be exported.** JSON preserves the full output, including counts and release information. TSV and CSV contain the returned region rows.
