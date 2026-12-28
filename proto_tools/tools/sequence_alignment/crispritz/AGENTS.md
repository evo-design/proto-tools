# CRISPRitz

## Toolkit Notes

The reference is never modified. The wrapper splits multi-record FASTA only in
its private staging area and builds a CRISPRitz TST index under a cache key made
from the reference checksum, guide length, PAM, PAM side, bulge capacity, and
CRISPRitz version. No genome or curated sequence database ships with Proto.

Setup compiles CRISPRitz from its pinned source with `g++ -fopenmp`, which
Apple's `clang++` rejects, so the environment builds on Linux only and setup
exits early on macOS.

## Tools

### CRISPRitz Off-Target Search (`crispritz-search`)

- `guides`: one or more **PAM-free protospacers** of equal length. Supply the
  20-nt guide for SpCas9, not a 23-nt guide-plus-PAM and not CRISPRitz's `NNN`
  placeholder form. RNA `U` is normalized to DNA `T`.
- `reference_fasta`: either one uncompressed `.fa`, `.fasta`, or `.fna` file
  (multi-record files are supported), or a directory containing those files.
  An `.fna` artifact returned by `ncbi-reference-bundle` can be passed directly.
- `reference_id`: optional versioned assembly/accession provenance, such as
  `GCF_000001405.40`.
- `pam` and `pam_side`: the IUPAC PAM without the guide. SpCas9 is `NGG` on
  `three_prime`. Cas12a is commonly `TTTV` on `five_prime`.
- mismatch, DNA-bulge, RNA-bulge, and optional combined edit limits are
  inclusive maxima.
