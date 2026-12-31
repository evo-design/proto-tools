# CRISPRtracrRNA

## Toolkit Notes

These apply to every CRISPRtracrRNA tool in this toolkit (`crispr-tracr-rna`).

- **Runs on CPU only.** The pipeline drives Infernal, IntaRNA, fasta36, vmatch, Clustal Omega, BLAST, and erpin, all CPU-based programs. There is no GPU acceleration to enable.
- **Initial install pulls model archives from Google Drive.** `complete_run` mode requires the CRISPRcasIdentifier ML and HMM archives, which the standalone install fetches once. Google Drive rate-limits anonymous fetches, so on a failed install retry after a minute or follow the upstream README to place the two archives in the CRISPRcasIdentifier directory by hand. After install the runtime needs no further network access.
- **`num_workers` parallelizes across input sequences, not within a sequence.** Each worker runs the full pipeline in its own working directory to avoid file-name collisions between concurrent jobs. The default of 1 is single-process; set it explicitly when batch-scanning many loci. The wrapper caps the effective worker count at `len(sequences)`, so over-provisioning is safe.

## Tools

### CRISPRtracrRNA Prediction (`crispr-tracr-rna`)

- **Provide each CRISPR locus with at least 5 kb of flanking sequence on either side.** The multi-evidence pipeline needs adjacent context to locate the Cas cassette and the downstream transcription terminator. Loci submitted as narrow windows lose those evidence channels and fall back to a covariance-model-only score.
- **`model_type` defaults to `"II"`, which only screens for Cas9 systems.** To also screen tracr-bearing Type V (Cas12b, Cas12c, Cas12e, ...) loci, set `model_type="all"` and `perform_type_v_anti_repeat_analysis=True`. The Type V path is off by default because it is slower and irrelevant when only Cas9 loci are of interest.
- **Type I and Type III CRISPR systems do not use a tracrRNA.** A `complete_run` on such a locus returns array context and Cas annotations but empty tracrRNA fields, with the ranking score reflecting only the partial evidence.
- **The ten `weight_*` ranking parameters interact.** Sweep them together against a held-out positive and negative set rather than tuning a single weight in isolation, and keep upstream's documented defaults when there is no specific objective to optimize for.
- **`run_type="model_run"` is the high-throughput pre-filter, not the final answer.** It runs only the Infernal `cmsearch` step and returns candidates with E-values but none of the array, interaction, or terminator evidence, so re-run promising candidates through `complete_run` before drawing conclusions.
