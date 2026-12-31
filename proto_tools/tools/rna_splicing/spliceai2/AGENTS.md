# SpliceAI2

## Toolkit Notes

These apply to both SpliceAI2 tools in this toolkit (`spliceai2-score`, `spliceai2-predict`).

- **CUDA GPU required.** SpliceAI2 runs only on GPU (default `device="gpu"`). As upstream does, `spliceai2-score` runs under 16-bit mixed precision and `spliceai2-predict` in full precision.
- **Gated weights.** The two ensemble checkpoints are gated on HuggingFace. Accept the terms at [illumina-ai/SpliceAI2](https://huggingface.co/illumina-ai/SpliceAI2) and set `HF_TOKEN` (or run `hf auth login`). The standalone environment then downloads both checkpoints automatically.
- **Run it yourself.** The license prohibits hosting and third-party access, so run SpliceAI2 locally on your own GPU, or deploy it on your own Modal account and use `device='modal'`.
- **Scope of the release.** This toolkit runs the released multispecies ensemble. Illumina's tissue-specific fine-tuned models are not publicly released, and the precomputed genome-wide scores (HuggingFace dataset [illumina-ai/SpliceAI2-data](https://huggingface.co/datasets/illumina-ai/SpliceAI2-data)) are not part of this toolkit.

## Tools

### SpliceAI2 Variant Scoring (`spliceai2-score`)

- **`strand` is required for every variant.** It is the strand of the gene the variant is scored against. When it is unknown, score the variant on both strands as two separate entries and aggregate the predictions (as the upstream README recommends).
- **Filter on `summary_score` with the upstream thresholds.** 0.1 for high recall, 0.25 to balance precision and recall, 0.5 for high precision (the SpliceAI equivalents are 0.2 / 0.5 / 0.8). The summary score is the maximum of the strongest donor gain, donor loss, acceptor gain, and acceptor loss delta scores. Junction effects are reported but excluded from it.
- **`reference_fasta` is required.** Pass `'grch38'` (or `'grch37'`; `'hg38'`/`'hg19'` also work), which is downloaded on first use, or a path to a local FASTA. A `chr` prefix on `chromosome` is added or dropped to match the FASTA (`'chr1'` and `'1'` both work), and `ref` must match the genome at `position`.
- **Keep `assembly='GRCh38'` for any human variant, including GRCh37 coordinates.** `assembly` selects the species channel the model is conditioned on, not the coordinate system. Set it to another training assembly only for non-human sequence.
- **The scoring geometry is fixed.** Each allele is scored in a 196,608 bp window centered on the variant, changes are reported within ±32,768 bp, both alleles share 1,024 candidate splice sites, and predictions average the two-model ensemble. These are the values the model was trained and evaluated with, so they are not configurable. Positions beyond a chromosome end are padded with all-zero (unknown) input.

### SpliceAI2 Splice and Transcript Prediction (`spliceai2-predict`)

- **Embed short constructs in genomic context where possible.** Every input is padded with 65,536 bp of unknown (all-zero) context per side, so predictions cover every input position at any length. Isolated short sequences fall outside what the model was evaluated on (it always saw real flanking genome), so prefer including the surrounding genomic sequence and reading predictions over the region of interest.
- **Coordinates are 1-based and intron-anchored.** Donor usage is scored at the intron's first base and acceptor usage at its last base. Each junction's `donor` and `acceptor` are those intron boundary positions. Transcript `exons` are 1-based inclusive intervals.
- **Transcript ends are not predicted.** The first and last exon of every decoded transcript extend to the start and end of the input sequence, because SpliceAI2 does not model transcription start or end sites. `num_transcripts` (default 3) sets how many top-scoring paths are decoded. Duplicates are dropped, so fewer may be returned, and none are returned when fewer than two candidate sites clear 0.01 usage.
- **Junctions are reported at usage >= 0.01** between candidate sites (positions whose donor or acceptor usage exceeds 0.01), ordered by donor then acceptor.
- **`N` bases are encoded as `A`, matching upstream.** Ambiguous bases are read as adenine rather than as missing sequence, so avoid `N` runs in regions you care about; only the padding outside the input is all-zero.
- **Use `assembly='GRCh38'` for any human sequence.** It selects the species channel the model is conditioned on; choose another training assembly only for non-human sequence.
- **GPU memory grows with input length.** Peak memory is about 5 GiB plus 4 GiB per 100 kb of input (measured on an H100: 13 GiB at 190 kb, 44 GiB at 1 Mb, 63 GiB at 1.5 Mb), so inputs longer than about 1.8 Mb do not fit on an 80 GB GPU, and smaller GPUs reach their limit proportionally sooner. For a long locus, predict overlapping windows that each keep genomic flanking sequence.
