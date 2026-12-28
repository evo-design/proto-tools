# NA-MPNN

## Toolkit Notes

- NA-MPNN runs as an isolated standalone environment that shells out to the upstream NA-MPNN inference CLI; the heavy model dependencies stay out of the main environment.
- The standalone setup clones a pinned NA-MPNN revision (with its in-tree specificity checkpoint) into the managed weights cache. If the clone cannot reach GitHub, the environment setup signals a clean test skip rather than a hard failure.

## Tools

### NA-MPNN Specificity (`na-mpnn-specificity`)

- **The NA-MPNN checkout and checkpoint are provisioned for you.** The standalone setup clones a pinned revision of the repository (which ships the specificity checkpoint in-tree) into the managed weights cache, so no repository or checkpoint path is configured. Point `PROTO_NA_MPNN_SPECIFICITY_WEIGHTS_DIR` at an existing checkout to reuse it.
- **`predicted_ppm` rows are DNA-only and renormalized.** Only positions that are both valid and DNA are kept, and each row is renormalized over `A,C,G,T`, so the returned matrix already excludes protein and masked positions.
- **`temperature` controls sampling sharpness.** Lower values (default `0.1`) concentrate probability on the most-preferred base; raise it to soften the distribution.
- **Files are kept only under `output_directory`.** Leave it unset and nothing is written to disk for you: scratch files go in a temporary directory that is removed, each result's `output_npz_path` is `None`, and the result's arrays hold the same data. Set it to keep the canonical `.npz` files there. `keep_intermediate=True` also keeps the raw NA-MPNN output under `output_directory/na_mpnn_raw/`, and requires `output_directory`.
