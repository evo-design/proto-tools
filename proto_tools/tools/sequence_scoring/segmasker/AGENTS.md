# Segmasker

## Toolkit Notes

- **Detection runs on CPU and is deterministic.** Segmasker takes only protein sequences, runs without a GPU, and returns the same values for identical inputs on repeated calls.
- **Results are index-aligned with the input.** Each result corresponds to the input sequence at the same position, so a batch of sequences returns metrics in the order they were supplied.

## Tools

### Segmasker Low-Complexity Detection (`segmasker-score`)

- **`window` sets the scale of the regions detected.** A larger window targets broader low-complexity stretches, while a smaller window resolves shorter runs.
- **`locut` and `hicut` set how aggressively regions are flagged.** Raising the cutoffs classifies more of the sequence as low-complexity, while lowering them applies a stricter criterion that flags only the most biased regions. `hicut` must be greater than or equal to `locut`.
- **Very short and empty sequences are limited.** A sequence shorter than the window cannot be assessed reliably, and an empty sequence reports a low-complexity fraction of zero.
