# X3DNA Fiber

## Toolkit Notes

These apply to the X3DNA Fiber tool in this toolkit (`x3dna-fiber`).

- **Runs on CPU and is deterministic.** The `fiber` program is a fast command-line builder with no GPU and no random sampling; the same sequence and `form` always yield the same coordinates. Generation is near-instant for typical sequences.
- **User-provisioned local install only.** X3DNA is gated behind free registration at [x3dna.org](https://x3dna.org/) under CC-BY-NC-4.0 and is not bundled or downloaded automatically. After downloading X3DNA v2.4, place it in the managed cache so `bin/fiber` resolves automatically, or expose it through the `X3DNA` environment variable, `PROTO_X3DNA_WEIGHTS_DIR`, or the `x3dna_dir` config field (see [SETUP.md](SETUP.md)). The tool therefore runs locally with `device='cpu'`.
- **Produces idealized canonical models, not predictions.** Output is a regular fiber helix with fixed canonical geometry for the chosen form; it does not model sequence-dependent deformation, non-canonical pairing, or energetics. Use a structure-prediction or refinement method when the real conformation of a specific sequence is required.

## Tools

### X3DNA Fiber (`x3dna-fiber`)

- **`form` (default `B-DNA`) selects the canonical model to build.** Choose `A-DNA`, `B-DNA`, `Z-DNA`, or `RNA` (an A-form RNA duplex). `T` and `U` are interconverted automatically to match the form (`T` for the DNA forms, `U` for RNA), so the same sequence can be built in any form without manual editing.
- **`single_stranded` (default `False`) returns only the sense strand.** Leave it `False` to build the full duplex with the auto-generated complement; set it `True` (fiber `-single`) when you need a single strand, such as a single-stranded RNA helix.
- **X3DNA must be installed by you (it is user-provisioned).** X3DNA is not auto-downloaded (it is gated behind free registration at [x3dna.org](https://x3dna.org/) and distributed under CC-BY-NC-4.0). After downloading X3DNA v2.4, place it in the managed cache so `bin/fiber` is found automatically with no environment variable, or point the tool at the install root via the `X3DNA` environment variable (or `PROTO_X3DNA_WEIGHTS_DIR`, or the `x3dna_dir` config field). See [SETUP.md](SETUP.md) for copy-paste steps. Without a resolvable install, the tool cannot run.
