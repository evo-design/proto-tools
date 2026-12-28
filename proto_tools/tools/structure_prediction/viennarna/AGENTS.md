# ViennaRNA

## Toolkit Notes

These apply to every ViennaRNA tool in this toolkit (`viennarna-prediction`).

- **Runs on CPU.** ViennaRNA is a fast C package and does not use a GPU. Folding is near-instant for typical sequences, and runtime grows as the cube of sequence length, so very long inputs are slower.
- **Predicts secondary structure only.** The output is a base-pairing pattern and a free energy, not three-dimensional atomic coordinates; use a tertiary-structure method when 3D is needed.

## Tools

### ViennaRNA Secondary Structure Prediction (`viennarna-prediction`)

- **`temperature` (default `37.0`, degrees Celsius) sets the folding temperature.** The energy model is temperature-dependent, so the predicted structure and free energy change with it. Keep the default for physiological predictions and change it to model other conditions.
- **`use_dna_params` (default `False`) also changes how the input is read.** When `False`, any `T` in a sequence is converted to `U` and the sequence is folded as RNA with the Turner 2004 parameters. Set it `True` to fold the sequence as DNA with the Mathews 2004 DNA parameters and no `T`-to-`U` conversion.
- **Set `circ` to `True` for circular molecules.** Plasmids, viroids, and circular RNAs fold differently from linear strands, and the default treats the sequence as linear.
- **`no_lonely_pairs` (default `False`) forbids isolated base pairs.** Enabling it removes length-one helices, which often yields more physically realistic structures.
- **`dangles` (default `2`) sets dangling-end energy treatment.** Choose `0` to ignore dangling ends, `1` for minimal, `2` for multibranch, or `3` for the most accurate model.
- **`max_bp_span` (default `-1`, unlimited) caps the base-pair span.** Set a positive value to forbid long-range pairs, which is useful for very long sequences or local-structure analysis.
