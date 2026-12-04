# NetSolP Setup (user-staged)

The `netsolp-predict` tool wraps **NetSolP-1.0** from DTU Health Tech. proto-tools does not
download it: you fetch the package yourself, extract it, and point the tool at it. The download
section of the service page states that the code and trained models are under the 3-Clause BSD
License, and that downloading the file means agreeing to it.

## 1. Download the package

Go to [services.healthtech.dtu.dk/services/NetSolP-1.0](https://services.healthtech.dtu.dk/services/NetSolP-1.0/),
open the downloads section, read the terms shown there, and download
`netsolp-1.0.ALL.tar.gz` (about 5.6 GB compressed).

## 2. Extract it

```bash
mkdir -p ~/netsolp && tar -xzf ~/Downloads/netsolp-1.0.ALL.tar.gz -C ~/netsolp
# ~/netsolp now holds models/ and Data_and_Code/; this directory is the install root.
```

The archive bundles every ONNX model (solubility and usability, ESM12 and ESM-1b folds, and the
distilled ESM-1b models) and the ESM alphabet, so nothing is fetched on first run. The tool reads
only `models/`, so the `Data_and_Code/` datasets and notebooks can be deleted to save space.

## 3. Make the install discoverable

Either stage it into the managed cache, in which case **no environment variable is needed**:

```bash
NETSOLP_CACHE="${PROTO_MODEL_CACHE:-${PROTO_HOME:-$HOME/.proto}/proto_model_cache}/netsolp/weights"
mkdir -p "$NETSOLP_CACHE"
cp -a ~/netsolp/models "$NETSOLP_CACHE/"
```

Or keep it where it is and point one variable at the install root:

```bash
export NETSOLP_HOME=~/netsolp
```

`PROTO_NETSOLP_WEIGHTS_DIR` is accepted equivalently, and the `netsolp_dir` config field overrides
both per call. Resolution order is `netsolp_dir`, then `NETSOLP_HOME`, then the managed cache
(which honors `PROTO_NETSOLP_WEIGHTS_DIR`).

> If you have set `PROTO_MODEL_CACHE=IN_ENV` or `=NONE`, the per-environment cache cannot be
> pre-populated. Use the `export NETSOLP_HOME=...` alternative above.

## 4. Verify

```bash
INSTALL=~/netsolp                     # or "$NETSOLP_CACHE"
test -f "$INSTALL/models/ESM12_alphabet.pkl" \
  && test -f "$INSTALL/models/Solubility_ESM1b_distilled_quantized.onnx" \
  && ls "$INSTALL"/models/*_quantized.onnx | wc -l
```

Both files present means the default `distilled` model will run. The fold ensembles also need
`{Solubility,Usability}_{ESM12,ESM1b}_{0..4}_quantized.onnx`.

## Failure modes

- **Nothing configured.** The environment build emits the `ASSET_NOT_AVAILABLE` sentinel and
  exits 64, so env builds and integration tests skip cleanly on hosts without NetSolP.
- **A path is set but wrong.** If `NETSOLP_HOME` or `PROTO_NETSOLP_WEIGHTS_DIR` is set and
  `models/ESM12_alphabet.pkl` is not there, setup fails immediately rather than skipping.
- **Partial extraction.** An install with the alphabet but without the distilled solubility model
  fails setup; a missing fold model fails the call that needs it, naming the file. Re-extract the
  archive.
