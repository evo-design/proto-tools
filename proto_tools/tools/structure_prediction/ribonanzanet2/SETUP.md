# RibonanzaNet2 Setup (user-staged)

The `ribonanzanet2-reactivity` and `ribonanzanet2-secondary-structure` tools run
**RibonanzaNet2 alpha** by Shujun He (Das Lab, Stanford). The model is MIT-licensed, but it is
distributed only through Kaggle, and Kaggle requires a signed-in account to download it.
proto-tools therefore never downloads it for you.

| Files | Kaggle source | Size | License | Needed by |
| --- | --- | --- | --- | --- |
| `Network.py`, `dropout.py`, `pairwise.yaml`, `pytorch_model_fsdp.bin` | model [`shujun717/ribonanzanet2/PyTorch/alpha/1`](https://www.kaggle.com/models/shujun717/ribonanzanet2) | 405 MB | MIT (`dropout.py`: Apache-2.0) | both tools |
| five `config_*.yaml.pt` files | dataset [`shujun717/rnet2-alpha-ss-weights`](https://www.kaggle.com/datasets/shujun717/rnet2-alpha-ss-weights) | 2 GB | CC0-1.0 | `ribonanzanet2-secondary-structure` |

## 1. Download from Kaggle

Sign in to Kaggle and download both from the pages above, or use the Kaggle CLI with your own
credentials:

```bash
kaggle models instances versions download shujun717/ribonanzanet2/pytorch/alpha/1 -p ~/rnet2 --untar
kaggle datasets download shujun717/rnet2-alpha-ss-weights -p ~/rnet2/ss --unzip
```

## 2. Make it discoverable

The weights directory holds the model files at its top level and the secondary-structure weights
under `ss/`. Either copy them into the managed cache, in which case **no environment variable is
needed**:

```bash
RNET2_CACHE="${PROTO_MODEL_CACHE:-${PROTO_HOME:-$HOME/.proto}/proto_model_cache}/ribonanzanet2/weights"
mkdir -p "$RNET2_CACHE/ss"
cp -a ~/rnet2/Network.py ~/rnet2/dropout.py ~/rnet2/pairwise.yaml ~/rnet2/pytorch_model_fsdp.bin "$RNET2_CACHE/"
cp -a ~/rnet2/ss/*.pt "$RNET2_CACHE/ss/"
```

Or point one variable at the download:

```bash
export PROTO_RIBONANZANET2_WEIGHTS_DIR=~/rnet2
```

> If you have set `PROTO_MODEL_CACHE=IN_ENV` or `=NONE`, the per-environment cache cannot be
> pre-populated. Use `PROTO_RIBONANZANET2_WEIGHTS_DIR` instead.

## 3. Verify

```bash
cd "${PROTO_RIBONANZANET2_WEIGHTS_DIR:-$RNET2_CACHE}" && sha256sum Network.py pairwise.yaml && ls ss/
# 64bd5d1f45e92d7d0dd3de6b1f6a12687b8f556457947d267dbc2095b03008e4  Network.py
# 0d90ad2f69b5fa230b5da5546646a666c160cab28493c2f5c0677e1a058489ff  pairwise.yaml
# config_141.yaml.pt  config_183.yaml.pt  config_213.yaml.pt  config_45.yaml.pt  config_69.yaml.pt
```

## Failure modes

- **Nothing staged.** The environment build emits the `ASSET_NOT_AVAILABLE` sentinel and exits 64,
  so env builds and integration tests skip cleanly.
- **`PROTO_RIBONANZANET2_WEIGHTS_DIR` set but incomplete.** Setup fails immediately and lists the
  missing model files.
- **A staged code file differs from alpha/1.** Setup prints a warning and continues.
- **No `ss/*.pt`.** The reactivity tool works; the secondary-structure tool raises an error naming
  the directory to fill.
