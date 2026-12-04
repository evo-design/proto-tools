# DeepLoc 2.1 Setup (gated)

The `deeploc2-predict` tool wraps **DeepLoc 2.1**, which DTU Health Tech distributes under an
**academic software license** gated behind per-user registration. It was developed and verified
against the `deeploc-2.1.All.tar.gz` package.

DeepLoc 2.1 cannot be auto-downloaded and the license forbids redistribution, so in order to use
this tool you must accept DTU's terms and download the software yourself. The license is free for
publicly funded academic, educational, and research institutions. Commercial use requires a
separate license from <health-software@dtu.dk>.

## 1. Request the software

1. Go to [services.healthtech.dtu.dk/services/DeepLoc-2.1](https://services.healthtech.dtu.dk/services/DeepLoc-2.1/)
   and open the **Downloads** tab.
2. Read the academic software license agreement. After agreeing to its terms you can submit a
   download request, which needs an institutional e-mail address.
3. If you are approved, DTU e-mails you a time-limited download link. Use it to fetch
   `deeploc-2.1.All.tar.gz` (~100 MB) and `deeploc-2.1_license.txt`. Keep the archive, because
   the link expires.

## 2. Extract the software

```bash
mkdir -p ~/deeploc2 && tar -xzf ~/Downloads/deeploc-2.1.All.tar.gz -C ~/deeploc2
# Produces ~/deeploc2/deeploc2_package, which holds setup.py and DeepLoc2/models/.
```

The archive bundles the localization, membrane-type and signal-type classifier weights. The
embedding backbones are not in it: ESM-1b (`Fast`) and ProtT5-XL-UniRef50 (`Accurate`) are
public models that are downloaded into the toolkit's cache the first time each is used.

## 3. Make the package discoverable

Either stage it into the managed cache, in which case **no environment variable is needed**:

```bash
DEEPLOC2_CACHE="${PROTO_MODEL_CACHE:-${PROTO_HOME:-$HOME/.proto}/proto_model_cache}/deeploc2/weights"
mkdir -p "$DEEPLOC2_CACHE"
cp -a ~/deeploc2/deeploc2_package/. "$DEEPLOC2_CACHE/"
```

Or keep it where it is and point one variable at the package directory:

```bash
export DEEPLOC2_HOME=~/deeploc2/deeploc2_package
```

`PROTO_DEEPLOC2_WEIGHTS_DIR` is accepted equivalently. Pointing either variable at the archive's
top-level directory (the parent of `deeploc2_package`) also works.

> If you have set `PROTO_MODEL_CACHE=IN_ENV` or `=NONE`, the per-environment cache cannot be
> pre-populated. Use the `export DEEPLOC2_HOME=...` alternative above.

The environment is built once from the staged package. If you later replace the package, rebuild
the `deeploc2` environment.

## 4. Nothing in the package needs editing

The environment build installs the package from a temporary copy, so the build never writes
into your copy, and the package's code is used unchanged (the license prohibits modifying it).

## 5. Verify

```python
from proto_tools.tools import DeepLoc2Config, DeepLoc2Input, run_deeploc2_predict

out = run_deeploc2_predict(DeepLoc2Input(sequences=["MALWMRLLPLLALLALWGPDPAAAFVNQHLCGSHLVEALYLVCGERGFFYTPKTRREAEDLQVGQVELGGGPGAGSLQPLALEGSLQKRGIVEQCCTSICSLYQLENYCN"]), DeepLoc2Config())
print(out.predictions[0].localizations, out.predictions[0].signals)
```

The human insulin precursor should be called `Extracellular` with a `Signal peptide`.

## Failure modes

- **Nothing configured.** The environment build emits the `ASSET_NOT_AVAILABLE` sentinel and
  exits 64, so env builds and integration tests skip cleanly on hosts with no DeepLoc 2.1 package.
- **A path is set but wrong.** If `DEEPLOC2_HOME` or `PROTO_DEEPLOC2_WEIGHTS_DIR` is set and holds
  no `setup.py`, `DeepLoc2/deeploc2.py` and `DeepLoc2/model.py`, setup fails immediately, naming
  the path. A typo is an error rather than a silent skip.
- **Classifier weights missing.** A package without `DeepLoc2/models/models_esm1b/` is a partial
  extraction. Re-extract the archive.
