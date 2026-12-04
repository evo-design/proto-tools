# SignalP 6.0 Setup (gated)

The `signalp6-predict` tool wraps **SignalP 6.0** (developed and verified against the
**6.0h** package, distributed as `signalp-6.0i.fast.tar.gz`), which DTU Health Tech
distributes under an **academic software license** gated behind per-user registration.

SignalP 6.0 cannot be auto-downloaded and the license forbids redistribution, so in order to
use this tool you must accept the terms and download the software yourself.

The license is free for publicly funded academic, educational, and research institutions.
Commercial use requires a separate license from <health-software@dtu.dk>.

## 1. Request the software

1. Go to [services.healthtech.dtu.dk/services/SignalP-6.0](https://services.healthtech.dtu.dk/services/SignalP-6.0/)
   and open the **Downloads** tab.
2. Pick a run mode. Each download contains the weights for one mode: **fast** (the distilled
   model, ~1.5 GB archive, the tool's default), **slow** (the full ensemble, needs >14 GB RAM) or
   **slow-sequential** (the full ensemble run one model at a time).
3. Read the academic software license agreement, agree to it, and submit the request. DTU
   e-mails a time-limited download link once approved. Keep the archive and the
   `signalp-6.0_license.txt` that comes with it.

## 2. Extract the software

```bash
mkdir -p ~/signalp6 && tar -xzf ~/Downloads/signalp-6.0i.fast.tar.gz -C ~/signalp6
# Produces ~/signalp6/signalp6_fast/signalp-6-package -- this directory is the package root.
```

The package root holds `setup.py`, the `signalp/` source and a `models/` directory with the
weights (`distilled_model_signalp6.pt` for the fast mode).

## 3. Make the package discoverable

Either stage it into the managed cache, in which case **no environment variable is needed**:

```bash
SIGNALP6_CACHE="${PROTO_MODEL_CACHE:-${PROTO_HOME:-$HOME/.proto}/proto_model_cache}/signalp6/weights"
mkdir -p "$SIGNALP6_CACHE"
cp -a ~/signalp6/signalp6_fast/signalp-6-package/. "$SIGNALP6_CACHE/"
```

Or keep it where it is and point one variable at the package root:

```bash
export SIGNALP6_HOME=~/signalp6/signalp6_fast/signalp-6-package
```

`PROTO_SIGNALP6_WEIGHTS_DIR` is accepted equivalently. Resolution order is `SIGNALP6_HOME`,
then `PROTO_SIGNALP6_WEIGHTS_DIR`, then the managed cache.

The environment build installs the package's Python code (not its weights) into the tool's
isolated environment, together with PyTorch 1.13.1 (SignalP 6.0 does not run on PyTorch 2).
The weights are read from the staged package at run time, so you do not need to copy them into
the installed package as the upstream README describes. If you have more than one mode, put the
extra weights in `models/` or `signalp/model_weights/` of the same package root.

> If you have set `PROTO_MODEL_CACHE=IN_ENV` or `=NONE`, the per-environment cache cannot be
> pre-populated. Use the `export SIGNALP6_HOME=...` alternative above.

## 4. Verify

```python
from proto_tools.tools import SignalP6Config, run_signalp6_predict
from proto_tools.tools.protein_property.signalp6.signalp6_predict import example_input

out = run_signalp6_predict(example_input(), SignalP6Config(organism="eukarya"))
print(out.signalp_version, [(p.prediction, p.cleavage_site) for p in out.predictions])
```

A version line and `SP` with a cleavage site for the first (preproinsulin) sequence and
`OTHER` for the second (ubiquitin) means the tool is ready.

## Failure modes

- **Nothing configured.** The environment build emits the `ASSET_NOT_AVAILABLE` sentinel and
  exits 64, so env builds and integration tests skip cleanly on hosts without SignalP 6.0.
- **A path is set but wrong.** If `SIGNALP6_HOME` or `PROTO_SIGNALP6_WEIGHTS_DIR` is set and
  does not hold `setup.py` and `signalp/predict.py`, setup fails immediately with the path it
  checked.
- **Weights missing.** A package root with no model file fails setup; re-extract the archive.
- **Mode not installed.** Asking for `mode='slow'` or `'slow-sequential'` with only the fast
  weights staged raises an error naming the missing file. Request that mode's package from DTU.
