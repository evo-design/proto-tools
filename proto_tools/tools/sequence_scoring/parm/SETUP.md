# PARM Setup (gated)

The `parm-score` tool wraps **PARM** ([vansteensellab/PARM](https://github.com/vansteensellab/PARM)),
developed and verified against upstream commit `260a2708` (PARM 0.2.6). PARM's code and its
pre-trained models are licensed under the Oncode **Evaluation Software License Agreement**, which
grants use only to users who agree to it and forbids distributing the software, creating
derivative works, or providing services through it. proto-tools therefore never downloads or
redistributes PARM. You stage it yourself.

Commercial use requires a separate agreement with Oncode Business Development
(<valorization@oncode.nl>, Oncode file no. 2022-022).

## 1. Read the license and get the repository

Read the [LICENSE](https://github.com/vansteensellab/PARM/blob/main/LICENSE). If you agree to its
terms, clone the repository. It ships the pre-trained models in `pre_trained_models/`, one folder
per cell line with five fold files each, so there is no separate weights download.

```bash
git clone https://github.com/vansteensellab/PARM.git ~/PARM
git -C ~/PARM checkout 260a27082942060364c1c4e2393018a0fa128844   # the commit this wrapper was checked against
```

## 2. Make the checkout discoverable

Either copy it into the managed cache, in which case **no environment variable is needed**:

```bash
PARM_CACHE="${PROTO_MODEL_CACHE:-${PROTO_HOME:-$HOME/.proto}/proto_model_cache}/parm/weights"
mkdir -p "$PARM_CACHE"
cp -a ~/PARM/. "$PARM_CACHE/"
```

Or keep it where it is and point one variable at the checkout root:

```bash
export PROTO_PARM_WEIGHTS_DIR=~/PARM
```

The root is the directory that holds both `PARM/` (the Python package) and `pre_trained_models/`.

> If you have set `PROTO_MODEL_CACHE=IN_ENV` or `=NONE`, the per-environment cache cannot be
> pre-populated. Use the `export PROTO_PARM_WEIGHTS_DIR=...` alternative above.

## 3. Verify

```bash
ROOT="${PROTO_PARM_WEIGHTS_DIR:-$PARM_CACHE}"
for cell in AGS HAP1 HCT116 HEK293 HepG2 K562 LNCaP MCF7 U2OS; do
  ls "$ROOT/pre_trained_models/$cell/"*.parm | wc -l   # expect 5 for each cell line
done
grep __version__ "$ROOT/PARM/version.py"
```

Then run the tool once:

```python
from proto_tools.tools import PARMScoreConfig, PARMScoreInput, run_parm_score

out = run_parm_score(PARMScoreInput(sequences=["ACGT" * 57]), PARMScoreConfig(cell_types=["K562"]))
print(out.results[0].scores["K562"])
```

## Failure modes

- **Nothing staged.** The standalone environment build emits the `ASSET_NOT_AVAILABLE` sentinel
  and exits 64, so env builds and integration tests skip cleanly on hosts without PARM.
- **A path is set but wrong.** If `PROTO_PARM_WEIGHTS_DIR` is set and the `PARM/` package is not
  there, setup fails immediately with the path it checked.
- **Models missing.** A staged `PARM/` package without a `pre_trained_models/<cell>/*.parm` folder
  for every cell line is a partial copy. Setup fails and names the missing cell lines.
- **A different PARM release.** The worker logs a warning when the staged `PARM/version.py` is not
  0.2.6 and reports the staged version as `parm_version` in the output metadata. PARM 0.1.x's own
  CLI padded short sequences differently, so its numbers differ from this tool's for inputs
  shorter than 600 bp.
