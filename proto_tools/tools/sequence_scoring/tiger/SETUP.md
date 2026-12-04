# TIGER Setup (user-staged)

The `tiger-on-target` tool runs **TIGER** from the
[davidaknowles/tiger](https://huggingface.co/spaces/davidaknowles/tiger) Hugging Face Space,
pinned to commit `744cee01b31a7e32412282cf4210aa7c4c6fd584`.

TIGER is distributed under the **NYGC single-user academic and non-commercial license**
([LICENSE.txt](https://huggingface.co/spaces/davidaknowles/tiger/blob/main/LICENSE.txt)). The
license states that completing the download constitutes acceptance, and it forbids distributing
the program or putting it on a server that others can access. proto-tools therefore never
downloads it for you. Read the license first, and download TIGER only if you accept it.

## 1. Download TIGER

```bash
git clone https://huggingface.co/spaces/davidaknowles/tiger ~/tiger
git -C ~/tiger checkout 744cee01b31a7e32412282cf4210aa7c4c6fd584
```

## 2. Make it discoverable

Either copy the files the tool needs into the managed cache, in which case **no environment
variable is needed**:

```bash
TIGER_CACHE="${PROTO_MODEL_CACHE:-${PROTO_HOME:-$HOME/.proto}/proto_model_cache}/tiger/weights"
mkdir -p "$TIGER_CACHE"
cp -a ~/tiger/tiger.py ~/tiger/calibration_params.pkl ~/tiger/scoring_params.pkl ~/tiger/model "$TIGER_CACHE/"
```

Or point one variable at the clone:

```bash
export PROTO_TIGER_WEIGHTS_DIR=~/tiger
```

> If you have set `PROTO_MODEL_CACHE=IN_ENV` or `=NONE`, the per-environment cache cannot be
> pre-populated. Use `PROTO_TIGER_WEIGHTS_DIR` instead.

## 3. Verify

```bash
cd "${PROTO_TIGER_WEIGHTS_DIR:-$TIGER_CACHE}" && sha256sum tiger.py model/saved_model.pb
# 069c12912eaf939f9d335394264f13043666061b9bbd6beb661c0aeec6eaa868  tiger.py
# 4331dfc2ceff3b436baa2e10ccaa863d4037bcfa0183195b3c0f43d44cda77fb  model/saved_model.pb
```

The environment build checks every staged file against the SHA-256 pinned in
`standalone/setup.sh`.

## Failure modes

- **Nothing staged.** The environment build emits the `ASSET_NOT_AVAILABLE` sentinel and exits
  64, so env builds and integration tests skip cleanly.
- **`PROTO_TIGER_WEIGHTS_DIR` set but incomplete.** Setup fails immediately and lists the missing
  files.
- **A staged file differs from the pinned version.** Setup fails and names the file; re-stage from
  commit `744cee01`.
