# Absolut! Setup (gated)

The `absolut-binding` tool wraps **Absolut!** (developed and verified against commit
`beb1821568f3ba5b7861255ab19172bbc65a7480`), which Inven2 distributes under a
**non-commercial use license**: teaching and research by educational institutions and other
non-profit entities only, with copying and modification allowed inside the licensee's own
organization and **no distribution outside it**.

Because of that clause proto-tools never downloads Absolut!, vendors it, or bakes it into an
image. You obtain it under the license and stage it yourself, together with the precomputed
lattice structures of the antigens you want to use.

## 1. Obtain the software

Read the license (`20221122 Absolutt license.pdf` in the repository) and, if your organization
qualifies, download the source from [github.com/csi-greifflab/Absolut](https://github.com/csi-greifflab/Absolut),
either as a checkout or as the GitHub archive `Absolut-<commit>.tar.gz`. Commercial use needs a
separate license from Inven2 (<post@inven2.com>).

## 2. Stage it

Resolve the managed cache directory the tool reads from (default `~/.proto/proto_model_cache`):

```bash
ABSOLUT_ROOT="${PROTO_MODEL_CACHE:-${PROTO_HOME:-$HOME/.proto}/proto_model_cache}/absolut/weights"
mkdir -p "$ABSOLUT_ROOT"
```

Put **one** of these in it:

- a compiled binary: `$ABSOLUT_ROOT/AbsolutNoLib` (built with `make LFLAGS= AbsolutNoLib` in `src/`);
- the source tree: `$ABSOLUT_ROOT/src/Makefile` and the rest of the checkout;
- the archive: `$ABSOLUT_ROOT/Absolut-<commit>.tar.gz`.

With source, the environment setup compiles `AbsolutNoLib` into the tool env (a few minutes, `g++`
required). Instead of the managed cache you can keep the install anywhere and
`export ABSOLUT_HOME=/path/to/root` (or `PROTO_ABSOLUT_WEIGHTS_DIR`); the `absolut_dir` config
field overrides both per call for the Structures lookup.

## 3. Stage the precomputed structures

For each antigen, Absolut! needs a precomputed structures file. Computing one from scratch takes
12 to 50 hours, so the tool refuses to run without it. Find the file name and download URL with:

```bash
AbsolutNoLib info_filenames 1FBI_X
# Pre-calculated structures are in SULSU0406...efc862c2cdef086ba79606103a3dfc62Structures.txt
# curl -O -J https://ns9999k.webs.sigma2.no/.../Structures/SULSU0406...Structures.txt.zip
```

Place the file, zipped or unzipped, in `<root>/Structures/`:

```bash
mkdir -p "$ABSOLUT_ROOT/Structures"
mv SULSU0406...Structures.txt.zip "$ABSOLUT_ROOT/Structures/"
```

The full set for the library antigens (225 files, about 5 GB zipped) is part of the
[Absolut! dataset](https://doi.org/10.11582/2021.00063) under `Structures/`.

## 4. First use of an antigen

The first call for an antigen extracts its structures file and lets Absolut! build its
interaction caches (about a minute and 200-400 MB per antigen) under
`<managed cache>/absolut/weights/antigen_cache/<antigen>/`. This directory must be writable;
later calls and concurrent workers reuse it.

## Failure modes

- **Nothing staged.** The environment build emits the `ASSET_NOT_AVAILABLE` sentinel and exits
  64, so env builds and integration tests skip cleanly.
- **A path is set but wrong.** If `ABSOLUT_HOME` or `PROTO_ABSOLUT_WEIGHTS_DIR` holds no binary,
  `src/Makefile` or archive, setup fails immediately with the paths it checked.
- **Structures file missing.** The call fails with the file name Absolut! expects and its
  upstream download URL.
- **Unknown antigen.** Antigens are checked against `AbsolutNoLib listAntigens` before binding
  (Absolut! itself crashes on an unknown ID).
