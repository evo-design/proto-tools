#!/bin/bash
# Install CRISPRCasTyper 1.9.0; its Cas HMMs, subtype scoring tables and repeat XGBoost model ship inside the wheel.
set -euo pipefail
source standalone_helpers.sh

echo "Installing CRISPRCasTyper..."
uv pip install -r requirements.txt

# cctyper 1.9.0 crashes (KeyError in load_hmm, then UnboundLocalError in typing) when no protein hits a Cas
# HMM, so inputs without Cas genes never reach CRISPR array detection. Apply the two code hunks of upstream
# PR #75 (https://github.com/Russel88/CRISPRCasTyper/pull/75, head 453c11c4), which return early instead.
# Each site-packages file is written to <file>.proto-patch and swapped in, so envs sharing uv's hardlinked copy are untouched.
"$PYTHON_EXE" - <<'PY'
import os
import sysconfig
from pathlib import Path

pkg = Path(sysconfig.get_paths()["purelib"]) / "cctyper"
patches = {
    "hmmer.py": (
        "    def load_hmm(self):\n    \n        logging.debug('Loading HMMER output')\n",
        "    def load_hmm(self):\n\n        if self.hmm_df.empty:\n"
        "            # no hit at all: run_hmm() already wrote the empty table with the\n"
        "            # full column set, which the groupby below would collapse\n"
        "            logging.debug('No HMMER hits to load')\n            return\n\n"
        "        logging.debug('Loading HMMER output')\n",
    ),
    "castyping.py": (
        "        Subtyping of putative Cas operons\n        '''\n\n        if self.any_cas:\n",
        "        Subtyping of putative Cas operons\n        '''\n\n        if not self.any_cas:\n"
        "            # No protein passed the HMM search. That is a valid result (the\n"
        "            # input has no CRISPR-Cas system), so report it instead of failing\n"
        "            # in the code below, which expects at least one hit.\n"
        "            logging.info('No Cas proteins found, nothing to subtype')\n"
        "            self.preddf = pd.DataFrame()\n            self.circ_operons = []\n            return\n\n"
        "        if self.any_cas:\n",
    ),
}
for name, (old, new) in patches.items():
    path = pkg / name
    text = path.read_text()
    if new in text:
        continue
    if text.count(old) != 1:
        raise SystemExit(f"cctyper setup: {name} does not match cctyper 1.9.0; cannot apply the PR #75 patch")
    with open(path.with_name(path.name + ".proto-patch"), "w") as handle:
        handle.write(text.replace(old, new))
    os.replace(path.with_name(path.name + ".proto-patch"), path)
    print(f"Patched {name} (CRISPRCasTyper PR #75)")
PY

echo "CRISPRCasTyper setup complete!"
