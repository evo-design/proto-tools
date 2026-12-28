"""In-env check that protenix selects its cuequivariance kernel where the package is installed.

``setup.sh`` installs cuequivariance's ops (the cu12 build, or the cu13 one on cu130), and
``_cuequivariance_available`` decides from an import whether protenix uses them. A wrong module
name makes that import fail, so every run silently takes the slower torch path, as does a host
whose ``libcublas`` only torch can supply. Nothing here may import torch first: the point is that
the check works in a fresh process, which is how protenix calls it.

Run by ``test_protenix_selects_the_cuequivariance_kernel`` in ``test_protenix.py`` with the path to
``standalone/inference.py``. Plain asserts; a non-zero exit surfaces as ``RuntimeError``.
"""

from __future__ import annotations

import importlib.util
import sys

spec = importlib.util.spec_from_file_location("protenix_inference", sys.argv[1])
assert spec is not None and spec.loader is not None, sys.argv[1]
inference = importlib.util.module_from_spec(spec)
spec.loader.exec_module(inference)

assert inference._cuequivariance_available(), "cuequivariance is installed but protenix would not select it"
print("PROTENIX_CUEQUIVARIANCE_KERNEL_OK")
