"""Check that an installed proto-bio works without this repository.

CI runs it against the built wheel on every pull request and against the published package after
each release. Run it with the installed interpreter, from outside the repository, so that
``proto_tools`` resolves to the install rather than the checkout:

    cd /tmp && /path/to/venv/bin/python -I /path/to/proto-tools/scripts/smoke_installed_package.py

Exits non-zero, naming the failed check, if anything is wrong.
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import subprocess
import sys
import tempfile
from importlib.metadata import version
from pathlib import Path

logger = logging.getLogger("smoke")

DISTRIBUTION = "proto-bio"
# Tools that run in this process from their packaged example, so they need no GPU, no environment
# build and no network, and read example data files that must ship in the wheel.
IN_PROCESS_EXAMPLES = ("pdockq2", "crispr-guides-enumerate", "structure-metrics")
# Set to "1" in a development copy, which bumps versions only when it releases (see notes/versioning.md).
_SKIP_HASH_CHECK = "PROTO_TOOLS_SKIP_VERSION_HASH_CHECK"
# A CI runner has no Modal credential, so doctor may report this one and nothing else.
_ALLOWED_DOCTOR_REMEDIES = ("modal auth:",)


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise SystemExit(f"FAIL: {message}")


def check_install(expected_version: str | None) -> None:
    """The package imports from the install and reports the installed version."""
    import proto_tools

    location = Path(proto_tools.__file__).resolve()
    _require("site-packages" in location.parts, f"proto_tools imported from {location}, not an install")
    installed = version(DISTRIBUTION)
    _require(proto_tools.__version__ == installed, f"__version__ {proto_tools.__version__} != {installed}")
    if expected_version:
        _require(installed == expected_version, f"installed {installed}, expected {expected_version}")
    logger.info("install: %s %s at %s", DISTRIBUTION, installed, location.parent)


def check_dependencies() -> None:
    """Remote images built from an install get the install's requirements."""
    from proto_tools.modal.base_images import _CHECKOUT, _runtime_requirements

    _require(_CHECKOUT is None, f"found a source checkout at {_CHECKOUT}; expected a plain install")
    requirements = _runtime_requirements()
    _require(bool(requirements), "no runtime requirements found; remote images would get no dependencies")
    logger.info("dependencies: %d runtime requirements", len(requirements))


def check_commands() -> None:
    """The console script starts, and doctor finds nothing wrong beyond a missing Modal credential."""
    command = Path(sys.executable).parent / "proto-tools"
    help_run = subprocess.run([command, "--help"], capture_output=True, text=True, check=False)
    _require(help_run.returncode == 0, f"proto-tools --help exited {help_run.returncode}: {help_run.stderr}")

    doctor = subprocess.run([command, "doctor", "--json"], capture_output=True, text=True, check=False)
    try:
        remedies = json.loads(doctor.stdout)["remedies"]
    except (json.JSONDecodeError, KeyError) as exc:
        raise SystemExit(f"FAIL: proto-tools doctor --json printed no report ({exc}): {doctor.stderr}") from exc
    unexpected = [r for r in remedies if not r.startswith(_ALLOWED_DOCTOR_REMEDIES)]
    _require(not unexpected, f"proto-tools doctor reported: {unexpected}")
    logger.info("commands: proto-tools --help and doctor OK")


def check_catalogue() -> None:
    """Every tool's schema, example and info load, and every toolkit's version matches what ships."""
    from proto_tools.mcp import tools
    from proto_tools.tools import ToolRegistry
    from proto_tools.utils.tool_versions import packaged_toolkit_dirs, toolkit_version

    keys = sorted(spec.key for spec in ToolRegistry.list_all())
    _require(bool(keys), "the registry is empty")
    failed = []
    for key in keys:
        for lookup in (tools.get_tool_schema, tools.get_tool_example, tools.get_tool_info):
            try:
                answer = lookup(key)
            except Exception as exc:  # report every failing tool, not just the first
                failed.append(f"{lookup.__name__}({key}): {exc!r}")
                continue
            if isinstance(answer, dict) and answer.get("ok") is False:
                failed.append(f"{lookup.__name__}({key}): {answer.get('error')}")
    _require(not failed, "catalogue lookups failed:\n  " + "\n  ".join(failed))

    toolkits = packaged_toolkit_dirs()
    allow_dirty = os.environ.get(_SKIP_HASH_CHECK) == "1"
    unversioned = [
        d.name for d in toolkits if not (v := toolkit_version(d)) or (v.endswith("+dirty") and not allow_dirty)
    ]
    _require(not unversioned, f"toolkits whose shipped source does not match versions.yaml: {unversioned}")
    logger.info("catalogue: %d tools, %d toolkits versioned", len(keys), len(toolkits))


def check_runs(output_dir: str) -> None:
    """Tools that run in this process produce results from their packaged examples."""
    from proto_tools.mcp import tools

    for key in IN_PROCESS_EXAMPLES:
        result = tools.run_tool(key, use_example=True, device="local", output_dir=output_dir)
        _require(result.get("ok") is True, f"{key} failed: {result.get('error', result)}")
    logger.info("runs: %s", ", ".join(IN_PROCESS_EXAMPLES))


def main() -> None:
    """Run every check against the installed package."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--version", help="Fail unless this exact proto-bio version is installed.")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s")

    check_install(args.version)
    check_dependencies()
    check_commands()
    check_catalogue()
    with tempfile.TemporaryDirectory() as output_dir:
        check_runs(output_dir)
    logger.info("all checks passed")


if __name__ == "__main__":
    main()
