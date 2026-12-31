"""tests/conftest.py.

Supports the same CLI options and markers as the main proto-language tests.

Gate flags come in three families, and the name says which:
  --with-*     ALSO run something the suite skips by default
  --only-*     ONLY that kind of test; everything else is skipped
  --no-* / --*-only   SKIP something that runs by default

  --cpu-only        SKIP GPU tests (uses_gpu)
  --gpu-only        SKIP CPU-only tests (uses_cpu without uses_gpu)
  --no-envs         SKIP tests that build or run a tool env (uses_env)
  --with-slow       ALSO run slow tests. GPU tests are not gated by default, so this
                    does not affect them, and it does not enable network or extensive.
  --only-slow       ONLY slow tests
  --benchmark       ONLY benchmark tests. Bypasses the slow gate.
  --multi-gpu       ONLY tests that need two or more GPUs, including slow ones
  --with-ext        ALSO run extensive combinatorial tests (e.g. every tool x device).
                    Implies --with-slow. Long form: --with-extensive
  --with-network    ALSO run tests that call live external services. Narrows nothing;
                    for only those tests add -m network.
  --skip-ci         SKIP tests marked skip_ci (mimics CI)
  --no-log-console  Disable console logging during tests
  --env-report[=PATH]  ONLY the env report tests. DELETES built tool envs, rebuilds
                       them for every backend with its own env, and generates a
                       compatibility report (combine with -k to rebuild only
                       specific tools or backends). Prompts before deleting.
  -Y, --yes    Skip the --env-report confirmation prompt (-y is reserved by pytest)
  --tool KEY   Run only the tests of tool KEY (repeatable; see tests/_selection.py)
  --toolkit NAME  Run only the tests of toolkit NAME's tools, and those of NAME only
                  (repeatable)
  --backend NAME  Run only the tool-env tests of tools implementing backend NAME,
                  on NAME; "all" runs each on every backend its tools implement
                  (see tests/_selection.py); narrows --env-report to NAME
"""

import functools
import hashlib
import importlib
import json
import logging
import os
import random
import re
import shlex
import subprocess
import sys
import time
import zipfile
from collections.abc import Callable, Iterable
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pytest

# Register testing tools so consistency tests cover them.
# These are NOT exported via tools/__init__.py and are invisible outside tests.
import proto_tools.tools.testing  # noqa: F401
from proto_tools import setup_logging
from proto_tools.backends import BACKEND_ENV_VAR, BACKEND_STRICT_ENV_VAR, REFERENCE
from proto_tools.tools.tool_registry import ToolRegistry
from proto_tools.utils.standalone_helpers_source.standalone_helpers.vocabulary import (
    AMINO_ACIDS_LIST,
    DNA_NUCLEOTIDES,
)
from proto_tools.utils.system_info import (
    capture_parent_env,
    collect_system_info,
    get_captured_env,
    get_platform_id,
)
from proto_tools.utils.tool_instance import ToolInstance
from proto_tools.utils.tool_io import MissingAssetError

# Characters of a -k expression kept in a log filename, leaving room for the prefix,
# the suffix, and the hash appended when the expression is truncated.
_MAX_K_EXPRESSION_IN_FILENAME = 200


def log_filename_for_k_expression(k_expression: str) -> str:
    """Return a filesystem-safe log filename for a ``-k`` selection expression.

    Args:
        k_expression (str): The value passed to pytest's ``-k`` option.

    Returns:
        str: A filename within the 255-byte limit that filesystems impose.
    """
    sanitized = re.sub(r"[^\w\s-]", "", k_expression)  # Remove special chars except spaces, hyphens, underscores
    sanitized = re.sub(r"\s+", "_", sanitized)  # Replace spaces with underscores
    sanitized = sanitized.strip("_")  # Remove leading/trailing underscores
    # Filenames are limited to 255 bytes; a hash keeps truncated expressions distinct
    if len(sanitized) > _MAX_K_EXPRESSION_IN_FILENAME:
        digest = hashlib.sha256(k_expression.encode()).hexdigest()[:8]
        sanitized = f"{sanitized[:_MAX_K_EXPRESSION_IN_FILENAME]}_{digest}"
    return f"pytest_{sanitized}.log"


_CUDA_PROBE = Path(__file__).with_name("_cuda_probe.py")


@functools.cache
def _visible_gpus(kind: str) -> tuple[int, str]:
    """Return how many visible GPUs of ``kind`` can run work, with a reason for skip messages.

    cuda runs ``tests/_cuda_probe.py`` in a subprocess so no CUDA context lives in the pytest
    process while tool workers use the same devices. Other kinds ask their torch-free probe.
    """
    from proto_tools.utils.device import accelerator_probe, hidden_accelerators

    if kind in hidden_accelerators():
        return 0, f"PROTO_HIDDEN_ACCELERATORS hides {kind}"
    if kind != "cuda":
        count = len(accelerator_probe(kind).visible())
        return count, f"{count} {kind} device(s) visible"
    try:
        result = subprocess.run(
            [sys.executable, str(_CUDA_PROBE)], capture_output=True, text=True, timeout=120, check=False
        )
    except subprocess.TimeoutExpired:
        return 0, "CUDA probe timed out"
    count, _, reason = result.stdout.strip().partition("\t")
    if not count.isdigit():
        return 0, f"CUDA probe failed: {result.stderr.strip()[-200:] or 'no output'}"
    return int(count), reason


def _gpu_available() -> bool:
    """Return whether a GPU of any kind is visible and can run work."""
    from proto_tools.utils.device import ACCELERATOR_KINDS

    return any(_visible_gpus(kind)[0] for kind in ACCELERATOR_KINDS)


def _validate_uses_gpu_kinds(items: list[pytest.Item]) -> None:
    """Reject a misspelled ``uses_gpu(kind=...)`` on any collected test.

    Kept out of :func:`_gpu_shortfall` on purpose. That function only runs when a GPU test
    could execute here, so a check living inside it is skipped under ``--cpu-only`` — the mode
    CI runs in. A typo would then pass CI and fail much later on a GPU host, where a
    ``UsageError`` interrupts collection and takes the whole run down.
    """
    from proto_tools.utils.device import ACCELERATOR_KINDS, unknown_accelerator_kinds

    for item in items:
        for marker in item.iter_markers("uses_gpu"):
            if unknown := unknown_accelerator_kinds([marker.kwargs.get("kind")]):
                raise pytest.UsageError(
                    f"{item.nodeid}: uses_gpu(kind=...) must be one of {ACCELERATOR_KINDS}, not {unknown}"
                )


def _gpu_shortfall(item: pytest.Item) -> str | None:
    """Return why this machine cannot run a ``uses_gpu`` test, or None.

    ``uses_gpu(n)`` (or ``kind=None``) needs ``n`` visible GPUs of one kind, and ``uses_gpu(n, kind="cuda")`` of that kind.

    Assumes every ``kind=`` has already been validated by :func:`_validate_uses_gpu_kinds`.
    """
    from proto_tools.utils.device import ACCELERATOR_KINDS

    for marker in item.iter_markers("uses_gpu"):
        required = marker.args[0] if marker.args else 1
        kind = marker.kwargs.get("kind")
        kinds = (kind,) if kind else ACCELERATOR_KINDS
        found = {kind: _visible_gpus(kind) for kind in kinds}
        if all(count < required for count, _ in found.values()):
            reasons = "; ".join(f"{kind}: {reason}" for kind, (_, reason) in found.items())
            return f"Requires {required} GPUs of one kind ({'/'.join(kinds)}): {reasons}"
    return None


def _all_subclasses(cls: type) -> set[type]:
    """Recursively collect every subclass of ``cls``."""
    result: set[type] = set()
    for sub in cls.__subclasses__():
        result.add(sub)
        result.update(_all_subclasses(sub))
    return result


# ============================================================================
# Environment Report Collector
# ============================================================================
def skip_reason(longrepr: object) -> str | None:
    """Return a skip's message without the ``(path, line, "Skipped: ...")`` wrapping pytest gives it."""
    if isinstance(longrepr, tuple) and len(longrepr) == 3:
        return str(longrepr[2]).removeprefix("Skipped: ")
    return str(longrepr) if longrepr else None


@dataclass
class ToolTestResult:
    """Result of a single tool smoke test."""

    tool_key: str
    category: str
    test_name: str
    status: str  # "passed", "failed", "skipped"
    duration_seconds: float
    uses_gpu: bool
    env_path: str | None
    env_status: str  # "success", "build_failed", "not_found"
    error_message: str | None
    git_commit: str | None = None
    git_dirty: bool = False
    backend: str = REFERENCE


@dataclass
class EnvReportCollector:
    """Collects test results for environment compatibility report."""

    output_path: Path | None = None
    results: list[ToolTestResult] = field(default_factory=list)
    _test_start_times: dict[str, float] = field(default_factory=dict)
    selected_tools: set[tuple[str, str]] = field(default_factory=set)
    expected_count: int = 0
    is_filtered: bool = False

    def record_start(self, nodeid: str) -> None:
        """Record when a test starts."""
        import time

        self._test_start_times[nodeid] = time.time()

    def record_result(
        self,
        nodeid: str,
        outcome: str,
        *,
        has_gpu_marker: bool = False,
        error_message: str | None = None,
        tool_key: str | None = None,
        category: str | None = None,
        backend: str = REFERENCE,
    ) -> None:
        """Record a test result.

        Args:
            nodeid (str): Pytest node ID for the test.
            outcome (str): Test outcome (``"passed"``, ``"failed"``, ``"skipped"``).
            has_gpu_marker (bool): Whether the test is marked with ``uses_gpu``.
            error_message (str | None): Why the test failed or skipped.
            tool_key (str | None): Tool key from the ``include_in_env_report`` marker.
            category (str | None): Tool category from the marker.
            backend (str): Backend the test pinned, from the marker.
        """
        import time

        if not tool_key:
            return  # Marker must provide tool name

        # Calculate duration
        start_time = self._test_start_times.pop(nodeid, time.time())
        duration = time.time() - start_time

        if not category:
            category = "unknown"

        # Determine venv path and status
        env_path, env_status = self._get_venv_info(tool_key, backend)

        # Capture git state at test time
        from proto_tools.utils.system_info import get_git_info

        git_info = get_git_info()

        self.results.append(
            ToolTestResult(
                tool_key=tool_key,
                category=category,
                test_name=nodeid,
                status=outcome,
                duration_seconds=round(duration, 2),
                uses_gpu=has_gpu_marker,
                env_path=env_path,
                env_status=env_status,
                error_message=error_message,
                git_commit=git_info.get("commit"),
                git_dirty=git_info.get("dirty", False),
                backend=backend,
            )
        )

    def _get_venv_info(self, tool_key: str, backend: str) -> tuple[str | None, str]:
        """Get venv path and status for a tool on a backend.

        Args:
            tool_key (str): Registry key (e.g., ``"fampnn-sample"``).
            backend (str): Backend whose environment to look up.
        """
        from proto_tools.utils.tool_instance import ToolInstance

        venvs_dir = ToolInstance._get_tool_envs_root()

        # Map registry key → env name via ToolInstance, so shared-env tools
        # report the actual env path instead of a non-existent per-tool path.
        spec = ToolRegistry.get(tool_key)
        if not spec:
            return None, "not_found"
        try:
            _, env_name = ToolInstance._resolve_env_def(spec.source_file.parent.name, backend)
        except ValueError:
            return None, "not_found"

        venv_dir = venvs_dir / f"{env_name}_env"
        if venv_dir.is_dir():
            python_path = venv_dir / "bin" / "python"
            if python_path.exists():
                return str(venv_dir), "success"
            return str(venv_dir), "build_failed"
        return None, "not_found"

    def _get_output_path(self) -> Path:
        """Resolve the output path for the report."""
        if self.output_path:
            path = self.output_path
            if path.suffix != ".md":
                path = path.with_suffix(".md")
            return path
        # Set PROTO_ENV_REPORT_DIR (or pass --env-report=PATH) to write reports outside the source tree.
        env_report_dir = os.environ.get("PROTO_ENV_REPORT_DIR")
        if env_report_dir:
            env_dir = Path(env_report_dir)
        else:
            env_dir = Path(__file__).parent.parent / ".environment_checks"
            print(
                "[env-report] PROTO_ENV_REPORT_DIR is not set; writing to a "
                f"gitignored {env_dir}. Set it to a directory where reports should be collected."
            )
        env_dir.mkdir(parents=True, exist_ok=True)
        platform_id = get_platform_id(include_date=False, include_commit=False)
        return env_dir / f"{platform_id}.md"

    @staticmethod
    def _load_embedded_data(path: Path) -> list[ToolTestResult]:
        """Load ToolTestResult entries from the embedded data block in a report."""
        if not path.exists():
            return []
        text = path.read_text()
        match = re.search(r"<!-- env-report-data\n(.*?)\n-->", text, re.DOTALL)
        if not match:
            return []
        try:
            raw = json.loads(match.group(1))
            return [ToolTestResult(**entry) for entry in raw]
        except (json.JSONDecodeError, TypeError):
            return []

    @staticmethod
    def _serialize_embedded_data(results: list[ToolTestResult]) -> str:
        """Serialize results as an HTML comment block."""
        data = [asdict(r) for r in results]
        return "<!-- env-report-data\n" + json.dumps(data, indent=2) + "\n-->"

    def finalize_and_write(self) -> Path | None:
        """Write the report to disk and return the path.

        Filtered runs (``-k``) merge new results into existing data.
        Full runs only write if all expected tests completed.
        """
        if not self.results:
            return None

        output_path = self._get_output_path()

        # Full run safety: don't overwrite with partial results
        if not self.is_filtered and len(self.results) < self.expected_count:
            logger = logging.getLogger("proto_tools.tests")
            logger.warning(
                f"--env-report: only {len(self.results)}/{self.expected_count} "
                f"tests completed — skipping report write to preserve existing data"
            )
            return None

        # Merge results
        if self.is_filtered:
            existing = self._load_embedded_data(output_path)
            # Build lookup: new results override by tool and backend
            merged = {(r.tool_key, r.backend): r for r in existing}
            for r in self.results:
                merged[(r.tool_key, r.backend)] = r
            all_results = list(merged.values())
        else:
            all_results = self.results

        # Collect system info
        system_info = collect_system_info()
        git_info = system_info["git_info"]
        platform = system_info["platform"]
        gpu = system_info["gpu"]
        parent_env = system_info["parent_process_env"]

        # Build summary (skipped tools excluded from pass rate)
        passed = sum(1 for r in all_results if r.status == "passed")
        failed = sum(1 for r in all_results if r.status == "failed")
        skipped = sum(1 for r in all_results if r.status == "skipped")
        tested = passed + failed

        # Group results by category
        by_category: dict[str, list[ToolTestResult]] = {}
        for r in all_results:
            by_category.setdefault(r.category, []).append(r)

        # Build README content
        lines: list[str] = []

        # Header with badges
        pass_rate = int(100 * passed / tested) if tested > 0 else 0
        if pass_rate >= 80:
            rate_color = "brightgreen"
        elif pass_rate >= 50:
            rate_color = "yellow"
        else:
            rate_color = "red"

        # Determine environment name for title
        if "dgx" in platform["hostname"].lower() or "spark" in platform["hostname"].lower():
            env_name = "DGX Spark"
        else:
            env_name = f"{platform['os']} {platform['architecture']}"

        lines.append(f"# {env_name} Environment Report")
        lines.append("")
        lines.append(
            f"![Pass Rate](https://img.shields.io/badge/pass_rate-{pass_rate}%25-{rate_color})"
            f" ![Passed](https://img.shields.io/badge/passed-{passed}-brightgreen)"
            f" ![Failed](https://img.shields.io/badge/failed-{failed}-red)"
            f" ![Skipped](https://img.shields.io/badge/skipped-{skipped}-lightgrey)"
        )
        lines.append("")

        # Platform info table
        lines.append("## Platform")
        lines.append("")
        lines.append("| Property | Value |")
        lines.append("|----------|-------|")
        lines.append(f"| **OS** | {platform['os']} {platform['os_version']} |")
        lines.append(f"| **Architecture** | {platform['architecture']} |")
        lines.append(f"| **Hostname** | `{platform['hostname']}` |")
        lines.append(f"| **Python** | {platform['python_version']} |")
        lines.append(f"| **RAM** | {platform['ram_gb']:.1f} GB |")

        # GPU info
        if gpu["available"]:
            devices = ", ".join(d["name"] for d in gpu["devices"]) or "Unknown"
            lines.append(f"| **GPU** | {gpu['count']}x {devices} |")
            if gpu["cuda_version"]:
                lines.append(f"| **CUDA** | {gpu['cuda_version']} |")
        else:
            lines.append("| **GPU** | None |")

        # Parent environment
        if parent_env["type"] == "mamba":
            lines.append(f"| **Mamba Env** | `{parent_env['name']}` |")
        elif parent_env["type"] == "conda":
            lines.append(f"| **Conda Env** | `{parent_env['name']}` |")
        elif parent_env["type"] == "venv":
            lines.append(f"| **Venv** | `{parent_env['prefix']}` |")

        lines.append("")

        # Git info
        lines.append("## Git")
        lines.append("")
        lines.append(f"- **Commit**: `{git_info['commit']}`")
        lines.append(f"- **Branch**: `{git_info['branch']}`")
        lines.append(f"- **Dirty**: {'Yes' if git_info['dirty'] else 'No'}")
        lines.append("")

        # Environment variables
        captured_env = get_captured_env()
        if captured_env["parent_env"] or captured_env["subprocess_env"]:
            lines.append("## Environment Variables")
            lines.append("")

            if captured_env["parent_env"]:
                lines.append("### Parent Process Environment")
                lines.append("")
                lines.append("```")
                for key in sorted(captured_env["parent_env"].keys()):
                    value = captured_env["parent_env"][key]
                    # Truncate long values (like PATH)
                    if len(value) > 200:
                        value = value[:200] + "..."
                    lines.append(f"{key}={value}")
                lines.append("```")
                lines.append("")

            if captured_env["subprocess_env"]:
                lines.append("### Subprocess Environment (passed to tools)")
                lines.append("")
                lines.append("```")
                for key in sorted(captured_env["subprocess_env"].keys()):
                    value = captured_env["subprocess_env"][key]
                    # Truncate long values (like PATH)
                    if len(value) > 200:
                        value = value[:200] + "..."
                    lines.append(f"{key}={value}")
                lines.append("```")
                lines.append("")

        # Results by category
        lines.append("## Results by Category")
        lines.append("")

        for category in sorted(by_category.keys()):
            results = by_category[category]
            cat_passed = sum(1 for r in results if r.status == "passed")
            cat_tested = sum(1 for r in results if r.status != "skipped")

            # Category header with mini badge
            lines.append(f"### {category.replace('_', ' ').title()} ({cat_passed}/{cat_tested})")
            lines.append("")
            lines.append("| Tool | Backend | Requires GPU | Venv Build Succeeded | Duration | Tested At | Status |")
            lines.append("|------|---------|--------------|----------------------|----------|-----------|--------|")

            for r in sorted(results, key=lambda x: (x.tool_key, x.backend)):
                # Status emoji
                if r.status == "passed":
                    status = "✅ Pass"
                elif r.status == "failed":
                    status = "❌ Fail"
                else:
                    status = "⏭️ Skip"

                # Duration formatting
                duration = f"{r.duration_seconds:.1f}s" if r.status != "skipped" else "-"

                # GPU indicator
                gpu_req = "yes" if r.uses_gpu else "no"

                # Venv status
                if r.env_status == "success":
                    venv = "✅"
                elif r.env_status == "build_failed":
                    venv = "❌"
                else:
                    venv = "-"

                # Commit tag
                if r.git_commit:
                    commit_tag = f"`{r.git_commit[:7]}`"
                    if r.git_dirty:
                        commit_tag += " ✱"
                else:
                    commit_tag = "—"

                lines.append(
                    f"| `{r.tool_key}` | `{r.backend}` | {gpu_req} | {venv} | {duration} | {commit_tag} | {status} |"
                )

            lines.append("")

        # Failure details section
        failures = [r for r in all_results if r.status == "failed" and r.error_message]
        if failures:
            lines.append("## Failure Details")
            lines.append("")

            for r in failures:
                lines.append(f"### ❌ `{r.tool_key}` (`{r.backend}`)")
                lines.append("")
                lines.append(f"**Test**: `{r.test_name}`")
                lines.append("")
                lines.append("```")
                lines.append(r.error_message)
                lines.append("```")
                lines.append("")

        skips = sorted((r for r in all_results if r.status == "skipped"), key=lambda r: (r.tool_key, r.backend))
        if skips:
            lines.append("## Skipped")
            lines.append("")
            lines.extend(f"- `{r.tool_key}` (`{r.backend}`): {r.error_message or 'no reason given'}" for r in skips)
            lines.append("")

        # Footer
        lines.append("---")
        lines.append(f"*Generated at {datetime.now().strftime('%Y-%m-%d %H:%M:%S')} by `pytest --env-report`*")
        lines.append("")

        # Embedded data block (source of truth for merging)
        lines.append(self._serialize_embedded_data(all_results))

        # Write report
        output_path.parent.mkdir(parents=True, exist_ok=True)
        with open(output_path, "w") as f:
            f.write("\n".join(lines))

        return output_path


# Global collector instance (set in pytest_configure if --env-report is used)
_env_report_collector: EnvReportCollector | None = None


# ============================================================================
# Benchmark Report Collector
# ============================================================================
# Benchmarks that pin ``device=``, and why. Pinning defeats ``--use-modal``,
# which routes a run by patching config defaults — an explicit value wins. An entry here says the
# benchmark can only run on this machine, and the report writer labels its backend accordingly
# rather than repeating the run's remote one. ``test_benchmark_coverage`` keeps the two in step.
DEVICE_PINNED_BENCHMARKS: dict[str, str] = {
    "spliceai-score": (
        "scores against a fixture mini-genome that exists only on the machine running the test, so "
        "SpliceAIScoreConfig.remote_unsupported_reason refuses a remote device by design"
    ),
    "foldseek-search": (
        "measures local-DB search throughput against a database built on this machine, which the "
        "config refuses on a remote device; search_mode='remote' would measure the public server"
    ),
    "foldseek-multimer-search": (
        "measures local-DB multimer search against a database built on this machine, which the "
        "config refuses on a remote device; search_mode='remote' would measure the public server"
    ),
    "local-blast-search": (
        "measures local BLAST+ throughput against a database built on this machine, which a remote "
        "device cannot reach (local_only); blast-search would measure NCBI's queue"
    ),
}

# What a pinned benchmark's report says instead of the run's remote backend.
_PINNED_BACKEND_LABEL = "local (this benchmark pins `device=`; see DEVICE_PINNED_BENCHMARKS)"


@dataclass
class BenchmarkResult:
    """Outcome of a single @pytest.mark.benchmark test.

    ``cold_seconds`` and ``warm_seconds`` are optional split timings recorded by
    benchmarks that run their workload twice within one test (first call
    cold-starts the worker; second call reuses it). When unset, the benchmark
    only reported a single duration. See ``_render_benchmark_body`` for
    how these are surfaced in the per-tool report.
    """

    tool_key: str
    toolkit: str
    test_nodeid: str
    status: str  # "passed", "failed", "skipped"
    duration_seconds: float
    error_message: str | None
    backend_url: str | None
    parametrize_summary: dict[str, str] | None  # callspec.params for parametrized tests
    timestamp: str  # ISO-8601 UTC
    cold_seconds: float | None = None  # First-call duration: model load + execute
    warm_seconds: float | None = None  # Second-call duration: execute only (warm worker)
    backend: str = REFERENCE


def _resolve_toolkit(tool_key: str) -> str:
    """Map a registered tool_key to its toolkit (parent directory) name.

    Falls back to the part before the first '-' if the registry doesn't know
    the key (e.g. test-only registration).
    """
    spec = ToolRegistry.get(tool_key)
    if spec is not None:
        return spec.source_file.parent.name
    return tool_key.split("-", 1)[0]


def _summarize_callspec(item: pytest.Item) -> dict[str, str] | None:
    """Compact one-line summary of pytest parametrize values, if any.

    Returns ``{"test_name": "trp_heterodimer", "tool_key": "esmfold-prediction", ...}``
    so the report can identify which row inside a parametrized test was run.
    """
    callspec = getattr(item, "callspec", None)
    if callspec is None or not getattr(callspec, "params", None):
        return None
    return {k: repr(v) if not isinstance(v, str) else v for k, v in callspec.params.items()}


@dataclass
class BenchmarkReportCollector:
    """Collects benchmark test results and writes them as markdown.

    Two destinations, chosen by where the run measured. A local run writes one file per tool under
    ``<output_dir>/{toolkit}/{tool_key}.md``, with a section per backend; a run that measured some
    backends replaces their sections and keeps the others, and a skip replaces none. A run routed to a remote device writes one README per
    deployed app, beside the service it describes, so a reader opening a deployment folder sees what
    that deployment costs. Local timings never land in a deployment README: they describe this
    machine, not the deployment.

    A deployment README is merged rather than overwritten. Benchmarking one tool of a multi-tool app
    must not erase its siblings' numbers, which is the normal way of iterating on a single failure.

    The ``results`` mapping is keyed by ``(tool_key, backend)`` and uses last-write-wins
    semantics. Today only one parametrize row per tool carries the benchmark
    marker, so this is unambiguous; if a future change marks two rows with the
    same tool_key, only the last to finish will appear in the report.
    """

    output_dir: Path
    backend_url: str | None = None
    # Set when the run is routed to a remote device. Deployment READMEs are written only then.
    remote_device: str | None = None
    results: dict[tuple[str, str], BenchmarkResult] = field(default_factory=dict)

    def record_result(
        self,
        item: pytest.Item,
        tool_key: str,
        outcome: str,
        duration_seconds: float,
        *,
        backend: str = REFERENCE,
        error_message: str | None = None,
        cold_seconds: float | None = None,
        warm_seconds: float | None = None,
    ) -> None:
        self.results[(tool_key, backend)] = BenchmarkResult(
            tool_key=tool_key,
            toolkit=_resolve_toolkit(tool_key),
            test_nodeid=item.nodeid,
            status=outcome,
            duration_seconds=round(duration_seconds, 2),
            error_message=error_message,
            backend_url=_PINNED_BACKEND_LABEL if tool_key in DEVICE_PINNED_BENCHMARKS else self.backend_url,
            parametrize_summary=_summarize_callspec(item),
            timestamp=datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            cold_seconds=round(cold_seconds, 2) if cold_seconds is not None else None,
            warm_seconds=round(warm_seconds, 2) if warm_seconds is not None else None,
            backend=backend,
        )
        # Live ticker: emit one INFO line per benchmark as it completes so a
        # caller (CLI or CI) sees progress instead of waiting for the markdown
        # reports written at session end. The structured shape mirrors the
        # post-deploy smoke check's per-job log line for easy grep/diff across
        # the two surfaces.
        suffix = f" — {error_message}" if error_message else ""
        logging.getLogger("proto_tools.tests").info(
            "[%s on %s] %s in %.0fs%s", tool_key, backend, outcome.upper(), duration_seconds, suffix
        )
        # Write the report this result belongs to now. A sweep over the fleet runs for hours, and
        # holding every report to the end loses all of them to one interruption.
        target = self._report_path(self.results[(tool_key, backend)])
        if target is not None:
            self._render(target, [r for r in self.results.values() if self._report_path(r) == target])

    def _report_path(self, result: BenchmarkResult) -> Path | None:
        """Return the file reporting ``result``, or ``None`` if nothing reports it.

        A tool with no deployment is dropped on a remote run rather than filed somewhere else: it
        was skipped there, so there is no deployment cost to report for it. Its numbers come from a
        local run, which writes under ``output_dir`` instead.
        """
        if not self.remote_device:
            return self.output_dir / result.toolkit / f"{result.tool_key}.md"
        target_dir = _deployment_dir_for_tool(result.tool_key)
        return None if target_dir is None else target_dir / "README.md"

    def _render(self, target: Path, results: list[BenchmarkResult]) -> None:
        """Merge ``results`` into ``target``, replacing only the sections they measured."""
        target.parent.mkdir(parents=True, exist_ok=True)
        existing = target.read_text() if target.is_file() else ""
        merged = (
            _merge_benchmark_readme(existing, results, target.parent)
            if self.remote_device
            else _merge_tool_benchmarks(existing, results)
        )
        # Rename over the old file so a crash mid-write leaves the previous report, not half of one.
        scratch = target.with_name(f".{target.name}.{os.getpid()}.tmp")
        scratch.write_text(merged)
        scratch.replace(target)

    def _grouped(self) -> dict[Path, list[BenchmarkResult]]:
        """Group every recorded result under the file that reports it."""
        grouped: dict[Path, list[BenchmarkResult]] = {}
        for result in self.results.values():
            target = self._report_path(result)
            if target is not None:
                grouped.setdefault(target, []).append(result)
        return grouped

    def write_reports(self) -> list[Path]:
        """Render the recorded results. Returns the paths written."""
        grouped = self._grouped()
        for target, results in grouped.items():
            self._render(target, results)
        return list(grouped)


# Opens a section in a benchmark README. The heading names what the section measured, so a merge
# can replace one section without disturbing the others.
_TOOL_SECTION_PREFIX = "## `"


def _deployment_dir_for_tool(tool_key: str) -> Path | None:
    """Return the Modal deployment directory serving ``tool_key``, or ``None`` if none does.

    Resolved through the dispatch table and the manifest, so the report lands beside the service
    that owns the tool rather than a directory named after its toolkit. The two differ: the
    ``orfipy`` toolkit is served by ``orf_deployment``.
    """
    from proto_tools.modal.manifest import SERVICE_TO_MODULE
    from proto_tools.modal.tool_map import TOOL_MAP

    entry = TOOL_MAP.get(tool_key)
    if entry is None:
        return None
    module = SERVICE_TO_MODULE.get(entry.service)
    if module is None:
        return None
    import proto_tools

    package_root = Path(proto_tools.__file__).resolve().parent
    # "proto_tools.modal.masked_models.ablang_deployment.ablang_service" -> that directory
    return package_root.joinpath(*module.split(".")[1:-1])


def _split_readme_sections(text: str) -> tuple[str, dict[tuple[str, ...], str]]:
    """Split a benchmark README into its preamble and ``{heading names: section}``.

    A section runs from one ``## `name`` heading to the next, and its key is the backtick-quoted
    names in that heading: ``(backend,)`` in a tool's own report, ``(tool_key, backend)`` in a
    deployment README. Anything before the first heading is preamble and is preserved untouched,
    so hand-written notes at the top of a README survive a benchmark run.
    """
    lines = text.splitlines(keepends=True)
    preamble: list[str] = []
    sections: dict[tuple[str, ...], list[str]] = {}
    current: tuple[str, ...] | None = None
    for line in lines:
        names = tuple(re.findall(r"`([^`]+)`", line)) if line.startswith(_TOOL_SECTION_PREFIX) else ()
        if names:
            current = names
            sections[current] = [line]
        elif current is None:
            preamble.append(line)
        else:
            sections[current].append(line)
    return "".join(preamble), {k: "".join(v) for k, v in sections.items()}


def _toolkit_readme_links(tool_keys: Iterable[str], deployment_dir: Path) -> list[str]:
    """Return markdown links from a deployment folder to the toolkit READMEs it serves.

    The report says what a deployment costs, the toolkit README says what the tool does, and they
    live in different halves of the tree. Relative, so the link resolves on GitHub and locally.
    """
    seen: dict[str, str] = {}
    for tool_key in tool_keys:
        try:
            spec = ToolRegistry.get(tool_key)
        except Exception:  # a report for a tool that no longer exists should not break the write
            continue
        readme = spec.source_file.parent / "README.md"
        if not readme.is_file():
            continue
        toolkit = spec.source_file.parent.name
        seen[toolkit] = os.path.relpath(readme, deployment_dir)
    return [f"[`{toolkit}` toolkit]({path})" for toolkit, path in sorted(seen.items())]


def _merge_benchmark_readme(existing: str, results: list[BenchmarkResult], deployment_dir: Path) -> str:
    """Merge fresh results into a deployment README, leaving untouched tools and backends alone.

    Sections are replaced by ``(tool key, backend)``, so re-running one tool of a multi-tool app
    keeps its siblings' numbers and re-running one backend keeps the others', and ordered by that
    key so the file does not churn. A section from before deployments served more than one backend
    is read as that tool's ``reference`` section and its heading rewritten, rather than left to
    sit beside the new one. The header is regenerated rather than preserved, so the toolkit links
    track the tools present.
    """
    _, found = _split_readme_sections(existing)
    sections = {
        (key if len(key) > 1 else (key[0], REFERENCE)): (
            body if len(key) > 1 else body.replace(f"## `{key[0]}`", f"## `{key[0]}` (`{REFERENCE}`)", 1)
        )
        for key, body in found.items()
    }
    for result in results:
        sections[result.tool_key, result.backend] = _render_benchmark_section(result)

    links = _toolkit_readme_links((key[0] for key in sections), deployment_dir)
    header = ["# Benchmarks", ""]
    if links:
        header += ["Deployment tests for " + " · ".join(links), ""]
    header += ["Generated by `pytest --benchmark --use-modal`.", ""]
    return "\n".join(header) + "\n" + "".join(sections[key] for key in sorted(sections))


def _render_benchmark_section(result: BenchmarkResult) -> str:
    """Render one tool's result as a README section, headed by its tool key and backend."""
    body = _render_benchmark_markdown(result)
    # Demote the standalone renderer's headings one level so its H2s do not read as sibling tools.
    body = body.replace(f"# `{result.tool_key}`", f"## `{result.tool_key}` (`{result.backend}`)", 1)
    body = body.replace("\n## Parametrize values", "\n### Parametrize values")
    body = body.replace("\n## Error", "\n### Error")
    return body.rstrip() + "\n\n"


def _merge_tool_benchmarks(existing: str, results: list[BenchmarkResult]) -> str:
    """Merge fresh results into a tool's local report, one ``## `backend``` section per backend.

    Sections are replaced by backend, so a run narrowed with ``--backend`` keeps the other
    backends' numbers, and ordered as the backends are registered so the file does not churn. A
    skip measured nothing, so it fills only a backend with no section yet: a machine that cannot
    run a backend never erases another machine's numbers for it.
    """
    from proto_tools.backends import backend_names

    _, found = _split_readme_sections(existing)
    sections = {key[0]: body for key, body in found.items()}
    for result in results:
        if result.status == "skipped" and result.backend in sections:
            continue
        sections[result.backend] = "\n".join(
            [f"## `{result.backend}`", "", *_render_benchmark_body(result, "###"), "", ""]
        )
    order = {name: rank for rank, name in enumerate(backend_names())}
    header = [f"# `{results[0].tool_key}`", "", "One section per backend, from `pytest --benchmark-report`.", ""]
    ranked = sorted(sections, key=lambda name: (order.get(name, len(order)), name))
    return "\n".join(header) + "\n" + "".join(sections[name] for name in ranked)


def _render_benchmark_body(result: BenchmarkResult, heading: str) -> list[str]:
    """Render a result's badge, table, parameters and error, with subsections at ``heading`` level."""
    if result.status == "passed":
        status_emoji, color = "✅", "brightgreen"
    elif result.status == "failed":
        status_emoji, color = "❌", "red"
    else:
        status_emoji, color = "⏭️", "lightgrey"

    endpoint = result.backend_url or "local (default device)"

    lines: list[str] = [
        f"![status](https://img.shields.io/badge/status-{result.status}-{color})",
        "",
        "| | |",
        "|---|---|",
        f"| **Toolkit** | `{result.toolkit}` |",
        f"| **Endpoint** | `{endpoint}` |",
        f"| **Test** | `{result.test_nodeid}` |",
        f"| **Duration** | {result.duration_seconds:.2f}s |",
    ]
    if result.cold_seconds is not None:
        lines.append(f"| **First execution** (load + execute) | {result.cold_seconds:.2f}s |")
    if result.warm_seconds is not None:
        lines.append(f"| **Second execution** (warm worker, execute only) | {result.warm_seconds:.2f}s |")
    lines += [
        f"| **Status** | {status_emoji} {result.status} |",
        f"| **Run at** | {result.timestamp} |",
        "",
        f"{heading} Parametrize values",
        "",
    ]
    if result.parametrize_summary:
        lines += ["| Parameter | Value |", "|---|---|"]
        lines += [f"| `{k}` | `{v}` |" for k, v in result.parametrize_summary.items()]
    else:
        lines.append("_(test is not parametrized)_")

    if result.error_message:
        lines += ["", f"{heading} Error", "", "```", result.error_message, "```"]
    return lines


def _render_benchmark_markdown(result: BenchmarkResult) -> str:
    """Render a BenchmarkResult as a standalone markdown report, as a deployment README section uses."""
    lines = [f"# `{result.tool_key}`", "", *_render_benchmark_body(result, "##")]
    lines += ["", "---", f"*Generated by `pytest --benchmark-report` at {result.timestamp}.*", ""]
    return "\n".join(lines)


# Global collector (set in pytest_configure if --benchmark-report is used)
_benchmark_report_collector: BenchmarkReportCollector | None = None


# ============================================================================
# Pytest Hooks
# ============================================================================
def pytest_addoption(parser):
    """Add custom command line options to pytest."""
    parser.addoption(
        "--cpu-only",
        action="store_true",
        default=False,
        help="SKIP GPU tests (uses_gpu). Everything else still runs.",
    )
    parser.addoption(
        "--gpu-only",
        action="store_true",
        default=False,
        help="SKIP CPU-only tests (uses_cpu without uses_gpu). Everything else still runs.",
    )
    parser.addoption(
        "--multi-gpu",
        action="store_true",
        default=False,
        help="ONLY tests that need two or more GPUs (uses_gpu(n), n >= 2), including slow ones",
    )
    parser.addoption(
        "--random-order",
        action="store_true",
        default=False,
        help="Shuffle test order (pytest-randomly's reordering, which this suite disables by default)",
    )
    parser.addoption(
        "--gpu-phase",
        choices=("serial", "parallel"),
        default=None,
        help="Run only one phase of a multi-GPU session (tests/_gpu_shards.py): 'serial' is the tests "
        "that need more than one GPU or lease GPUs themselves, 'parallel' everything else",
    )
    parser.addoption(
        "--shard",
        default=None,
        metavar="K/N",
        help="With --gpu-phase parallel, run only shard K of N; a shard holds whole toolkits",
    )
    parser.addoption(
        "--shard-weights",
        default=None,
        metavar="PATH",
        help="JSON of per-test seconds (python -m tests._gpu_shards weights <junit.xml> <out.json>) to balance shards",
    )
    parser.addoption(
        "--no-toolkit-order",
        action="store_true",
        default=False,
        help="Keep collection order instead of running each toolkit's tests together (tests/_warm_workers.py)",
    )
    parser.addoption(
        "--with-slow",
        action="store_true",
        default=False,
        help="ALSO run slow tests (marked slow), which are skipped by default. GPU tests are not "
        "gated by default, so this does not affect them. Does not enable network or extensive "
        "tests; pass --with-network and --with-ext for those.",
    )
    parser.addoption(
        "--only-slow",
        action="store_true",
        default=False,
        help="ONLY slow tests (marked slow); everything not slow-marked is skipped",
    )
    parser.addoption(
        "--skip-ci",
        action="store_true",
        default=False,
        help="SKIP tests marked skip_ci (mimics CI environment behavior)",
    )
    parser.addoption(
        "--with-network",
        action="store_true",
        default=False,
        help="ALSO run tests that call live external services (marked network), which are skipped "
        "by default. This does not narrow the run: everything else still runs too. For ONLY the "
        "network tests, add -m network. Not enabled by --with-slow or --with-ext.",
    )
    parser.addoption(
        "--no-envs",
        action="store_true",
        default=False,
        help="SKIP tests that build or run a tool env (marked uses_env, which every uses_gpu test is too).",
    )
    parser.addoption(
        "--try-unverified-platforms",
        action="store_true",
        default=False,
        help="Build tool envs on platforms their platforms.yaml does not list, with a warning, instead of "
        "skipping their uses_env tests (PROTO_STRICT_PLATFORMS stays unset). Implied by --env-report.",
    )
    parser.addoption(
        "--with-extensive",
        "--with-ext",
        action="store_true",
        default=False,
        dest="extensive",
        help="ALSO run extensive combinatorial tests (marked extensive), e.g. every tool x device "
        "transition. Implies --with-slow.",
    )
    parser.addoption(
        "--benchmark",
        action="store_true",
        default=False,
        help="ONLY @pytest.mark.benchmark tests. Selecting benchmark mode deselects "
        "everything that isn't benchmark-marked (similar to --env-report). The 'slow' gate is "
        "bypassed for benchmarks (no need to also pass --with-slow); hardware gates (uses_gpu, GPU "
        "count) are bypassed only when --use-modal is set. Each benchmark runs on every backend its "
        "tool implements; narrow with --backend, --tool and --toolkit. Without this flag (or "
        "--benchmark-report / --benchmark-app, which imply --benchmark), "
        "benchmark-marked tests are skipped: they do NOT run under --with-slow or --only-slow.",
    )
    parser.addoption(
        "--backend",
        default=None,
        metavar="NAME",
        help="Run only the tests that run a tool env (uses_env, uses_gpu) of a tool implementing "
        "backend NAME, and those marked pins_backend(NAME), each on NAME: a refusal raises instead "
        "of resolving another backend. 'all' runs each unmarked one on every backend its tools "
        "implement. Narrows --env-report to NAME. See tests/_selection.py.",
    )
    parser.addoption(
        "--tool",
        action="append",
        metavar="KEY",
        help="Run only the tests of tool KEY (a registry key, such as boltz2-prediction). Repeatable; "
        "combines with --toolkit and --backend. See tests/_selection.py.",
    )
    parser.addoption(
        "--toolkit",
        action="append",
        metavar="NAME",
        help="Run only the tests of toolkit NAME's tools, and the tests that belong to NAME but to no "
        "one tool (an env check, say). Repeatable; combines with --tool and --backend.",
    )
    parser.addoption(
        "--use-modal",
        action="store_true",
        default=False,
        help="Route every tool run through device='modal', against the apps deployed in your own "
        "Modal workspace. Requires Modal credentials; the environment comes from MODAL_ENVIRONMENT, "
        "else 'proto-env'. Benchmarks for tools with no deployment are skipped, not failed.",
    )
    parser.addoption(
        "--benchmark-report",
        default=None,
        help="Write per-tool benchmark markdown reports under the given directory "
        "(layout: <dir>/{toolkit}/{tool_key}.md, a section per backend). Implies --benchmark.",
    )
    parser.addoption(
        "--benchmark-app",
        default=None,
        metavar="APP",
        help="Narrow --benchmark selection to the tools one Modal app serves (e.g. "
        "--benchmark-app=in-process runs every tool in proto-tools-in-process). Implies --benchmark.",
    )
    parser.addoption(
        "--no-log-console",
        action="store_true",
        default=False,
        help="Disable console logging during tests",
    )
    parser.addoption(
        "--env-report",
        nargs="?",
        const=True,
        default=False,
        help=(
            "ONLY the environment report tests. DELETES built tool environments and rebuilds them "
            "from scratch, then writes a platform compatibility report with one row per backend that "
            "has its own environment. "
            "Without -k this removes ALL of tool_envs/; combine with -k to delete only the selected "
            "tools' and backends' envs (results merge into the existing report). Prompts for "
            "confirmation unless -y is passed. Optionally specify output path: "
            "--env-report=path/to/report.md"
        ),
    )
    # pytest reserves lowercase short options for itself ("lowercase shortoptions
    # reserved"), so the conventional -y is unavailable here.
    parser.addoption(
        "-Y",
        "--yes",
        action="store_true",
        default=False,
        help="Skip the --env-report confirmation prompt (for CI and unattended runs)",
    )


def pytest_configure(config):
    """Configure pytest with custom markers and options."""
    global _env_report_collector  # noqa: PLW0603 -- test infrastructure
    global _benchmark_report_collector  # noqa: PLW0603 -- test infrastructure

    if hasattr(config.option, "randomly_reorganize"):
        config.option.randomly_reorganize = bool(config.getoption("--random-order"))

    from tests import _gpu_refusals, _metric_ranges, _selection, _warm_workers

    if not config.pluginmanager.has_plugin(_warm_workers.PLUGIN_NAME):
        config.pluginmanager.register(_warm_workers.WarmWorkersPlugin(config), _warm_workers.PLUGIN_NAME)
    if not config.pluginmanager.has_plugin(_gpu_refusals.PLUGIN_NAME):
        config.pluginmanager.register(_gpu_refusals, _gpu_refusals.PLUGIN_NAME)
    if not config.pluginmanager.has_plugin(_metric_ranges.PLUGIN_NAME):
        config.pluginmanager.register(_metric_ranges, _metric_ranges.PLUGIN_NAME)
    if not config.pluginmanager.has_plugin("pytester"):
        config.pluginmanager.import_plugin("pytester")
    config.addinivalue_line(
        "markers",
        "worker_config(**fields): the reload_on_change values a test runs with, for run ordering "
        "when they cannot be inferred",
    )

    config.addinivalue_line("markers", "uses_gpu: mark test as requiring GPU")
    config.addinivalue_line(
        "markers",
        "fake_gpus(cuda, *, mps, nvidia_smi, cuda_visible_devices, exclusive): run on a fake machine with this many "
        "NVIDIA GPUs and mps Apple GPUs (tests/_gpu_mocks.install_fake_gpus); unlike uses_gpu, it needs no GPU",
    )
    config.addinivalue_line(
        "markers",
        "uses_env: test builds or runs a tool env; runs by default, skipped with --no-envs. "
        "Applied automatically to uses_gpu tests",
    )
    config.addinivalue_line(
        "markers",
        "uses_cpu: mark test as CPU-only. Optional arg: @pytest.mark.uses_cpu(n) skips unless n CPUs are visible",
    )
    config.addinivalue_line(
        "markers",
        "include_in_env_report: Include test in --env-report. "
        "Requires kwargs: tool='tool-key', category='category_name'; optional backend='name' (default reference). "
        "Applied automatically by test_env_report.py parametrize",
    )
    config.addinivalue_line(
        "markers",
        "pins_backend(*names): The backends this test pins in its calls (config.backend, ToolInstance, "
        "run_in_env); selection under --backend reads it, and a guard enforces it (tests/_selection.py)",
    )
    config.addinivalue_line(
        "markers",
        "tests_tool(*keys): The tools this test tests, where they cannot be inferred; "
        "--tool, --toolkit and --backend select by them (tests/_selection.py)",
    )

    # Set environment variable to indicate we're in pytest
    # This prevents setup_logging() from creating timestamped files during test imports
    os.environ["PYTEST_RUNNING"] = "1"

    # An env on a platform its platforms.yaml does not list raises before building, so its tests skip
    from proto_tools.utils.platforms import STRICT_PLATFORMS_ENV_VAR

    if config.getoption("--try-unverified-platforms") or config.getoption("--env-report"):
        os.environ.pop(STRICT_PLATFORMS_ENV_VAR, None)
    else:
        os.environ[STRICT_PLATFORMS_ENV_VAR] = "1"

    # Hide every accelerator when --skip-ci is specified to simulate CI environment
    if config.getoption("--skip-ci"):
        from proto_tools.utils.device import ACCELERATOR_KINDS, HIDDEN_ACCELERATORS_ENV_VAR

        os.environ["CUDA_VISIBLE_DEVICES"] = ""
        os.environ[HIDDEN_ACCELERATORS_ENV_VAR] = ",".join(ACCELERATOR_KINDS)

    # --backend NAME holds for the whole session, fixtures of any scope included; "all" is set per test.
    # Not for --env-report, whose tests pass their backend and whose report records this environment.
    backend = _selection.requested_backend(config)
    if not config.getoption("--env-report") and backend not in (None, _selection.ALL):
        os.environ[BACKEND_ENV_VAR] = backend
        os.environ[BACKEND_STRICT_ENV_VAR] = "1"

    # Handle --env-report
    env_report_opt = config.getoption("--env-report")
    if env_report_opt:
        # Parse output path if provided
        output_path = None
        if isinstance(env_report_opt, str):
            output_path = Path(env_report_opt)

        # Initialize collector
        _env_report_collector = EnvReportCollector(output_path=output_path)

        # Capture parent process environment before any tools run
        capture_parent_env()

    # Handle --benchmark-report (implies --benchmark via pytest_collection_modifyitems below)
    benchmark_report_opt = config.getoption("--benchmark-report")
    if benchmark_report_opt:
        use_modal = config.getoption("--use-modal")

        # Name the backend the numbers came from, or the report claims "local (default device)".
        if use_modal:
            from proto_tools.modal.app import resolve_environment

            backend_url = f"modal environment {resolve_environment(None)!r}"
        else:
            backend_url = None

        _benchmark_report_collector = BenchmarkReportCollector(
            output_dir=Path(benchmark_report_opt),
            backend_url=backend_url,
            remote_device="modal" if use_modal else None,
        )


def pytest_runtest_logstart(nodeid, location):
    """Log when a test starts (DEBUG level, file only)."""
    logger = logging.getLogger("proto_tools.tests")
    logger.debug(f"TEST START: {nodeid}")

    # Record start time for env report
    if _env_report_collector is not None:
        _env_report_collector.record_start(nodeid)


def pytest_runtest_logreport(report):
    """Log test results (DEBUG level to avoid console output)."""
    logger = logging.getLogger("proto_tools.tests")

    # Only log on the call phase (not setup/teardown)
    if report.when == "call":
        if report.passed:
            logger.debug(f"TEST PASSED: {report.nodeid}")
        elif report.failed:
            logger.error(f"TEST FAILED: {report.nodeid}")
            if report.longrepr:
                # Use DEBUG level to keep it file-only, but prefix with ERROR for visibility in logs
                logger.debug(f"Error Traceback:\n{report.longreprtext}")


# The GPU detection a fake replaces, as (module, attribute); compared by identity after each test
_GPU_DETECTION = [
    *(
        ("proto_tools.utils.device", name)
        for name in (
            "_cuda_inventory",
            "_libcuda_inventory",
            "_LIBCUDA_INVENTORY",
            "_WARNED_CUDA_VISIBLE",
            "_run_nvidia_smi_query",
            "nvidia_smi_present",
            "is_exclusive_process_mode",
            "visible_gpus",
            "cuda_physical_indices",
            "_mps_inventory",
            "_run_text",
            "_PROBES",
        )
    ),
    ("proto_tools.utils.device_manager", "visible_gpus"),
    ("proto_tools.utils.system_info", "get_gpu_info"),
    ("proto_tools.utils.system_info", "_NVIDIA_DRIVER_VERSION_FILES"),
]
_HOST_GPU_DETECTION: dict[Any, Any] = {}  # filled at session start, after pytest_configure's --skip-ci

# The environment variables that decide which accelerators are visible; compared by value after each test
_GPU_VISIBILITY_ENV = ("CUDA_VISIBLE_DEVICES", "PROTO_HIDDEN_ACCELERATORS")


def pytest_sessionstart(session):
    """Record the host's GPU detection and visibility variables, which every test must leave as found."""
    for name in _GPU_VISIBILITY_ENV:
        _HOST_GPU_DETECTION[name] = os.environ.get(name)
    for module, name in _GPU_DETECTION:
        _HOST_GPU_DETECTION[module, name] = getattr(importlib.import_module(module), name)


def _restore_host_gpu_detection() -> list[str]:
    """Put the host's GPU detection and visibility variables back, returning what had been left changed."""
    changed = []
    for module, name in _GPU_DETECTION:
        original = _HOST_GPU_DETECTION[module, name]
        if getattr(importlib.import_module(module), name) is not original:
            changed.append(f"{module}.{name}")
            setattr(importlib.import_module(module), name, original)
    for name in _GPU_VISIBILITY_ENV:
        host, left = _HOST_GPU_DETECTION[name], os.environ.get(name)
        if left != host:
            changed.append(f"{name}={left!r} (host: {host!r})")
            if host is None:
                os.environ.pop(name, None)
            else:
                os.environ[name] = host
    return changed


@pytest.hookimpl(wrapper=True)
def pytest_runtest_teardown(item, nextitem):
    """Fail a test that leaves the host's GPU detection or visibility variables changed, after restoring them.

    Runs after every fixture has torn down, so it sees what the next test would inherit.
    """
    try:
        result = yield
    finally:
        changed = _restore_host_gpu_detection()
    if changed:
        raise AssertionError(
            f"{item.nodeid} left GPU detection changed: {', '.join(changed)}. Fake GPUs with "
            "@fake_gpus(N) or install_fake_gpus(monkeypatch, ...) from tests/_gpu_mocks.py"
        )
    return result


@pytest.hookimpl(hookwrapper=True)
def pytest_runtest_makereport(item, call):
    """Hook to capture test results for env report."""
    outcome = yield
    report = outcome.get_result()

    # Convert MissingAssetError into a skip outcome. Tools whose external assets aren't provisioned
    # on this machine emit ASSET_NOT_AVAILABLE via standalone_helpers.sh, which ToolInstance
    # surfaces as MissingAssetError; treating it as a skip keeps test output clean.
    if call.excinfo is not None and call.excinfo.errisinstance(MissingAssetError):
        exc = call.excinfo.value
        report.outcome = "skipped"
        location_path = str(item.location[0]) if item.location else str(item.fspath)
        location_line = item.location[1] if item.location and len(item.location) > 1 else 0
        report.longrepr = (
            location_path,
            location_line or 0,
            f"asset not provisioned: {exc.toolkit}:{exc.asset_kind} "
            f"(provision the asset and re-run, or set PROTO_{exc.toolkit.upper()}_WEIGHTS_DIR)",
        )

    # Only record final outcome (call phase for pass/fail, setup/teardown for errors)
    if _env_report_collector is not None:
        # Only record tests marked with include_in_env_report
        if "include_in_env_report" not in item.keywords:
            return

        # Extract tool name and category from marker if provided
        tool_key = None
        category = None
        backend = REFERENCE
        marker = item.get_closest_marker("include_in_env_report")
        if marker:
            tool_key = marker.kwargs.get("tool")
            category = marker.kwargs.get("category")
            backend = marker.kwargs.get("backend", backend)

        # Determine outcome
        if report.when == "call":
            if report.passed:
                status = "passed"
                error_msg = None
            elif report.failed:
                status = "failed"
                error_msg = str(report.longrepr) if report.longrepr else None
            elif report.skipped:
                status = "skipped"
                error_msg = skip_reason(report.longrepr)
            else:
                return

            # Check for GPU marker
            has_gpu = "uses_gpu" in item.keywords

            _env_report_collector.record_result(
                item.nodeid,
                status,
                has_gpu_marker=has_gpu,
                error_message=error_msg,
                tool_key=tool_key,
                category=category,
                backend=backend,
            )
        elif report.when == "setup" and report.failed:
            # Setup failure
            _env_report_collector.record_result(
                item.nodeid,
                "failed",
                has_gpu_marker="uses_gpu" in item.keywords,
                error_message=f"Setup failed: {report.longrepr}",
                tool_key=tool_key,
                category=category,
                backend=backend,
            )
        elif report.when == "setup" and report.skipped:
            # Skipped via marker (e.g., insufficient GPUs)
            _env_report_collector.record_result(
                item.nodeid,
                "skipped",
                has_gpu_marker="uses_gpu" in item.keywords,
                error_message=skip_reason(report.longrepr),
                tool_key=tool_key,
                category=category,
                backend=backend,
            )

    # Benchmark report: capture per-tool outcome.
    # On the call phase: record pass/fail/skip with the call duration.
    # On setup-phase failures or skips (e.g. missing weights, insufficient GPUs):
    # record so the report shows "this tool was selected but didn't run", instead of
    # silently leaving the file out.
    if _benchmark_report_collector is not None and "benchmark" in item.keywords:
        marker = item.get_closest_marker("benchmark")
        if marker and marker.args:
            from tests import _selection

            tool_key = marker.args[0]
            backend = _selection.warm_backend(item) or REFERENCE
            longrepr = skip_reason(report.longrepr) if report.skipped else str(report.longrepr or "") or None
            # Tests that run their workload twice (cold + warm) record split
            # timings via request.node.user_properties. Pull them out here.
            user_props = dict(getattr(report, "user_properties", []) or [])
            cold = user_props.get("cold_seconds")
            warm = user_props.get("warm_seconds")
            if report.when == "call":
                if report.passed:
                    status, err = "passed", None
                elif report.skipped:
                    status, err = "skipped", longrepr
                else:
                    status, err = "failed", longrepr
                _benchmark_report_collector.record_result(
                    item,
                    tool_key,
                    status,
                    call.duration,
                    backend=backend,
                    error_message=err,
                    cold_seconds=cold,
                    warm_seconds=warm,
                )
            elif report.when == "setup" and (report.failed or report.skipped):
                status = "skipped" if report.skipped else "failed"
                _benchmark_report_collector.record_result(
                    item, tool_key, status, call.duration, backend=backend, error_message=longrepr
                )


def pytest_sessionfinish(session, exitstatus):
    """Log test session summary at the end and write env report if requested."""
    logger = logging.getLogger("proto_tools.tests")

    # Get test statistics from the session
    test_reports = session.items
    num_collected = len(test_reports)

    # Count passed and failed tests from the terminal reporter
    if hasattr(session.config, "pluginmanager"):
        terminalreporter = session.config.pluginmanager.get_plugin("terminalreporter")
        if terminalreporter:
            stats = terminalreporter.stats

            passed = len(stats.get("passed", []))
            failed = len(stats.get("failed", []))
            skipped = len(stats.get("skipped", []))
            errors = len(stats.get("error", []))

            # Build summary message
            summary_lines = [
                "\n" + "=" * 80,
                "TEST SESSION SUMMARY",
                "=" * 80,
                f"Tests collected: {num_collected}",
                f"Tests passed:    {passed}",
                f"Tests failed:    {failed}",
                f"Tests skipped:   {skipped}",
                f"Tests errors:    {errors}",
            ]

            # Add list of failed tests if any
            if failed > 0:
                summary_lines.append("\nFailed tests:")
                failed_reports = stats.get("failed", [])
                summary_lines.extend(f"  - {report.nodeid}" for report in failed_reports)

            # Add list of error tests if any
            if errors > 0:
                summary_lines.append("\nTests with errors:")
                error_reports = stats.get("error", [])
                summary_lines.extend(f"  - {report.nodeid}" for report in error_reports)

            summary_lines.append("=" * 80)

            # Log the summary at INFO level so it appears in both console and file
            summary_message = "\n".join(summary_lines)
            logger.info(summary_message)

    # Write env report if collector is active
    if _env_report_collector is not None:
        report_path = _env_report_collector.finalize_and_write()
        if report_path:
            logger.info(f"\n--env-report: Compatibility report written to {report_path}")
            print(f"\n[env-report] Report written to: {report_path}")

    # Write benchmark reports if collector is active
    if _benchmark_report_collector is not None:
        for path in _benchmark_report_collector.write_reports():
            logger.info(f"--benchmark-report: wrote {path}")
            print(f"[benchmark-report] {path}")


def _report_backend(item: pytest.Item) -> str:
    """Return the backend an env-report test pins, from its ``include_in_env_report`` marker."""
    marker = item.get_closest_marker("include_in_env_report")
    return marker.kwargs.get("backend", REFERENCE) if marker is not None else REFERENCE


def _deselect(config: pytest.Config, items: list[pytest.Item], keep: Callable[[pytest.Item], bool]) -> None:
    """Keep only the ``items`` that ``keep`` accepts, reporting the rest as deselected."""
    dropped = [item for item in items if not keep(item)]
    if dropped:
        items[:] = [item for item in items if keep(item)]
        config.hook.pytest_deselected(items=dropped)


def _benchmark_filter(config: pytest.Config) -> Callable[[pytest.Item], bool]:
    """Return whether to keep a test in benchmark mode: benchmarks only, of ``--benchmark-app``'s tools if given."""
    app = config.getoption("--benchmark-app")
    if not app:
        return lambda item: "benchmark" in item.keywords
    from proto_tools.modal.manifest import app_name_for_slug
    from proto_tools.modal.tool_map import TOOL_MAP

    try:
        app_name = app_name_for_slug(app)
    except KeyError as exc:
        raise pytest.UsageError(f"--benchmark-app: {exc.args[0]}") from None
    served = {key for key, entry in TOOL_MAP.items() if entry.app == app_name}

    def keep(item: pytest.Item) -> bool:
        marker = item.get_closest_marker("benchmark")
        return marker is not None and bool(marker.args) and marker.args[0] in served

    return keep


def _required_gpus(item: pytest.Item) -> int:
    """GPUs a test needs: the largest ``uses_gpu(n)`` count (1 for bare ``uses_gpu``, 0 if unmarked)."""
    return max((marker.args[0] if marker.args else 1 for marker in item.iter_markers("uses_gpu")), default=0)


@functools.cache
def _declared_credentials() -> frozenset[str]:
    """Environment variables that a ``ConfigField(credential=...)`` somewhere falls back to."""
    from proto_tools.tools.tool_registry import ToolRegistry

    declared = set()
    for spec in ToolRegistry.list_all():
        model = spec.config_model
        for name in model.credential_fields() if hasattr(model, "credential_fields") else ():
            extra = model.model_fields[name].json_schema_extra
            if isinstance(extra, dict) and extra.get("credential"):
                declared.add(extra["credential"])
    return frozenset(declared)


def _skip_without_credentials(items) -> None:
    """Skip ``requires_credential(...)`` tests, at collection, unless every named credential is set.

    The names must be credentials some tool config declares, so a typo fails the run rather than
    quietly skipping the test forever. A blank value counts as unset, as it does for the config.
    """
    for item in items:
        marker = item.get_closest_marker("requires_credential")
        if marker is None:
            continue
        unknown = [name for name in marker.args if name not in _declared_credentials()]
        if not marker.args or unknown:
            raise pytest.UsageError(
                f"{item.nodeid}: requires_credential({', '.join(map(repr, marker.args))}) must name credentials "
                f"declared by a ConfigField(credential=...); unknown: {unknown or 'none given'}. "
                f"Known: {', '.join(sorted(_declared_credentials()))}"
            )
        missing = [name for name in marker.args if not os.environ.get(name, "").strip()]
        if missing:
            item.add_marker(pytest.mark.skip(reason=f"needs credential {' and '.join(missing)} set in the environment"))


def pytest_collection_modifyitems(config, items):
    """Modify test collection based on command line options and auto-mark tests."""
    # Before any early return or gate: a bad kind= is a mistake in the suite, not a property of
    # this machine, so it is reported in every run rather than only where GPU tests can execute.
    _validate_uses_gpu_kinds(items)
    _skip_without_credentials(items)
    # --env-report: keep only env-report smoke tests, deselect everything else
    if config.getoption("--env-report"):
        skip_ci_mark = pytest.mark.skip(reason="--env-report: skip_ci honored under GitHub Actions / --skip-ci")
        in_ci = os.getenv("GITHUB_ACTIONS") == "true" or config.getoption("--skip-ci")

        selected = []
        deselected = []
        for item in items:
            if "include_in_env_report" not in item.keywords:
                deselected.append(item)
            elif in_ci and "skip_ci" in item.keywords:
                # Honor skip_ci in env-report mode too — same intent as the
                # normal-mode handler below, just reachable from this early-return path.
                item.add_marker(skip_ci_mark)
                selected.append(item)
            else:
                # Skip GPU tests this machine cannot run, but still include them in the report
                if "uses_gpu" in item.keywords and (shortfall := _gpu_shortfall(item)):
                    item.add_marker(pytest.mark.skip(reason=f"--env-report: {shortfall}"))
                selected.append(item)
        items[:] = selected
        if deselected:
            config.hook.pytest_deselected(items=deselected)
        from tests import _selection

        if config.getoption("--tool") or config.getoption("--toolkit"):
            raise pytest.UsageError("--tool and --toolkit do not apply to --env-report; narrow it with -k")
        backend = _selection.requested_backend(config)
        if backend not in (None, _selection.ALL):
            _deselect(config, items, lambda item: _report_backend(item) == backend)

        # Detect -k / --backend here (pytest applies -k after this hook); _env_report_clean_envs
        # populates selected_tools once collection finishes.
        if _env_report_collector is not None:
            k_expr = config.getoption("-k", default=None)
            _env_report_collector.is_filtered = bool(k_expr) or backend not in (None, _selection.ALL)
        return

    # Normal mode: deselect env-report-only tests entirely
    selected = []
    deselected = []
    for item in items:
        if "include_in_env_report" in item.keywords:
            deselected.append(item)
        else:
            selected.append(item)
    if deselected:
        items[:] = selected
        config.hook.pytest_deselected(items=deselected)

    # --multi-gpu: keep only tests that need two or more GPUs. uses_gpu(n) is the source of truth;
    # pytest's -m cannot select on a marker's positional argument.
    multi_gpu = config.getoption("--multi-gpu")
    if multi_gpu:
        single = [item for item in items if _required_gpus(item) < 2]
        if single:
            items[:] = [item for item in items if _required_gpus(item) >= 2]
            config.hook.pytest_deselected(items=single)

    # Auto-mark CPU tests — skip if already tagged (uses_gpu or explicit uses_cpu(n))
    # so we don't stack a zero-arg duplicate on top of an explicit count.
    # A GPU test always runs a tool env, so it is marked uses_env too.
    for item in items:
        markers = list(item.iter_markers())
        if not any(m.name == "uses_gpu" for m in markers) and not any(m.name == "uses_cpu" for m in markers):
            item.add_marker(pytest.mark.uses_cpu)
        if any(m.name == "uses_gpu" for m in markers) and not any(m.name == "uses_env" for m in markers):
            item.add_marker(pytest.mark.uses_env)

    from tests import _selection

    # Benchmark tests are off by default; opt in via --benchmark (or --benchmark-report / --benchmark-app).
    # Benchmark mode is exclusive: non-benchmark tests are deselected before selection copies any.
    if _selection.benchmark_mode(config):
        _deselect(config, items, _benchmark_filter(config))
    else:
        skip_benchmark = pytest.mark.skip(reason="benchmark test (use --benchmark to run)")
        for item in items:
            if "benchmark" in item.keywords:
                item.add_marker(skip_benchmark)

    # --tool, --toolkit and --backend: keep, copy and record how each tool-env test runs its backend
    _selection.select(config, items)

    # Skip tests marked with skip_ci when running in GitHub Actions or --skip-ci is specified
    if os.getenv("GITHUB_ACTIONS") == "true" or config.getoption("--skip-ci"):
        skip_ci = pytest.mark.skip(reason="Skipped in CI environment (GitHub Actions or --skip-ci)")
        for item in items:
            if "skip_ci" in item.keywords:
                item.add_marker(skip_ci)

    # --cpu-only / --gpu-only are selection filters only; GPU readiness is checked via
    # _gpu_shortfall below (bypassed for remote devices, where GPUs live on the server).
    use_remote = config.getoption("--use-modal")

    # Under --use-modal a benchmark can only run where a deployment exists, and TOOL_MAP is that
    # set. A tool with no deployment has nothing to measure, so skip rather than fail.
    if config.getoption("--use-modal"):
        from proto_tools.modal.tool_map import TOOL_MAP

        for item in items:
            marker = item.get_closest_marker("benchmark")
            if marker and marker.args and marker.args[0] not in TOOL_MAP:
                item.add_marker(
                    pytest.mark.skip(reason=f"{marker.args[0]} has no Modal deployment; nothing to benchmark remotely")
                )

    # Skip GPU tests when --cpu-only is specified
    if config.getoption("--cpu-only"):
        skip_gpu = pytest.mark.skip(reason="--cpu-only specified")
        for item in items:
            if "uses_gpu" in item.keywords and not use_remote:
                item.add_marker(skip_gpu)

    # Skip CPU tests when --gpu-only is specified
    elif config.getoption("--gpu-only"):
        skip_cpu = pytest.mark.skip(reason="--gpu-only specified")
        for item in items:
            if "uses_cpu" in item.keywords and "uses_gpu" not in item.keywords:
                item.add_marker(skip_cpu)

    # Handle slow test filtering
    # Multi-GPU tests are mostly slow; --multi-gpu runs them all rather than selecting and then skipping them.
    run_all = config.getoption("--with-slow") or multi_gpu
    run_slow_only = config.getoption("--only-slow")
    benchmark_mode = _selection.benchmark_mode(config)

    if run_slow_only:
        # When --only-slow is specified, skip tests NOT marked as slow
        skip_non_slow = pytest.mark.skip(reason="--only-slow specified, skipping non-slow tests")
        for item in items:
            if "slow" not in item.keywords:
                item.add_marker(skip_non_slow)
    elif not run_all and not config.getoption("extensive"):
        # Skip slow tests by default. --benchmark exempts benchmark-marked slow tests only.
        skip_slow = pytest.mark.skip(
            reason="slow test (use --with-slow or --with-ext to run, or --only-slow to run only slow tests)"
        )
        for item in items:
            if "slow" in item.keywords:
                if benchmark_mode and "benchmark" in item.keywords:
                    continue
                item.add_marker(skip_slow)

    # Skip tests that build or run a tool env when --no-envs is specified
    if config.getoption("--no-envs"):
        skip_env = pytest.mark.skip(reason="builds or runs a tool env; --no-envs specified")
        for item in items:
            if "uses_env" in item.keywords:
                item.add_marker(skip_env)

    # Skip tests that call live external services unless --with-network is specified. --with-slow
    # does not enable them: an upstream queue or outage would otherwise decide how long a run takes.
    if not config.getoption("--with-network"):
        skip_network = pytest.mark.skip(reason="needs network access to an external service; pass --with-network")
        for item in items:
            if "network" in item.keywords:
                item.add_marker(skip_network)

    # Skip extensive tests unless --with-ext (or --with-extensive) is specified
    if not config.getoption("extensive"):
        skip_extensive = pytest.mark.skip(reason="extensive test (use --with-ext to run)")
        for item in items:
            if "extensive" in item.keywords:
                item.add_marker(skip_extensive)

    # Skip test_on_platforms tests when current architecture doesn't match
    import platform as _platform

    current_arch = _platform.machine()
    for item in items:
        for marker in item.iter_markers("test_on_platforms"):
            allowed = marker.args
            if current_arch not in allowed:
                item.add_marker(pytest.mark.skip(reason=f"Requires platform {allowed}, current is {current_arch}"))

    # Skip uses_gpu(n) tests when no kind has n visible GPUs, bypassed under --use-modal (the GPUs
    # live on the server). The probes only run when a GPU test could actually execute here.
    gpu_items = [] if use_remote or config.getoption("--cpu-only") else [i for i in items if "uses_gpu" in i.keywords]
    for item in gpu_items:
        if shortfall := _gpu_shortfall(item):
            item.add_marker(pytest.mark.skip(reason=shortfall))

    # Skip uses_cpu(n) tests when fewer than n CPUs are visible. Bare uses_cpu = count=1.
    from proto_tools.utils.tool_pool import _detect_cpus

    visible_cpus = _detect_cpus()
    for item in items:
        for marker in item.iter_markers("uses_cpu"):
            required = marker.args[0] if marker.args else 1
            if visible_cpus < required:
                item.add_marker(pytest.mark.skip(reason=f"Requires {required} CPUs, only {visible_cpus} visible"))


@pytest.fixture(scope="session", autouse=True)
def setup_test_logging(request):
    """Set up logging for the test session. Runs early to prevent timestamped log files."""
    # Use same log directory as application logs (logs/ in project root)
    project_root = Path(__file__).parent.parent
    log_dir = os.environ.get("PROTO_LOG_DIR", str(project_root / "logs"))

    # Get options from command line
    no_log_console = request.config.getoption("--no-log-console")
    k_expression = request.config.getoption("-k", default=None)

    # Clear any existing handlers first to prevent duplicate log files
    proto_tools_logger = logging.getLogger("proto_tools")
    proto_tools_logger.handlers.clear()

    # Create header with pytest command and timestamp
    # Shell-quoted so scripts/list_incomplete_tests.py can replay it (a multi-word -k stays one argument).
    pytest_command = shlex.join(sys.argv)
    now = datetime.now()
    timestamp = now.strftime("%H:%M:%S")
    datestamp = now.strftime("%m/%d/%Y")
    header = f"Pytest Run Command: `{pytest_command}`\nRun Started: {timestamp} on {datestamp}\n{'=' * 80}\n\n"

    # Create log filename — env-report gets a distinct prefix
    env_report = request.config.getoption("--env-report")
    if env_report:
        file_timestamp = now.strftime("%Y%m%d_%H%M%S")
        log_filename = f"pytest_env_report_{file_timestamp}.log"
    elif k_expression:
        log_filename = log_filename_for_k_expression(k_expression)
    else:
        # Use timestamp for the log file
        file_timestamp = now.strftime("%Y%m%d_%H%M%S")
        log_filename = f"pytest_{file_timestamp}.log"

    # Configure logging (use pytest's --log-cli-level for level control)
    setup_logging(
        level=logging.INFO,
        log_dir=log_dir,
        log_filename=log_filename,
        log_to_file=True,
        log_to_console=not no_log_console,
        log_file_header=header,
    )

    # Suppress noisy third-party loggers that aren't suppressed by setup_logging
    noisy_test_loggers = [
        "httpcore",
        "httpx",
        "urllib3",
        "requests",
        "asyncio",
    ]
    for logger_name in noisy_test_loggers:
        logging.getLogger(logger_name).setLevel(logging.WARNING)

    yield


def _confirm_env_deletion(config, targets: list[Path], *, full_root: Path | None) -> None:
    """Require explicit confirmation before ``--env-report`` deletes built tool environments.

    Rebuilding an env re-downloads every dependency and can take hours, so the
    destructive step is made opt-in rather than a side effect of asking for a
    report. ``-y`` skips the prompt. A non-interactive session without ``-y``
    aborts rather than guessing, so an unattended run can never silently wipe
    a populated ``tool_envs/``.

    Args:
        config: The pytest config, used for the ``-y`` flag and capture manager.
        targets (list[Path]): Environment directories that would be removed.
        full_root (Path | None): The env root when the whole tree is being
            removed, or None when only selected envs are.
    """
    if config.getoption("--yes"):
        return

    scope = f"ALL {len(targets)} environments under {full_root}" if full_root else f"{len(targets)} environment(s)"
    preview = targets[:10]
    lines = [
        "",
        "--env-report DELETES built tool environments and rebuilds them from scratch.",
        f"  About to remove: {scope}",
        *[f"    - {path.name}" for path in preview],
    ]
    if len(targets) > len(preview):
        lines.append(f"    ... and {len(targets) - len(preview)} more")
    lines += ["  This re-downloads every dependency and can take hours.", "  Pass -Y (--yes) to skip this prompt.", ""]

    capman = config.pluginmanager.getplugin("capturemanager")
    if capman is not None:
        capman.suspend_global_capture(in_=True)
    try:
        print("\n".join(lines), file=sys.stderr)
        if sys.stdin is None or not sys.stdin.isatty():
            pytest.exit(
                "--env-report needs confirmation but stdin is not interactive; re-run with -Y (--yes) to proceed.",
                returncode=pytest.ExitCode.USAGE_ERROR,
            )
        answer = input("Type 'yes' to delete and rebuild: ").strip().lower()
    finally:
        if capman is not None:
            capman.resume_global_capture()

    if answer != "yes":
        pytest.exit("--env-report aborted; no environments were deleted.", returncode=pytest.ExitCode.INTERRUPTED)


@pytest.fixture(autouse=True)
def _backend_run(request, monkeypatch):
    """Set the test's backend and guard the backends its calls use (``tests/_selection.py``)."""
    from tests import _selection

    _selection.install_guard(request, monkeypatch)


@pytest.fixture(scope="session", autouse=True)
def _env_report_clean_envs(request, setup_test_logging):
    """Clean tool envs when --env-report is active (after logging is configured).

    When ``-k`` filtering is active, only deletes envs for selected tools.
    Otherwise deletes the entire ``tool_envs/`` directory for a full rebuild.
    """
    if _env_report_collector is None:
        return

    # Populate selected_tools from the session's final item list (after -k
    # filtering has been applied by pytest's built-in hook).
    for item in request.session.items:
        marker = item.get_closest_marker("include_in_env_report")
        if marker:
            tool = marker.kwargs.get("tool")
            if tool:
                _env_report_collector.selected_tools.add((tool, marker.kwargs.get("backend", REFERENCE)))
    _env_report_collector.expected_count = len(_env_report_collector.selected_tools)

    logger = logging.getLogger("proto_tools.tests")
    venvs_dir = ToolInstance._get_tool_envs_root()
    if not venvs_dir.exists():
        return

    if _env_report_collector.is_filtered:
        # Selective cleanup: only delete envs for the tools being re-tested.
        # Resolve via ToolInstance so shared-env tools target the right physical
        # env (and naturally dedupe — two siblings of one shared env clean once).
        env_names_to_clean: set[str] = set()
        for key, backend in _env_report_collector.selected_tools:
            spec = ToolRegistry.get(key)
            if not spec:
                continue
            try:
                _, env_name = ToolInstance._resolve_env_def(spec.source_file.parent.name, backend)
            except ValueError:
                continue
            env_names_to_clean.add(env_name)
        targets = sorted(path for path in (venvs_dir / f"{name}_env" for name in env_names_to_clean) if path.exists())
        if not targets:
            return
        _confirm_env_deletion(request.config, targets, full_root=None)
        for env_dir in targets:
            logger.warning(f"Cleaning {env_dir} for rebuild...")
            subprocess.run(
                ["rm", "-rf", str(env_dir)],
                check=False,
                capture_output=True,
            )
    else:
        # Full run: clean everything
        targets = sorted(path for path in venvs_dir.iterdir() if path.is_dir())
        if not targets:
            return
        _confirm_env_deletion(request.config, targets, full_root=venvs_dir)
        logger.warning(
            f"Cleaning {venvs_dir} for fresh environment rebuilds (this may take a while on network filesystems)..."
        )
        subprocess.run(
            ["rm", "-rf", str(venvs_dir)],
            check=False,
            capture_output=True,
        )
        logger.warning(f"Finished cleaning {venvs_dir}")


@pytest.fixture(scope="session", autouse=True)
def _route_tests_to_modal(request):
    """Patch BaseConfig.device default to ``"modal"`` when --use-modal is set.

    Lets a test that already passes ``Config()`` without an explicit ``device=`` run locally
    (default ``"cpu"``) or against the apps in your own Modal workspace (``--use-modal``), without
    any change to the test body. Modal activates on your Modal credentials plus a deployed app.

    Configs belonging to ``local_only`` tools keep their own default. A tool can construct one
    internally — a structure predictor builds an ``Mmseqs2HomologySearchConfig`` to generate an MSA
    — and that tool refuses every remote device by declaration. Patching it would route a nested
    search to a backend that has already said no, failing the outer tool for a reason the test never
    asked for.
    """
    device = "modal"
    if not request.config.getoption("--use-modal"):
        yield
        return

    from proto_tools.tools import ToolRegistry
    from proto_tools.utils.base_config import BaseConfig

    local_only_configs = {spec.config_model for spec in ToolRegistry.list_all() if spec.local_only}
    all_classes = ({BaseConfig} | _all_subclasses(BaseConfig)) - local_only_configs
    originals = {}
    for cls in all_classes:
        fi = cls.model_fields.get("device")
        if fi is not None:
            originals[cls] = fi.default
            fi.default = device
    for cls in all_classes:
        cls.model_rebuild(force=True)

    yield

    for cls, original in originals.items():
        fi = cls.model_fields.get("device")
        if fi is not None:
            fi.default = original
    for cls in all_classes:
        cls.model_rebuild(force=True)


@pytest.fixture(scope="session", autouse=True)
def _force_verbose_tools():
    """Force max-verbose (level 3) on every tool config and worker subprocess so test logs capture everything for debugging.

    Sets:
        - ``BaseConfig.verbose`` field default to ``3`` (raw subprocess stderr teed).
        - ``PROTO_WORKER_VERBOSE=3`` so the drain thread tees untagged stderr.
        - ``PROTO_ENV_VERBOSE=1`` so env-setup subprocesses are also chatty.

    Tests that need to assert behavior at lower verbose levels (e.g.
    ``test_run_oneshot_level_2_does_not_tee_raw_stderr``) must clear the
    ``PROTO_WORKER_VERBOSE`` env var locally with monkeypatch.
    """
    from proto_tools.utils.base_config import BaseConfig

    all_classes = {BaseConfig} | _all_subclasses(BaseConfig)

    originals = {}
    for cls in all_classes:
        fi = cls.model_fields.get("verbose")
        if fi is not None:
            originals[cls] = fi.default
            fi.default = 3

    for cls in all_classes:
        cls.model_rebuild(force=True)

    old_env_verbose = os.environ.get("PROTO_ENV_VERBOSE")
    old_worker_verbose = os.environ.get("PROTO_WORKER_VERBOSE")
    os.environ["PROTO_ENV_VERBOSE"] = "1"
    os.environ["PROTO_WORKER_VERBOSE"] = "3"

    yield

    for cls, original in originals.items():
        fi = cls.model_fields.get("verbose")
        if fi is not None:
            fi.default = original
    for cls in all_classes:
        cls.model_rebuild(force=True)

    if old_env_verbose is None:
        os.environ.pop("PROTO_ENV_VERBOSE", None)
    else:
        os.environ["PROTO_ENV_VERBOSE"] = old_env_verbose

    if old_worker_verbose is None:
        os.environ.pop("PROTO_WORKER_VERBOSE", None)
    else:
        os.environ["PROTO_WORKER_VERBOSE"] = old_worker_verbose


@pytest.fixture(scope="session", autouse=True)
def _cleanup_tool_instances():
    """Final safety net: kill any stray ToolInstance workers at session end."""
    yield
    ToolInstance.clear_all()


@pytest.fixture(autouse=True)
def _default_raise_mode(monkeypatch):
    """Run every test in default raise mode unless it explicitly opts into capture.

    If ``PROTO_CAPTURE_ERRORS`` leaks in from the developer shell or CI
    environment, every ``pytest.raises(...)`` assertion would fail with
    "DID NOT RAISE" because the ``@tool`` wrapper would be capturing
    instead of raising. Clearing the var here guarantees the suite tests
    the documented default behaviour.

    Tests that need capture mode override this by calling
    ``monkeypatch.setenv("PROTO_CAPTURE_ERRORS", "1")`` (or using the
    ``capture_errors`` fixture in ``tool_infra_tests/test_tool_registry.py``).
    """
    monkeypatch.delenv("PROTO_CAPTURE_ERRORS", raising=False)


@pytest.fixture(autouse=True)
def _strict_platforms_only_for_env_tests(request, monkeypatch):
    """Keep ``PROTO_STRICT_PLATFORMS`` for ``uses_env`` tests and benchmarks, since the others never build an env."""
    from proto_tools.utils.platforms import STRICT_PLATFORMS_ENV_VAR
    from tests._gpu_refusals import builds_env

    if not builds_env(request.node):
        monkeypatch.delenv(STRICT_PLATFORMS_ENV_VAR, raising=False)


@pytest.fixture(autouse=True)
def _forget_device_state(monkeypatch):
    """Start every test with no log-once device notices and no cached GPU report from an earlier test."""
    from proto_tools.tools import tool_registry
    from proto_tools.utils import base_config, device, system_info
    from proto_tools.utils.tool_instance import ToolInstance

    monkeypatch.setattr(tool_registry, "_CPU_NOTICES_LOGGED", set())
    monkeypatch.setattr(device, "_WARNED_CUDA_VISIBLE", set())
    monkeypatch.setattr(base_config, "_ENV_BACKEND_WARNED", set())
    monkeypatch.setattr(ToolInstance, "_platform_warned", set())
    system_info.get_gpu_info.cache_clear()
    yield
    system_info.get_gpu_info.cache_clear()


@pytest.fixture(autouse=True)
def _install_fake_gpus_marker(request, monkeypatch):
    """Run a test marked ``@fake_gpus(N, ...)`` on that fake machine (see ``tests/_gpu_mocks.py``)."""
    if (marker := request.node.get_closest_marker("fake_gpus")) is not None:
        from tests._gpu_mocks import install_fake_gpus

        install_fake_gpus(monkeypatch, *marker.args, **marker.kwargs)


# ============================================================================
# Persistent tool fixture factory
# ============================================================================
def make_persistent_fixture(toolkit: str, *, gpu: bool = True):
    """Create an autouse fixture that gives every test in the calling module a warm worker.

    The worker comes from the session pool in ``tests/_warm_workers.py``, on the backend the test runs
    (``tests/_selection.py``; none for a test that runs several). It is started for the
    module's first test, and kept for as long as consecutive tests use it, which with the suite's
    toolkit ordering can span several files; it is released as soon as the next test does not.

    Parameters
    ----------
    toolkit : str
        Worker group passed to ``ToolInstance.get()`` (e.g. ``"pyrosetta"``, ``"esm2"``).
        Accepts a registered tool_key too (it will be normalized).
    gpu : bool
        When *True* (default), the fixture skips persistence when no
        GPU of any kind is available: ``--cpu-only`` flag, or no visible GPU
        can run work (hidden, no driver, or a failed probe).
        When *False* (CPU-only tools), persistence is always active.

    Note:
        Skipped in benchmark mode (any of ``--benchmark``, ``--benchmark-report``,
        ``--benchmark-app``). Benchmarks measure
        cold-start vs warm by running their workload twice with their own
        ``ToolInstance.persist()`` scope; a warm pooled worker would
        steal the cold-start measurement.
    """
    import sys

    from tests import _warm_workers

    toolkit = ToolInstance._normalize_toolkit(toolkit)
    _warm_workers.register_module_toolkit(sys._getframe(1).f_globals["__name__"], toolkit)

    @pytest.fixture(autouse=True)
    def _persistent_tool(request):
        if gpu and (request.config.getoption("--cpu-only") or not _gpu_available()):
            yield
            return
        from tests import _selection

        if _selection.benchmark_mode(request.config):
            yield
            return

        pool = _warm_workers.pool(request.config)
        backend = _selection.warm_backend(request.node)
        if pool is not None and backend is not None:
            pool.acquire(toolkit, request.node.nodeid, backend)
        yield

    return _persistent_tool


def benchmark_twice(request: pytest.FixtureRequest, toolkit: str, runner: Callable[[], Any]) -> Any:
    """Run ``runner()`` twice in a persistent-worker scope, recording cold/warm timings.

    The first call cold-starts the worker (model load + execute); the second
    call reuses the warm worker (execute only). Both elapsed times are written
    to ``request.node.user_properties`` as ``("cold_seconds", float)`` and
    ``("warm_seconds", float)`` so :class:`BenchmarkReportCollector` can include
    them in the per-tool markdown report. Returns the second call's result so
    the test can assert against a warm-worker output.

    Uses :meth:`ToolInstance.persist_tool` (not ``persist()``) so the worker
    is pre-registered in the active cache, on the backend the test runs
    (``tests/_selection.py``). Tools whose Config defines a
    ``preprocess`` hook (e.g. masked-model samplers) trigger
    ``_auto_persist_scope`` inside the ``@tool`` wrapper; with a pre-cached
    instance, that scope short-circuits to a no-op and the warm worker
    survives into the second call.

    Args:
        request (pytest.FixtureRequest): The active test's pytest request.
        toolkit (str): Toolkit name to keep persistent (e.g. ``"esm2"``,
            ``"esm3"``). Accepts a registered tool_key too; it will be
            normalized to its toolkit.
        runner (Callable[[], Any]): Zero-arg callable that executes the
            tool's workload (e.g. ``lambda: run_esm2_score(inputs, config)``).

    Returns:
        Any: The result of the second (warm) ``runner()`` call.
    """
    from tests import _selection

    with ToolInstance.persist_tool(toolkit, backend=_selection.warm_backend(request.node) or REFERENCE):
        t0 = time.perf_counter()
        _ = runner()
        cold = time.perf_counter() - t0

        t0 = time.perf_counter()
        result = runner()
        warm = time.perf_counter() - t0

    request.node.user_properties.append(("cold_seconds", cold))
    request.node.user_properties.append(("warm_seconds", warm))
    return result


def random_protein_sequences(n: int, length: int, seed: int = 0) -> list[str]:
    """Generate ``n`` deterministic synthetic protein sequences of length ``length``.

    Uses a seeded ``random.Random`` so calls with the same ``seed`` produce
    identical output across runs and across machines. Sequences contain only
    the 20 standard amino acids from ``AMINO_ACIDS_LIST``. Intended for
    benchmark workloads that need a reproducible-but-large input.

    Args:
        n (int): Number of sequences to generate.
        length (int): Length of each sequence in residues.
        seed (int): Seed for the local RNG. Default ``0``.

    Returns:
        list[str]: ``n`` strings of length ``length`` over standard AAs.
    """
    rng = random.Random(seed)
    return ["".join(rng.choices(AMINO_ACIDS_LIST, k=length)) for _ in range(n)]


def random_dna_sequences(n: int, length: int, seed: int = 0) -> list[str]:
    """Generate ``n`` deterministic synthetic DNA sequences of length ``length``.

    Companion of :func:`random_protein_sequences` for nucleotide-domain tools
    (Evo, Borzoi, Enformer, ...). Uses a seeded ``random.Random`` so calls with
    the same ``seed`` produce identical output across runs and machines.
    Sequences are uppercase and contain only A/C/G/T from ``DNA_NUCLEOTIDES``.

    Args:
        n (int): Number of sequences to generate.
        length (int): Length of each sequence in nucleotides.
        seed (int): Seed for the local RNG. Default ``0``.

    Returns:
        list[str]: ``n`` strings of length ``length`` over A/C/G/T.
    """
    rng = random.Random(seed)
    return ["".join(rng.choices(DNA_NUCLEOTIDES, k=length)) for _ in range(n)]


@pytest.fixture(scope="session")
def wheel_contents(tmp_path_factory: pytest.TempPathFactory) -> set[str]:
    """Build the wheel once per session and return the names it contains.

    The dev extra declares setuptools, which builds wheels itself from 70.1 on.
    Calling its build backend directly exercises the checkout without resolving
    packages from PyPI, and without pip, which a uv-created environment lacks.
    """
    out = tmp_path_factory.mktemp("wheel")
    repo = Path(__file__).resolve().parent.parent
    result = subprocess.run(
        [
            sys.executable,
            "-c",
            "import sys; from setuptools.build_meta import build_wheel; build_wheel(sys.argv[1])",
            out,
        ],
        cwd=repo,
        capture_output=True,
        text=True,
        check=False,
    )
    if result.returncode != 0:
        # setuptools' own diagnosis, rather than a bare non-zero exit code.
        pytest.fail(f"wheel build failed ({result.returncode}):\n{result.stdout[-1500:]}\n{result.stderr[-1500:]}")
    return set(zipfile.ZipFile(next(out.glob("*.whl"))).namelist())
