"""Tests for verified platforms per toolkit and backend."""

import warnings

import pytest

from proto_tools.backends import REFERENCE
from proto_tools.tools.testing.mock_cpu_tool.mock_cpu_tool import MockCPUToolInput, run_mock_cpu_tool
from proto_tools.tools.tool_registry import _CAPTURE_ERRORS_ENV_VAR
from proto_tools.utils import platforms, run_in_env
from proto_tools.utils.platforms import (
    STRICT_PLATFORMS_ENV_VAR,
    UnverifiedPlatformWarning,
    build_note,
    parse_platforms,
    toolkit_platforms_dir,
    verified_platforms,
)
from proto_tools.utils.tool_instance import ToolInstance

_UNLISTED = "linux-riscv64"


@pytest.fixture
def unlisted_platform(monkeypatch):
    """Run on a platform no platforms.yaml lists."""
    monkeypatch.setattr(platforms, "platform_key", lambda: _UNLISTED)
    monkeypatch.delenv(STRICT_PLATFORMS_ENV_VAR, raising=False)


@pytest.fixture
def no_build(monkeypatch):
    """Fail the test if an env build starts."""

    def _refuse(_self) -> None:
        raise AssertionError("the env build started")

    monkeypatch.setattr(ToolInstance, "_create_env", _refuse)


def test_missing_platforms_file_means_linux_x86_64_only(tmp_path):
    assert verified_platforms(tmp_path) == {"linux-x86_64"}


def test_a_toolkit_in_a_shared_env_reads_its_own_platforms_file():
    platforms_dir = toolkit_platforms_dir("esmc", REFERENCE)
    env_def_dir, env_name = ToolInstance._resolve_env_def("esmc")
    assert env_name == "biohub_esm"
    assert platforms_dir == ToolInstance._find_tool_dir("esmc") / "standalone"
    assert platforms_dir != env_def_dir


def test_a_standalone_override_carries_its_own_platforms_file(monkeypatch, tmp_path):
    for name in ("setup.sh", "python_version.txt"):
        (tmp_path / name).write_text("")
    monkeypatch.setenv("PROTO_MOCK_CPU_TOOL_STANDALONE_DIR", str(tmp_path))
    assert toolkit_platforms_dir("mock_cpu_tool", REFERENCE) == tmp_path


def test_build_note_is_for_this_platform_only(monkeypatch, tmp_path):
    (tmp_path / "platforms.yaml").write_text("linux-x86_64:\nlinux-aarch64:\n  build_note: compiles flash-attn\n")
    monkeypatch.setattr(platforms, "platform_key", lambda: "linux-aarch64")
    assert build_note(tmp_path) == "compiles flash-attn"
    monkeypatch.setattr(platforms, "platform_key", lambda: "linux-x86_64")
    assert build_note(tmp_path) is None
    assert build_note(tmp_path / "missing") is None


@pytest.mark.parametrize(
    "content",
    [
        "- linux-x86_64\n",
        "linux-aarch64: slow\n",
        "linux-aarch64:\n  note: slow\n",
        "linux-aarch64: {}\n",
        "linux-aarch64:\n  build_note: 123\n",
        "linux-aarch64:\n  incompatible: 123\n",
        "linux-aarch64:\n  incompatible: needs vmatch\n  build_note: slow\n",
        "false\n",
    ],
)
def test_malformed_platforms_file_is_refused(content):
    with pytest.raises(ValueError, match=r"platforms\.yaml"):
        parse_platforms(content)


def test_an_incompatible_platform_is_not_verified(tmp_path):
    (tmp_path / "platforms.yaml").write_text("linux-x86_64:\nlinux-aarch64:\n  incompatible: needs vmatch\n")
    assert verified_platforms(tmp_path) == {"linux-x86_64"}


def test_an_incompatible_platform_warns_with_its_reason(monkeypatch, tmp_path):
    import proto_tools.utils.tool_instance as tool_instance

    (tmp_path / "platforms.yaml").write_text("linux-x86_64:\nlinux-aarch64:\n  incompatible: needs vmatch\n")
    monkeypatch.setattr(tool_instance, "toolkit_platforms_dir", lambda _toolkit, _backend: tmp_path)
    monkeypatch.setattr(platforms, "platform_key", lambda: "linux-aarch64")
    monkeypatch.delenv(STRICT_PLATFORMS_ENV_VAR, raising=False)
    with pytest.warns(
        UnverifiedPlatformWarning, match="mock_cpu_tool is incompatible with linux-aarch64: needs vmatch"
    ):
        ToolInstance("mock_cpu_tool")._check_platform()


def test_an_untested_platform_does_not_warn(unlisted_platform):
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        ToolInstance("mock_cpu_tool")._check_platform()


@pytest.mark.parametrize(
    "run",
    [
        pytest.param(lambda: ToolInstance("mock_cpu_tool")._ensure_env(), id="tool_instance"),
        pytest.param(lambda: run_in_env("mock_cpu_tool", code="pass"), id="run_in_env"),
        pytest.param(lambda: run_mock_cpu_tool(MockCPUToolInput(items=[1])), id="registry"),
    ],
)
def test_strict_platforms_raise_before_any_build(monkeypatch, unlisted_platform, no_build, run):
    monkeypatch.setenv(STRICT_PLATFORMS_ENV_VAR, "1")
    monkeypatch.setenv(_CAPTURE_ERRORS_ENV_VAR, "1")
    with pytest.raises(UnverifiedPlatformWarning, match=f"this machine is {_UNLISTED}"):
        run()


def test_strict_platforms_raise_after_a_non_strict_note(monkeypatch, unlisted_platform):
    """A toolkit already noted in this process still refuses once strict mode is on."""
    ToolInstance("mock_cpu_tool")._check_platform()
    monkeypatch.setenv(STRICT_PLATFORMS_ENV_VAR, "1")
    with pytest.raises(UnverifiedPlatformWarning, match=f"this machine is {_UNLISTED}"):
        ToolInstance("mock_cpu_tool")._check_platform()
