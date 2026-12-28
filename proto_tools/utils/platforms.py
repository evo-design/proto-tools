"""Platform verification metadata for each toolkit backend.

Each toolkit backend has its own ``platforms.yaml`` in ``standalone/`` (for ``reference``)
or ``standalone_<backend>/`` (for other backends), even when it uses a shared environment.
The file maps each platform key (see :func:`proto_tools.backends.platform_key`) to:

- an empty value or ``build_note`` (logged during build) if the backend is verified there, or
- an ``incompatible`` reason if the backend cannot run there.

When ``platforms.yaml`` is absent, only ``linux-x86_64`` is treated as verified. Building or
launching an environment on an incompatible platform emits :class:`UnverifiedPlatformWarning`,
and on an unlisted platform logs at INFO; ``PROTO_STRICT_PLATFORMS=1`` turns either into an
exception. See ``notes/tool-environments.md``.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

import yaml

from proto_tools.backends import platform_key, standalone_dir_name

PLATFORMS_FILE = "platforms.yaml"

# Makes an environment on an unverified platform raise instead of warn.
STRICT_PLATFORMS_ENV_VAR = "PROTO_STRICT_PLATFORMS"

# Every key platform_key() returns on a supported OS and architecture.
KNOWN_PLATFORMS = frozenset({"linux-x86_64", "linux-aarch64", "darwin-arm64"})

DEFAULT_PLATFORMS = frozenset({"linux-x86_64"})


class UnverifiedPlatformWarning(UserWarning):
    """Warning emitted when a toolkit environment is built or launched on a platform not verified in ``platforms.yaml``."""


@dataclass(frozen=True)
class Platforms:
    """Parsed platform compatibility entries from ``platforms.yaml``.

    Attributes:
        verified (dict[str, str | None]): Verified platform keys mapped to an optional build note.
        incompatible (dict[str, str]): Incompatible platform keys mapped to the reason they are unsupported.
    """

    verified: dict[str, str | None]
    incompatible: dict[str, str] = field(default_factory=dict)


def parse_platforms(content: str) -> Platforms:
    """Parse ``platforms.yaml`` content.

    Args:
        content (str): Raw YAML text.

    Returns:
        Platforms: Verified platforms (with optional build notes) and incompatible platforms (with reasons).

    Raises:
        ValueError: If the YAML is not a mapping of platform keys to null, ``build_note``, or ``incompatible``.
    """
    data = yaml.safe_load(content)
    data = {} if data is None else data
    if not isinstance(data, dict):
        raise ValueError(f"{PLATFORMS_FILE} must map platform keys to settings, got {data!r}")
    verified: dict[str, str | None] = {}
    incompatible: dict[str, str] = {}
    for key, entry in data.items():
        setting = next(iter(entry)) if isinstance(entry, dict) and len(entry) == 1 else None
        if entry is not None and not (setting in ("build_note", "incompatible") and isinstance(entry[setting], str)):
            raise ValueError(
                f"{PLATFORMS_FILE}: {key} takes nothing, a build_note string or an incompatible string, got {entry!r}"
            )
        if setting == "incompatible":
            incompatible[str(key)] = entry[setting]
        else:
            verified[str(key)] = None if entry is None else entry[setting]
    return Platforms(verified, incompatible)


def read_platforms(platforms_dir: Path) -> Platforms:
    """Read ``platforms.yaml`` from ``platforms_dir``.

    Args:
        platforms_dir (Path): Toolkit backend directory (see :func:`toolkit_platforms_dir`).

    Returns:
        Platforms: Parsed platform metadata, defaulting to ``linux-x86_64`` only if no file exists.
    """
    path = platforms_dir / PLATFORMS_FILE
    return parse_platforms(path.read_text()) if path.is_file() else Platforms(dict.fromkeys(DEFAULT_PLATFORMS))


def verified_platforms(platforms_dir: Path) -> frozenset[str]:
    """Return the platform keys verified by ``platforms.yaml`` in ``platforms_dir``.

    Args:
        platforms_dir (Path): Toolkit backend directory (see :func:`toolkit_platforms_dir`).

    Returns:
        frozenset[str]: Verified platform keys, defaulting to ``{"linux-x86_64"}`` if no file exists.
    """
    return frozenset(read_platforms(platforms_dir).verified)


def build_note(platforms_dir: Path) -> str | None:
    """Return the ``platforms.yaml`` build note for the current platform, if any.

    Args:
        platforms_dir (Path): Toolkit backend directory (see :func:`toolkit_platforms_dir`).

    Returns:
        str | None: The ``build_note`` string for this platform, or ``None``.
    """
    return read_platforms(platforms_dir).verified.get(platform_key())


def incompatible_here(platforms_dir: Path) -> bool:
    """Return whether ``platforms.yaml`` in ``platforms_dir`` marks the current platform incompatible.

    Args:
        platforms_dir (Path): Toolkit backend directory (see :func:`toolkit_platforms_dir`).

    Returns:
        bool: True if the current platform is listed as incompatible.
    """
    return platform_key() in read_platforms(platforms_dir).incompatible


def unverified_platform_warning(name: str, platforms_dir: Path) -> UnverifiedPlatformWarning | None:
    """Return a warning if building ``name`` on this platform is not verified, or ``None`` if it is.

    Args:
        name (str): Toolkit name used in the warning message.
        platforms_dir (Path): Toolkit backend directory (see :func:`toolkit_platforms_dir`).

    Returns:
        UnverifiedPlatformWarning | None: Warning instance for an unverified or incompatible platform, or ``None``.
    """
    here = platform_key()
    platforms = read_platforms(platforms_dir)
    if here in platforms.verified:
        return None
    refused = f" Unset {STRICT_PLATFORMS_ENV_VAR} to try the build anyway." if strict_platforms() else ""
    if (reason := platforms.incompatible.get(here)) is not None:
        return UnverifiedPlatformWarning(f"{name} is incompatible with {here}: {reason}{refused}")
    return UnverifiedPlatformWarning(
        f"{name} is verified on {', '.join(sorted(platforms.verified))}; this machine is {here}, so its environment "
        f"may not build.{refused}"
    )


def strict_platforms() -> bool:
    """Return whether unverified platforms should raise instead of warn.

    Returns:
        bool: True when ``PROTO_STRICT_PLATFORMS=1``.
    """
    return os.environ.get(STRICT_PLATFORMS_ENV_VAR) == "1"


def toolkit_platforms_dir(toolkit: str, backend: str) -> Path | None:
    """Return the directory holding ``platforms.yaml`` for ``toolkit`` and ``backend``.

    Resolves to ``standalone_<backend>/``, or ``standalone/`` for ``reference`` and any backend
    without its own directory (which runs the reference worker). Uses the backend's standalone
    override directory if its environment variable is set.

    Args:
        toolkit (str): Toolkit directory name.
        backend (str): Backend name.

    Returns:
        Path | None: Directory path, or ``None`` if no matching toolkit exists.
    """
    # Lazy import: tool_instance imports base_config, which imports this module.
    from proto_tools.utils.tool_instance import ToolInstance

    override = ToolInstance._standalone_override_dir(toolkit, backend)
    if override is not None:
        return override
    tool_dir = ToolInstance._find_tool_dir(toolkit)
    return None if tool_dir is None else tool_dir / standalone_dir_name(ToolInstance._env_backend(toolkit, backend))


def verified_here(tool_key: str | None, backend: str) -> bool:
    """Return whether ``tool_key`` on ``backend`` is verified on the current platform.

    In-process tools (without a standalone environment) are treated as verified everywhere.

    Args:
        tool_key (str | None): Tool registry key, or ``None`` for an unregistered config.
        backend (str): Backend name.

    Returns:
        bool: True if this platform is verified.
    """
    # Lazy import: tool_registry imports base_config, which imports this module.
    from proto_tools.tools.tool_registry import ToolRegistry

    spec = ToolRegistry._registry.get(tool_key) if tool_key is not None else None
    if spec is None or not spec.has_standalone_env:
        return True
    try:
        platforms_dir = toolkit_platforms_dir(spec.toolkit_dir.name, backend)
    except ValueError:
        return False  # an unusable override fails with its own error when the env is built
    return platforms_dir is None or platform_key() in verified_platforms(platforms_dir)
