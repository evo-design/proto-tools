"""The platforms each toolkit is verified on, per backend.

Each backend of a toolkit has its own ``platforms.yaml`` in that backend's folder, ``standalone/``
for ``reference`` and ``standalone_<backend>/`` for another backend, even when the folder uses a
shared environment. It maps each platform key
(see :func:`proto_tools.backends.platform_key`) the toolkit is verified to build and run on to
nothing, or to a ``build_note`` logged when the environment builds there. A platform the toolkit
cannot run on maps to an ``incompatible`` reason instead. A missing file means ``linux-x86_64`` only.
Building or launching an environment on an incompatible platform warns with
:class:`UnverifiedPlatformWarning`, and on an untested one logs it at INFO. Under
``PROTO_STRICT_PLATFORMS=1`` either raises it. See ``notes/tool-environments.md``.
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
    """A toolkit's environment is built or launched on a platform its ``platforms.yaml`` does not list."""


@dataclass(frozen=True)
class Platforms:
    """What a ``platforms.yaml`` says about each platform.

    Attributes:
        verified (dict[str, str | None]): The build note, or None, per platform the env is verified on.
        incompatible (dict[str, str]): Why the toolkit cannot run, per platform it is incompatible with.
    """

    verified: dict[str, str | None]
    incompatible: dict[str, str] = field(default_factory=dict)


def parse_platforms(content: str) -> Platforms:
    """Parse a ``platforms.yaml``.

    Args:
        content (str): The file's contents.

    Returns:
        Platforms: Its verified platforms with their build notes, and its incompatible platforms with their reasons.

    Raises:
        ValueError: When the file is not a mapping of platform keys to nothing, a ``build_note`` or an ``incompatible``
            reason.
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
    """Read the ``platforms.yaml`` in ``platforms_dir``.

    Args:
        platforms_dir (Path): A toolkit backend's folder (see :func:`toolkit_platforms_dir`).

    Returns:
        Platforms: What the file says, or ``linux-x86_64`` alone verified without one.
    """
    path = platforms_dir / PLATFORMS_FILE
    return parse_platforms(path.read_text()) if path.is_file() else Platforms(dict.fromkeys(DEFAULT_PLATFORMS))


def verified_platforms(platforms_dir: Path) -> frozenset[str]:
    """Return the platforms the ``platforms.yaml`` in ``platforms_dir`` verifies.

    Args:
        platforms_dir (Path): A toolkit backend's folder (see :func:`toolkit_platforms_dir`).

    Returns:
        frozenset[str]: The keys its ``platforms.yaml`` verifies, or ``linux-x86_64`` alone without one.
    """
    return frozenset(read_platforms(platforms_dir).verified)


def build_note(platforms_dir: Path) -> str | None:
    """Return the note on building the environment on this platform.

    Args:
        platforms_dir (Path): A toolkit backend's folder (see :func:`toolkit_platforms_dir`).

    Returns:
        str | None: The ``build_note`` its ``platforms.yaml`` gives this platform, or None.
    """
    return read_platforms(platforms_dir).verified.get(platform_key())


def incompatible_here(platforms_dir: Path) -> bool:
    """Return whether the ``platforms.yaml`` in ``platforms_dir`` marks this machine's platform incompatible.

    Args:
        platforms_dir (Path): A toolkit backend's folder (see :func:`toolkit_platforms_dir`).

    Returns:
        bool: Whether this platform is marked incompatible.
    """
    return platform_key() in read_platforms(platforms_dir).incompatible


def unverified_platform_warning(name: str, platforms_dir: Path) -> UnverifiedPlatformWarning | None:
    """Return the warning for building ``name``'s environment on this machine, or None when it is verified here.

    Args:
        name (str): The toolkit, for the message.
        platforms_dir (Path): The toolkit backend's folder (see :func:`toolkit_platforms_dir`).

    Returns:
        UnverifiedPlatformWarning | None: The warning, or None.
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
    """Return whether an unverified platform raises rather than warns.

    Returns:
        bool: True when ``PROTO_STRICT_PLATFORMS=1``.
    """
    return os.environ.get(STRICT_PLATFORMS_ENV_VAR) == "1"


def toolkit_platforms_dir(toolkit: str, backend: str) -> Path | None:
    """Return the folder holding ``toolkit``'s ``platforms.yaml`` for ``backend``, or None for an unknown toolkit.

    That is the backend's folder, ``standalone_<backend>/``, or ``standalone/`` for ``reference`` and
    for a backend without its own folder, which runs the reference worker. The backend's override
    variable replaces the folder when set.

    Args:
        toolkit (str): The toolkit's directory name.
        backend (str): Backend name.

    Returns:
        Path | None: The folder, or None when no toolkit has that name.
    """
    # Lazy import: tool_instance imports base_config, which imports this module.
    from proto_tools.utils.tool_instance import ToolInstance

    override = ToolInstance._standalone_override_dir(toolkit, backend)
    if override is not None:
        return override
    tool_dir = ToolInstance._find_tool_dir(toolkit)
    return None if tool_dir is None else tool_dir / standalone_dir_name(ToolInstance._env_backend(toolkit, backend))


def verified_here(tool_key: str | None, backend: str) -> bool:
    """Return whether ``tool_key`` on ``backend`` is verified on this machine's platform.

    A tool that runs in the main process is verified everywhere.

    Args:
        tool_key (str | None): Registry key of the tool, or None for a config never registered.
        backend (str): Backend name.

    Returns:
        bool: Whether this platform is verified.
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
