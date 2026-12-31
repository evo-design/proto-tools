"""Read git metadata from a checkout, for provenance that never fails the work it annotates.

Every helper here takes the checkout to ask about, so one process can report on several: a run that
records both the library's commit and the commit its input data was read at needs two answers, and a
caller vendored as a submodule needs the parent's, not its own.

Provenance is a nicety and the work it annotates is not, so nothing here raises. A compute node with no
``git`` binary, a package installed from a wheel, and a directory that is not a checkout all answer
``None`` (or ``False``), which is also why "dirty" is reported as ``False`` when git could not be run at
all: a checkout we cannot read is not a checkout we can call modified.
"""

import subprocess
from pathlib import Path

#: Seconds to allow a git subcommand. Generous for the metadata reads here, short enough that provenance
#: cannot hang a run when the work tree lives on an unresponsive network filesystem.
GIT_TIMEOUT_SECONDS = 5.0


def run_git(
    directory: str | Path, *args: str, timeout: float = GIT_TIMEOUT_SECONDS
) -> subprocess.CompletedProcess[str]:
    """Run a git subcommand against a checkout, capturing output and never raising.

    ``check=False`` only covers a non-zero exit. A missing ``git`` binary raises ``FileNotFoundError`` and a
    stalled filesystem raises ``TimeoutExpired``, both of which compute nodes hit routinely, so each is
    reported the same way as "not a checkout": a non-zero ``returncode``.

    Args:
        directory (str | Path): Directory to run in. It need not exist; git then fails like any other miss.
        *args (str): The subcommand and its arguments.
        timeout (float): Seconds to allow before giving up.

    Returns:
        subprocess.CompletedProcess[str]: The completed process. ``returncode`` is 127 when git could not be
            run at all and 124 when it timed out, neither of which git itself returns.
    """
    command = ["git", "-C", str(directory), *args]  # fixed subcommands, no shell
    try:
        return subprocess.run(command, check=False, capture_output=True, text=True, timeout=timeout)  # noqa: S603
    except OSError:
        return subprocess.CompletedProcess(command, returncode=127, stdout="", stderr="git is not installed")
    except subprocess.TimeoutExpired:
        return subprocess.CompletedProcess(command, returncode=124, stdout="", stderr="git timed out")


def _checkout_dir(path: str | Path) -> str:
    """The directory to run git in for ``path``, which may name a file inside the checkout."""
    resolved = Path(path).resolve()
    return str(resolved if resolved.is_dir() else resolved.parent)


def git_commit(path: str | Path, *, length: int = 7, mark_dirty: bool = False) -> str | None:
    """Short commit of the checkout containing ``path``.

    Args:
        path (str | Path): A file or directory inside the checkout; a file's directory is used. A module's
            ``__file__`` is the usual way to ask "which commit is this code".
        length (int): Characters of the hash to return. Git lengthens it anyway if that is ambiguous.
        mark_dirty (bool): Append ``-dirty`` when tracked files have uncommitted changes, so that a commit
            recorded as provenance cannot be mistaken for one that reproduces the tree.

    Returns:
        str | None: The short commit, or ``None`` when ``path`` is not inside a checkout git can read (for
            example a package installed from a wheel).
    """
    directory = _checkout_dir(path)
    head = run_git(directory, "rev-parse", f"--short={length}", "HEAD")
    if head.returncode != 0:
        return None
    commit = head.stdout.strip()
    return f"{commit}-dirty" if mark_dirty and git_dirty(directory) else commit


def git_branch(path: str | Path) -> str | None:
    """Current branch of the checkout containing ``path``, or ``HEAD`` when it is detached.

    Args:
        path (str | Path): A file or directory inside the checkout.

    Returns:
        str | None: The branch name, or ``None`` when ``path`` is not inside a checkout git can read.
    """
    branch = run_git(_checkout_dir(path), "rev-parse", "--abbrev-ref", "HEAD")
    return branch.stdout.strip() if branch.returncode == 0 else None


def git_dirty(path: str | Path, *, untracked: bool = False) -> bool:
    """Whether the checkout containing ``path`` has uncommitted changes.

    Args:
        path (str | Path): A file or directory inside the checkout.
        untracked (bool): Count untracked-but-not-ignored files as changes. Off by default, so that a build
            artifact or a scratch file beside the code does not make a reproducible tree look modified.

    Returns:
        bool: True when git reports changes. False when there are none, and also when git could not be run:
            a checkout we cannot read is not one we can call modified.
    """
    scope = "normal" if untracked else "no"
    status = run_git(_checkout_dir(path), "status", "--porcelain", f"--untracked-files={scope}")
    return status.returncode == 0 and bool(status.stdout.strip())
