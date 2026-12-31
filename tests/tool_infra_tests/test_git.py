"""Tests for the git provenance helpers in ``proto_tools/utils/git.py``."""

import subprocess
from pathlib import Path

import pytest

from proto_tools.utils.git import git_branch, git_commit, git_dirty, run_git


def a_checkout(root: Path) -> Path:
    """Make a one-commit git repository at ``root`` and return it."""
    root.mkdir(parents=True, exist_ok=True)
    subprocess.run(["git", "init", "-q", "-b", "main", str(root)], check=True)
    subprocess.run(["git", "-C", str(root), "config", "user.email", "test@example.invalid"], check=True)
    subprocess.run(["git", "-C", str(root), "config", "user.name", "Test"], check=True)
    (root / "module.py").write_text(f"x = 1  # {root.name}\n")  # distinct content, so distinct commits
    subprocess.run(["git", "-C", str(root), "add", "module.py"], check=True)
    subprocess.run(["git", "-C", str(root), "commit", "-qm", "first"], check=True)
    return root


def test_a_directory_that_is_not_a_checkout_answers_none(tmp_path: Path) -> None:
    """Provenance is a nicety; a package installed from a wheel must not fail the run it annotates."""
    assert git_commit(tmp_path) is None
    assert git_branch(tmp_path) is None
    assert git_dirty(tmp_path) is False


def test_the_commit_is_read_from_the_checkout_the_path_is_in(tmp_path: Path) -> None:
    """The point of taking a path: one process can report on several checkouts."""
    one = a_checkout(tmp_path / "one")
    two = a_checkout(tmp_path / "two")

    assert git_commit(one) is not None
    assert git_commit(one) != git_commit(two)


def test_a_file_is_asked_about_through_its_directory(tmp_path: Path) -> None:
    """Callers pass a module's ``__file__``, which is the usual way to ask which commit some code is."""
    root = a_checkout(tmp_path / "repo")

    assert git_commit(root / "module.py") == git_commit(root)


def test_the_hash_is_as_long_as_asked_for(tmp_path: Path) -> None:
    root = a_checkout(tmp_path / "repo")

    assert len(git_commit(root, length=7) or "") == 7
    assert len(git_commit(root, length=12) or "") == 12


def test_the_branch_is_reported(tmp_path: Path) -> None:
    root = a_checkout(tmp_path / "repo")

    assert git_branch(root) == "main"


def test_a_modified_tracked_file_makes_the_checkout_dirty(tmp_path: Path) -> None:
    root = a_checkout(tmp_path / "repo")
    assert git_dirty(root) is False

    (root / "module.py").write_text("x = 2\n")

    assert git_dirty(root) is True
    assert (git_commit(root, mark_dirty=True) or "").endswith("-dirty")
    assert not (git_commit(root) or "").endswith("-dirty")


def test_an_untracked_file_counts_only_when_asked(tmp_path: Path) -> None:
    """A build artifact beside the code must not make a reproducible tree look modified."""
    root = a_checkout(tmp_path / "repo")
    (root / "scratch.txt").write_text("notes\n")

    assert git_dirty(root) is False
    assert git_dirty(root, untracked=True) is True


def test_a_missing_git_binary_reads_as_not_a_checkout(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Compute node images are minimal, so ``git`` is routinely absent and must not raise."""

    def no_git(*args: object, **kwargs: object) -> object:
        raise FileNotFoundError(2, "No such file or directory: 'git'")

    monkeypatch.setattr(subprocess, "run", no_git)

    assert run_git(tmp_path, "rev-parse", "HEAD").returncode == 127
    assert git_commit(tmp_path) is None
    assert git_dirty(tmp_path) is False


def test_a_hung_filesystem_cannot_hang_the_run(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A work tree on an unresponsive network filesystem times out rather than blocking forever."""

    def too_slow(*args: object, **kwargs: object) -> object:
        raise subprocess.TimeoutExpired(cmd="git", timeout=5)

    monkeypatch.setattr(subprocess, "run", too_slow)

    assert run_git(tmp_path, "rev-parse", "HEAD").returncode == 124
    assert git_commit(tmp_path) is None


def test_system_info_still_reports_on_proto_tools_own_checkout() -> None:
    """``get_git_info`` answers for this package, wherever the caller happens to be."""
    from proto_tools.utils.system_info import _get_git_commit_short, get_git_info

    info = get_git_info()

    assert set(info) == {"commit", "branch", "dirty", "version"}
    assert isinstance(info["dirty"], bool)
    assert info["version"] is not None
    if info["commit"] is not None:  # a wheel install has no checkout to read
        assert len(info["commit"]) == 12
        short = _get_git_commit_short() or ""
        assert info["commit"].startswith(short)  # git lengthens a short hash only when it is ambiguous
