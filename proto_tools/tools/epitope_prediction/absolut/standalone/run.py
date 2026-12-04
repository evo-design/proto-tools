"""Absolut! lattice binding runner."""

import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import zipfile
from pathlib import Path
from typing import Any

from standalone_helpers import ensure_complete, get_logger, require_weights_dir

logger = get_logger(__name__)

_BINARY = "AbsolutNoLib"

# Install roots that may hold the staged Structures/ directory, in resolution order after the
# explicit config field; the managed weights cache comes last.
_ENV_VAR = "ABSOLUT_HOME"
_STRUCTURES_SUBDIR = "Structures"

# `info_filenames` names the precomputed structures file for an antigen and where upstream hosts it.
_STRUCTURES_RE = re.compile(r"Pre-calculated structures are in (\S+Structures\.txt)")
_DOWNLOAD_RE = re.compile(r"(https?://\S+Structures\.txt\.zip)")

# Absolut! writes per-antigen interaction caches ("<hash>+<hash>...Compact.txt") into its working
# directory the first time an antigen is used, and reads them only from there; this suffix finds them.
_COMPACT_SUFFIX = "Compact.txt"

# Any 11-mer triggers the cache build; the binding it computes is discarded.
_PRIMING_CDR3 = "A" * 11


def _binary() -> str:
    """Return the Absolut! binary that setup.sh placed in the tool env."""
    path = Path(sys.executable).parent / _BINARY
    if not os.access(path, os.X_OK):
        raise FileNotFoundError(f"absolut: {_BINARY} not found in {path.parent}; re-run standalone/setup.sh")
    return str(path)


def _run(args: list[str], cwd: str | Path) -> str:
    """Run Absolut! in ``cwd`` and return its stdout, raising with the output on failure."""
    completed = subprocess.run([_binary(), *args], cwd=cwd, capture_output=True, text=True, check=False)
    if completed.returncode != 0:
        raise RuntimeError(
            f"absolut: `{_BINARY} {' '.join(args[:2])}` exited with status {completed.returncode}\n"
            f"stdout (tail): {completed.stdout[-2000:]}\nstderr (tail): {completed.stderr[-2000:]}"
        )
    return completed.stdout


def library_antigens() -> set[str]:
    """Return the antigen IDs compiled into the Absolut! library."""
    names = set()
    for line in _run(["listAntigens"], cwd=tempfile.gettempdir()).splitlines():
        fields = line.split()
        if len(fields) == 2 and fields[0].isdigit():
            names.add(fields[1])
    return names


def structures_filename(antigen: str) -> tuple[str, str | None]:
    """Return the precomputed structures file name for ``antigen`` and its upstream download URL."""
    stdout = _run(["info_filenames", antigen], cwd=tempfile.gettempdir())
    match = _STRUCTURES_RE.search(stdout)
    if match is None:
        raise RuntimeError(f"absolut: info_filenames printed no structures file for {antigen}:\n{stdout[-1000:]}")
    url = _DOWNLOAD_RE.search(stdout)
    return match.group(1), url.group(1) if url else None


def resolve_structures_dir(absolut_dir: str | None) -> Path:
    """Locate the staged Structures/ directory.

    Try the explicit ``absolut_dir`` config field, then ``$ABSOLUT_HOME``, then the managed weights
    cache. An explicit setting without a Structures/ directory fails rather than falling through.

    Args:
        absolut_dir (str | None): Explicit install root, or None. An empty string counts as unset.

    Returns:
        Path: The Structures/ directory.

    Raises:
        FileNotFoundError: If an explicit setting is invalid, or nothing is staged.
    """
    for root, source in ((absolut_dir, "config.absolut_dir"), (os.environ.get(_ENV_VAR), f"${_ENV_VAR}")):
        if root:
            candidate = Path(root) / _STRUCTURES_SUBDIR
            if not candidate.is_dir():
                raise FileNotFoundError(f"{source} is set to {root!r} but it has no {_STRUCTURES_SUBDIR}/ directory")
            return candidate
    candidate = Path(require_weights_dir("absolut")) / _STRUCTURES_SUBDIR
    if not candidate.is_dir():
        raise FileNotFoundError(
            f"absolut: no {_STRUCTURES_SUBDIR}/ directory staged at {candidate}; see the absolut toolkit SETUP.md"
        )
    return candidate


def _stage_structures(source_dir: Path, filename: str, url: str | None, dest: Path) -> None:
    """Place the antigen's structures file in ``dest``, extracting a staged .zip if needed."""
    plain, archive = source_dir / filename, source_dir / f"{filename}.zip"
    if plain.is_file():
        os.symlink(plain.resolve(), dest / filename)
    elif archive.is_file():
        with zipfile.ZipFile(archive) as handle:
            member = next((name for name in handle.namelist() if Path(name).name == filename), None)
            if member is None:
                raise FileNotFoundError(f"absolut: {archive} does not contain {filename}")
            with handle.open(member) as src, (dest / filename).open("wb") as out:
                shutil.copyfileobj(src, out)
    else:
        # Without the file Absolut! recomputes every lattice structure, which upstream documents as
        # 12-50 hours per antigen, so a missing file is an error rather than a silent recompute.
        hint = f" Download it from {url} and place it there." if url else ""
        raise FileNotFoundError(
            f"absolut: precomputed structures file {filename} (or {filename}.zip) is not staged in {source_dir}.{hint}"
        )


def prepare_antigen(antigen: str, absolut_dir: str | None) -> Path:
    """Return a working directory holding the antigen's structures and interaction caches.

    The first use of an antigen extracts its structures file and lets Absolut! build its
    interaction caches (about a minute and ~200 MB per antigen). The directory is kept in the
    managed weights cache, so later calls, and concurrent workers, reuse it.

    Args:
        antigen (str): Absolut! library antigen ID.
        absolut_dir (str | None): Explicit install root holding Structures/, or None.

    Returns:
        Path: The prepared per-antigen working directory.
    """
    if antigen not in library_antigens():
        raise ValueError(f"absolut: antigen {antigen!r} is not in the Absolut! library (see `listAntigens`)")
    filename, url = structures_filename(antigen)
    source_dir = resolve_structures_dir(absolut_dir)

    def build(directory: Path) -> None:
        logger.update_status("Preparing Absolut! antigen interaction caches")
        _stage_structures(source_dir, filename, url, directory)
        _run(["singleBinding", antigen, _PRIMING_CDR3], cwd=directory)
        if not any(path.name.endswith(_COMPACT_SUFFIX) and "+" in path.name for path in directory.iterdir()):
            raise RuntimeError(f"absolut: Absolut! built no interaction cache for {antigen} in {directory}")

    cache_root = Path(require_weights_dir("absolut")) / "antigen_cache"
    cache_root.mkdir(parents=True, exist_ok=True)
    return Path(ensure_complete(cache_root / antigen, build, stage=True))


def parse_final_bindings(text: str) -> list[dict[str, Any]]:
    """Parse an Absolut! raw-binding table into one record per optimal pose.

    Args:
        text (str): Contents of ``<antigen>FinalBindings_Process_1_Of_1.txt``.

    Returns:
        list[dict[str, Any]]: Records with ``id`` (the CDR3 line ID), ``slide_index`` (0-based),
            ``cdr3``, ``best`` (Absolut!'s flag for the CDR3's best window), ``sequence``, ``energy``
            and ``structure``.
    """
    records = []
    for line in text.splitlines():
        if not line.strip() or line.startswith(("#", "ID_slide_Variant")):
            continue
        fields = line.split("\t")
        if len(fields) < 6:
            raise ValueError(f"absolut: malformed raw-binding line: {line!r}")
        # ID_slide_Variant is <line id>_<2-digit slide index><variant letter>, e.g. 42881_03b.
        line_id, _, slide_variant = fields[0].rpartition("_")
        records.append(
            {
                "id": line_id,
                "slide_index": int(slide_variant[:-1]),
                "cdr3": fields[1],
                "best": fields[2].lower() == "true",
                "sequence": fields[3],
                "energy": float(fields[4]),
                "structure": fields[5],
            }
        )
    return records


def group_slides(records: list[dict[str, Any]], cdr3_by_id: dict[str, str]) -> dict[str, list[dict[str, Any]]]:
    """Group pose records into per-window slides keyed by CDR3, pooling tied poses.

    Args:
        records (list[dict[str, Any]]): Output of :func:`parse_final_bindings`.
        cdr3_by_id (dict[str, str]): The CDR3 written under each line ID.

    Returns:
        dict[str, list[dict[str, Any]]]: For each CDR3, one slide per window with ``sequence``,
            ``start`` (1-indexed), ``energy``, ``best`` and every tied ``structures`` code.
    """
    grouped: dict[str, dict[int, dict[str, Any]]] = {}
    for record in records:
        cdr3 = cdr3_by_id[record["id"]]
        if record["cdr3"] != cdr3:
            raise ValueError(f"absolut: line {record['id']} came back as {record['cdr3']!r}, expected {cdr3!r}")
        slides = grouped.setdefault(cdr3, {})
        slide = slides.setdefault(
            record["slide_index"],
            {
                "sequence": record["sequence"],
                "start": record["slide_index"] + 1,
                "energy": record["energy"],
                "best": False,
                "structures": [],
            },
        )
        if slide["energy"] != record["energy"] or slide["sequence"] != record["sequence"]:
            raise ValueError(f"absolut: tied poses of {cdr3!r} window {record['slide_index']} disagree")
        slide["best"] = slide["best"] or record["best"]
        slide["structures"].append(record["structure"])
    return {cdr3: [slides[index] for index in sorted(slides)] for cdr3, slides in grouped.items()}


def bind(cdr3_sequences: list[str], antigen: str, num_threads: int, absolut_dir: str | None) -> dict[str, Any]:
    """Bind CDR3s to an antigen with Absolut!'s repertoire mode.

    Args:
        cdr3_sequences (list[str]): CDR3 sequences of at least 11 residues; duplicates are bound once.
        antigen (str): Absolut! library antigen ID.
        num_threads (int): Threads for the repertoire run, capped at the number of sequences.
        absolut_dir (str | None): Explicit install root holding Structures/, or None.

    Returns:
        dict[str, Any]: ``slides`` mapping each CDR3 to its per-window records.
    """
    workdir = prepare_antigen(antigen, absolut_dir)
    unique = list(dict.fromkeys(cdr3_sequences))
    cdr3_by_id = {str(index + 1): cdr3 for index, cdr3 in enumerate(unique)}
    threads = max(1, min(num_threads, len(unique)))

    # Absolut! reads the caches only from its working directory, so it runs there, with the input
    # list and every output file confined to a private subdirectory through the filename prefix.
    with tempfile.TemporaryDirectory(dir=workdir, prefix="run_") as run_dir:
        listing = Path(run_dir) / "cdr3s.txt"
        listing.write_text("".join(f"{line_id}\t{cdr3}\n" for line_id, cdr3 in cdr3_by_id.items()))
        logger.update_status("Binding CDR-H3 sequences with Absolut!")
        prefix = f"{Path(run_dir).name}/"
        _run(["repertoire", antigen, str(listing), str(threads), prefix], cwd=workdir)
        final = list(Path(run_dir).glob("*FinalBindings_Process_1_Of_1.txt"))
        if len(final) != 1:
            raise RuntimeError(f"absolut: repertoire wrote {len(final)} FinalBindings files in {run_dir}")
        slides = group_slides(parse_final_bindings(final[0].read_text()), cdr3_by_id)

    missing = [cdr3 for cdr3 in unique if cdr3 not in slides]
    if missing:
        raise RuntimeError(f"absolut: repertoire returned no bindings for {len(missing)} CDR3(s), e.g. {missing[0]!r}")
    return {"slides": slides}


def dispatch(input_dict: dict[str, Any]) -> dict[str, Any]:
    """Entry point for persistent-worker and one-shot execution."""
    operation = input_dict.get("operation")
    if operation != "bind":
        raise ValueError(f"absolut: unknown operation {operation!r}")
    return bind(
        input_dict["cdr3_sequences"],
        input_dict["antigen"],
        input_dict["num_threads"],
        input_dict.get("absolut_dir"),
    )


def to_device(device: str) -> dict[str, Any]:
    """Passthrough for the CPU-only Absolut! binary."""
    return {"success": True, "device": device, "note": "CLI tool, auto-unloads"}


def get_memory_stats() -> dict[str, Any]:
    """Report that Absolut! uses no GPU memory."""
    return {"available": False, "framework": "cpu", "note": "CPU tool"}


if __name__ == "__main__":
    if len(sys.argv) != 3:
        print(f"absolut: usage: {sys.argv[0]} <input_json_path> <output_json_path>", file=sys.stderr)
        sys.exit(1)

    with open(sys.argv[1]) as f:
        input_data = json.load(f)

    output_data = dispatch(input_data)

    with open(sys.argv[2], "w") as f:
        json.dump(output_data, f)
