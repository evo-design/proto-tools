"""tests/tool_infra_tests/test_colabfold_helper.py.

Tests for the resident-server lifecycle in ``standalone_helpers.colabfold``, against a stdlib fake
``cf-af3`` that speaks the real binary's ``--serve`` / ``--server`` protocol: a server that dies is
restarted, one that dies during a fold fails the fold at once, a changed model starts a new one, a
failed start or fold says why, concurrent first starts take turns, and a worker stopped with SIGTERM,
even mid-start, removes its server's files. Temp files live behind a symlink, as on macOS, where the
binary prints its directory resolved.
"""

from __future__ import annotations

import json
import os
import signal
import subprocess
import sys
import textwrap
import threading
import time
from pathlib import Path

import pytest

import proto_tools.utils.standalone_helpers_source.standalone_helpers.colabfold as colabfold

_HELPERS_ROOT = Path(colabfold.__file__).resolve().parents[1]

# Startup prints a line containing "serving" before the ready line, as a weights path might.
# Two servers starting at once in one weights dir fail, as some cf-af3 builds do when unpacking weights.
_FAKE_CF_AF3 = """#!{python}
import json, os, sys, time
from pathlib import Path

args = dict(arg[2:].split("=", 1) for arg in sys.argv[1:] if "=" in arg)
if "serve" in args:
    if os.environ.get("FAKE_CF_FAIL"):
        print("bad weights", flush=True)
        sys.exit(3)
    print("preserving caches", flush=True)
    caches = {{name: os.environ.get(name) for name in ("XDG_CACHE_HOME", "CUDA_CACHE_PATH")}}
    (Path(args["weights-dir"]) / "server_env.json").write_text(json.dumps(caches))
    time.sleep(float(os.environ.get("FAKE_CF_STARTUP_SECONDS", "0")))
    starting = Path(args["weights-dir"]) / ".starting"
    try:
        fd = os.open(starting, os.O_CREAT | os.O_EXCL)
    except FileExistsError:
        print("cannot write weights", flush=True)
        sys.exit(1)
    time.sleep(0.5)
    (Path(args["serve"]) / "pid").write_text(str(os.getpid()))
    os.close(fd)
    starting.unlink()
    print(f"af3: serving {{os.path.realpath(args['serve'])}}", flush=True)
    while not (Path(args["serve"]) / "crash.job").exists():
        time.sleep(0.05)
    print("out of device memory", flush=True)
    os.kill(os.getpid(), 9)
if os.environ.get("FAKE_CF_FOLD_FAIL"):
    print("bad job", flush=True)
    sys.exit(2)
def serving():  # as the real client checks: true of a dead server its parent has not reaped
    try:
        os.kill(int((Path(args["server"]) / "pid").read_text()), 0)
    except (OSError, ValueError):
        return False
    return True
if not serving():
    print(f"Error: the cf-af3 that served {{args['server']}} has stopped", flush=True)
    sys.exit(1)
if os.environ.get("FAKE_CF_SERVER_CRASH"):
    (Path(args["server"]) / "crash.job").touch()
    while serving():
        time.sleep(0.05)
    print(f"Error: the cf-af3 serving {{args['server']}} stopped during this fold", flush=True)
    sys.exit(1)
out = Path(args["out"])
fmt = out.suffix
inputs = {{flag: [Path(path).read_text() for path in args[flag].split(",")] for flag in ("a3m", "paired-a3m") if flag in args}}
samples = int(args.get("samples", 1))
seeds = args["seeds"].split(",") if "seeds" in args else [args.get("seed", "0")]
pairs = [(seed, index) for seed in seeds for index in range(samples)]
names = [f"seed{{seed}}_sample{{index}}" if len(seeds) > 1 else f"sample{{index}}" for seed, index in pairs]
stems = [out.stem] + ([f"{{out.stem}}_{{name}}" for name in names] if len(names) > 1 else [])
scores = [float(score) for score in os.environ.get("FAKE_CF_RANKING", "").split(",") if score]
scores = scores + [0.5] * (len(pairs) - len(scores))
if len(names) > 1:  # rows in the seed order given, which need not be the order they sort in
    rows = ["seed,sample,ranking_score"] + [f"{{seed}},{{index}},{{scores[at]!r}}" for at, (seed, index) in enumerate(pairs)]
    (out.parent / f"{{out.stem}}_ranking_scores.csv").write_text("\\n".join(rows) + "\\n")
for index, stem in enumerate(stems):
    (out.parent / f"{{stem}}{{fmt}}").write_text("data_fold")
    for suffix in ("_confidences.json", "_summary_confidences.json"):
        # cf-af3 prints the score into every summary with "%.2f", losing the precision its CSV keeps.
        report = {{"args": args, "xdg": os.environ.get("XDG_CACHE_HOME"), "sample": index - 1, "inputs": inputs,
                  "ranking_score": float(f"{{scores[max(index - 1, 0)]:.2f}}")}}
        (out.parent / f"{{stem}}{{suffix}}").write_text(json.dumps(report))
"""


@pytest.fixture
def fake_colabfold(tmp_path, monkeypatch):
    """Install the fake ``cf-af3`` and point the helper's weights and temp files into ``tmp_path``."""
    root, weights, tmp = tmp_path / "colabfold", tmp_path / "weights", tmp_path / "tmp"
    for path in (root / "bin", weights, tmp):
        path.mkdir(parents=True)
    (tmp_path / "tmp-link").symlink_to(tmp)
    binary = root / "bin" / "cf-af3"
    binary.write_text(_FAKE_CF_AF3.format(python=sys.executable))
    binary.chmod(0o755)
    monkeypatch.setattr(colabfold, "install_root", lambda: root)
    monkeypatch.setattr(colabfold, "require_weights_dir", lambda _key: str(weights))
    monkeypatch.setenv("TMPDIR", str(tmp_path / "tmp-link"))
    monkeypatch.setattr(colabfold.tempfile, "tempdir", None)  # re-read TMPDIR
    sigterm = signal.getsignal(signal.SIGTERM)  # the first fold installs the helper's handler
    yield tmp
    colabfold.stop()
    signal.signal(signal.SIGTERM, sigterm)


def _samples(
    model: str = "boltz2",
    flags: list[str] | None = None,
    suffix: str = ".cif",
    input_files: dict[str, list[str]] | None = None,
) -> list[dict]:
    return colabfold.fold(
        {"name": "job"},
        toolkit="boltz2",
        binary="cf-af3",
        model=model,
        device="cpu",
        flags=flags,
        suffix=suffix,
        input_files=input_files,
    )


def _fold(model: str = "boltz2") -> dict:
    (sample,) = _samples(model)
    return sample


def test_every_sample_is_returned_in_order(fake_colabfold):
    """cf-af3 also writes its own pick of the samples, by AlphaFold 3's score; ranking is the caller's."""
    samples = _samples(flags=["--samples=11"])
    assert [sample["summary"]["sample"] for sample in samples] == list(range(11))


def test_every_seeds_samples_are_returned(fake_colabfold):
    """Several seeds each write their own samples, named for the seed."""
    samples = _samples(flags=["--seeds=11,3", "--samples=2"])
    assert [sample["summary"]["sample"] for sample in samples] == [2, 3, 0, 1]  # seed 3's, then seed 11's


#: ``fold_ranking_scores.csv`` from one real 5-sample fold, whose summaries all read ``0.03``.
_REAL_SCORES = (
    0.032737578386440876,
    0.032953649489209057,
    0.032552054617553949,
    0.032894403617829082,
    0.032689826032146811,
)


def test_the_best_sample_is_the_one_the_ranking_scores_file_ranks_first(fake_colabfold, monkeypatch):
    """Ranking on the summary would take sample 0 of a 0.03 tie; the CSV separates them."""
    monkeypatch.setenv("FAKE_CF_RANKING", ",".join(repr(score) for score in _REAL_SCORES))
    samples = _samples(flags=["--samples=5"])
    assert [sample["summary"]["ranking_score"] for sample in samples] == [0.03] * 5, "cf-af3 rounds every summary"
    assert [sample["ranking_score"] for sample in samples] == list(_REAL_SCORES)
    assert samples.index(max(samples, key=lambda sample: sample["ranking_score"])) == 1


def test_a_ranking_score_belongs_to_its_own_seed_and_sample(fake_colabfold, monkeypatch):
    """A CSV whose rows are not in sorted order is matched by (seed, sample), not by position."""
    monkeypatch.setenv("FAKE_CF_RANKING", "0.111,0.112,0.221,0.222")  # seed 11's samples, then seed 3's
    samples = _samples(flags=["--seeds=11,3", "--samples=2"])
    assert [sample["summary"]["sample"] for sample in samples] == [2, 3, 0, 1]  # seed 3's, then seed 11's
    assert [sample["ranking_score"] for sample in samples] == [0.221, 0.222, 0.111, 0.112]


def test_one_sample_keeps_the_score_from_its_summary(fake_colabfold, monkeypatch):
    """A single sample gets no CSV, so the rounded summary score is the only one cf-af3 wrote."""
    monkeypatch.setenv("FAKE_CF_RANKING", "0.4567")
    (sample,) = _samples()
    assert sample["ranking_score"] == 0.46


@pytest.mark.parametrize(
    "contents",
    [
        pytest.param(None, id="no file at all"),
        pytest.param("seed,sample,ranking_score\n", id="a header and no rows"),
        pytest.param("seed,sample,ranking_score\n101,0,0.03\n", id="fewer rows than samples"),
        pytest.param("seed,sample,score\n101,0,0.03\n101,1,0.04\n", id="no ranking_score column"),
        pytest.param("seed,sample,ranking_score\n101,0,high\n101,1,0.04\n", id="a score that is not a number"),
        pytest.param("seed,sample,ranking_score\nfirst,0,0.03\nfirst,1,0.04\n", id="a seed that is not a number"),
    ],
)
def test_a_ranking_file_that_cannot_be_used_leaves_the_rounded_scores(tmp_path, contents):
    """Nothing here is worth failing a finished fold over, so each falls back to the summary's score."""
    if contents is not None:
        (tmp_path / "fold_ranking_scores.csv").write_text(contents)
    assert colabfold._ranking_scores(tmp_path, 2) == [None, None]


def test_one_sample_expects_no_ranking_file(tmp_path):
    """cf-af3 writes the CSV only for several samples or seeds, so its absence is not a problem."""
    assert colabfold._ranking_scores(tmp_path, 1) == [None]


def test_the_alignments_go_in_the_files_the_flags_name(fake_colabfold):
    """A port reading alignments from files takes one path per chain copy, in the job's chain order."""
    (sample,) = _samples(input_files={"a3m": ["chain one", "chain two"], "paired-a3m": []})
    args = sample["summary"]["args"]
    assert [Path(path).name for path in args["a3m"].split(",")] == ["a3m-0.a3m", "a3m-1.a3m"]
    assert sample["summary"]["inputs"]["a3m"] == ["chain one", "chain two"]
    assert "paired-a3m" not in args, "a flag with no files must not reach the binary"


def test_a_port_that_writes_pdb_reads_its_samples_back(fake_colabfold):
    """``cf-af2`` and ``cf-ef2`` write PDB on every build, so the suffix asked for is the one read back."""
    (single,) = _samples(suffix=".pdb")
    assert (single["structure"], Path(single["summary"]["args"]["out"]).suffix) == ("data_fold", ".pdb")
    samples = _samples(flags=["--samples=2"], suffix=".pdb")
    assert [sample["summary"]["sample"] for sample in samples] == [0, 1]


def test_a_dead_server_is_restarted(fake_colabfold):
    assert _fold()["structure"] == "data_fold"
    first = colabfold._server
    first.process.kill()
    first.process.wait()
    assert _fold()["structure"] == "data_fold"
    assert colabfold._server is not first
    assert not first.dir.exists()


def test_the_client_keeps_its_files_in_the_toolkits_folder(fake_colabfold):
    """The client featurises the job itself, so it takes the server's file flags and variables."""
    files = fake_colabfold.parent / "weights" / "colabfold"
    client = _fold()["summary"]
    assert (client["args"]["weights-dir"], client["args"]["ccd-dir"]) == (str(files), str(files / "ccd"))
    assert client["xdg"] == str(files / "cache")


def test_the_toolkits_caches_win_over_the_hosts(fake_colabfold, monkeypatch):
    """A host that already sets the cache variables must not pull the server's caches out of the toolkit's folder."""
    monkeypatch.setenv("XDG_CACHE_HOME", "/host/xdg")
    monkeypatch.setenv("CUDA_CACHE_PATH", "/host/nv")
    files = fake_colabfold.parent / "weights" / "colabfold"
    client = _fold()["summary"]
    server = json.loads((files / "server_env.json").read_text())
    assert server == {"XDG_CACHE_HOME": str(files / "cache"), "CUDA_CACHE_PATH": str(files / "cuda-cache")}
    assert client["xdg"] == str(files / "cache")


def test_another_model_gets_its_own_server(fake_colabfold):
    _fold()
    first = colabfold._server
    _fold("protenix2")
    assert colabfold._server.signature[2] == "protenix2"
    assert first.exit_status is not None and not first.dir.exists()


def test_a_failed_fold_says_why(fake_colabfold, monkeypatch):
    _fold()
    monkeypatch.setenv("FAKE_CF_FOLD_FAIL", "1")
    with pytest.raises(RuntimeError, match="cf-af3 fold failed with status 2:\nbad job"):
        _fold()


def test_a_server_that_dies_during_a_fold_fails_the_fold(fake_colabfold, monkeypatch):
    """The client waits on a dead server until the worker, its parent, reaps it."""
    _fold()
    monkeypatch.setenv("FAKE_CF_SERVER_CRASH", "1")
    errors: list[BaseException] = []

    def fold() -> None:
        try:
            _fold()
        except RuntimeError as exc:
            errors.append(exc)

    thread = threading.Thread(target=fold, daemon=True)
    thread.start()
    thread.join(timeout=30)
    assert not thread.is_alive(), "the fold is still waiting on a dead server"
    (error,) = errors
    assert "stopped during this fold" in str(error)
    assert "server exited with status -9 (killed, often out of memory)" in str(error)
    assert "out of device memory" in str(error)


def _unmappable_device(device: str) -> dict[str, str]:
    raise ValueError(f"cannot map {device}")


@pytest.mark.parametrize("failure", ["binary", "device"])
def test_a_failed_start_leaves_nothing_behind(fake_colabfold, monkeypatch, failure):
    if failure == "binary":
        monkeypatch.setenv("FAKE_CF_FAIL", "1")
        error, match = RuntimeError, "exited with status 3 before serving:\nbad weights"
    else:
        monkeypatch.setattr(colabfold, "get_subprocess_device_env", _unmappable_device)
        error, match = ValueError, "cannot map cpu"
    with pytest.raises(error, match=match):
        _fold()
    assert colabfold._server is None
    assert not list(fake_colabfold.iterdir())


def test_concurrent_first_starts_take_turns(fake_colabfold):
    servers: list[colabfold._Server] = []
    errors: list[BaseException] = []

    def start() -> None:
        try:
            servers.append(colabfold._Server("boltz2", "cf-af3", "boltz2", "cpu", ()))
        except BaseException as exc:
            errors.append(exc)

    threads = [threading.Thread(target=start) for _ in range(2)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    for server in servers:
        server.stop()
    assert not errors, errors
    assert len(servers) == 2


@pytest.mark.parametrize("during", ["startup", "idle"])
def test_sigterm_removes_the_servers_files(fake_colabfold, during):
    worker = textwrap.dedent(
        f"""
        import sys, time
        sys.path.insert(0, {str(_HELPERS_ROOT)!r})
        from pathlib import Path
        from standalone_helpers import colabfold
        colabfold.install_root = lambda: Path({str(fake_colabfold.parent / "colabfold")!r})
        colabfold.require_weights_dir = lambda _key: {str(fake_colabfold.parent / "weights")!r}
        colabfold.fold({{"name": "job"}}, toolkit="boltz2", binary="cf-af3", model="boltz2", device="cpu")
        print("FOLDED", flush=True)
        time.sleep(60)
        """
    )
    env = {**os.environ, "FAKE_CF_STARTUP_SECONDS": "60" if during == "startup" else "0"}
    proc = subprocess.Popen(
        [sys.executable, "-c", worker], stdout=subprocess.PIPE, text=True, env=env, start_new_session=True
    )
    try:
        if during == "startup":
            # Once the binary writes its file, the worker is inside the server's startup, not still before it.
            deadline = time.monotonic() + 30
            started = fake_colabfold.parent / "weights" / "colabfold" / "server_env.json"
            while time.monotonic() < deadline and not started.exists():
                time.sleep(0.1)
        else:
            assert proc.stdout is not None and proc.stdout.readline().strip() == "FOLDED"
        assert list(fake_colabfold.iterdir())
        os.killpg(proc.pid, signal.SIGTERM)  # as PersistentWorker.stop() does
        proc.wait(timeout=30)
        assert not list(fake_colabfold.iterdir())
    finally:
        if proc.poll() is None:
            os.killpg(proc.pid, signal.SIGKILL)
            proc.wait()


@pytest.mark.parametrize(("target", "stopped"), [("cuda:0", False), ("cuda:1", True), ("cpu", True)])
def test_a_move_off_the_servers_device_frees_it(fake_colabfold, target, stopped):
    colabfold.fold({"name": "job"}, toolkit="boltz2", binary="cf-af3", model="boltz2", device="cuda:0")
    server = colabfold._server
    assert colabfold.to_device(target) == {"success": True, "device": target}
    assert (colabfold._server is None, server.exit_status is not None) == (stopped, stopped)
