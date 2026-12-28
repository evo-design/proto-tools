"""tests/tool_infra_tests/test_cli.py.

Smoke tests for the ``proto-tools`` CLI entry point. These check argument parsing,
exit codes, text and JSON output, and whether commands that mirror MCP tools
print the same results.
Behavioral coverage of the underlying functions lives in ``test_tool_docs.py``
and ``tests/modal_tests/test_mcp*.py``.

All tests invoke the CLI via the in-process ``main()`` rather than a
subprocess so they stay fast (no Python startup cost per call).
"""

from __future__ import annotations

import json
import logging
from collections.abc import Callable

import pytest

from proto_tools.cli import main
from proto_tools.mcp import tools as impl


@pytest.fixture
def run_cli(capsys: pytest.CaptureFixture[str]) -> Callable[..., tuple[int, str, str]]:
    """Invoke ``main(argv)`` and capture ``(exit_code, stdout, stderr)`` via pytest's ``capsys``.

    Uses ``capsys`` rather than ``contextlib.redirect_stdout``/``redirect_stderr`` because
    pytest's live logging (``log_cli = true``) suspends and resumes global capture on every
    emitted log record, restoring pytest's streams and clobbering manual redirects.
    """

    def _run(*argv: str) -> tuple[int, str, str]:
        capsys.readouterr()
        code = main(list(argv))
        captured = capsys.readouterr()
        return code, captured.out, captured.err

    return _run


# ── Verbs mirroring the MCP tools ───────────────────────────────────────────


@pytest.mark.parametrize(
    ("argv", "expected"),
    [
        (
            ("list", "--category", "masked_models", "--json"),
            lambda: impl.catalogue(category="masked_models", device="local"),
        ),
        (("search", "fold a protein", "--json"), lambda: impl.search_tools("fold a protein", device="local")),
        (("schema", "esm2-embedding"), lambda: impl.get_tool_schema("esm2-embedding")),
        (("example", "esmfold-prediction"), lambda: impl.get_tool_example("esmfold-prediction")),
        (("info", "esmfold-prediction"), lambda: impl.get_tool_info("esmfold-prediction")),
        (("workspace",), lambda: impl.workspace_info("local")),
    ],
    ids=lambda v: v[0] if isinstance(v, tuple) else "",
)
def test_mirrored_verb_prints_the_mcp_payload(run_cli, argv, expected) -> None:
    """The CLI returns the same payload as the MCP implementation."""
    code, out, _ = run_cli(*argv)
    assert code == 0
    assert json.loads(out) == json.loads(json.dumps(expected(), default=str))


def test_list_default_outputs_text(run_cli) -> None:
    code, out, _ = run_cli("list")
    assert code == 0
    assert "esm2-embedding" in out
    assert "[masked_models]" in out


def test_list_category_filter(run_cli) -> None:
    code, out, _ = run_cli("list", "--category", "masked_models")
    assert code == 0
    lines = [line for line in out.splitlines() if line.strip()]
    assert all("[masked_models]" in line for line in lines)
    assert any(line.startswith("esm2-embedding") for line in lines)


def test_run_reads_inputs_and_config_from_json_and_files(run_cli, tmp_path) -> None:
    example = impl.get_tool_example("random-protein-sample")
    inputs = tmp_path / "inputs.json"
    inputs.write_text(json.dumps(example))
    code, out, _ = run_cli("run", "random-protein-sample", "--inputs", f"@{inputs}", "--config", '{"seed": 7}')
    assert code == 0
    assert json.loads(out)["ok"] is True


def test_run_stdout_survives_live_logging_during_command(run_cli, monkeypatch) -> None:
    """Emitting a WARNING log inside a CLI command must not drop its JSON stdout under ``log_cli=true``."""

    def logging_run_tool(*_args, **_kwargs):
        logging.getLogger("proto_tools.test_cli").warning("simulated mid-run warning")
        return {"ok": True, "tool_key": "fake-tool"}

    monkeypatch.setattr(impl, "run_tool", logging_run_tool)
    code, out, _ = run_cli("run", "fake-tool", "--inputs", "{}")
    assert code == 0
    assert json.loads(out) == {"ok": True, "tool_key": "fake-tool"}


def test_categories_outputs_known_value(run_cli) -> None:
    code, out, _ = run_cli("categories")
    assert code == 0
    assert "masked_models" in out.splitlines()


def test_catalog_json_groups_by_category(run_cli) -> None:
    code, out, _ = run_cli("catalog", "--json")
    assert code == 0
    payload = json.loads(out)
    assert "masked_models" in payload
    assert any(item["key"] == "esm2-embedding" for item in payload["masked_models"])


# ── Agent context ───────────────────────────────────────────────────────────


def test_agent_context_prints_primer(run_cli) -> None:
    code, out, _ = run_cli("agent-context")
    assert code == 0
    assert "Input -> Config -> run_*() -> Output" in out
    assert "github.com/evo-design/proto-tools/tree/main/notes" in out


# ── Per-tool docs ───────────────────────────────────────────────────────────


def test_docs_text_includes_canonical_sections(run_cli) -> None:
    code, out, _ = run_cli("docs", "esm2-embedding")
    assert code == 0
    assert "ESM2 Embeddings" in out
    assert "Applications" in out
    assert "Usage Tips" in out
    assert "Toolkit Notes" in out


def test_docs_no_toolkit_notes_flag(run_cli) -> None:
    code, out, _ = run_cli("docs", "esm2-embedding", "--no-toolkit-notes")
    assert code == 0
    assert "Toolkit Notes" not in out


def test_docs_accepts_run_function_name(run_cli) -> None:
    code, out, _ = run_cli("docs", "run_esm2_embeddings")
    assert code == 0
    assert "esm2-embedding" in out


def test_docs_json_roundtrips_to_pydantic_payload(run_cli) -> None:
    code, out, _ = run_cli("docs", "esm2-embedding", "--json")
    assert code == 0
    payload = json.loads(out)
    assert payload["key"] == "esm2-embedding"
    assert payload["toolkit_notes"]


# ── Error paths ─────────────────────────────────────────────────────────────


def test_ambiguous_toolkit_exits_two(run_cli) -> None:
    code, _, err = run_cli("docs", "esm2")
    assert code == 2
    assert "ambiguous" in err
    assert "esm2-embedding" in err  # candidate list should be in the message


def test_unknown_identifier_exits_two(run_cli) -> None:
    code, _, err = run_cli("docs", "not-a-real-tool")
    assert code == 2
    assert "Could not resolve" in err


def test_unknown_section_exits_one(run_cli) -> None:
    code, _, err = run_cli("section", "esm2", "Nonexistent Section")
    assert code == 1
    assert "not found" in err


# ── Signature ──────────────────────────────────────────────────────────────


def test_signature_names_symbols_the_key_cannot_predict(run_cli) -> None:
    """The point of the verb: registry key 'blast-create-db' does not yield these names."""
    code, out, _ = run_cli("signature", "blast-create-db")
    assert code == 0
    assert "CreateBlastDbInput" in out  # not BlastCreateDbInput
    assert "run_create_blast_db" in out  # not run_blast_create_db
    assert "CreateBlastDbConfig" in out
    assert "CreateBlastDbOutput" in out
    assert "proto_tools.tools.sequence_alignment.blast.create_blast_db" in out


def test_signature_names_the_output_without_importing_it(run_cli) -> None:
    """Callers never construct an Output, so importing it would leave an unused name."""
    code, out, _ = run_cli("signature", "ipsae-scoring")
    assert code == 0
    imports, call = out.split("\n\nresult =", maxsplit=1)
    assert "IPSAEScoringOutput" not in imports
    assert "-> IPSAEScoringOutput" in call


def test_signature_lists_required_input_fields_only(run_cli) -> None:
    code, out, _ = run_cli("signature", "ipsae-scoring")
    assert code == 0
    assert "IPSAEScoringInput(structure=..., binder_chain=..., target_chains=...)" in out


def test_signature_stays_small_for_a_tool_with_a_huge_example(run_cli) -> None:
    """Cost is fixed, not proportional to the example payload.

    borzoi's example input is a 524,288 bp window (the model context length, enforced by
    ``BorzoiInput``), so a signature that rendered any of it would blow past this bound.
    """
    code, signature, _ = run_cli("signature", "borzoi-prediction")
    assert code == 0
    assert len(signature) < 1024


def test_signature_json_carries_symbols_and_modules(run_cli) -> None:
    code, out, _ = run_cli("signature", "blast-create-db", "--json")
    assert code == 0
    payload = json.loads(out)
    assert payload["input_class"] == "CreateBlastDbInput"
    assert payload["run_function"] == "run_create_blast_db"
    assert payload["output_class"] == "CreateBlastDbOutput"
    assert payload["required_input_fields"] == ["fasta"]
    assert payload["modules"]["input_class"].startswith("proto_tools.tools.")


@pytest.mark.extensive
def test_signature_parses_and_imports_resolve_for_every_tool(run_cli) -> None:
    """Every rendered signature is valid Python whose imports bind the names it uses."""
    import ast

    from proto_tools.tools.tool_registry import ToolRegistry

    specs = {s.key: s for s in [*ToolRegistry.list_cpu_tools(), *ToolRegistry.list_gpu_tools()]}
    failures: list[str] = []
    for key, spec in sorted(specs.items()):
        code, out, _ = run_cli("signature", key)
        if code != 0:
            failures.append(f"{key}: exit {code}")
            continue
        try:
            tree = ast.parse(out)
        except SyntaxError as exc:
            failures.append(f"{key}: {exc}")
            continue
        imports = [node for node in tree.body if isinstance(node, ast.Import | ast.ImportFrom)]
        namespace: dict[str, object] = {}
        try:
            exec(compile(ast.Module(body=imports, type_ignores=[]), "<generated>", "exec"), namespace)  # noqa: S102
        except Exception as exc:
            failures.append(f"{key}: {type(exc).__name__}: {exc}")
            continue
        failures.extend(
            f"{key}: emitted import did not bind {symbol}"
            for symbol in (spec.input_model.__name__, spec.config_model.__name__, spec.function.__name__)
            if symbol not in namespace
        )

    assert not failures, "signatures with unusable imports:\n" + "\n".join(failures)


# ── example --as-python ────────────────────────────────────────────────────


def test_example_as_python_runs_verbatim(run_cli) -> None:
    """The emitted snippet is executable as-is, not just syntactically valid."""
    code, out, _ = run_cli("example", "random-protein-sample", "--as-python")
    assert code == 0

    namespace: dict[str, object] = {}
    exec(out, namespace)  # noqa: S102 -- executing our own generated snippet is the assertion
    assert namespace["result"].success is True  # type: ignore[union-attr]


def test_example_as_python_names_symbols_the_key_cannot_predict(run_cli) -> None:
    """The point of the flag: registry key 'blast-create-db' does not yield these names."""
    code, out, _ = run_cli("example", "blast-create-db", "--as-python")
    assert code == 0
    assert "CreateBlastDbInput" in out  # not BlastCreateDbInput
    assert "run_create_blast_db" in out  # not run_blast_create_db
    assert "CreateBlastDbConfig" in out


# ── Example notebook ───────────────────────────────────────────────────────


def test_notebook_renders_markdown_and_code_fences(run_cli) -> None:
    code, out, _ = run_cli("notebook", "esm2-embedding")
    assert code == 0
    assert out.startswith("# example notebook:")
    assert "example.ipynb" in out
    assert "```python" in out


def test_notebook_missing_notebook_exits_one(run_cli) -> None:
    code, _, err = run_cli("notebook", "mmseqs2-clustering")
    assert code == 1
    assert "No example notebook found" in err


# ── Model doc verbs ────────────────────────────────────────────────────────


@pytest.mark.parametrize("verb", ["input", "config", "output"])
def test_model_doc_verbs(run_cli, verb: str) -> None:
    code, out, _ = run_cli(verb, "esm2-embedding")
    assert code == 0
    assert "ESM2Embeddings" in out
    if verb == "output":  # the results' own fields, not just the list type holding them
        assert "SequenceEmbedding:" in out and "mean_embedding" in out


# ── doctor ─────────────────────────────────────────────────────────────────


def _modal_auth(monkeypatch, tmp_path, *, found: bool, accepted: bool = True, from_env_vars: bool = False) -> None:
    """Pin Modal's credential state, so doctor is tested against it and not against this host.

    ``found`` is what ``from_env`` decides from the environment alone; ``accepted`` is what the
    server says about the token. They fail separately and are reported separately.
    """
    import modal
    from modal.exception import AuthError

    def from_env(*args, **kwargs):
        if not found:
            raise AuthError("Token missing.")
        return modal.Client

    def hello(*args, **kwargs):
        if not accepted:
            raise AuthError("Token not found")

    monkeypatch.setattr(modal.Client, "from_env", from_env)
    monkeypatch.setattr(modal.Client, "hello", hello)
    monkeypatch.setattr("proto_tools.utils.modal_status.deployed_apps", lambda: {"proto-tools-esm2"})
    monkeypatch.setenv("MODAL_CONFIG_PATH", str(tmp_path / "absent.toml"))
    for var in ("MODAL_TOKEN_ID", "MODAL_TOKEN_SECRET"):
        if from_env_vars:
            monkeypatch.setenv(var, "placeholder")
        else:
            monkeypatch.delenv(var, raising=False)


def test_doctor_names_both_environment_variables_when_no_credential_is_found(run_cli, monkeypatch, tmp_path) -> None:
    """The remedy is the whole point of the verb: `modal token new` is unactionable in a sandbox."""
    _modal_auth(monkeypatch, tmp_path, found=False)
    code, out, _ = run_cli("doctor", "--json")

    payload = json.loads(out)
    assert code == 1
    assert all(var in payload["remedies"][0] for var in ("MODAL_TOKEN_ID", "MODAL_TOKEN_SECRET"))
    assert "not found" in payload["checks"]["modal auth"]
    assert "workspace" not in payload["checks"], "nothing may claim a workspace it could not reach"


def test_doctor_separates_a_rejected_token_from_a_missing_one(run_cli, monkeypatch, tmp_path) -> None:
    """A revoked token satisfies `from_env` and fails every real call; reporting it OK is the bug."""
    _modal_auth(monkeypatch, tmp_path, found=True, accepted=False, from_env_vars=True)
    code, out, _ = run_cli("doctor", "--json")

    payload = json.loads(out)
    assert code == 1
    assert "rejected" in payload["checks"]["modal auth"]
    assert "workspace" not in payload["checks"]
    assert "revoked" in payload["remedies"][0], "a found-but-refused token needs a different fix"


def test_doctor_reports_which_mechanism_authenticated(run_cli, monkeypatch, tmp_path) -> None:
    """Which of the three mechanisms was used is the fact that ends the diagnosis."""
    _modal_auth(monkeypatch, tmp_path, found=True, from_env_vars=True)
    code, out, _ = run_cli("doctor")

    assert code == 0
    assert "OK via MODAL_TOKEN_ID/MODAL_TOKEN_SECRET" in out
    assert "proto-tools-esm2" in out, "deployed apps are listed so the caller sees what is reachable"
