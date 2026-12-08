"""tests/tool_infra_tests/test_provider_errors.py.

A tool failure a third-party service caused is raised (or captured) as ProviderUnavailableError,
naming the service from the toolkits' ``links.yaml`` ``services`` maps; anything else is untouched.
"""

from __future__ import annotations

import pickle
from collections.abc import Callable
from typing import Any

import pytest
import requests
import yaml
from pydantic import Field
from urllib3.exceptions import MaxRetryError, ResponseError

from proto_tools.tools import tool_registry
from proto_tools.tools.tool_registry import ToolRegistry, tool
from proto_tools.utils import BaseConfig, DeadlineExceededError, ProviderUnavailableError
from proto_tools.utils.tool_io import BaseToolInput
from tests.tool_infra_tests.test_export_functionality import MockToolOutputBase

_KEY = "provider-error-probe"
_ENSEMBL = "https://rest.ensembl.org/vep/human/hgvs"


class _ProbeInput(BaseToolInput):
    """Inputs for the provider-error stand-in tool."""

    query: str = Field(default="q", description="Query string")


class _ProbeOutput(MockToolOutputBase):
    """Outputs for the provider-error stand-in tool."""


def _request(url: str = _ENSEMBL) -> requests.PreparedRequest:
    return requests.Request("GET", url).prepare()


def _http_error(status: int, url: str = _ENSEMBL) -> requests.HTTPError:
    response = requests.Response()
    response.status_code = status
    response.url = url
    return requests.HTTPError(f"{status} error", response=response)


def _retry_error() -> requests.exceptions.RetryError:
    reason = ResponseError("too many 500 error responses")
    return requests.exceptions.RetryError(MaxRetryError(None, _ENSEMBL, reason), request=_request())  # type: ignore[arg-type]


def _deadline_after(cause: BaseException) -> DeadlineExceededError:
    try:
        raise DeadlineExceededError("Timed out polling: the tool's timeout elapsed") from cause
    except DeadlineExceededError as timed_out:
        return timed_out


@pytest.fixture
def probe(monkeypatch) -> Any:
    """Register a tool that raises whatever the test hands it; yield a setter for that error."""
    monkeypatch.setattr(tool_registry, "RETRY_DELAY", 0.0)
    raised: dict[str, BaseException] = {}

    @tool(
        key=_KEY,
        label="Provider Error Probe",
        category="testing",
        input_class=_ProbeInput,
        config_class=BaseConfig,
        output_class=_ProbeOutput,
        description="Stand-in tool for provider error tests",
        uses_gpu=False,
        example_input=_ProbeInput,
    )
    def _run(inputs: _ProbeInput, config: BaseConfig, instance: Any = None) -> _ProbeOutput:
        raise raised["error"]

    def raise_with(error: BaseException) -> Callable[[], Any]:
        raised["error"] = error
        return lambda: ToolRegistry.get(_KEY).function(_ProbeInput(), BaseConfig())

    yield raise_with
    ToolRegistry._registry.pop(_KEY, None)


@pytest.mark.parametrize(
    ("make_error", "expected"),
    [
        pytest.param(_retry_error, ("Ensembl", "rest.ensembl.org", "HTTP 500"), id="5xx-retries-exhausted"),
        pytest.param(
            lambda: requests.ConnectionError("refused", request=_request()),
            ("Ensembl", "rest.ensembl.org", "could not be reached"),
            id="connection-error-after-wrapper-retries",
        ),
        pytest.param(
            lambda: requests.ReadTimeout("read timed out", request=_request()),
            ("Ensembl", "rest.ensembl.org", "did not answer"),
            id="timeout",
        ),
        pytest.param(lambda: _http_error(502), ("Ensembl", "rest.ensembl.org", "HTTP 502"), id="5xx-from-tool-code"),
        pytest.param(
            lambda: _deadline_after(_http_error(503, "https://blast.ncbi.nlm.nih.gov/Blast.cgi")),
            ("NCBI BLAST", "blast.ncbi.nlm.nih.gov", "HTTP 503"),
            id="deadline-after-a-failing-poll",
        ),
        pytest.param(
            lambda: _http_error(500, "https://api.example.invalid/x"),
            ("api.example.invalid", "api.example.invalid", "HTTP 500"),
            id="undeclared-host-is-named-by-host",
        ),
        pytest.param(lambda: _http_error(404), None, id="4xx-is-the-request"),
        pytest.param(lambda: ValueError("bad input"), None, id="non-http-error"),
        pytest.param(
            lambda: _deadline_after(requests.ReadTimeout("clamped", request=_request())),
            None,
            id="timeout-under-the-tools-own-deadline",
        ),
    ],
)
@pytest.mark.parametrize("capture", ["0", "1"])
def test_provider_failures_are_named_and_others_pass_through(probe, monkeypatch, capture, make_error, expected):
    monkeypatch.setenv("PROTO_CAPTURE_ERRORS", capture)
    error = make_error()
    run = probe(error)

    if capture == "1":
        first = run().errors[0]
        if expected is None:
            assert not first.startswith("ProviderUnavailableError")
        else:
            service, host, detail = expected
            assert first.startswith(f"ProviderUnavailableError: {service}")
            assert host in first and detail in first
        return

    if expected is None:
        with pytest.raises(type(error)) as raised:
            run()
        assert raised.value is error
        return
    service, host, detail = expected
    with pytest.raises(ProviderUnavailableError) as raised:
        run()
    assert (raised.value.service, raised.value.host) == (service, host)
    assert detail in raised.value.detail
    assert "not with the request" in str(raised.value)
    assert raised.value.__cause__ is error


def test_the_error_pickles_round_trip():
    error = ProviderUnavailableError("Ensembl", "rest.ensembl.org", "it returned a server error (HTTP 500)")
    restored = pickle.loads(pickle.dumps(error))  # noqa: S301 -- our own object, round-tripped
    assert (restored.service, restored.host, restored.detail, str(restored)) == (
        error.service,
        error.host,
        error.detail,
        str(error),
    )


@pytest.mark.parametrize("hosts", ["api.example.org", 7, None], ids=["bare-string", "int", "empty"])
def test_a_malformed_services_entry_is_skipped_not_raised(tmp_path, hosts):
    """The map is read while a tool failure is handled, so a bad entry must not mask that failure."""
    from proto_tools.tools.tool_registry import _declared_services

    links = tmp_path / "links.yaml"
    links.write_text(yaml.safe_dump({"services": {"My API": hosts, "Good API": ["good.example.org"]}}))

    assert _declared_services(links) == {"good.example.org": "Good API"}
