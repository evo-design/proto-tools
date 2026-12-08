"""tests/style_consistency_tests/test_links_services.py.

Every toolkit that calls a remote service names it in ``links.yaml`` under ``services``.

A tool failure a remote service caused is reported as ``ProviderUnavailableError``, naming the
service found for the failed host in these maps. A host no toolkit declares is reported by its
bare hostname, which tells a reader far less than "Ensembl" or "NCBI BLAST" does.

``sequence-fetch`` has no ``links.yaml`` of its own: it calls services the NCBI, PDB, and UniProt
toolkits already declare, and the lookup reads every toolkit's map.
"""

from __future__ import annotations

import re
from pathlib import Path

import pytest
import yaml

from proto_tools.tools.tool_registry import TOOLS_DIR, _packaged_toolkit_names

_HOSTNAME = re.compile(r"^[a-z0-9-]+(\.[a-z0-9-]+)+$")

_TOOLKITS = list(_packaged_toolkit_names().values())


def _services(toolkit_dir: Path) -> object:
    links = toolkit_dir / "links.yaml"
    if not links.exists():
        return None
    data = yaml.safe_load(links.read_text())
    return data.get("services") if isinstance(data, dict) else None


def _builds_http_session(toolkit_dir: Path) -> bool:
    return any("build_http_session(" in path.read_text() for path in toolkit_dir.glob("*.py"))


#: Toolkits that must declare ``services`` (they build an HTTP session), plus any that declare it anyway.
_CHECKED = sorted(d for d in _TOOLKITS if _builds_http_session(d) or _services(d) is not None)


@pytest.mark.parametrize("toolkit_dir", _CHECKED, ids=lambda d: d.name)
def test_toolkits_name_their_services(toolkit_dir: Path):
    """``services`` maps each service's name to a list of its hosts, wherever it is declared.

    A toolkit with a ``links.yaml`` that builds an HTTP session must declare it.
    """
    if not (toolkit_dir / "links.yaml").exists():
        pytest.skip(f"{toolkit_dir.name} has no links.yaml; its hosts must be declared by the toolkits it calls")
    services = _services(toolkit_dir)
    assert isinstance(services, dict) and services, (
        f"{toolkit_dir.relative_to(TOOLS_DIR)}/links.yaml: add a `services:` map from each service's name to its hosts"
    )
    for name, hosts in services.items():
        assert isinstance(name, str) and name.strip(), f"{toolkit_dir.name}: every service needs a name"
        assert isinstance(hosts, list) and hosts, f"{toolkit_dir.name}: {name} needs a list of its hosts"
        for host in hosts:
            assert isinstance(host, str) and _HOSTNAME.match(host), (
                f"{toolkit_dir.name}: {host!r} is not a bare hostname"
            )


def test_a_host_has_one_name_across_toolkits():
    """Two toolkits calling the same host must agree on its name, or the error would depend on lookup order."""
    names: dict[str, set[str]] = {}
    for toolkit_dir in _TOOLKITS:
        services = _services(toolkit_dir)
        if isinstance(services, dict):
            for name, hosts in services.items():
                for host in hosts if isinstance(hosts, list) else []:
                    names.setdefault(host, set()).add(name)
    conflicts = {host: sorted(found) for host, found in names.items() if len(found) > 1}
    assert not conflicts, f"hosts named differently across toolkits: {conflicts}"
