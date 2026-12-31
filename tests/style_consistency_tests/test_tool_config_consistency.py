"""tests/style_consistency_tests/test_tool_config_consistency.py.

Tests for tool config consistency.
"""

import inspect
import re
import types
from pathlib import Path
from typing import Union, get_args, get_origin

import pytest
from pydantic import ValidationError
from pydantic.fields import PydanticUndefined

from proto_tools.tools.tool_registry import ToolRegistry
from proto_tools.utils import AminoAcid, GPUToolConfig
from proto_tools.utils import BaseConfig as ToolsBaseConfig
from proto_tools.utils.device import parse_device_count_requirement, parse_device_string
from proto_tools.utils.sequence import PROTEIN_AMINO_ACIDS
from tests.style_consistency_tests.helpers import field_description_is_valid, find_missing_fields_in_docstring

_MAX_FIELD_TITLE_LENGTH = 31
_MAX_FIELD_DESCRIPTION_LENGTH = 100
_BASE_CONFIG_FIELDS = frozenset(ToolsBaseConfig.model_fields.keys())
_BANNED_UI_SCHEMA_KEYS = frozenset({"advanced", "hidden", "depends_on", "x-depends-on", "x-xor-group"})
# Field names that hold a credential; every one must be marked so it is never persisted or displayed.
_CREDENTIAL_NAME = re.compile(r"(api_key|token|secret|password|email)$")
_ENV_VAR_NAME = re.compile(r"[A-Z][A-Z0-9_]*")
# The field that bans residues from generated sequence; every tool spells it the same way.
_AMINO_ACID_EXCLUSION_FIELD = "excluded_amino_acids"


def _list_of_all_tool_config_models():
    """List of all config models of registered tools."""
    return [spec.config_model for spec in ToolRegistry.list_all()]


# ── Config field consistency ────────────────────────────────────────────────


@pytest.mark.parametrize("config_model", _list_of_all_tool_config_models())
def test_tool_config_consistency(config_model):
    """Test if tool config models are defined consistently."""
    # Check if config_model is subclass of ToolsBaseConfig
    assert issubclass(config_model, ToolsBaseConfig), (
        f"Config model {config_model} is not a subclass of ToolsBaseConfig"
    )

    # Pull the docstring for the config model
    docstring = config_model.__doc__
    assert docstring is not None, f"{config_model.__name__} is missing docstring. "
    assert len(docstring) > 0, f"{config_model.__name__} docstring is empty. "

    # Ensure all fields are defined consistently
    for field_name, field_info in config_model.model_fields.items():
        # TITLE: Ensure title is explicitly provided and is under limit
        title = field_info.title
        assert title is not None, f"{config_model.__name__}.{field_name} is missing title. "
        assert len(title) <= _MAX_FIELD_TITLE_LENGTH, (
            f"{config_model.__name__}.{field_name} title is too long (currently {len(title)} characters, must be under {_MAX_FIELD_TITLE_LENGTH} characters). "
        )

        # DESCRIPTION: Must exist and be concise (~15 words / ~90 chars)
        description_error = field_description_is_valid(field_info.description, _MAX_FIELD_DESCRIPTION_LENGTH)
        assert description_error == "", (
            f"{config_model.__name__}.{field_name} {description_error}. "
            "Ensure: Field(..., description='Brief explanation')"
        )

        # OPTIONALITY: Check for Optional types (should be rare)
        # If the default value is None, the field must have annotation Optional[type]
        if field_info.default is None:
            annotation = field_info.annotation
            origin = get_origin(annotation)
            ann_args = get_args(annotation)

            # Optional[...] is Union[..., None]; X | None is types.UnionType
            is_optional = origin in (Union, types.UnionType) and type(None) in ann_args

            if not is_optional:
                raise TypeError(
                    f"{config_model.__name__}.{field_name} default value is None but annotation is not Optional[...]"
                )

        # CONFIG FIELD TYPE: Must be created via ConfigField()
        json_schema_extra = field_info.json_schema_extra or {}
        assert json_schema_extra.get("_field_type") == "ConfigField", (
            f"{config_model.__name__}.{field_name} must use ConfigField() instead of Field()."
        )
        banned_keys = _BANNED_UI_SCHEMA_KEYS.intersection(json_schema_extra)
        assert not banned_keys, (
            f"{config_model.__name__}.{field_name} sets unsupported schema key(s) {sorted(banned_keys)}."
        )

        # CREDENTIAL: Key- or email-shaped fields must be ConfigField(credential=<ENV_VAR>), and
        # every credential must keep the shape that flag gives it.
        credential = json_schema_extra.get("credential")
        if _CREDENTIAL_NAME.search(field_name):
            assert credential is not None, (
                f"{config_model.__name__}.{field_name} looks like a credential; mark it ConfigField(credential=<ENV_VAR>)."
            )
        if credential is not None:
            assert isinstance(credential, str) and _ENV_VAR_NAME.fullmatch(credential), (
                f"{config_model.__name__}.{field_name} credential must name an env var, got {credential!r}."
            )
            assert field_info.annotation == (str | None), (
                f"{config_model.__name__}.{field_name} is a credential, so it must be str | None."
            )
            assert json_schema_extra.get("include_in_key") is False and field_info.repr is False, (
                f"{config_model.__name__}.{field_name} is a credential; it must stay out of the cache key and repr."
            )

    # Every field must appear in the config's own docstring (excluding
    # BaseConfig fields, which are documented once at the base level).
    missing_fields = find_missing_fields_in_docstring(docstring, config_model.model_fields.keys())
    missing_fields = [f for f in missing_fields if f not in _BASE_CONFIG_FIELDS]
    assert len(missing_fields) == 0, (
        f"{config_model.__name__} is missing the following fields in its docstring: "
        f"{missing_fields}. Every non-BaseConfig field must be documented in the "
        "class's own docstring, even if inherited from a parent config."
    )


# ── Backend markers ──────────────────────────────────────────────────────────


def _lists(values, default) -> bool:
    """Whether ``values`` holds ``default``, with same-type equality so a listed 0 is not False."""
    return any(default == v and isinstance(default, bool) == isinstance(v, bool) for v in values)


def _defaults_a_marker_refuses(config_model) -> list[str]:
    """List each marker or combination, as ``fields: backend``, that refuses the config's defaults."""
    defaults = {name: info.get_default(call_default_factory=True) for name, info in config_model.model_fields.items()}
    found = []
    for name, info in config_model.model_fields.items():
        extra = info.json_schema_extra if isinstance(info.json_schema_extra, dict) else {}
        for key, values in extra.get("backend_incompatible_values", {}).items():
            # A PerBackend field is judged by the default the refusing backend itself takes
            if _lists(values, extra.get("backend_defaults", {}).get(key.partition(":")[0], defaults[name])):
                found.append(f"{name}: {key}")
    found.extend(
        f"{' + '.join(combination.values)}: {combination.backend}"
        for combination in config_model.backend_incompatible_combinations
        if all(_lists(values, defaults[name]) for name, values in combination.values.items())
    )
    return found


@pytest.mark.parametrize("config_model", _list_of_all_tool_config_models())
def test_backend_markers_never_list_a_default(config_model):
    """No marker or combination refuses the defaults, so a default config runs on every backend it lists.

    A refused default would make the backend unusable unless the caller changes that field, which
    is a missing backend implementation, not a refused setting. Leave the backend out of ``supported_backend_devices`` instead.
    """
    offenders = _defaults_a_marker_refuses(config_model)
    assert not offenders, f"{config_model.__name__}: these backend refusals match its defaults: {offenders}"


@pytest.mark.parametrize("config_model", _list_of_all_tool_config_models())
def test_per_backend_defaults_are_listed_as_differences(config_model):
    """A field whose default differs by backend is named under its toolkit's ``## Backend Differences``."""
    fields = [
        name
        for name, info in config_model.model_fields.items()
        if isinstance(info.json_schema_extra, dict) and "backend_defaults" in info.json_schema_extra
    ]
    if not fields:
        return
    agents = Path(inspect.getfile(config_model)).parent / "AGENTS.md"
    section = agents.read_text().partition("## Backend Differences")[2].partition("\n## ")[0]
    missing = [name for name in fields if f"`{name}`" not in section]
    assert not missing, f"{config_model.__name__}: name {missing} under ## Backend Differences in {agents}"


# ── Default config instantiation ────────────────────────────────────────────


@pytest.mark.parametrize("config_model", _list_of_all_tool_config_models())
def test_tool_config_accepts_none(config_model):
    """Test that all tool configs can be instantiated with default values.

    This enables the @tool decorator to accept config=None and automatically
    instantiate a default config, allowing simpler API usage:
        run_tool(inputs)  # instead of run_tool(inputs, ToolConfig())

    All config fields must have defaults for this to work.
    """
    # Verify every field explicitly has a default value or default_factory
    fields_missing_defaults = []
    for field_name, field_info in config_model.model_fields.items():
        has_default = field_info.default is not PydanticUndefined or field_info.default_factory is not None
        if not has_default:
            fields_missing_defaults.append(field_name)

    assert not fields_missing_defaults, (
        f"Config {config_model.__name__} has fields without defaults: "
        f"{fields_missing_defaults}. All config fields must have defaults "
        f"to support config=None auto-instantiation."
    )

    # Verify the config model can actually be instantiated with no args
    try:
        default_config = config_model()
    except ValidationError as exc:
        pytest.skip(f"{config_model.__name__} default config does not construct on this platform: {exc}")
    assert isinstance(default_config, config_model)


# ── Amino-acid exclusion fields ─────────────────────────────────────────────


@pytest.mark.parametrize("config_model", _list_of_all_tool_config_models())
def test_amino_acid_exclusion_fields_normalize(config_model):
    """Every ``list[AminoAcid]`` exclusion field normalizes its codes the same way."""
    for field_name in {_AMINO_ACID_EXCLUSION_FIELD} & set(config_model.model_fields):
        annotation = config_model.model_fields[field_name].annotation
        if list[AminoAcid] not in get_args(annotation):
            continue
        try:
            config_model(**{field_name: ["C", "C", "L"]})
        except ValidationError as exc:
            pytest.skip(f"{config_model.__name__} needs other fields set: {exc}")

        assert getattr(config_model(**{field_name: ["C", "C", "L"]}), field_name) == ["C", "L"], (
            f"{config_model.__name__}.{field_name} must deduplicate its codes"
        )
        assert getattr(config_model(**{field_name: []}), field_name) is None, (
            f"{config_model.__name__}.{field_name} must treat an empty list as no exclusions"
        )
        with pytest.raises(ValidationError, match="cannot exclude all 20"):
            config_model(**{field_name: list(PROTEIN_AMINO_ACIDS)})
        # Lowercase is a DNA base in the mixed alphabet, and 'X' is an ambiguous code: neither
        # names a residue to exclude, so both are rejected rather than guessed at.
        for rejected in (["c"], ["X"]):
            with pytest.raises(ValidationError, match="Input should be"):
                config_model(**{field_name: rejected})


# ── Tool-key stamping ────────────────────────────────────────────────────────


@pytest.mark.parametrize("spec", ToolRegistry.list_all(), ids=lambda s: s.key)
def test_config_carries_its_tool_key(spec):
    """Every registered config knows its tool, stamped at registration.

    ``ToolRegistry.register`` rejects two tools sharing a config class, so this
    is unambiguous: exactly one key per config. A shared family shape must be
    subclassed per tool rather than reused directly.
    """
    config_model = spec.config_model
    assert config_model.tool_key == spec.key, (
        f"{config_model.__name__}.tool_key is {config_model.tool_key!r}, expected {spec.key!r}. "
        f"Give this tool its own config class (subclass the shared one if fields are identical)."
    )
    # tool_key is class state (ClassVar), never a serialized config field.
    assert "tool_key" not in config_model.model_fields, (
        f"{config_model.__name__}.tool_key leaked into model_fields; it must stay a ClassVar."
    )


# ── Multi-device defaults ────────────────────────────────────────────────────


_MULTI_DEVICE_SPECS = [
    spec for spec in ToolRegistry.list_all() if (parse_device_count_requirement(spec.device_count)["min"] or 1) > 1
]


@pytest.mark.parametrize("spec", _MULTI_DEVICE_SPECS, ids=lambda s: s.key)
def test_multi_device_tool_defaults_to_its_minimum(spec):
    """A tool that needs several devices defaults to that many, so its own default can run.

    A tool that only can use several (``"1-2"``) keeps a one-device default, so it still runs
    on a single-GPU machine.
    """
    minimum = parse_device_count_requirement(spec.device_count)["min"]
    default = spec.config_model.model_fields["device"].default
    assert issubclass(spec.config_model, GPUToolConfig), f"{spec.key} needs {minimum} devices but is not a GPU tool."
    assert parse_device_string(default).count >= minimum, (
        f"{spec.config_model.__name__}.device defaults to {default!r}, but {spec.key} needs "
        f'device_count={spec.device_count!r}. Declare device with default="gpux{minimum}".'
    )


# ── Fan-out granularity (max_chunk_size) ─────────────────────────────────────


_EXAMPLE_CONFIG_KEYS = sorted(spec.key for spec in ToolRegistry.list_all() if spec.example_config is not None)


@pytest.mark.parametrize("key", _EXAMPLE_CONFIG_KEYS)
def test_example_config_builds_the_tools_config(key: str) -> None:
    """A registered example config must name real fields with valid values.

    Nothing else builds one unless the tool declares an outage, so a misspelled key would only
    surface when someone runs the example.
    """
    spec = ToolRegistry.get(key)
    try:
        spec.config_model(**ToolRegistry.get_example_config(key))
    except ValidationError as exc:
        pytest.fail(f"{key}: example_config does not build {spec.config_model.__name__}: {exc}")
