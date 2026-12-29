"""Factories for the metric shapes that recur across tools.

A metric that several tools report should mean the same thing in each of them. The
same name carrying different bounds, units or directions is how a consumer ends up
reading one tool's 0-to-1 confidence as another's 0-to-100, and nothing in a schema
catches it: both are floats. These factories put the canonical choice in one place,
so declaring a shared metric correctly takes less effort than declaring it wrongly.

Each returns a :func:`~proto_tools.utils.tool_io.MetricField`, so a tool declares a
typed, documented field and the spec follows from the factory rather than being
retyped per tool:

    class AlphaFold2Metrics(Metrics):
        avg_plddt: float | None = confidence_metric("Mean pLDDT over all residues.")
        avg_pae: float | None = distance_metric("Mean predicted aligned error.", max_value=32.0)

Reach for a bare ``MetricField`` when a metric is genuinely a tool's own and shares
its name with nothing: these are for the shapes that recur.
"""

from __future__ import annotations

from typing import Any

from proto_tools.utils.tool_io import Directionality, MetricField

__all__ = [
    "confidence_metric",
    "count_metric",
    "distance_metric",
    "energy_metric",
    "percentage_metric",
]


def confidence_metric(
    description: str,
    *,
    availability: str = "always",
    better_values_are: Directionality = "higher",
) -> Any:
    """A dimensionless confidence score on 0 to 1, where higher is better.

    This is the shape of pLDDT, pTM, ipTM, ranking and ranking-like scores. The unit
    is ``None`` rather than ``"fraction"``: the value is a score, not a quantity of
    anything, and a unit string on it only invites a second spelling of the same idea.

    Report pLDDT here on 0 to 1, matching :attr:`Structure.per_residue_plddt`, even
    where the model and the B-factor column use 0 to 100.

    Args:
        description (str): Human-readable description of the metric.
        availability (str): When the metric is populated; ``"always"`` makes
            ``validate_against_spec`` require it.
        better_values_are (Directionality): Direction, for the rare score where
            higher is not better.

    Returns:
        Any: A ``MetricField`` bounded to 0 to 1 with no unit.
    """
    return MetricField(
        better_values_are=better_values_are,
        availability=availability,
        min_value=0.0,
        max_value=1.0,
        unit=None,
        description=description,
    )


def distance_metric(
    description: str,
    *,
    availability: str = "always",
    max_value: float | None = None,
    better_values_are: Directionality = "lower",
) -> Any:
    """A distance in angstroms, at least zero, where lower is usually better.

    This is the shape of PAE, RMSD and other angstrom quantities. Pass ``max_value``
    where the model's own head is bounded, such as a predicted aligned error that
    saturates at 32 angstroms; leave it ``None`` for an unbounded measurement.

    Args:
        description (str): Human-readable description of the metric.
        availability (str): When the metric is populated.
        max_value (float | None): Upper bound where the quantity has one.
        better_values_are (Directionality): Direction, for a distance that is not
            better when smaller.

    Returns:
        Any: A ``MetricField`` in angstroms with a lower bound of zero.
    """
    return MetricField(
        better_values_are=better_values_are,
        availability=availability,
        min_value=0.0,
        max_value=max_value,
        unit="Å",
        description=description,
    )


def energy_metric(
    description: str,
    *,
    availability: str = "always",
    unit: str = "REU",
    min_value: float | None = None,
    max_value: float | None = None,
) -> Any:
    """An energy, where lower is better.

    ``unit`` is ``"REU"`` for Rosetta energy units, ``"kcal/mol"`` for a physical
    energy, or ``"REU/Å²"`` for an energy density. Energies are usually unbounded in
    both directions, so bounds are opt-in.

    Args:
        description (str): Human-readable description of the metric.
        availability (str): When the metric is populated.
        unit (str): The energy unit, from :data:`CANONICAL_UNITS`.
        min_value (float | None): Lower bound where the quantity has one.
        max_value (float | None): Upper bound where the quantity has one.

    Returns:
        Any: A ``MetricField`` in ``unit`` where lower is better.
    """
    return MetricField(
        better_values_are="lower",
        availability=availability,
        min_value=min_value,
        max_value=max_value,
        unit=unit,
        description=description,
    )


def percentage_metric(
    description: str,
    *,
    availability: str = "always",
    better_values_are: Directionality = "context-dependent",
) -> Any:
    """A percentage on 0 to 100, in ``%``.

    Secondary-structure content and interface composition are percentages with no
    universal direction, so the default is ``"context-dependent"``. A proportion
    expressed on 0 to 1 is a :func:`confidence_metric`-shaped score instead, and
    should not carry a unit.

    Args:
        description (str): Human-readable description of the metric.
        availability (str): When the metric is populated.
        better_values_are (Directionality): Direction, where the percentage has one.

    Returns:
        Any: A ``MetricField`` bounded to 0 to 100 in ``%``.
    """
    return MetricField(
        better_values_are=better_values_are,
        availability=availability,
        min_value=0.0,
        max_value=100.0,
        unit="%",
        description=description,
    )


def count_metric(
    description: str,
    *,
    availability: str = "always",
    better_values_are: Directionality = "context-dependent",
    unit: str = "count",
) -> Any:
    """A non-negative integer tally.

    ``unit`` is ``"count"`` for a plain tally or ``"residues"`` where the things
    counted are residues. A count rarely has a universal direction: more hydrogen
    bonds across an interface is usually good, more clashes is not, so the caller
    says which.

    Args:
        description (str): Human-readable description of the metric.
        availability (str): When the metric is populated.
        better_values_are (Directionality): Direction for this tally.
        unit (str): ``"count"`` or ``"residues"``.

    Returns:
        Any: A ``MetricField`` with a lower bound of zero.
    """
    return MetricField(
        better_values_are=better_values_are,
        availability=availability,
        min_value=0,
        max_value=None,
        unit=unit,
        description=description,
    )
