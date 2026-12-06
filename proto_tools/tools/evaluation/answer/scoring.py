"""Pure-Python scoring functions behind ``answer-check``, one per mode.

Each ``score_*`` function returns ``(correct, score, details)``. Wrong JSON types and malformed
labels raise ``TypeError`` or ``ValueError``. A well-typed answer whose content is unusable (an
unbalanced dot-bracket string, a reversed interval, a ranking with repeated IDs) is scored, not
raised: ``correct=False``, ``score=0.0`` and ``details["valid"] = False`` with the reason.
"""

import math
from collections.abc import Hashable, Sequence
from typing import Any

Result = tuple[bool | None, float, dict[str, Any]]

_OPENERS = {"(": ")", "[": "]", "{": "}", "<": ">"}
_CLOSERS = {close: open_ for open_, close in _OPENERS.items()}
_CANONICAL_PAIRS = frozenset({("A", "U"), ("U", "A"), ("G", "C"), ("C", "G"), ("G", "U"), ("U", "G")})


# ============================================================================
# Value validation and normalization
# ============================================================================


def _is_number(value: Any) -> bool:
    """Return whether ``value`` is an int or float (bools excluded)."""
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def _type_name(value: Any) -> str:
    """Return the JSON-ish type name used in error messages."""
    return "null" if value is None else type(value).__name__


def normalize_text(text: str, case_sensitive: bool) -> str:
    """Collapse internal whitespace, strip the ends, and lowercase unless ``case_sensitive``.

    Args:
        text (str): Raw string.
        case_sensitive (bool): Keep the original case when True.

    Returns:
        str: Normalized string.
    """
    collapsed = " ".join(text.split())
    return collapsed if case_sensitive else collapsed.lower()


def _require_list(value: Any, role: str) -> list[Any]:
    """Return ``value`` if it is a list, else raise ``TypeError`` naming ``role``."""
    if not isinstance(value, list):
        raise TypeError(f"{role} must be a JSON array, got {_type_name(value)}")
    return value


def _key(item: Any, role: str, case_sensitive: bool) -> str | int:
    """Normalize one set/ranking element: strings are normalized, ints kept, anything else rejected."""
    if isinstance(item, str):
        return normalize_text(item, case_sensitive)
    if isinstance(item, int) and not isinstance(item, bool):
        return item
    raise TypeError(f"{role} elements must be strings or integers, got {_type_name(item)}")


def _keys(values: Any, role: str, case_sensitive: bool) -> list[str | int]:
    """Normalize every element of a JSON array (order and duplicates preserved)."""
    return [_key(item, role, case_sensitive) for item in _require_list(values, role)]


def _prf(true_positives: int, n_answer: int, n_label: int) -> dict[str, float]:
    """Precision, recall and F1; an empty side scores 1.0 only when the other side is empty too."""
    precision = true_positives / n_answer if n_answer else (1.0 if n_label == 0 else 0.0)
    recall = true_positives / n_label if n_label else (1.0 if n_answer == 0 else 0.0)
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {"precision": precision, "recall": recall, "f1": f1}


def _invalid(reason: str, **details: Any) -> Result:
    """Score a well-typed but unusable answer as wrong."""
    return False, 0.0, {"valid": False, "reason": reason, **details}


# ============================================================================
# exact / choice
# ============================================================================


def _scalar_equal(answer: Any, label: Any, case_sensitive: bool) -> bool:
    """Compare two JSON scalars of the same kind; raise when the kinds differ."""
    if isinstance(label, bool) or isinstance(answer, bool):
        if not (isinstance(label, bool) and isinstance(answer, bool)):
            raise TypeError(f"answer ({_type_name(answer)}) and label ({_type_name(label)}) must both be booleans")
        return answer is label
    if _is_number(label) or _is_number(answer):
        if not (_is_number(label) and _is_number(answer)):
            raise TypeError(f"answer ({_type_name(answer)}) and label ({_type_name(label)}) must both be numbers")
        return bool(answer == label)
    if isinstance(label, str) and isinstance(answer, str):
        return normalize_text(answer, case_sensitive) == normalize_text(label, case_sensitive)
    raise TypeError(
        f"exact mode compares strings, numbers or booleans; got answer {_type_name(answer)} "
        f"and label {_type_name(label)}"
    )


def score_exact(answer: Any, label: Any, case_sensitive: bool) -> Result:
    """Score ``exact`` mode: normalized string equality, or exact equality for numbers and booleans.

    Args:
        answer (Any): String, number or boolean.
        label (Any): Value of the same kind as ``answer``.
        case_sensitive (bool): Compare strings without lowercasing.

    Returns:
        Result: ``(correct, 1.0 or 0.0, details)``.
    """
    correct = _scalar_equal(answer, label, case_sensitive)
    return correct, float(correct), {}


def score_choice(answer: Any, label: Any, options: Sequence[str | int] | None, case_sensitive: bool) -> Result:
    """Score ``choice`` mode: the answer must be one of ``options``, then match the label exactly.

    Args:
        answer (Any): Chosen option, a string or integer.
        label (Any): Correct option; must itself be one of ``options``.
        options (Sequence[str | int] | None): Allowed options; required.
        case_sensitive (bool): Compare strings without lowercasing.

    Returns:
        Result: ``(correct, 1.0 or 0.0, details)``; ``details["in_options"]`` says whether the
            answer was an allowed option.
    """
    if not options:
        raise ValueError("choice mode requires a non-empty options list")
    normalized_options = [_key(option, "options", case_sensitive) for option in options]
    if len(set(normalized_options)) != len(normalized_options):
        raise ValueError("options must be distinct after normalization")
    label_key = _key(label, "label", case_sensitive)
    if label_key not in normalized_options:
        raise ValueError(f"label {label!r} is not one of the options")
    answer_key = _key(answer, "answer", case_sensitive)
    in_options = answer_key in normalized_options
    correct = in_options and answer_key == label_key
    return correct, float(correct), {"in_options": in_options}


# ============================================================================
# set_f1
# ============================================================================


def score_set_f1(answer: Any, label: Any, case_sensitive: bool) -> Result:
    """Score ``set_f1`` mode: precision, recall and F1 between two sets of strings or integers.

    Duplicates are dropped. Both sets empty scores 1.0.

    Args:
        answer (Any): JSON array of strings or integers.
        label (Any): JSON array of strings or integers.
        case_sensitive (bool): Compare strings without lowercasing.

    Returns:
        Result: ``(sets equal, F1, details)``.
    """
    answer_set = set(_keys(answer, "answer", case_sensitive))
    label_set = set(_keys(label, "label", case_sensitive))
    true_positives = len(answer_set & label_set)
    metrics = _prf(true_positives, len(answer_set), len(label_set))
    details = {
        **metrics,
        "true_positives": true_positives,
        "n_answer": len(answer_set),
        "n_label": len(label_set),
    }
    return answer_set == label_set, metrics["f1"], details


# ============================================================================
# position_f1
# ============================================================================


def _positions(values: Any, role: str, match_keys: Sequence[str], case_sensitive: bool) -> set[tuple[Hashable, int]]:
    """Parse positions (integers, or objects with ``position`` plus every match key) into (group, position)."""
    parsed: set[tuple[Hashable, int]] = set()
    for item in _require_list(values, role):
        if isinstance(item, dict):
            position = item.get("position")
            missing = [key for key in ("position", *match_keys) if key not in item]
            if missing:
                raise ValueError(f"{role} position objects must have keys {missing}")
            group = tuple(_key(item[key], f"{role} '{key}'", case_sensitive) for key in match_keys)
        elif match_keys:
            raise TypeError(
                f"{role} elements must be objects with keys {['position', *match_keys]} when match_keys is set"
            )
        else:
            position, group = item, ()
        if not isinstance(position, int) or isinstance(position, bool):
            raise TypeError(f"{role} positions must be integers, got {_type_name(position)}")
        parsed.add((group, position))
    return parsed


def _match_within(answer: list[int], label: list[int], tol: float) -> int:
    """Size of the largest one-to-one matching with ``|a - b| <= tol``.

    Both lists must be sorted. On a line the two-pointer greedy is optimal: the leftmost
    unmatched answer either matches the leftmost reachable label or no label at all.
    """
    i = j = matched = 0
    while i < len(answer) and j < len(label):
        if abs(answer[i] - label[j]) <= tol:
            matched += 1
            i += 1
            j += 1
        elif answer[i] < label[j]:
            i += 1
        else:
            j += 1
    return matched


def score_position_f1(answer: Any, label: Any, tol: float, match_keys: Sequence[str], case_sensitive: bool) -> Result:
    """Score ``position_f1`` mode: F1 over positions, each label matched at most once within ``tol``.

    With ``match_keys`` (e.g. ``["strand"]`` or ``["strand", "label"]``) elements are objects and a
    pair matches only when every listed key is equal. Duplicates are dropped.

    Args:
        answer (Any): JSON array of integers, or of objects with ``position`` and the match keys.
        label (Any): Same shape as ``answer``.
        tol (float): Largest allowed ``|answer - label|`` for a match.
        match_keys (Sequence[str]): Extra keys that must agree for a match.
        case_sensitive (bool): Compare string key values without lowercasing.

    Returns:
        Result: ``(every position matched both ways, F1, details)``.
    """
    answer_items = _positions(answer, "answer", match_keys, case_sensitive)
    label_items = _positions(label, "label", match_keys, case_sensitive)
    groups = {group for group, _ in answer_items | label_items}
    matched = 0
    for group in groups:
        answer_positions = sorted(position for g, position in answer_items if g == group)
        label_positions = sorted(position for g, position in label_items if g == group)
        matched += _match_within(answer_positions, label_positions, tol)
    metrics = _prf(matched, len(answer_items), len(label_items))
    correct = matched == len(answer_items) == len(label_items)
    details = {**metrics, "matched": matched, "n_answer": len(answer_items), "n_label": len(label_items)}
    return correct, metrics["f1"], details


# ============================================================================
# numeric
# ============================================================================


def score_numeric(answer: Any, label: Any, tol: float | None, tol_type: str) -> Result:
    """Score ``numeric`` mode: absolute and relative error, and whether the error is within ``tol``.

    Args:
        answer (Any): Finite number.
        label (Any): Finite number.
        tol (float | None): Tolerance on the absolute error, or on the relative error when
            ``tol_type="relative"``; required.
        tol_type (str): ``"absolute"`` or ``"relative"``.

    Returns:
        Result: ``(within, 1.0 or 0.0, details)``. ``relative_error`` is ``None`` when the label is 0.
    """
    if tol is None:
        raise ValueError("numeric mode requires tol")
    for role, value in (("answer", answer), ("label", label)):
        if not _is_number(value):
            raise TypeError(f"{role} must be a number, got {_type_name(value)}")
        if not math.isfinite(value):
            raise ValueError(f"{role} must be finite, got {value}")
    absolute_error = abs(float(answer) - float(label))
    relative_error = absolute_error / abs(float(label)) if label != 0 else None
    if tol_type == "absolute":
        within = absolute_error <= tol
    else:
        within = absolute_error == 0.0 if relative_error is None else relative_error <= tol
    details = {"absolute_error": absolute_error, "relative_error": relative_error, "within": within}
    return within, float(within), details


# ============================================================================
# ranking
# ============================================================================


def _count_inversions(values: list[int]) -> int:
    """Count pairs ``i < j`` with ``values[i] > values[j]`` by merge sort."""
    if len(values) < 2:
        return 0
    middle = len(values) // 2
    left, right = values[:middle], values[middle:]
    inversions = _count_inversions(left) + _count_inversions(right)
    merged: list[int] = []
    i = j = 0
    while i < len(left) and j < len(right):
        if left[i] <= right[j]:
            merged.append(left[i])
            i += 1
        else:
            merged.append(right[j])
            inversions += len(left) - i
            j += 1
    merged.extend(left[i:])
    merged.extend(right[j:])
    values[:] = merged
    return inversions


def score_ranking(answer: Any, label: Any, k: int | None, case_sensitive: bool) -> Result:
    """Score ``ranking`` mode: Spearman and Kendall between the answer order and the label order.

    Correlations use the IDs present in both lists (ranks recomputed within them); IDs only in the
    answer are reported as ``extra`` and ignored, label IDs absent from the answer as ``missing``.
    Neither list has ties, so Kendall tau-a equals tau-b. With ``k``, ``top_k_overlap`` is
    ``|top-k(answer) & top-k(label)| / k``.

    Args:
        answer (Any): JSON array of distinct string or integer IDs, best first.
        label (Any): JSON array of distinct IDs in the true order.
        k (int | None): Cut-off for top-k overlap; at most the label length.
        case_sensitive (bool): Compare string IDs without lowercasing.

    Returns:
        Result: ``(answer order identical to label, Spearman or 0.0 if undefined, details)``.
    """
    answer_ids = _keys(answer, "answer", case_sensitive)
    label_ids = _keys(label, "label", case_sensitive)
    if len(set(label_ids)) != len(label_ids):
        raise ValueError("label IDs must be distinct")
    if k is not None and k > len(label_ids):
        raise ValueError(f"k={k} exceeds the label length {len(label_ids)}")
    if len(set(answer_ids)) != len(answer_ids):
        return _invalid("answer IDs are not distinct")
    label_rank = {item: rank for rank, item in enumerate(label_ids)}
    answer_set = set(answer_ids)
    common = [item for item in answer_ids if item in label_rank]
    n = len(common)
    spearman: float | None = None
    kendall: float | None = None
    if n >= 2:
        # Ranks of the shared IDs in the label order, listed in answer order.
        order = sorted(common, key=label_rank.__getitem__)
        true_position = {item: index for index, item in enumerate(order)}
        sequence = [true_position[item] for item in common]
        squared = sum((index - true_index) ** 2 for index, true_index in enumerate(sequence))
        spearman = 1.0 - 6.0 * squared / (n * (n * n - 1))
        pairs = n * (n - 1) // 2
        kendall = 1.0 - 2.0 * _count_inversions(list(sequence)) / pairs
    details: dict[str, Any] = {
        "valid": True,
        "spearman": spearman,
        "kendall": kendall,
        "n_common": n,
        "missing": [item for item in label_ids if item not in answer_set],
        "extra": [item for item in answer_ids if item not in label_rank],
    }
    if k is not None:
        details["top_k_overlap"] = len(set(answer_ids[:k]) & set(label_ids[:k])) / k
    return answer_ids == label_ids, spearman if spearman is not None else 0.0, details


# ============================================================================
# interval_iou
# ============================================================================


def _interval(value: Any, role: str) -> tuple[int, int]:
    """Parse ``[start, end]`` (1-indexed, inclusive integers); type errors raise."""
    values = _require_list(value, role)
    if len(values) != 2 or not all(isinstance(v, int) and not isinstance(v, bool) for v in values):
        raise TypeError(f"{role} must be [start, end] with two integers, got {value!r}")
    return values[0], values[1]


def score_interval_iou(answer: Any, label: Any) -> Result:
    """Score ``interval_iou`` mode: intersection over union of two 1-indexed inclusive intervals.

    Args:
        answer (Any): ``[start, end]`` integers.
        label (Any): ``[start, end]`` integers with ``start <= end``.

    Returns:
        Result: ``(intervals identical, IoU, details)``.
    """
    label_start, label_end = _interval(label, "label")
    if label_start > label_end:
        raise ValueError(f"label start {label_start} is after end {label_end}")
    answer_start, answer_end = _interval(answer, "answer")
    if answer_start > answer_end:
        return _invalid(f"answer start {answer_start} is after end {answer_end}")
    intersection = max(0, min(answer_end, label_end) - max(answer_start, label_start) + 1)
    union = (answer_end - answer_start + 1) + (label_end - label_start + 1) - intersection
    iou = intersection / union
    details = {"valid": True, "iou": iou, "intersection": intersection, "union": union}
    return (answer_start, answer_end) == (label_start, label_end), iou, details


# ============================================================================
# dot_bracket
# ============================================================================


def _pairs_or_error(structure: str) -> tuple[set[tuple[int, int]], str | None]:
    """Parse a dot-bracket string into 1-indexed pairs, or return the reason it is malformed."""
    stacks: dict[str, list[int]] = {opener: [] for opener in _OPENERS}
    pairs: set[tuple[int, int]] = set()
    for index, char in enumerate(structure, start=1):
        if char in _OPENERS:
            stacks[char].append(index)
        elif char in _CLOSERS:
            stack = stacks[_CLOSERS[char]]
            if not stack:
                return set(), f"unmatched '{char}' at position {index}"
            pairs.add((stack.pop(), index))
        elif char != ".":
            return set(), f"invalid character '{char}' at position {index}"
    unclosed = sorted(position for stack in stacks.values() for position in stack)
    if unclosed:
        return set(), f"unclosed bracket at position {unclosed[0]}"
    return pairs, None


def parse_dot_bracket(structure: str) -> set[tuple[int, int]]:
    """Return the base pairs of a dot-bracket string as 1-indexed ``(i, j)`` with ``i < j``.

    ``.`` is unpaired; ``()``, ``[]``, ``{}`` and ``<>`` are independent bracket types, so
    pseudoknots are supported.

    Args:
        structure (str): Dot-bracket string.

    Returns:
        set[tuple[int, int]]: Base pairs.

    Raises:
        ValueError: On an unknown character or unbalanced brackets.
    """
    pairs, error = _pairs_or_error(structure)
    if error is not None:
        raise ValueError(f"invalid dot-bracket string: {error}")
    return pairs


def _canonical(pairs: set[tuple[int, int]], bases: str) -> set[tuple[int, int]]:
    """Keep the pairs whose bases (1-indexed into ``bases``, an uppercase RNA string) are AU, GC or GU."""
    return {(i, j) for i, j in pairs if (bases[i - 1], bases[j - 1]) in _CANONICAL_PAIRS}


def score_dot_bracket(answer: Any, label: Any, sequence: str | None, canonical_only: bool) -> Result:
    """Score ``dot_bracket`` mode: base-pair precision, recall and F1.

    With ``canonical_only`` the pairs of both structures that are not AU, GC or GU in ``sequence``
    (T read as U) are dropped first.

    Args:
        answer (Any): Dot-bracket string the same length as the label.
        label (Any): Reference dot-bracket string.
        sequence (str | None): RNA or DNA sequence; required with ``canonical_only``.
        canonical_only (bool): Score canonical pairs only.

    Returns:
        Result: ``(pair sets equal, F1, details)``.
    """
    for role, value in (("answer", answer), ("label", label)):
        if not isinstance(value, str):
            raise TypeError(f"{role} must be a dot-bracket string, got {_type_name(value)}")
    label_pairs = parse_dot_bracket(label)
    if canonical_only and sequence is None:
        raise ValueError("canonical_only requires the sequence input")
    if sequence is not None and len(sequence) != len(label):
        raise ValueError(f"sequence length {len(sequence)} does not match label length {len(label)}")
    if len(answer) != len(label):
        return _invalid(f"answer length {len(answer)} does not match label length {len(label)}")
    answer_pairs, error = _pairs_or_error(answer)
    if error is not None:
        return _invalid(f"answer is not a valid dot-bracket string: {error}")
    dropped = {"answer": 0, "label": 0}
    if canonical_only and sequence is not None:  # sequence presence was checked above
        bases = sequence.upper().replace("T", "U")
        kept_answer, kept_label = _canonical(answer_pairs, bases), _canonical(label_pairs, bases)
        dropped = {"answer": len(answer_pairs - kept_answer), "label": len(label_pairs - kept_label)}
        answer_pairs, label_pairs = kept_answer, kept_label
    true_positives = len(answer_pairs & label_pairs)
    metrics = _prf(true_positives, len(answer_pairs), len(label_pairs))
    details = {
        "valid": True,
        **metrics,
        "true_positives": true_positives,
        "n_answer_pairs": len(answer_pairs),
        "n_label_pairs": len(label_pairs),
        "noncanonical_dropped": dropped,
    }
    return answer_pairs == label_pairs, metrics["f1"], details
