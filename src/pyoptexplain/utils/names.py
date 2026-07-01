"""Name helpers for LP variables and constraints."""

from __future__ import annotations

from collections import Counter
from collections.abc import Sequence


def default_names(prefix: str, count: int) -> list[str]:
    """Generate stable default names using zero-based suffixes."""

    return [f"{prefix}{i}" for i in range(count)]


def normalize_names(names: Sequence[str] | None, *, prefix: str, count: int, label: str) -> list[str]:
    """Return validated names, generating defaults when none are provided."""

    if names is None:
        normalized = default_names(prefix, count)
    else:
        normalized = [str(name) for name in names]

    if len(normalized) != count:
        raise ValueError(f"{label} must have length {count}; got {len(normalized)}.")

    ensure_unique(normalized, label=label)
    return normalized


def ensure_unique(names: Sequence[str], *, label: str) -> None:
    duplicates = sorted(name for name, n_seen in Counter(names).items() if n_seen > 1)
    if duplicates:
        duplicate_list = ", ".join(repr(name) for name in duplicates)
        raise ValueError(f"{label} must be unique; duplicates: {duplicate_list}.")
