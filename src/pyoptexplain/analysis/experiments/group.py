"""Group-level removal experiments.

These are thin typed wrappers; the bundling mechanism lives in the
representation ``with_removed_*_group`` methods, which compose the single-block
operations.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any, ClassVar


@dataclass(frozen=True)
class RemoveConstraintGroup:
    """Remove every constraint block in the named group."""

    target_type: ClassVar[str] = "constraint_group"

    group_name: str

    def describe(self) -> dict[str, Any]:
        return {
            "operation": "remove_constraint_group",
            "group_name": self.group_name,
        }

    def apply(self, representation: Any) -> Any:
        remove = getattr(representation, "with_removed_constraint_group", None)
        if remove is None:
            raise ValueError(
                "This representation does not support removing constraint groups."
            )
        return remove(self.group_name)


@dataclass(frozen=True)
class RemoveVariableGroup:
    """Fix every variable in the named group to a supplied value.

    ``values`` must cover every member of the group exactly.
    """

    target_type: ClassVar[str] = "variable_group"

    group_name: str
    values: Mapping[str, float]

    def describe(self) -> dict[str, Any]:
        return {
            "operation": "remove_variable_group",
            "group_name": self.group_name,
            "values": {str(name): float(value) for name, value in dict(self.values).items()},
        }

    def apply(self, representation: Any) -> Any:
        remove = getattr(representation, "with_removed_variable_group", None)
        if remove is None:
            raise ValueError(
                "This representation does not support removing variable groups."
            )
        return remove(self.group_name, self.values)
