"""Block-removal experiments (constraints and variables)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, ClassVar


@dataclass(frozen=True)
class RemoveConstraint:
    """Remove one named constraint block when the representation supports it."""

    target_type: ClassVar[str] = "constraint_block"

    constraint_name: str

    def describe(self) -> dict[str, Any]:
        return {
            "operation": "remove_block",
            "block_name": self.constraint_name,
        }

    def apply(self, representation: Any) -> Any:
        remove = getattr(representation, "with_removed_block", None)
        if remove is None:
            raise ValueError("This representation does not support block ablation.")
        return remove(self.constraint_name)


@dataclass(frozen=True)
class RemoveVariable:
    """Fix one variable to a supplied value, folding its contribution out.

    The variable's linear and (for QP) quadratic contribution is folded into the
    objective constant and the right-hand sides. Removing the only variable is
    unsupported. Matrix representations only.
    """

    target_type: ClassVar[str] = "variable_block"

    variable_name: str
    value: float

    def describe(self) -> dict[str, Any]:
        return {
            "operation": "remove_variable",
            "variable_name": self.variable_name,
            "value": float(self.value),
        }

    def apply(self, representation: Any) -> Any:
        remove = getattr(representation, "with_removed_variable", None)
        if remove is None:
            raise ValueError("This representation does not support variable removal.")
        return remove(self.variable_name, value=self.value)
