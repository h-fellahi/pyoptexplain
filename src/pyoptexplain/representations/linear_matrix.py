"""Domain-aware linear matrix representation for LP and MILP analyses."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, Any, Literal

import numpy as np
from scipy import sparse

from pyoptexplain.core.blocks import (
    ConstraintBlock,
    VariableBlock,
    block_by_name,
    variable_block,
)
from pyoptexplain.core.certificates import (
    RepresentationCertificate,
    RepresentationRef,
)
from pyoptexplain.core.results import SolveResult
from pyoptexplain.core.solvers import SolveParameters, SolverBackend
from pyoptexplain.utils.matrices import (
    _Matrix,
    _matrix_column,
    _matrix_format,
    _matrix_row,
    _remove_matrix_columns,
    _remove_matrix_rows,
    _stack_matrices,
    _validate_normalized_matrix,
)
from pyoptexplain.utils.names import ensure_unique

ArrayLike = Any
Bound = tuple[Any, Any]
VariableType = Literal["continuous", "integer", "binary"]

if TYPE_CHECKING:
    from pyoptexplain.core.representations import BlockObservationProvider


@dataclass
class LinearMatrixRepresentation:
    """Native array-backed LP or MILP representation."""

    sense: Literal["min", "max"]
    c: ArrayLike
    variable_types: Sequence[VariableType] | None = None
    A_ub: ArrayLike | None = None
    b_ub: ArrayLike | None = None
    A_eq: ArrayLike | None = None
    b_eq: ArrayLike | None = None
    bounds: Sequence[Bound] | None = None
    variable_names: Sequence[str] | None = None
    inequality_names: Sequence[str] | None = None
    equality_names: Sequence[str] | None = None
    constraint_groups: Mapping[str, Sequence[str]] | None = None
    constraint_blocks: Sequence[ConstraintBlock] | None = None
    certificate: RepresentationCertificate | None = None
    objective_constant: float = 0.0
    metadata: Mapping[str, Any] | None = None
    block_observation_provider: BlockObservationProvider | None = None
    variable_blocks: Sequence[VariableBlock] | None = None
    variable_groups: Mapping[str, Sequence[str]] | None = None

    representation_kind = "linear_matrix"

    def __post_init__(self) -> None:
        if self.sense not in {"min", "max"}:
            raise ValueError("sense must be either 'min' or 'max'.")
        self.c = _validated_vector(self.c, name="c")
        self.variable_types = _validated_variable_types(
            self.variable_types,
            dimension=int(self.c.size),
        )
        self.A_ub, self.b_ub = _validated_constraint_pair(
            self.A_ub,
            self.b_ub,
            matrix_name="A_ub",
            rhs_name="b_ub",
        )
        self.A_eq, self.b_eq = _validated_constraint_pair(
            self.A_eq,
            self.b_eq,
            matrix_name="A_eq",
            rhs_name="b_eq",
        )
        _validate_column_compatibility(self.A_ub, self.A_eq)
        _validate_matrix_dimensions(self.c, self.A_ub, self.A_eq)
        self.variable_names = _validated_names(
            self.variable_names,
            count=self.n_variables,
            label="variable_names",
        )
        self.inequality_names = _validated_names(
            self.inequality_names,
            count=self.n_inequality_constraints,
            label="inequality_names",
        )
        self.equality_names = _validated_names(
            self.equality_names,
            count=self.n_equality_constraints,
            label="equality_names",
        )
        self.bounds = _normalized_variable_bounds(
            self.variable_types,
            _validated_bounds(self.bounds, dimension=self.n_variables),
        )
        self.constraint_groups = {
            str(group_name): [str(name) for name in members]
            for group_name, members in (self.constraint_groups or {}).items()
        }
        self.constraint_blocks = _validated_blocks(self.constraint_blocks)
        self.variable_groups = _normalized_variable_groups(self.variable_groups)
        self.variable_blocks = _validated_variable_blocks(
            self.variable_blocks,
            variable_names=self.variable_names,
            variable_groups=self.variable_groups,
        )
        if self.certificate is None:
            raise ValueError("LinearMatrixRepresentation requires a certificate.")
        expected_problem_class = "milp" if self.is_mip else "lp"
        if (
            self.certificate.status in {"verified", "asserted"}
            and self.certificate.problem_class != expected_problem_class
        ):
            raise ValueError(
                "certificate.problem_class must match variable_types; expected "
                f"{expected_problem_class!r}."
            )
        _validate_certificate(
            self.certificate,
            constraint_blocks=self.constraint_blocks,
            n_inequality_constraints=self.n_inequality_constraints,
            n_equality_constraints=self.n_equality_constraints,
            n_variables=self.n_variables,
            bounds=self.bounds,
        )
        self.objective_constant = float(self.objective_constant)
        self.metadata = {
            **dict(self.metadata or {}),
            "inequality_matrix_format": _matrix_format(self.A_ub),
            "equality_matrix_format": _matrix_format(self.A_eq),
            "variable_types": list(self.variable_types),
        }

    @property
    def n_variables(self) -> int:
        return int(self.c.size)

    @property
    def n_inequality_constraints(self) -> int:
        return 0 if self.b_ub is None else int(self.b_ub.size)

    @property
    def n_equality_constraints(self) -> int:
        return 0 if self.b_eq is None else int(self.b_eq.size)

    @property
    def is_mip(self) -> bool:
        return any(value != "continuous" for value in self.variable_types)

    def lower_bound_for(self, index: int) -> float | None:
        return self.bounds[index][0]

    def upper_bound_for(self, index: int) -> float | None:
        return self.bounds[index][1]

    def group_for(self, constraint_name: str) -> str | None:
        for group_name, members in self.constraint_groups.items():
            if constraint_name in members:
                return group_name
        return None

    def block(self, name: str) -> ConstraintBlock:
        return block_by_name(self.constraint_blocks, name)

    def solve(self, options: SolveParameters | None = None, backend: SolverBackend | None = None) -> SolveResult:
        if backend is None:
            from pyoptexplain.solvers.defaults import default_backend_for

            backend = default_backend_for(self)
        return backend.solve(self, options)

    def with_perturbed_parameter_family(self, target: str, *, delta: float, mode: str = "relative", direction: Any | None = None) -> LinearMatrixRepresentation:
        """Return a derived representation with one parameter family perturbed."""
        solve_capability = "solve_mip" if self.is_mip else "solve_lp"
        if not self.certificate.allows(solve_capability):
            raise ValueError(
                "Parameter-family perturbations require an analysis-ready "
                f"{solve_capability} certificate."
            )
        target = str(target)
        mode = str(mode)
        if target not in _PERTURBATION_TARGETS:
            raise ValueError(
                f"Unknown perturbation target {target!r}; expected one of "
                f"{', '.join(_PERTURBATION_TARGETS)}."
            )
        if mode not in {"relative", "absolute"}:
            raise ValueError("Perturbation mode must be 'relative' or 'absolute'.")
        value = getattr(self, _PERTURBATION_TARGETS[target])
        if value is None:
            raise ValueError(
                f"Perturbation target {target!r} is unavailable in this representation."
            )
        perturbed = _perturbed_parameter_value(
            value,
            delta=float(delta),
            mode=mode,
            direction=direction,
            target=target,
        )
        certificate = _certificate_after_parameter_perturbation(
            self.certificate,
            target=target,
            mode=mode,
            delta=float(delta),
            direction=direction,
            value=value,
        )
        return replace(
            self,
            **{_PERTURBATION_TARGETS[target]: perturbed},
            certificate=certificate,
            block_observation_provider=None,
        )

    def with_relaxed_integrality(
        self,
        variable_names: Sequence[str] | None = None,
    ) -> LinearMatrixRepresentation:
        if not self.is_mip:
            raise ValueError("Integrality relaxation requires a MILP representation.")
        if not self.certificate.allows("integrality_relaxation"):
            raise ValueError(
                "Integrality relaxation requires an analysis-ready "
                "integrality_relaxation certificate."
            )
        discrete = {
            name
            for name, variable_type in zip(self.variable_names, self.variable_types)
            if variable_type != "continuous"
        }
        selected = discrete if variable_names is None else {str(name) for name in variable_names}
        unknown = sorted(selected - set(self.variable_names))
        if unknown:
            raise KeyError(f"Unknown variable name(s): {', '.join(unknown)}")
        non_discrete = sorted(selected - discrete)
        if non_discrete:
            raise ValueError(
                "Integrality relaxation targets must currently be discrete: "
                f"{', '.join(non_discrete)}."
            )
        if not selected:
            raise ValueError("Integrality relaxation requires at least one discrete variable.")
        relaxed_types = [
            "continuous" if name in selected else variable_type
            for name, variable_type in zip(self.variable_names, self.variable_types)
        ]
        relaxed_names = [name for name in self.variable_names if name in selected]
        certificate = _certificate_after_integrality_relaxation(
            self.certificate,
            original_variable_types=self.variable_types,
            relaxed_variable_names=relaxed_names,
            remaining_variable_types=relaxed_types,
        )
        return replace(
            self,
            variable_types=relaxed_types,
            certificate=certificate,
            block_observation_provider=None,
        )

    def with_changed_block_rhs(self, block_name: str, *, delta: Any = 0.0, value: Any | None = None) -> LinearMatrixRepresentation:
        if not self.certificate.allows("block_experiments"):
            raise ValueError(
                "RHS changes require an analysis-ready block_experiments certificate."
            )
        block = self.block(block_name)
        refs = self.certificate.refs_for(block.id)
        kinds = {ref.kind for ref in refs}
        if kinds == {"ineq_row"}:
            return self._with_changed_row_rhs(
                block,
                refs,
                row_kind="ineq_row",
                delta=delta,
                value=value,
                operation="change_rhs",
            )
        if kinds == {"eq_row"}:
            return self._with_changed_row_rhs(
                block,
                refs,
                row_kind="eq_row",
                delta=delta,
                value=value,
                operation="change_rhs",
            )
        if kinds <= {"ineq_row", "eq_row"}:
            raise ValueError(
                "RHS changes require a block mapped exclusively to inequality "
                "rows or exclusively to equality rows."
            )
        raise ValueError(
            "RHS changes do not support blocks mapped to variable bounds or "
            f"unsupported ref kinds: {', '.join(sorted(kinds))}."
        )

    def _with_changed_row_rhs(self, block: ConstraintBlock, refs: tuple[RepresentationRef, ...], *, row_kind: str, delta: Any, value: Any | None, operation: str) -> LinearMatrixRepresentation:
        indexes = _ordered_row_indexes(
            refs,
            kind=row_kind,
            operation="RHS changes",
        )
        rhs = self.b_ub if row_kind == "ineq_row" else self.b_eq
        if rhs is None:
            row_label = "inequality" if row_kind == "ineq_row" else "equality"
            raise ValueError(f"This representation has no {row_label} rows.")
        updated_rhs = np.array(rhs, copy=True)
        values = _block_rhs_values(
            value if value is not None else delta,
            count=len(indexes),
            label=f"RHS values for block {block.name!r}"
            if value is not None
            else f"RHS delta for block {block.name!r}",
        )
        for position, index in enumerate(indexes):
            if value is not None:
                updated_rhs[index] = values[position]
            else:
                updated_rhs[index] += values[position]
        parameter_name = "value" if value is not None else "delta"
        parameter_value = value if value is not None else delta
        certificate = _certificate_after_transformation(
            self.certificate,
            block_mappings=self.certificate.block_mappings,
            operation=operation,
            block=block,
            parameters={parameter_name: parameter_value},
        )
        if row_kind == "ineq_row":
            return replace(
                self,
                b_ub=updated_rhs,
                certificate=certificate,
                block_observation_provider=None,
            )
        return replace(
            self,
            b_eq=updated_rhs,
            certificate=certificate,
            block_observation_provider=None,
        )

    def with_relaxed_block(self, block_name: str, *, delta: Any = 0.0) -> LinearMatrixRepresentation:
        if not self.certificate.allows("block_experiments"):
            raise ValueError(
                "Block relaxation requires an analysis-ready block_experiments certificate."
            )
        block = self.block(block_name)
        refs = self.certificate.refs_for(block.id)
        kinds = {ref.kind for ref in refs}
        if kinds == {"ineq_row"}:
            indexes = _ordered_row_indexes(
                refs,
                kind="ineq_row",
                operation="Block relaxation",
            )
            _block_rhs_values(
                delta,
                count=len(indexes),
                label=f"RelaxConstraint delta for block {block.name!r}",
                nonnegative=True,
            )
            return self._with_changed_row_rhs(
                block,
                refs,
                row_kind="ineq_row",
                delta=delta,
                value=None,
                operation="relax_block",
            )
        if kinds == {"eq_row"}:
            return self._with_relaxed_equality_block(block, refs, delta=delta)
        if kinds <= {"ineq_row", "eq_row"}:
            raise ValueError(
                "Block relaxation requires a block mapped exclusively to "
                "inequality rows or exclusively to equality rows."
            )
        raise ValueError(
            "Block relaxation does not support blocks mapped to variable bounds "
            f"or unsupported ref kinds: {', '.join(sorted(kinds))}."
        )

    def _with_relaxed_equality_block(self, block: ConstraintBlock, refs: tuple[RepresentationRef, ...], *, delta: Any) -> LinearMatrixRepresentation:
        if self.A_eq is None or self.b_eq is None:
            raise ValueError("This representation has no equality rows.")
        eq_indexes = _ordered_row_indexes(
            refs,
            kind="eq_row",
            operation="Block relaxation",
        )
        delta_values = _block_rhs_values(
            delta,
            count=len(eq_indexes),
            label=f"RelaxConstraint delta for block {block.name!r}",
            nonnegative=True,
        )
        generated_A: list[_Matrix] = []
        generated_b: list[float] = []
        generated_names: list[str] = []
        generated_refs: list[RepresentationRef] = []
        next_ineq_index = self.n_inequality_constraints
        replacements: dict[str, list[str]] = {}
        for position, eq_index in enumerate(eq_indexes):
            source_name = self.equality_names[eq_index]
            upper_name = f"{source_name}_relax_upper"
            lower_name = f"{source_name}_relax_lower"
            replacements[source_name] = [upper_name, lower_name]
            source_row = _matrix_row(self.A_eq, eq_index)
            generated_A.append(source_row.copy())
            generated_b.append(float(self.b_eq[eq_index] + delta_values[position]))
            generated_names.append(upper_name)
            generated_refs.append(
                RepresentationRef(
                    kind="ineq_row",
                    identifier=next_ineq_index,
                    metadata={
                        "role": "eq_relax_upper",
                        "label": f"{block.name}.{source_name}.upper",
                        "source_ref_kind": "eq_row",
                        "source_ref_identifier": eq_index,
                        "source_name": source_name,
                    },
                )
            )
            next_ineq_index += 1
            generated_A.append(-source_row.copy())
            generated_b.append(float(-self.b_eq[eq_index] + delta_values[position]))
            generated_names.append(lower_name)
            generated_refs.append(
                RepresentationRef(
                    kind="ineq_row",
                    identifier=next_ineq_index,
                    metadata={
                        "role": "eq_relax_lower",
                        "label": f"{block.name}.{source_name}.lower",
                        "source_ref_kind": "eq_row",
                        "source_ref_identifier": eq_index,
                        "source_name": source_name,
                    },
                )
            )
            next_ineq_index += 1

        removed_eq_indexes = sorted(eq_indexes)
        A_eq, b_eq, equality_names = _rows_removed(
            self.A_eq,
            self.b_eq,
            self.equality_names,
            removed_eq_indexes,
            label="equality",
        )
        generated_A_array = _stack_matrices(generated_A)
        generated_b_array = np.asarray(generated_b, dtype=float)
        if self.A_ub is None or self.b_ub is None:
            A_ub = generated_A_array
            b_ub = generated_b_array
            inequality_names = generated_names
        else:
            A_ub = _stack_matrices([self.A_ub, generated_A_array])
            b_ub = np.concatenate([self.b_ub, generated_b_array])
            inequality_names = list(self.inequality_names) + generated_names
        certificate = _certificate_after_relaxed_eq_rows(
            self.certificate,
            relaxed_block=block,
            removed_eq_indexes=removed_eq_indexes,
            generated_refs=tuple(generated_refs),
            delta=delta,
        )
        return LinearMatrixRepresentation(
            sense=self.sense,
            c=self.c,
            variable_types=self.variable_types,
            A_ub=A_ub,
            b_ub=b_ub,
            A_eq=A_eq,
            b_eq=b_eq,
            bounds=self.bounds,
            variable_names=self.variable_names,
            inequality_names=inequality_names,
            equality_names=equality_names,
            constraint_groups=_groups_after_replacements(
                self.constraint_groups,
                replacements,
            ),
            constraint_blocks=self.constraint_blocks,
            certificate=certificate,
            objective_constant=self.objective_constant,
            metadata=self.metadata,
            variable_blocks=self.variable_blocks,
            variable_groups=self.variable_groups,
        )

    def with_removed_block(self, block_name: str) -> LinearMatrixRepresentation:
        if not self.certificate.allows("block_experiments"):
            raise ValueError(
                "Block removal requires an analysis-ready block_experiments certificate."
            )
        block = self.block(block_name)
        refs = self.certificate.refs_for(block.id)
        unsupported_kinds = sorted(
            {ref.kind for ref in refs if ref.kind not in {"ineq_row", "eq_row"}}
        )
        if unsupported_kinds:
            raise ValueError(
                "Removing blocks does not support blocks mapped to variable "
                f"bounds or unsupported ref kinds: {', '.join(unsupported_kinds)}."
            )
        ineq_indexes = sorted(
            _ordered_row_indexes(
                [ref for ref in refs if ref.kind == "ineq_row"],
                kind="ineq_row",
                operation="Block removal",
            )
        )
        eq_indexes = sorted(
            _ordered_row_indexes(
                [ref for ref in refs if ref.kind == "eq_row"],
                kind="eq_row",
                operation="Block removal",
            )
        )
        if not ineq_indexes and not eq_indexes:
            raise ValueError("Removing blocks requires mapped row references.")
        A_ub, b_ub, inequality_names = _rows_removed(
            self.A_ub,
            self.b_ub,
            self.inequality_names,
            ineq_indexes,
            label="inequality",
        )
        A_eq, b_eq, equality_names = _rows_removed(
            self.A_eq,
            self.b_eq,
            self.equality_names,
            eq_indexes,
            label="equality",
        )
        removed_names = {self.inequality_names[index] for index in ineq_indexes}
        removed_names.update(self.equality_names[index] for index in eq_indexes)
        removed_names.add(block.name)
        constraint_groups = {
            group_name: [name for name in members if name not in removed_names]
            for group_name, members in self.constraint_groups.items()
        }
        remaining_blocks = [
            candidate
            for candidate in self.constraint_blocks
            if candidate.id != block.id
        ]
        certificate = _certificate_after_removed_rows(
            self.certificate,
            removed_block=block,
            removed_ineq_indexes=ineq_indexes,
            removed_eq_indexes=eq_indexes,
        )
        return LinearMatrixRepresentation(
            sense=self.sense,
            c=self.c,
            variable_types=self.variable_types,
            A_ub=A_ub,
            b_ub=b_ub,
            A_eq=A_eq,
            b_eq=b_eq,
            bounds=self.bounds,
            variable_names=self.variable_names,
            inequality_names=inequality_names,
            equality_names=equality_names,
            constraint_groups=constraint_groups,
            constraint_blocks=remaining_blocks,
            certificate=certificate,
            objective_constant=self.objective_constant,
            metadata=self.metadata,
            variable_blocks=self.variable_blocks,
            variable_groups=self.variable_groups,
        )

    def with_removed_variable(self, variable_name: str, *, value: float) -> LinearMatrixRepresentation:
        if not self.certificate.allows("block_experiments"):
            raise ValueError(
                "Removing a variable requires an analysis-ready block_experiments certificate."
            )
        context = _variable_removal_context(self, variable_name, value)
        objective_constant = self.objective_constant + context.c_i * context.value
        certificate = _certificate_after_removed_variable(
            self.certificate,
            removed_block=context.removed_variable_block,
            block_mappings=context.block_mappings,
            internal_mappings=context.internal_mappings,
            representation_kind="linear_matrix",
            problem_class=context.problem_class_linear,
            value=context.value,
        )
        return LinearMatrixRepresentation(
            sense=self.sense,
            c=context.c_remaining,
            variable_types=context.variable_types,
            A_ub=context.A_ub,
            b_ub=context.b_ub,
            A_eq=context.A_eq,
            b_eq=context.b_eq,
            bounds=context.bounds,
            variable_names=context.variable_names,
            inequality_names=self.inequality_names,
            equality_names=self.equality_names,
            constraint_groups=context.constraint_groups,
            constraint_blocks=context.constraint_blocks,
            certificate=certificate,
            objective_constant=objective_constant,
            metadata=self.metadata,
            variable_blocks=context.variable_blocks,
            variable_groups=context.variable_groups,
        )

    def with_removed_constraint_group(self, group_name: str) -> LinearMatrixRepresentation:
        return _remove_constraint_group(self, group_name)

    def with_removed_variable_group(self, group_name: str, values: Mapping[str, float]):
        return _remove_variable_group(self, group_name, values)

    def with_objective_coefficient(self, variable_name: str, *, value: Any | None = None, delta: Any | None = None) -> LinearMatrixRepresentation:
        """Return a derived representation with one variable's objective coefficient set or changed."""
        if not self.certificate.allows("block_experiments"):
            raise ValueError(
                "Objective-coefficient changes require an analysis-ready "
                "block_experiments certificate."
            )
        if (value is None) == (delta is None):
            raise ValueError(
                "Provide exactly one of value or delta for the objective coefficient."
            )
        index = _variable_index(self, variable_name)
        updated_c = np.array(self.c, copy=True)
        if value is not None:
            coefficient = _finite_scalar(value, label=f"objective coefficient for {variable_name!r}")
            updated_c[index] = coefficient
            operation = "set_objective_coefficient"
            parameters: dict[str, float] = {"value": coefficient}
        else:
            change = _finite_scalar(delta, label=f"objective-coefficient delta for {variable_name!r}")
            updated_c[index] += change
            operation = "change_objective_coefficient"
            parameters = {"delta": change}
        certificate = _certificate_after_variable_transformation(
            self.certificate,
            operation=operation,
            variable_name=str(variable_name),
            parameters=parameters,
        )
        return replace(
            self,
            c=updated_c,
            certificate=certificate,
            block_observation_provider=None,
        )

    def with_variable_bounds(self, variable_name: str, *, lower: Any = None, upper: Any = None) -> LinearMatrixRepresentation:
        """Return a derived representation with one variable's bounds set; ``None`` is infinite."""
        index = _variable_index(self, variable_name)
        lower_value = None if lower is None else _finite_scalar(lower, label=f"lower bound for {variable_name!r}")
        upper_value = None if upper is None else _finite_scalar(upper, label=f"upper bound for {variable_name!r}")
        return self._with_variable_bounds(
            index,
            str(variable_name),
            lower=lower_value,
            upper=upper_value,
            operation="set_variable_bounds",
            parameters={"lower": lower_value, "upper": upper_value},
        )

    def with_changed_variable_bounds(self, variable_name: str, *, lower_delta: Any = 0.0, upper_delta: Any = 0.0) -> LinearMatrixRepresentation:
        """Return a derived representation with one variable's finite bounds shifted."""
        index = _variable_index(self, variable_name)
        lower, upper = self.bounds[index]
        lower_change = _finite_scalar(lower_delta, label=f"lower-bound delta for {variable_name!r}")
        upper_change = _finite_scalar(upper_delta, label=f"upper-bound delta for {variable_name!r}")
        if lower_change != 0.0:
            if lower is None:
                raise ValueError(
                    f"Cannot shift the infinite lower bound of {variable_name!r}; "
                    "set it explicitly with SetVariableBounds."
                )
            lower = lower + lower_change
        if upper_change != 0.0:
            if upper is None:
                raise ValueError(
                    f"Cannot shift the infinite upper bound of {variable_name!r}; "
                    "set it explicitly with SetVariableBounds."
                )
            upper = upper + upper_change
        return self._with_variable_bounds(
            index,
            str(variable_name),
            lower=lower,
            upper=upper,
            operation="change_variable_bounds",
            parameters={"lower_delta": lower_change, "upper_delta": upper_change},
        )

    def _with_variable_bounds(self, index: int, variable_name: str, *, lower: float | None, upper: float | None, operation: str, parameters: Mapping[str, Any]) -> LinearMatrixRepresentation:
        if not self.certificate.allows("block_experiments"):
            raise ValueError(
                "Variable-bound changes require an analysis-ready "
                "block_experiments certificate."
            )
        if lower is not None and upper is not None and lower > upper:
            raise ValueError(
                f"lower bound {lower} exceeds upper bound {upper} for {variable_name!r}."
            )
        updated_bounds = list(self.bounds)
        updated_bounds[index] = (lower, upper)
        certificate = _certificate_after_variable_transformation(
            self.certificate,
            operation=operation,
            variable_name=variable_name,
            parameters=parameters,
        )
        return replace(
            self,
            bounds=updated_bounds,
            certificate=certificate,
            block_observation_provider=None,
        )


def _variable_index(representation: Any, variable_name: str) -> int:
    names = list(representation.variable_names)
    name = str(variable_name)
    if name not in names:
        raise KeyError(f"Unknown variable name {name!r}.")
    return names.index(name)


def _finite_scalar(value: Any, *, label: str) -> float:
    array = np.asarray(value, dtype=float)
    if array.ndim != 0:
        raise ValueError(f"{label} must be a scalar.")
    if not np.isfinite(array):
        raise ValueError(f"{label} must be finite.")
    return float(array)


def _validated_vector(values: Any, *, name: str) -> np.ndarray:
    if not isinstance(values, np.ndarray):
        raise ValueError(f"{name} must be a normalized numpy array.")
    if values.ndim != 1:
        raise ValueError(f"{name} must be one-dimensional.")
    normalized = values.astype(float, copy=False)
    if not np.all(np.isfinite(normalized)):
        raise ValueError(f"{name} must contain only finite values.")
    return normalized


def _validated_constraint_pair(matrix: Any | None, rhs: Any | None, *, matrix_name: str, rhs_name: str) -> tuple[_Matrix | None, np.ndarray | None]:
    if matrix is None and rhs is None:
        return None, None
    if matrix is None or rhs is None:
        raise ValueError(f"{matrix_name} and {rhs_name} must be provided together.")
    normalized_matrix = _validate_normalized_matrix(matrix, name=matrix_name)
    if not isinstance(rhs, np.ndarray):
        raise ValueError(f"{rhs_name} must be a normalized numpy array.")
    if rhs.ndim != 1:
        raise ValueError(f"{rhs_name} must be one-dimensional.")
    if normalized_matrix.shape[0] != rhs.size:
        raise ValueError(
            f"{matrix_name} rows must match {rhs_name} length; "
            f"got {normalized_matrix.shape[0]} rows and length {rhs.size}."
        )
    normalized_rhs = rhs.astype(float, copy=False)
    if not np.all(np.isfinite(normalized_rhs)):
        raise ValueError(f"{rhs_name} must contain only finite values.")
    return normalized_matrix, normalized_rhs


def _validated_names(names: Sequence[str] | None, *, count: int, label: str) -> list[str]:
    if names is None:
        raise ValueError(f"LinearMatrixRepresentation requires {label}.")
    normalized = [str(name) for name in names]
    if len(normalized) != count:
        raise ValueError(f"{label} must have length {count}; got {len(normalized)}.")
    ensure_unique(normalized, label=label)
    return normalized


def _validated_bounds(bounds: Sequence[Bound] | None, *, dimension: int) -> list[tuple[float | None, float | None]]:
    if bounds is None:
        raise ValueError("LinearMatrixRepresentation requires bounds.")
    if len(bounds) != dimension:
        raise ValueError(f"bounds must have length {dimension}; got {len(bounds)}.")
    normalized = []
    for index, bound in enumerate(bounds):
        if len(bound) != 2:
            raise ValueError(f"bounds[{index}] must be a pair.")
        lower, upper = bound
        lower_value = None if lower is None else float(lower)
        upper_value = None if upper is None else float(upper)
        if (
            lower_value is not None
            and upper_value is not None
            and lower_value > upper_value
        ):
            raise ValueError(f"bounds[{index}] has lower bound greater than upper bound.")
        normalized.append((lower_value, upper_value))
    return normalized


def _validated_variable_types(
    values: Sequence[VariableType] | None,
    *,
    dimension: int,
) -> list[str]:
    normalized = (
        ["continuous"] * dimension
        if values is None
        else [str(value) for value in values]
    )
    if len(normalized) != dimension:
        raise ValueError(
            f"variable_types must have length {dimension}; got {len(normalized)}."
        )
    unknown = sorted(set(normalized) - {"continuous", "integer", "binary"})
    if unknown:
        raise ValueError(
            "variable_types contains unsupported value(s): "
            f"{', '.join(repr(value) for value in unknown)}."
        )
    return normalized


def _normalized_variable_bounds(
    variable_types: Sequence[str],
    bounds: Sequence[tuple[float | None, float | None]],
) -> list[tuple[float | None, float | None]]:
    normalized = list(bounds)
    for index, variable_type in enumerate(variable_types):
        if variable_type != "binary":
            continue
        lower, upper = bounds[index]
        if lower is not None and lower > 1.0:
            raise ValueError(f"binary variable at index {index} has lower bound above 1.")
        if upper is not None and upper < 0.0:
            raise ValueError(f"binary variable at index {index} has upper bound below 0.")
        normalized[index] = (
            max(0.0, lower) if lower is not None else 0.0,
            min(1.0, upper) if upper is not None else 1.0,
        )
    return normalized


def _validated_blocks(blocks: Sequence[ConstraintBlock] | None) -> list[ConstraintBlock]:
    if blocks is None:
        raise ValueError("LinearMatrixRepresentation requires constraint_blocks.")
    normalized = list(blocks)
    ensure_unique([block.id for block in normalized], label="constraint block ids")
    ensure_unique([block.name for block in normalized], label="constraint block names")
    return normalized


def _normalized_variable_groups(
    groups: Mapping[str, Sequence[str]] | None,
) -> dict[str, list[str]]:
    return {
        str(group): [str(name) for name in members]
        for group, members in (groups or {}).items()
    }


def _validated_variable_blocks(
    blocks: Sequence[VariableBlock] | None,
    *,
    variable_names: Sequence[str],
    variable_groups: Mapping[str, Sequence[str]],
) -> list[VariableBlock]:
    """Return variable blocks bijective with the variable columns.

    When ``blocks`` is ``None`` a default block is derived per variable column
    (the common case). Supplied blocks must be one per variable, in column
    order, with names matching ``variable_names``.
    """
    if blocks is None:
        return [
            variable_block(name, groups=variable_groups) for name in variable_names
        ]
    normalized = list(blocks)
    if [block.name for block in normalized] != list(variable_names):
        raise ValueError(
            "variable_blocks must be one per variable, in column order, with "
            "names matching variable_names."
        )
    ensure_unique([block.id for block in normalized], label="variable block ids")
    return normalized


def _validate_matrix_dimensions(c: np.ndarray, A_ub: _Matrix | None, A_eq: _Matrix | None) -> None:
    for name, matrix in (("A_ub", A_ub), ("A_eq", A_eq)):
        if matrix is not None and matrix.shape[1] != c.size:
            raise ValueError(
                f"{name} must have {c.size} columns; got {matrix.shape[1]}."
            )


def _validate_certificate(
    certificate: RepresentationCertificate,
    *,
    constraint_blocks: Sequence[ConstraintBlock],
    n_inequality_constraints: int,
    n_equality_constraints: int,
    n_variables: int,
    bounds: Sequence[tuple[float | None, float | None]],
) -> None:
    if certificate.representation_kind != LinearMatrixRepresentation.representation_kind:
        raise ValueError(
            "certificate.representation_kind must match the representation."
        )
    block_ids = {block.id for block in constraint_blocks}
    unknown = sorted(set(certificate.block_mappings) - block_ids)
    if unknown:
        unknown_list = ", ".join(repr(block_id) for block_id in unknown)
        raise ValueError(
            f"certificate references unknown constraint blocks: {unknown_list}."
        )
    missing = sorted(block_ids - set(certificate.block_mappings))
    if missing:
        missing_list = ", ".join(repr(block_id) for block_id in missing)
        raise ValueError(
            f"certificate is missing mappings for constraint blocks: {missing_list}."
        )
    for block_id, refs in certificate.block_mappings.items():
        if not refs:
            raise ValueError(f"certificate mapping for {block_id!r} is empty.")
        for ref in refs:
            _validate_ref(
                block_id,
                ref,
                n_inequality_constraints=n_inequality_constraints,
                n_equality_constraints=n_equality_constraints,
                n_variables=n_variables,
                bounds=bounds,
            )
    for component_id, refs in certificate.internal_mappings.items():
        if not refs:
            raise ValueError(f"certificate internal mapping for {component_id!r} is empty.")
        for ref in refs:
            _validate_ref(
                component_id,
                ref,
                n_inequality_constraints=n_inequality_constraints,
                n_equality_constraints=n_equality_constraints,
                n_variables=n_variables,
                bounds=bounds,
            )


def _validate_ref(
    block_id: str,
    ref: RepresentationRef,
    *,
    n_inequality_constraints: int,
    n_equality_constraints: int,
    n_variables: int,
    bounds: Sequence[tuple[float | None, float | None]],
) -> None:
    if ref.kind == "ineq_row":
        _validate_index(
            ref.identifier,
            size=n_inequality_constraints,
            label=f"{block_id} ineq_row",
        )
        return
    if ref.kind == "eq_row":
        _validate_index(
            ref.identifier,
            size=n_equality_constraints,
            label=f"{block_id} eq_row",
        )
        return
    if ref.kind == "variable_bound":
        metadata = dict(ref.metadata)
        if "variable_index" not in metadata or "bound_type" not in metadata:
            raise ValueError(
                f"{block_id} variable_bound refs require variable_index "
                "and bound_type metadata."
            )
        variable_index = _validate_index(
            metadata["variable_index"],
            size=n_variables,
            label=f"{block_id} variable_bound",
        )
        bound_type = str(metadata["bound_type"])
        if bound_type not in {"lower", "upper"}:
            raise ValueError(
                f"{block_id} variable_bound bound_type must be 'lower' or 'upper'."
            )
        lower, upper = bounds[variable_index]
        if bound_type == "lower" and lower is None:
            raise ValueError(f"{block_id} maps to a missing lower bound.")
        if bound_type == "upper" and upper is None:
            raise ValueError(f"{block_id} maps to a missing upper bound.")
        return
    raise ValueError(f"{block_id} maps to unsupported ref kind {ref.kind!r}.")


def _validate_index(identifier: Any, *, size: int, label: str) -> int:
    try:
        index = int(identifier)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{label} identifier must be an integer.") from exc
    if index < 0 or index >= size:
        raise ValueError(
            f"{label} identifier {index} is out of range for size {size}."
        )
    return index


def _certificate_after_removed_rows(certificate: RepresentationCertificate, *, removed_block: ConstraintBlock, removed_ineq_indexes: list[int], removed_eq_indexes: list[int]) -> RepresentationCertificate:
    new_mappings: dict[str, tuple[RepresentationRef, ...]] = {}
    for block_id, refs in certificate.block_mappings.items():
        if block_id == removed_block.id:
            continue
        new_refs = []
        for ref in refs:
            if ref.kind == "ineq_row":
                new_refs.append(
                    _reindexed_row_ref(
                        ref,
                        removed_indexes=removed_ineq_indexes,
                        label="inequality",
                    )
                )
                continue
            if ref.kind == "eq_row":
                new_refs.append(
                    _reindexed_row_ref(
                        ref,
                        removed_indexes=removed_eq_indexes,
                        label="equality",
                    )
                )
                continue
            new_refs.append(ref)
        new_mappings[block_id] = tuple(new_refs)
    internal_mappings = _reindexed_internal_mappings(
        certificate.internal_mappings,
        removed_ineq_indexes=removed_ineq_indexes,
        removed_eq_indexes=removed_eq_indexes,
    )
    return _certificate_after_transformation(
        certificate,
        block_mappings=new_mappings,
        internal_mappings=internal_mappings,
        operation="remove_block",
        block=removed_block,
        parameters={},
    )


def _certificate_after_relaxed_eq_rows(certificate: RepresentationCertificate, *, relaxed_block: ConstraintBlock, removed_eq_indexes: list[int], generated_refs: tuple[RepresentationRef, ...], delta: Any) -> RepresentationCertificate:
    new_mappings: dict[str, tuple[RepresentationRef, ...]] = {}
    for block_id, refs in certificate.block_mappings.items():
        if block_id == relaxed_block.id:
            new_mappings[block_id] = generated_refs
            continue
        new_refs = []
        for ref in refs:
            if ref.kind == "eq_row":
                new_refs.append(
                    _reindexed_row_ref(
                        ref,
                        removed_indexes=removed_eq_indexes,
                        label="equality",
                    )
                )
                continue
            new_refs.append(ref)
        new_mappings[block_id] = tuple(new_refs)
    internal_mappings = _reindexed_internal_mappings(
        certificate.internal_mappings,
        removed_ineq_indexes=[],
        removed_eq_indexes=removed_eq_indexes,
    )
    return _certificate_after_transformation(
        certificate,
        block_mappings=new_mappings,
        internal_mappings=internal_mappings,
        operation="relax_block",
        block=relaxed_block,
        parameters={"delta": delta},
    )


def _certificate_after_transformation(certificate: RepresentationCertificate, *, block_mappings: Mapping[str, Sequence[RepresentationRef]], operation: str, block: ConstraintBlock, parameters: Mapping[str, Any], internal_mappings: Mapping[str, Sequence[RepresentationRef]] | None = None) -> RepresentationCertificate:
    metadata = dict(certificate.metadata)
    history = list(metadata.get("transformation_history", ()))
    history.append(
        {
            "operation": operation,
            "block_id": block.id,
            "block_name": block.name,
            "parameters": {
                str(name): _json_friendly_parameter(value)
                for name, value in parameters.items()
            },
        }
    )
    metadata.update(
        {
            "origin_certificate_source": metadata.get(
                "origin_certificate_source",
                certificate.source,
            ),
            "parent_certificate_source": certificate.source,
            "transformation_history": history,
        }
    )
    return RepresentationCertificate(
        representation_kind=certificate.representation_kind,
        problem_class=certificate.problem_class,
        status=certificate.status,
        source="pyoptexplain_experiment",
        block_mappings=block_mappings,
        internal_mappings=(
            certificate.internal_mappings
            if internal_mappings is None
            else internal_mappings
        ),
        capabilities=certificate.capabilities,
        warnings=certificate.warnings,
        limitations=certificate.limitations,
        metadata=metadata,
    )


def _certificate_after_variable_transformation(certificate: RepresentationCertificate, *, operation: str, variable_name: str, parameters: Mapping[str, Any]) -> RepresentationCertificate:
    metadata = dict(certificate.metadata)
    history = list(metadata.get("transformation_history", ()))
    history.append(
        {
            "operation": operation,
            "variable_name": str(variable_name),
            "parameters": {
                str(name): _json_friendly_parameter(value)
                for name, value in parameters.items()
            },
        }
    )
    metadata.update(
        {
            "origin_certificate_source": metadata.get(
                "origin_certificate_source",
                certificate.source,
            ),
            "parent_certificate_source": certificate.source,
            "transformation_history": history,
        }
    )
    return RepresentationCertificate(
        representation_kind=certificate.representation_kind,
        problem_class=certificate.problem_class,
        status=certificate.status,
        source="pyoptexplain_experiment",
        block_mappings=certificate.block_mappings,
        internal_mappings=certificate.internal_mappings,
        capabilities=certificate.capabilities,
        warnings=certificate.warnings,
        limitations=certificate.limitations,
        metadata=metadata,
    )


def _reindexed_internal_mappings(
    mappings: Mapping[str, Sequence[RepresentationRef]],
    *,
    removed_ineq_indexes: Sequence[int],
    removed_eq_indexes: Sequence[int],
) -> dict[str, tuple[RepresentationRef, ...]]:
    result: dict[str, tuple[RepresentationRef, ...]] = {}
    for component_id, refs in mappings.items():
        updated = []
        for ref in refs:
            if ref.kind == "ineq_row":
                updated.append(
                    _reindexed_row_ref(
                        ref,
                        removed_indexes=removed_ineq_indexes,
                        label="inequality",
                    )
                )
            elif ref.kind == "eq_row":
                updated.append(
                    _reindexed_row_ref(
                        ref,
                        removed_indexes=removed_eq_indexes,
                        label="equality",
                    )
                )
            else:
                updated.append(ref)
        result[component_id] = tuple(updated)
    return result


def _certificate_after_parameter_perturbation(certificate: RepresentationCertificate, *, target: str, mode: str, delta: float, direction: Any | None, value: Any) -> RepresentationCertificate:
    metadata = dict(certificate.metadata)
    history = list(metadata.get("transformation_history", ()))
    history.append(
        {
            "operation": "perturb_parameter_family",
            "target": target,
            "parameters": {
                "mode": mode,
                "delta": float(delta),
                "direction_source": "default" if direction is None else "custom",
                "shape": list(value.shape),
            },
        }
    )
    metadata.update(
        {
            "origin_certificate_source": metadata.get(
                "origin_certificate_source",
                certificate.source,
            ),
            "parent_certificate_source": certificate.source,
            "transformation_history": history,
        }
    )
    return RepresentationCertificate(
        representation_kind=certificate.representation_kind,
        problem_class=certificate.problem_class,
        status=certificate.status,
        source="pyoptexplain_perturbation",
        block_mappings=certificate.block_mappings,
        internal_mappings=certificate.internal_mappings,
        capabilities=certificate.capabilities,
        warnings=certificate.warnings,
        limitations=certificate.limitations,
        metadata=metadata,
    )


def _certificate_after_integrality_relaxation(
    certificate: RepresentationCertificate,
    *,
    original_variable_types: Sequence[str],
    relaxed_variable_names: Sequence[str],
    remaining_variable_types: Sequence[str],
) -> RepresentationCertificate:
    metadata = dict(certificate.metadata)
    history = list(metadata.get("transformation_history", ()))
    history.append(
        {
            "operation": "relax_integrality",
            "relaxed_variable_names": list(relaxed_variable_names),
            "original_variable_types": list(original_variable_types),
        }
    )
    is_full_relaxation = all(value == "continuous" for value in remaining_variable_types)
    capabilities = [
        capability
        for capability in certificate.capabilities
        if capability not in {"solve_lp", "solve_mip", "lp_duals", "integrality_relaxation"}
    ]
    if is_full_relaxation:
        capabilities.extend(("solve_lp", "lp_duals"))
    else:
        capabilities.extend(("solve_mip", "integrality_relaxation"))
    metadata.update(
        {
            "origin_certificate_source": metadata.get(
                "origin_certificate_source",
                certificate.source,
            ),
            "parent_certificate_source": certificate.source,
            "transformation_history": history,
            "integrality_relaxation": "full" if is_full_relaxation else "partial",
        }
    )
    return RepresentationCertificate(
        representation_kind=certificate.representation_kind,
        problem_class="lp" if is_full_relaxation else "milp",
        status=certificate.status,
        source="pyoptexplain_integrality_relaxation",
        block_mappings=certificate.block_mappings,
        internal_mappings=certificate.internal_mappings,
        capabilities=tuple(dict.fromkeys(capabilities)),
        warnings=certificate.warnings,
        limitations=certificate.limitations,
        metadata=metadata,
    )


_PERTURBATION_TARGETS = {
    "objective": "c",
    "inequality_rhs": "b_ub",
    "equality_rhs": "b_eq",
    "inequality_lhs": "A_ub",
    "equality_lhs": "A_eq",
}


def _perturbed_parameter_value(value: Any, *, delta: float, mode: str, direction: Any | None, target: str) -> Any:
    if sparse.issparse(value):
        return _perturbed_sparse_matrix(
            value,
            delta=delta,
            mode=mode,
            direction=direction,
            target=target,
        )
    array = np.asarray(value, dtype=float)
    normalized_direction = _dense_perturbation_direction(
        array,
        mode=mode,
        direction=direction,
        target=target,
    )
    if mode == "relative":
        return array * (1.0 + delta * normalized_direction)
    return array + delta * normalized_direction


def _perturbed_sparse_matrix(value: Any, *, delta: float, mode: str, direction: Any | None, target: str):
    matrix = sparse.csr_matrix(value, dtype=float)
    if direction is None:
        if mode == "relative":
            return (matrix * (1.0 + delta)).tocsr()
        support = matrix.copy()
        support.data = np.ones_like(support.data)
        if support.nnz == 0:
            raise ValueError(
                f"Absolute perturbation target {target!r} has no nonzero support; "
                "provide a custom direction."
            )
        return (matrix + delta * support).tocsr()
    if sparse.issparse(direction):
        normalized = sparse.csr_matrix(direction, dtype=float)
        if normalized.shape != matrix.shape:
            raise ValueError(
                f"Perturbation direction for {target!r} must have shape {matrix.shape}; "
                f"got {normalized.shape}."
            )
        if mode == "relative":
            return (matrix + delta * matrix.multiply(normalized)).tocsr()
        return (matrix + delta * normalized).tocsr()
    normalized = np.asarray(direction, dtype=float)
    if normalized.shape != matrix.shape:
        raise ValueError(
            f"Perturbation direction for {target!r} must have shape {matrix.shape}; "
            f"got {normalized.shape}."
        )
    if not np.all(np.isfinite(normalized)):
        raise ValueError(f"Perturbation direction for {target!r} must be finite.")
    if mode == "relative":
        return (matrix + delta * matrix.multiply(normalized)).tocsr()
    return matrix.toarray() + delta * normalized


def _dense_perturbation_direction(value: np.ndarray, *, mode: str, direction: Any | None, target: str) -> np.ndarray:
    if direction is not None:
        normalized = (
            direction.toarray()
            if sparse.issparse(direction)
            else np.asarray(direction, dtype=float)
        )
        if normalized.shape != value.shape:
            raise ValueError(
                f"Perturbation direction for {target!r} must have shape {value.shape}; "
                f"got {normalized.shape}."
            )
    elif mode == "relative" or value.ndim == 1:
        normalized = np.ones_like(value, dtype=float)
    else:
        normalized = (value != 0.0).astype(float)
        if not np.any(normalized):
            raise ValueError(
                f"Absolute perturbation target {target!r} has no nonzero support; "
                "provide a custom direction."
            )
    if not np.all(np.isfinite(normalized)):
        raise ValueError(f"Perturbation direction for {target!r} must be finite.")
    return normalized


def _json_friendly_parameter(value: Any) -> Any:
    array = np.asarray(value)
    if array.ndim == 0:
        return float(array)
    return [float(item) for item in array.reshape(-1)]


def _reindexed_row_ref(ref: RepresentationRef, *, removed_indexes: list[int], label: str) -> RepresentationRef:
    old_index = int(ref.identifier)
    removed = set(removed_indexes)
    if old_index in removed:
        raise ValueError(
            f"Cannot remove or relax block because another block maps to one "
            f"of the same {label} rows."
        )
    shift = sum(index < old_index for index in removed_indexes)
    return RepresentationRef(
        kind=ref.kind,
        identifier=old_index - shift,
        metadata=ref.metadata,
    )


def _ordered_row_indexes(refs: Sequence[RepresentationRef], *, kind: str, operation: str) -> list[int]:
    indexes = [int(ref.identifier) for ref in refs if ref.kind == kind]
    if len(set(indexes)) != len(indexes):
        raise ValueError(f"{operation} does not support duplicate {kind} mappings.")
    return indexes


_PROBLEM_CLASS_CAPABILITIES = {
    "solve_lp",
    "solve_mip",
    "solve_qp",
    "solve_miqp",
    "lp_duals",
    "qp_duals",
    "integrality_relaxation",
}

_CLASS_CAPABILITIES = {
    "lp": ("solve_lp", "lp_duals"),
    "milp": ("solve_mip", "integrality_relaxation"),
    "qp": ("solve_qp", "qp_duals"),
    "miqp": ("solve_miqp", "integrality_relaxation"),
}


def _capabilities_for_class(capabilities: Sequence[str], *, problem_class: str) -> tuple[str, ...]:
    """Swap the problem-class capabilities while preserving all other ones."""
    kept = [
        capability
        for capability in capabilities
        if capability not in _PROBLEM_CLASS_CAPABILITIES
    ]
    kept.extend(_CLASS_CAPABILITIES[problem_class])
    return tuple(dict.fromkeys(kept))


def _column_folded(matrix: _Matrix | None, rhs: np.ndarray | None, index: int, value: float) -> tuple[_Matrix | None, np.ndarray | None]:
    if matrix is None:
        return None, rhs
    column = _matrix_column(matrix, index)
    new_rhs = np.asarray(rhs, dtype=float) - column * value
    new_matrix = _remove_matrix_columns(matrix, [index])
    return new_matrix, new_rhs


def _is_bound_block_for(certificate: RepresentationCertificate, block_id: str, index: int) -> bool:
    return any(
        ref.kind == "variable_bound"
        and int(ref.metadata.get("variable_index", -1)) == index
        for ref in certificate.refs_for(block_id)
    )


def _reindexed_bound_ref(ref: RepresentationRef, *, removed_index: int) -> RepresentationRef:
    metadata = dict(ref.metadata)
    variable_index = int(metadata.get("variable_index", -1))
    if variable_index > removed_index:
        metadata["variable_index"] = variable_index - 1
    return RepresentationRef(kind=ref.kind, identifier=ref.identifier, metadata=metadata)


def _reindexed_bound_mappings(mappings: Mapping[str, Sequence[RepresentationRef]], *, removed_index: int) -> dict[str, tuple[RepresentationRef, ...]]:
    result: dict[str, tuple[RepresentationRef, ...]] = {}
    for block_id, refs in mappings.items():
        result[block_id] = tuple(
            _reindexed_bound_ref(ref, removed_index=removed_index)
            if ref.kind == "variable_bound"
            else ref
            for ref in refs
        )
    return result


@dataclass(frozen=True)
class _VariableRemoval:
    """Backend-neutral bundle of arrays/blocks after removing one variable."""

    index: int
    value: float
    c_i: float
    c_remaining: np.ndarray
    A_ub: _Matrix | None
    b_ub: np.ndarray | None
    A_eq: _Matrix | None
    b_eq: np.ndarray | None
    bounds: list[tuple[float | None, float | None]]
    variable_names: list[str]
    variable_types: list[str]
    variable_blocks: list[VariableBlock]
    variable_groups: dict[str, list[str]]
    removed_variable_block: VariableBlock
    constraint_blocks: list[ConstraintBlock]
    constraint_groups: dict[str, list[str]]
    block_mappings: dict[str, tuple[RepresentationRef, ...]]
    internal_mappings: dict[str, tuple[RepresentationRef, ...]]
    problem_class_linear: str


def _variable_removal_context(representation: Any, variable_name: str, value: Any) -> _VariableRemoval:
    name = str(variable_name)
    names = list(representation.variable_names)
    if name not in names:
        raise KeyError(f"Unknown variable {name!r}.")
    if representation.n_variables <= 1:
        raise ValueError(
            "Removing the final variable is not supported; a 0-variable "
            "representation has nothing to analyze."
        )
    index = names.index(name)
    value = float(value)
    lower, upper = representation.bounds[index]
    if lower is not None and value < lower - 1e-9 * max(1.0, abs(lower)):
        raise ValueError(
            f"value {value} for variable {name!r} is below its lower bound {lower}."
        )
    if upper is not None and value > upper + 1e-9 * max(1.0, abs(upper)):
        raise ValueError(
            f"value {value} for variable {name!r} is above its upper bound {upper}."
        )
    A_ub, b_ub = _column_folded(representation.A_ub, representation.b_ub, index, value)
    A_eq, b_eq = _column_folded(representation.A_eq, representation.b_eq, index, value)
    variable_names = [other for other in names if other != name]
    variable_types = [
        variable_type
        for position, variable_type in enumerate(representation.variable_types)
        if position != index
    ]
    bounds = [
        bound
        for position, bound in enumerate(representation.bounds)
        if position != index
    ]
    variable_blocks = [
        block
        for position, block in enumerate(representation.variable_blocks)
        if position != index
    ]
    variable_groups = {
        group: [member for member in members if member != name]
        for group, members in representation.variable_groups.items()
    }
    dropped_ids = {
        block.id
        for block in representation.constraint_blocks
        if _is_bound_block_for(representation.certificate, block.id, index)
    }
    dropped_names = {
        block.name
        for block in representation.constraint_blocks
        if block.id in dropped_ids
    }
    constraint_blocks = [
        block for block in representation.constraint_blocks if block.id not in dropped_ids
    ]
    block_mappings = _reindexed_bound_mappings(
        {
            block_id: refs
            for block_id, refs in representation.certificate.block_mappings.items()
            if block_id not in dropped_ids
        },
        removed_index=index,
    )
    internal_mappings = _reindexed_bound_mappings(
        representation.certificate.internal_mappings,
        removed_index=index,
    )
    constraint_groups = {
        group: [member for member in members if member not in dropped_names]
        for group, members in representation.constraint_groups.items()
    }
    problem_class_linear = (
        "milp"
        if any(variable_type != "continuous" for variable_type in variable_types)
        else "lp"
    )
    return _VariableRemoval(
        index=index,
        value=value,
        c_i=float(representation.c[index]),
        c_remaining=np.delete(representation.c, index),
        A_ub=A_ub,
        b_ub=b_ub,
        A_eq=A_eq,
        b_eq=b_eq,
        bounds=bounds,
        variable_names=variable_names,
        variable_types=variable_types,
        variable_blocks=variable_blocks,
        variable_groups=variable_groups,
        removed_variable_block=representation.variable_blocks[index],
        constraint_blocks=constraint_blocks,
        constraint_groups=constraint_groups,
        block_mappings=block_mappings,
        internal_mappings=internal_mappings,
        problem_class_linear=problem_class_linear,
    )


def _certificate_after_removed_variable(certificate: RepresentationCertificate, *, removed_block: VariableBlock, block_mappings: Mapping[str, Sequence[RepresentationRef]], internal_mappings: Mapping[str, Sequence[RepresentationRef]], representation_kind: str, problem_class: str, value: float) -> RepresentationCertificate:
    metadata = dict(certificate.metadata)
    history = list(metadata.get("transformation_history", ()))
    history.append(
        {
            "operation": "remove_variable",
            "variable_block_id": removed_block.id,
            "variable_name": removed_block.name,
            "parameters": {"value": float(value)},
        }
    )
    metadata.update(
        {
            "origin_certificate_source": metadata.get(
                "origin_certificate_source",
                certificate.source,
            ),
            "parent_certificate_source": certificate.source,
            "transformation_history": history,
        }
    )
    return RepresentationCertificate(
        representation_kind=representation_kind,
        problem_class=problem_class,
        status=certificate.status,
        source="pyoptexplain_experiment",
        block_mappings=block_mappings,
        internal_mappings=internal_mappings,
        capabilities=_capabilities_for_class(
            certificate.capabilities,
            problem_class=problem_class,
        ),
        warnings=certificate.warnings,
        limitations=certificate.limitations,
        metadata=metadata,
    )


# --- Group experiments (shared composition over single-block operations) ----

def _require_block_experiments(representation: Any, action: str) -> None:
    if not representation.certificate.allows("block_experiments"):
        raise ValueError(
            f"{action} requires an analysis-ready block_experiments certificate."
        )


def _remove_constraint_group(representation: Any, group_name: str) -> Any:
    _require_block_experiments(representation, "Removing a constraint group")
    group_name = str(group_name)
    if group_name not in representation.constraint_groups:
        raise KeyError(f"Unknown constraint group {group_name!r}.")
    members = list(representation.constraint_groups[group_name])
    if not members:
        raise ValueError(f"Constraint group {group_name!r} has no members.")
    current = representation
    for member in members:
        current = current.with_removed_block(member)
    return current


def _remove_variable_group(representation: Any, group_name: str, values: Mapping[str, float]) -> Any:
    _require_block_experiments(representation, "Removing a variable group")
    group_name = str(group_name)
    if group_name not in representation.variable_groups:
        raise KeyError(f"Unknown variable group {group_name!r}.")
    members = list(representation.variable_groups[group_name])
    if not members:
        raise ValueError(f"Variable group {group_name!r} has no members.")
    provided = {str(name): float(value) for name, value in dict(values).items()}
    missing = sorted(set(members) - set(provided))
    extra = sorted(set(provided) - set(members))
    if missing or extra:
        raise ValueError(
            f"Removing variable group {group_name!r} requires a value for every "
            f"member exactly; missing={missing}, unexpected={extra}."
        )
    current = representation
    for member in members:
        current = current.with_removed_variable(member, value=provided[member])
    return current


def _block_rhs_values(values: Any, *, count: int, label: str, nonnegative: bool = False) -> np.ndarray:
    array = np.asarray(values, dtype=float)
    if array.ndim == 0:
        normalized = np.full(count, float(array))
    elif array.ndim == 1:
        if array.size != count:
            raise ValueError(
                f"{label} must be a scalar or a vector with length {count}; "
                f"got length {array.size}."
            )
        normalized = array.astype(float, copy=True)
    else:
        raise ValueError(f"{label} must be a scalar or one-dimensional vector.")
    if nonnegative and np.any(normalized < 0):
        raise ValueError(f"{label} must be nonnegative.")
    return normalized


def _rows_removed(matrix: _Matrix | None, rhs: np.ndarray | None, names: Sequence[str], indexes: list[int], *, label: str) -> tuple[_Matrix | None, np.ndarray | None, list[str]]:
    if not indexes:
        return matrix, rhs, list(names)
    if matrix is None or rhs is None:
        raise ValueError(f"This representation has no {label} rows.")
    removed = set(indexes)
    remaining_matrix = _remove_matrix_rows(matrix, indexes)
    remaining_rhs = np.delete(rhs, indexes)
    remaining_names = [
        name
        for index, name in enumerate(names)
        if index not in removed
    ]
    if remaining_matrix.shape[0] == 0:
        return None, None, remaining_names
    return remaining_matrix, remaining_rhs, remaining_names


def _groups_after_replacements(groups: Mapping[str, Sequence[str]], replacements: Mapping[str, Sequence[str]]) -> dict[str, list[str]]:
    normalized: dict[str, list[str]] = {}
    for group_name, members in groups.items():
        updated_members: list[str] = []
        for name in members:
            replacement = replacements.get(name)
            if replacement is None:
                updated_members.append(name)
            else:
                updated_members.extend(str(item) for item in replacement)
        normalized[group_name] = updated_members
    return normalized


def _validate_column_compatibility(A_ub: _Matrix | None, A_eq: _Matrix | None) -> None:
    if A_ub is not None and A_eq is not None and A_ub.shape[1] != A_eq.shape[1]:
        raise ValueError(
            f"A_ub and A_eq must have the same number of columns; "
            f"got {A_ub.shape[1]} and {A_eq.shape[1]}."
        )
