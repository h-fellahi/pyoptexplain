"""Problem handle for native linear matrix problems."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Literal

import numpy as np

from pyoptexplain.core.blocks import ConstraintBlock, group_for
from pyoptexplain.core.certificates import (
    RepresentationCertificate,
    RepresentationRef,
)
from pyoptexplain.core.results import SolveResult
from pyoptexplain.handles._common import (
    _bound_block,
    _bound_ref,
    bound_blocks_and_mappings,
    normalize_constraint_groups,
    normalize_variable_groups,
)
from pyoptexplain.representations.basic import BasicProblemRepresentation
from pyoptexplain.representations.linear_matrix import LinearMatrixRepresentation
from pyoptexplain.representations.linear_matrix import VariableType
from pyoptexplain.utils.matrices import (
    _Matrix,
    _matrix_row,
    _normalize_user_matrix,
    _stack_matrices,
)
from pyoptexplain.utils.names import ensure_unique, normalize_names

ArrayLike = Any
Bound = tuple[Any, Any]


@dataclass(frozen=True)
class LinearConstraintBlockInput:
    """Convenience input for one user-level linear constraint block."""

    name: str
    coefficients: ArrayLike
    rhs: ArrayLike
    sense: Literal["<=", ">=", "=="] = "<="
    kind: str | None = None
    row_names: Sequence[str] | None = None
    metadata: Mapping[str, Any] | None = None


class LinearMatrixProblemHandle:
    """Handle-first entry point for native array-backed LP and MILP problems."""

    def __init__(
        self,
        *,
        sense: Literal["min", "max"],
        c: ArrayLike,
        variable_types: Sequence[VariableType] | None = None,
        A_ub: ArrayLike | None = None,
        b_ub: ArrayLike | None = None,
        A_eq: ArrayLike | None = None,
        b_eq: ArrayLike | None = None,
        bounds: Sequence[Bound] | None = None,
        variable_names: Sequence[str] | None = None,
        inequality_names: Sequence[str] | None = None,
        equality_names: Sequence[str] | None = None,
        constraint_groups: Mapping[str, Sequence[str]] | None = None,
        variable_groups: Mapping[str, Sequence[str]] | None = None,
        objective_constant: float = 0.0,
        metadata: Mapping[str, Any] | None = None,
    ) -> None:
        self.sense = sense
        self.c = c
        self.variable_types = variable_types
        self.A_ub = A_ub
        self.b_ub = b_ub
        self.A_eq = A_eq
        self.b_eq = b_eq
        self.bounds = bounds
        self.variable_names = variable_names
        self.inequality_names = inequality_names
        self.equality_names = equality_names
        self.constraint_groups = constraint_groups
        self.variable_groups = variable_groups
        self.objective_constant = objective_constant
        self.metadata = dict(metadata or {})
        self._constraint_blocks_input: Sequence[ConstraintBlock] | None = None
        self._certificate_input: RepresentationCertificate | None = None
        self._prepared_linear_inputs: _PreparedLinearMatrixInputs | None = None
        self._linear_representation: LinearMatrixRepresentation | None = None

    @classmethod
    def from_constraints(
        cls,
        *,
        sense: Literal["min", "max"],
        c: ArrayLike,
        variable_types: Sequence[VariableType] | None = None,
        constraints: Sequence[LinearConstraintBlockInput],
        bounds: Sequence[Bound] | None = None,
        variable_names: Sequence[str] | None = None,
        constraint_groups: Mapping[str, Sequence[str]] | None = None,
        variable_groups: Mapping[str, Sequence[str]] | None = None,
        objective_constant: float = 0.0,
        metadata: Mapping[str, Any] | None = None,
    ) -> LinearMatrixProblemHandle:
        c_array = _as_objective_vector(c)
        normalized_variable_names = normalize_names(
            variable_names,
            prefix="x",
            count=int(c_array.size),
            label="variable_names",
        )
        assembly = _assemble_constraint_inputs(
            constraints,
            n_variables=int(c_array.size),
            bounds=bounds,
            variable_names=normalized_variable_names,
            constraint_groups=constraint_groups,
        )
        handle = cls(
            sense=sense,
            c=c_array,
            variable_types=variable_types,
            A_ub=assembly["A_ub"],
            b_ub=assembly["b_ub"],
            A_eq=assembly["A_eq"],
            b_eq=assembly["b_eq"],
            bounds=bounds,
            variable_names=normalized_variable_names,
            inequality_names=assembly["inequality_names"],
            equality_names=assembly["equality_names"],
            constraint_groups=assembly["constraint_groups"],
            variable_groups=variable_groups,
            objective_constant=objective_constant,
            metadata=metadata,
        )
        handle._constraint_blocks_input = assembly["constraint_blocks"]
        handle._certificate_input = assembly["certificate"]
        return handle

    @classmethod
    def from_asserted_arrays(
        cls,
        *,
        sense: Literal["min", "max"],
        c: ArrayLike,
        variable_types: Sequence[VariableType] | None = None,
        constraint_blocks: Sequence[ConstraintBlock],
        block_mappings: Mapping[str, Sequence[RepresentationRef]],
        A_ub: ArrayLike | None = None,
        b_ub: ArrayLike | None = None,
        A_eq: ArrayLike | None = None,
        b_eq: ArrayLike | None = None,
        bounds: Sequence[Bound] | None = None,
        variable_names: Sequence[str] | None = None,
        inequality_names: Sequence[str] | None = None,
        equality_names: Sequence[str] | None = None,
        constraint_groups: Mapping[str, Sequence[str]] | None = None,
        objective_constant: float = 0.0,
        metadata: Mapping[str, Any] | None = None,
    ) -> LinearMatrixProblemHandle:
        certificate = RepresentationCertificate(
            representation_kind="linear_matrix",
            problem_class="lp",
            status="asserted",
            source="asserted_arrays",
            block_mappings=block_mappings,
            capabilities=(
                "solve_lp",
                "lp_duals",
                "block_report",
                "block_experiments",
                "scenario_analysis",
            ),
            warnings=(
                "pyoptexplain trusts the supplied matrix and block mappings "
                "without verifying equivalence to another model.",
            ),
        )
        handle = cls(
            sense=sense,
            c=c,
            variable_types=variable_types,
            A_ub=A_ub,
            b_ub=b_ub,
            A_eq=A_eq,
            b_eq=b_eq,
            bounds=bounds,
            variable_names=variable_names,
            inequality_names=inequality_names,
            equality_names=equality_names,
            constraint_groups=constraint_groups,
            objective_constant=objective_constant,
            metadata=metadata,
        )
        handle._constraint_blocks_input = list(constraint_blocks)
        handle._certificate_input = certificate
        return handle

    @classmethod
    def feasibility(
        cls,
        *,
        n_variables: int,
        variable_types: Sequence[VariableType] | None = None,
        constraints: Sequence[LinearConstraintBlockInput] | None = None,
        A_ub: ArrayLike | None = None,
        b_ub: ArrayLike | None = None,
        A_eq: ArrayLike | None = None,
        b_eq: ArrayLike | None = None,
        bounds: Sequence[Bound] | None = None,
        variable_names: Sequence[str] | None = None,
        constraint_groups: Mapping[str, Sequence[str]] | None = None,
        metadata: Mapping[str, Any] | None = None,
    ) -> LinearMatrixProblemHandle:
        c = np.zeros(int(n_variables), dtype=float)
        if constraints is not None:
            if any(value is not None for value in (A_ub, b_ub, A_eq, b_eq)):
                raise ValueError(
                    "feasibility() accepts either constraint inputs or matrix "
                    "arrays, not both."
                )
            return cls.from_constraints(
                sense="min",
                c=c,
                variable_types=variable_types,
                constraints=constraints,
                bounds=bounds,
                variable_names=variable_names,
                constraint_groups=constraint_groups,
                metadata=metadata,
            )
        return cls(
            sense="min",
            c=c,
            variable_types=variable_types,
            A_ub=A_ub,
            b_ub=b_ub,
            A_eq=A_eq,
            b_eq=b_eq,
            bounds=bounds,
            variable_names=variable_names,
            constraint_groups=constraint_groups,
            metadata=metadata,
        )

    @classmethod
    def standard_form(
        cls,
        *,
        c: ArrayLike,
        A_eq: ArrayLike,
        b_eq: ArrayLike,
        sense: Literal["min", "max"] = "min",
        variable_names: Sequence[str] | None = None,
        metadata: Mapping[str, Any] | None = None,
    ) -> LinearMatrixProblemHandle:
        c_array = _as_objective_vector(c)
        return cls(
            sense=sense,
            c=c_array,
            A_eq=A_eq,
            b_eq=b_eq,
            bounds=[(0.0, None) for _ in range(int(c_array.size))],
            variable_names=variable_names,
            metadata=metadata,
        )

    @property
    def constraint_blocks(self) -> list[ConstraintBlock]:
        return list(self.linear_representation().constraint_blocks)

    def basic_representation(self) -> BasicProblemRepresentation:
        representation = self.linear_representation()
        return BasicProblemRepresentation(
            native_object=self,
            solve_callback=representation.solve,
            constraint_blocks=representation.constraint_blocks,
            metadata=representation.metadata,
        )

    def linear_representation(self) -> LinearMatrixRepresentation:
        if self._linear_representation is None:
            prepared = self._prepare_linear_inputs()
            self._linear_representation = LinearMatrixRepresentation(
                sense=prepared.sense,
                c=prepared.c,
                variable_types=prepared.variable_types,
                A_ub=prepared.A_ub,
                b_ub=prepared.b_ub,
                A_eq=prepared.A_eq,
                b_eq=prepared.b_eq,
                bounds=prepared.bounds,
                variable_names=prepared.variable_names,
                inequality_names=prepared.inequality_names,
                equality_names=prepared.equality_names,
                constraint_groups=prepared.constraint_groups,
                constraint_blocks=prepared.constraint_blocks,
                certificate=prepared.certificate,
                objective_constant=prepared.objective_constant,
                metadata=prepared.metadata,
                variable_groups=prepared.variable_groups,
            )
        return self._linear_representation

    def solve(self, *args: Any, **kwargs: Any) -> SolveResult:
        return self.linear_representation().solve(*args, **kwargs)

    def _prepare_linear_inputs(self) -> _PreparedLinearMatrixInputs:
        if self._prepared_linear_inputs is None:
            self._prepared_linear_inputs = _prepare_linear_matrix_inputs(
                sense=self.sense,
                c=self.c,
                variable_types=self.variable_types,
                A_ub=self.A_ub,
                b_ub=self.b_ub,
                A_eq=self.A_eq,
                b_eq=self.b_eq,
                bounds=self.bounds,
                variable_names=self.variable_names,
                inequality_names=self.inequality_names,
                equality_names=self.equality_names,
                constraint_groups=self.constraint_groups,
                variable_groups=self.variable_groups,
                constraint_blocks=self._constraint_blocks_input,
                certificate=self._certificate_input,
                objective_constant=self.objective_constant,
                metadata=self.metadata,
            )
        return self._prepared_linear_inputs


@dataclass(frozen=True)
class _PreparedLinearMatrixInputs:
    """Private bundle of normalized inputs ready for representation construction."""

    sense: Literal["min", "max"]
    c: np.ndarray
    variable_types: list[str]
    A_ub: _Matrix | None
    b_ub: np.ndarray | None
    A_eq: _Matrix | None
    b_eq: np.ndarray | None
    bounds: list[tuple[float | None, float | None]]
    variable_names: list[str]
    inequality_names: list[str]
    equality_names: list[str]
    constraint_groups: dict[str, list[str]]
    variable_groups: dict[str, list[str]]
    constraint_blocks: list[ConstraintBlock]
    certificate: RepresentationCertificate
    objective_constant: float
    metadata: dict[str, Any]


def _prepare_linear_matrix_inputs(
    *,
    sense: Literal["min", "max"],
    c: ArrayLike,
    variable_types: Sequence[VariableType] | None = None,
    A_ub: ArrayLike | None = None,
    b_ub: ArrayLike | None = None,
    A_eq: ArrayLike | None = None,
    b_eq: ArrayLike | None = None,
    bounds: Sequence[Bound] | None = None,
    variable_names: Sequence[str] | None = None,
    inequality_names: Sequence[str] | None = None,
    equality_names: Sequence[str] | None = None,
    constraint_groups: Mapping[str, Sequence[str]] | None = None,
    variable_groups: Mapping[str, Sequence[str]] | None = None,
    constraint_blocks: Sequence[ConstraintBlock] | None = None,
    certificate: RepresentationCertificate | None = None,
    objective_constant: float = 0.0,
    metadata: Mapping[str, Any] | None = None,
) -> _PreparedLinearMatrixInputs:
    if sense not in {"min", "max"}:
        raise ValueError("sense must be either 'min' or 'max'.")
    c_array = _as_objective_vector(c)
    A_ub_array, b_ub_array = _normalize_constraint_pair(
        A_ub,
        b_ub,
        matrix_name="A_ub",
        rhs_name="b_ub",
    )
    A_eq_array, b_eq_array = _normalize_constraint_pair(
        A_eq,
        b_eq,
        matrix_name="A_eq",
        rhs_name="b_eq",
    )
    _validate_column_compatibility(A_ub_array, A_eq_array)
    _validate_matrix_dimensions(c_array, A_ub_array, A_eq_array)
    normalized_variable_names = normalize_names(
        variable_names,
        prefix="x",
        count=int(c_array.size),
        label="variable_names",
    )
    normalized_inequality_names = normalize_names(
        inequality_names,
        prefix="ineq",
        count=0 if b_ub_array is None else int(b_ub_array.size),
        label="inequality_names",
    )
    normalized_equality_names = normalize_names(
        equality_names,
        prefix="eq",
        count=0 if b_eq_array is None else int(b_eq_array.size),
        label="equality_names",
    )
    normalized_bounds = _normalize_bounds(bounds, dimension=int(c_array.size))
    normalized_variable_types = _normalize_variable_types(
        variable_types,
        dimension=int(c_array.size),
    )
    normalized_bounds = _normalize_binary_bounds(normalized_variable_types, normalized_bounds)
    groupable_names = (
        {block.name for block in constraint_blocks}
        if constraint_blocks is not None
        else set(normalized_inequality_names) | set(normalized_equality_names)
    )
    normalized_groups = normalize_constraint_groups(
        constraint_groups,
        known_names=groupable_names,
    )
    normalized_variable_groups = normalize_variable_groups(
        variable_groups,
        known_names=set(normalized_variable_names),
    )
    if constraint_blocks is None:
        normalized_blocks = _default_blocks_from_inputs(
            variable_names=normalized_variable_names,
            inequality_names=normalized_inequality_names,
            equality_names=normalized_equality_names,
            bounds=normalized_bounds,
            constraint_groups=normalized_groups,
        )
    else:
        normalized_blocks = list(constraint_blocks)
    ensure_unique([block.id for block in normalized_blocks], label="constraint block ids")
    ensure_unique([block.name for block in normalized_blocks], label="constraint block names")
    if certificate is None:
        if constraint_blocks is not None:
            raise ValueError("custom constraint_blocks require a certificate.")
        certificate = _default_certificate_from_inputs(
            variable_names=normalized_variable_names,
            inequality_names=normalized_inequality_names,
            equality_names=normalized_equality_names,
            bounds=normalized_bounds,
        )
    certificate = _certificate_for_variable_types(certificate, normalized_variable_types)
    return _PreparedLinearMatrixInputs(
        sense=sense,
        c=c_array,
        variable_types=normalized_variable_types,
        A_ub=A_ub_array,
        b_ub=b_ub_array,
        A_eq=A_eq_array,
        b_eq=b_eq_array,
        bounds=normalized_bounds,
        variable_names=normalized_variable_names,
        inequality_names=normalized_inequality_names,
        equality_names=normalized_equality_names,
        constraint_groups=normalized_groups,
        variable_groups=normalized_variable_groups,
        constraint_blocks=normalized_blocks,
        certificate=certificate,
        objective_constant=float(objective_constant),
        metadata=dict(metadata or {}),
    )


def _default_blocks_from_inputs(
    *,
    variable_names: Sequence[str],
    inequality_names: Sequence[str],
    equality_names: Sequence[str],
    bounds: Sequence[tuple[float | None, float | None]],
    constraint_groups: Mapping[str, Sequence[str]],
) -> list[ConstraintBlock]:
    blocks: list[ConstraintBlock] = []
    for name in inequality_names:
        blocks.append(
            ConstraintBlock(
                id=f"constraint:{name}",
                name=name,
                kind="linear_inequality",
                group=group_for(name, constraint_groups),
            )
        )
    for name in equality_names:
        blocks.append(
            ConstraintBlock(
                id=f"constraint:{name}",
                name=name,
                kind="linear_equality",
                group=group_for(name, constraint_groups),
            )
        )
    for variable_index, variable_name in enumerate(variable_names):
        lower, upper = bounds[variable_index]
        if lower is not None:
            blocks.append(
                _bound_block(
                    variable_name,
                    variable_index=variable_index,
                    bound_type="lower",
                    value=lower,
                )
            )
        if upper is not None:
            blocks.append(
                _bound_block(
                    variable_name,
                    variable_index=variable_index,
                    bound_type="upper",
                    value=upper,
                )
            )
    return blocks


def _default_certificate_from_inputs(
    *,
    variable_names: Sequence[str],
    inequality_names: Sequence[str],
    equality_names: Sequence[str],
    bounds: Sequence[tuple[float | None, float | None]],
) -> RepresentationCertificate:
    mappings: dict[str, tuple[RepresentationRef, ...]] = {}
    for index, name in enumerate(inequality_names):
        mappings[f"constraint:{name}"] = (
            RepresentationRef(kind="ineq_row", identifier=index),
        )
    for index, name in enumerate(equality_names):
        mappings[f"constraint:{name}"] = (
            RepresentationRef(kind="eq_row", identifier=index),
        )
    for variable_index, variable_name in enumerate(variable_names):
        lower, upper = bounds[variable_index]
        if lower is not None:
            mappings[f"bound:{variable_name}:lower"] = (
                _bound_ref(variable_name, variable_index, bound_type="lower"),
            )
        if upper is not None:
            mappings[f"bound:{variable_name}:upper"] = (
                _bound_ref(variable_name, variable_index, bound_type="upper"),
            )
    return RepresentationCertificate(
        representation_kind="linear_matrix",
        problem_class="lp",
        status="verified",
        source="native_arrays",
        block_mappings=mappings,
        capabilities=(
            "solve_lp",
            "lp_duals",
            "block_report",
            "block_experiments",
            "scenario_analysis",
        ),
    )


def _certificate_for_variable_types(
    certificate: RepresentationCertificate,
    variable_types: Sequence[str],
) -> RepresentationCertificate:
    from dataclasses import replace

    is_mip = any(value != "continuous" for value in variable_types)
    capabilities = [
        capability
        for capability in certificate.capabilities
        if capability
        not in {
            "solve_lp",
            "solve_mip",
            "lp_duals",
            "integrality_relaxation",
            "perturbation_robustness",
        }
    ]
    if is_mip:
        capabilities.extend(
            ("solve_mip", "perturbation_robustness", "integrality_relaxation")
        )
    else:
        capabilities.extend(("solve_lp", "lp_duals", "perturbation_robustness"))
    return replace(
        certificate,
        problem_class="milp" if is_mip else "lp",
        capabilities=tuple(dict.fromkeys(capabilities)),
        limitations=(
            *certificate.limitations,
            *(
                (
                    "Classical sensitivity and duals are available only through "
                    "an explicit LP relaxation.",
                )
                if is_mip
                else ()
            ),
        ),
    )


def _assemble_constraint_inputs(
    constraints: Sequence[LinearConstraintBlockInput],
    *,
    n_variables: int,
    bounds: Sequence[Bound] | None,
    variable_names: Sequence[str],
    constraint_groups: Mapping[str, Sequence[str]] | None,
) -> dict[str, Any]:
    inequality_rows: list[_Matrix] = []
    inequality_rhs: list[float] = []
    inequality_names: list[str] = []
    equality_rows: list[_Matrix] = []
    equality_rhs: list[float] = []
    equality_names: list[str] = []
    constraint_blocks: list[ConstraintBlock] = []
    block_mappings: dict[str, tuple[RepresentationRef, ...]] = {}
    normalized_groups = normalize_constraint_groups(
        constraint_groups,
        known_names={str(item.name) for item in constraints},
    )

    for item in constraints:
        normalized = _normalized_constraint_input(item, n_variables=n_variables)
        block = ConstraintBlock(
            id=f"constraint:{normalized['name']}",
            name=normalized["name"],
            kind=normalized["kind"],
            group=group_for(normalized["name"], normalized_groups),
            metadata=normalized["metadata"],
        )
        constraint_blocks.append(block)
        refs: list[RepresentationRef] = []

        for row_index, row_name in enumerate(normalized["row_names"]):
            ref_metadata = {
                "row_name": row_name,
                "source_constraint": normalized["name"],
                "source_sense": normalized["sense"],
            }
            if normalized["sense"] == "==":
                ref_identifier = len(equality_rows)
                equality_rows.append(
                    _matrix_row(normalized["coefficients"], row_index)
                )
                equality_rhs.append(float(normalized["rhs"][row_index]))
                equality_names.append(row_name)
                refs.append(
                    RepresentationRef(
                        kind="eq_row",
                        identifier=ref_identifier,
                        metadata=ref_metadata,
                    )
                )
            else:
                ref_identifier = len(inequality_rows)
                inequality_rows.append(
                    _matrix_row(normalized["coefficients"], row_index)
                )
                inequality_rhs.append(float(normalized["rhs"][row_index]))
                inequality_names.append(row_name)
                refs.append(
                    RepresentationRef(
                        kind="ineq_row",
                        identifier=ref_identifier,
                        metadata=ref_metadata,
                    )
                )
        block_mappings[block.id] = tuple(refs)

    bound_blocks, bound_mappings = bound_blocks_and_mappings(variable_names, bounds)
    constraint_blocks.extend(bound_blocks)
    block_mappings.update(bound_mappings)
    ensure_unique([block.id for block in constraint_blocks], label="constraint block ids")
    ensure_unique([block.name for block in constraint_blocks], label="constraint block names")
    certificate = RepresentationCertificate(
        representation_kind="linear_matrix",
        problem_class="lp",
        status="verified",
        source="linear_constraint_inputs",
        block_mappings=block_mappings,
        capabilities=(
            "solve_lp",
            "lp_duals",
            "block_report",
            "block_experiments",
            "scenario_analysis",
        ),
    )
    return {
        "A_ub": _matrix_or_none(inequality_rows),
        "b_ub": _rhs_or_none(inequality_rhs),
        "A_eq": _matrix_or_none(equality_rows),
        "b_eq": _rhs_or_none(equality_rhs),
        "inequality_names": inequality_names,
        "equality_names": equality_names,
        "constraint_groups": normalized_groups,
        "constraint_blocks": constraint_blocks,
        "certificate": certificate,
    }


def _normalized_constraint_input(item: LinearConstraintBlockInput, *, n_variables: int) -> dict[str, Any]:
    sense = str(item.sense)
    if sense not in {"<=", ">=", "=="}:
        raise ValueError(
            f"LinearConstraintBlockInput {item.name!r} has unsupported sense "
            f"{sense!r}; expected '<=', '>=', or '=='."
        )
    coefficients = _normalize_user_matrix(
        item.coefficients,
        name=f"LinearConstraintBlockInput {item.name!r} coefficients",
    )
    if coefficients.shape[1] != n_variables:
        raise ValueError(
            f"LinearConstraintBlockInput {item.name!r} coefficients must have "
            f"{n_variables} columns; got {coefficients.shape[1]}."
        )
    rhs = np.asarray(item.rhs, dtype=float)
    if rhs.ndim == 0:
        rhs = rhs.reshape(1)
    if rhs.ndim != 1:
        raise ValueError(
            f"LinearConstraintBlockInput {item.name!r} rhs must be a scalar "
            "or one-dimensional vector."
        )
    if rhs.size != coefficients.shape[0]:
        raise ValueError(
            f"LinearConstraintBlockInput {item.name!r} has {coefficients.shape[0]} "
            f"row(s) but rhs length {rhs.size}."
        )
    row_names = _row_names(item, n_rows=int(rhs.size))
    if sense == ">=":
        coefficients = -coefficients
        rhs = -rhs
    return {
        "name": str(item.name),
        "coefficients": coefficients,
        "rhs": rhs,
        "sense": sense,
        "kind": item.kind
        or ("linear_equality" if sense == "==" else "linear_inequality"),
        "row_names": row_names,
        "metadata": dict(item.metadata or {}),
    }


def _row_names(item: LinearConstraintBlockInput, *, n_rows: int) -> list[str]:
    if item.row_names is not None:
        return normalize_names(
            item.row_names,
            prefix=f"{item.name}_row_",
            count=n_rows,
            label=f"row_names for {item.name!r}",
        )
    if n_rows == 1:
        return [f"{item.name}_row"]
    return [f"{item.name}_row_{index}" for index in range(n_rows)]


def _as_objective_vector(c: ArrayLike) -> np.ndarray:
    c_array = np.asarray(c, dtype=float)
    if c_array.ndim != 1:
        raise ValueError("c must be one-dimensional.")
    if not np.all(np.isfinite(c_array)):
        raise ValueError("c must contain only finite values.")
    return c_array


def _normalize_constraint_pair(matrix: Any | None, rhs: Any | None, *, matrix_name: str, rhs_name: str) -> tuple[_Matrix | None, np.ndarray | None]:
    if matrix is None and rhs is None:
        return None, None
    if matrix is None or rhs is None:
        raise ValueError(f"{matrix_name} and {rhs_name} must be provided together.")
    matrix_array = _normalize_user_matrix(matrix, name=matrix_name)
    rhs_array = np.asarray(rhs, dtype=float)
    if rhs_array.ndim != 1:
        raise ValueError(f"{rhs_name} must be one-dimensional.")
    if matrix_array.shape[0] != rhs_array.size:
        raise ValueError(
            f"{matrix_name} rows must match {rhs_name} length; "
            f"got {matrix_array.shape[0]} rows and length {rhs_array.size}."
        )
    if not np.all(np.isfinite(rhs_array)):
        raise ValueError(f"{rhs_name} must contain only finite values.")
    if matrix_array.shape[0] == 0:
        return None, None
    return matrix_array, rhs_array


def _validate_column_compatibility(A_ub: _Matrix | None, A_eq: _Matrix | None) -> None:
    if A_ub is not None and A_eq is not None and A_ub.shape[1] != A_eq.shape[1]:
        raise ValueError(
            f"A_ub and A_eq must have the same number of columns; "
            f"got {A_ub.shape[1]} and {A_eq.shape[1]}."
        )


def _validate_matrix_dimensions(c: np.ndarray, A_ub: _Matrix | None, A_eq: _Matrix | None) -> None:
    for name, matrix in (("A_ub", A_ub), ("A_eq", A_eq)):
        if matrix is not None and matrix.shape[1] != c.size:
            raise ValueError(
                f"{name} must have {c.size} columns; got {matrix.shape[1]}."
            )


def _normalize_bounds(bounds: Sequence[Bound] | None, *, dimension: int) -> list[tuple[float | None, float | None]]:
    if bounds is None:
        return [(None, None) for _ in range(dimension)]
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


def _normalize_variable_types(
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


def _normalize_binary_bounds(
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


def _matrix_or_none(rows: Sequence[_Matrix]) -> _Matrix | None:
    if not rows:
        return None
    return _stack_matrices(rows)


def _rhs_or_none(values: Sequence[float]) -> np.ndarray | None:
    if not values:
        return None
    return np.asarray(values, dtype=float)
