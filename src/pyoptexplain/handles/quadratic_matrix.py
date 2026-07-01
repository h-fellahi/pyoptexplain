"""Problem handle for direct quadratic matrix problems."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import replace
from typing import Any, Literal

from pyoptexplain.core.blocks import ConstraintBlock
from pyoptexplain.core.certificates import RepresentationCertificate, RepresentationRef
from pyoptexplain.core.results import SolveResult
from pyoptexplain.handles.linear_matrix import (
    LinearConstraintBlockInput,
    LinearMatrixProblemHandle,
)
from pyoptexplain.representations.basic import BasicProblemRepresentation
from pyoptexplain.representations.linear_matrix import VariableType
from pyoptexplain.representations.quadratic_matrix import QuadraticMatrixRepresentation
from pyoptexplain.utils.matrices import _normalize_user_matrix

ArrayLike = Any
Bound = tuple[Any, Any]


class QuadraticMatrixProblemHandle:
    """Handle-first entry point for quadratic-objective problems."""

    def __init__(
        self,
        *,
        sense: Literal["min", "max"],
        Q: ArrayLike,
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
        self.Q = _normalize_user_matrix(Q, name="Q")
        self._linear_handle = LinearMatrixProblemHandle(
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
            variable_groups=variable_groups,
            objective_constant=objective_constant,
            metadata=metadata,
        )
        self._quadratic_representation: QuadraticMatrixRepresentation | None = None

    @classmethod
    def from_constraints(
        cls,
        *,
        sense: Literal["min", "max"],
        Q: ArrayLike,
        c: ArrayLike,
        constraints: Sequence[LinearConstraintBlockInput],
        variable_types: Sequence[VariableType] | None = None,
        bounds: Sequence[Bound] | None = None,
        variable_names: Sequence[str] | None = None,
        constraint_groups: Mapping[str, Sequence[str]] | None = None,
        variable_groups: Mapping[str, Sequence[str]] | None = None,
        objective_constant: float = 0.0,
        metadata: Mapping[str, Any] | None = None,
    ) -> QuadraticMatrixProblemHandle:
        linear = LinearMatrixProblemHandle.from_constraints(
            sense=sense,
            c=c,
            constraints=constraints,
            variable_types=variable_types,
            bounds=bounds,
            variable_names=variable_names,
            constraint_groups=constraint_groups,
            variable_groups=variable_groups,
            objective_constant=objective_constant,
            metadata=metadata,
        )
        return cls._from_linear_handle(Q, linear)

    @classmethod
    def from_asserted_arrays(
        cls,
        *,
        sense: Literal["min", "max"],
        Q: ArrayLike,
        c: ArrayLike,
        constraint_blocks: Sequence[ConstraintBlock],
        block_mappings: Mapping[str, Sequence[RepresentationRef]],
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
        objective_constant: float = 0.0,
        metadata: Mapping[str, Any] | None = None,
    ) -> QuadraticMatrixProblemHandle:
        linear = LinearMatrixProblemHandle.from_asserted_arrays(
            sense=sense,
            c=c,
            constraint_blocks=constraint_blocks,
            block_mappings=block_mappings,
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
        return cls._from_linear_handle(Q, linear)

    @classmethod
    def _from_linear_handle(
        cls,
        Q: ArrayLike,
        linear: LinearMatrixProblemHandle,
    ) -> QuadraticMatrixProblemHandle:
        handle = cls.__new__(cls)
        handle.Q = _normalize_user_matrix(Q, name="Q")
        handle._linear_handle = linear
        handle._quadratic_representation = None
        return handle

    @property
    def constraint_blocks(self) -> list[ConstraintBlock]:
        return list(self.quadratic_representation().constraint_blocks)

    def basic_representation(self) -> BasicProblemRepresentation:
        representation = self.quadratic_representation()
        return BasicProblemRepresentation(
            native_object=self,
            solve_callback=representation.solve,
            constraint_blocks=representation.constraint_blocks,
            metadata=representation.metadata,
        )

    def quadratic_representation(self) -> QuadraticMatrixRepresentation:
        if self._quadratic_representation is None:
            linear = self._linear_handle.linear_representation()
            certificate = _quadratic_certificate(linear.certificate)
            self._quadratic_representation = QuadraticMatrixRepresentation(
                sense=linear.sense,
                Q=self.Q,
                c=linear.c,
                variable_types=linear.variable_types,
                A_ub=linear.A_ub,
                b_ub=linear.b_ub,
                A_eq=linear.A_eq,
                b_eq=linear.b_eq,
                bounds=linear.bounds,
                variable_names=linear.variable_names,
                inequality_names=linear.inequality_names,
                equality_names=linear.equality_names,
                constraint_groups=linear.constraint_groups,
                constraint_blocks=linear.constraint_blocks,
                certificate=certificate,
                objective_constant=linear.objective_constant,
                metadata=linear.metadata,
                variable_groups=linear.variable_groups,
            )
        return self._quadratic_representation

    def solve(self, *args: Any, **kwargs: Any) -> SolveResult:
        return self.quadratic_representation().solve(*args, **kwargs)


def _quadratic_certificate(
    certificate: RepresentationCertificate,
) -> RepresentationCertificate:
    capabilities = [
        capability
        for capability in certificate.capabilities
        if capability not in {"solve_lp", "solve_mip", "lp_duals"}
    ]
    is_miqp = certificate.problem_class == "milp"
    limitations = tuple(
        (
            "Quadratic-program duals are available only through an explicit "
            "QP relaxation."
            if is_miqp
            and limitation
            == "Classical sensitivity and duals are available only through "
            "an explicit LP relaxation."
            else limitation
        )
        for limitation in certificate.limitations
    )
    capabilities.extend(
        ["solve_miqp", "integrality_relaxation"]
        if is_miqp
        else ["solve_qp", "qp_duals"]
    )
    source = {
        "native_arrays": "native_quadratic_arrays",
        "linear_constraint_inputs": "quadratic_constraint_inputs",
        "asserted_arrays": "asserted_quadratic_arrays",
    }.get(certificate.source, certificate.source)
    return replace(
        certificate,
        representation_kind="quadratic_matrix",
        problem_class="miqp" if is_miqp else "qp",
        source=source,
        capabilities=tuple(dict.fromkeys(capabilities)),
        limitations=limitations,
    )
