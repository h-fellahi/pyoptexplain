"""Domain-aware quadratic-objective matrix representation with linear constraints."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, Any, Literal

import numpy as np
from scipy import sparse

from pyoptexplain.core.blocks import ConstraintBlock, VariableBlock, block_by_name
from pyoptexplain.core.certificates import RepresentationCertificate
from pyoptexplain.core.changes import _json_friendly_value
from pyoptexplain.core.results import SolveResult
from pyoptexplain.representations.linear_matrix import (
    LinearMatrixRepresentation,
    _certificate_after_parameter_perturbation,
    _certificate_after_removed_variable,
    _normalized_variable_groups,
    _remove_constraint_group,
    _remove_variable_group,
    _perturbed_parameter_value,
    _validate_certificate,
    _validated_blocks,
    _validated_bounds,
    _validated_constraint_pair,
    _validated_names,
    _validated_variable_blocks,
    _normalized_variable_bounds,
    _validated_variable_types,
    _validated_vector,
    _variable_removal_context,
)
from pyoptexplain.core.solvers import SolveParameters, SolverBackend
from pyoptexplain.utils.matrices import _matrix_format, _validate_normalized_matrix

ArrayLike = Any
Bound = tuple[Any, Any]
VariableType = Literal["continuous", "integer", "binary"]

if TYPE_CHECKING:
    from pyoptexplain.core.representations import BlockObservationProvider


@dataclass
class QuadraticMatrixRepresentation:
    """Array-backed QP or MIQP with a quadratic objective and linear rows."""

    sense: Literal["min", "max"]
    Q: ArrayLike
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

    representation_kind = "quadratic_matrix"
    # Class a derivation lands on when the quadratic term vanishes (QP -> LP).
    # The scenario subclass points this at its linear scenario sibling so the
    # at-scale scenario surface survives the transition.
    _linear_counterpart = LinearMatrixRepresentation

    def __post_init__(self) -> None:
        if self.sense not in {"min", "max"}:
            raise ValueError("sense must be either 'min' or 'max'.")
        self.c = _validated_vector(self.c, name="c")
        self.variable_types = _validated_variable_types(
            self.variable_types,
            dimension=int(self.c.size),
        )
        self.Q = _validated_quadratic_matrix(self.Q, dimension=int(self.c.size))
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
        for name, matrix in (("A_ub", self.A_ub), ("A_eq", self.A_eq)):
            if matrix is not None and matrix.shape[1] != self.c.size:
                raise ValueError(
                    f"{name} must have {self.c.size} columns; got {matrix.shape[1]}."
                )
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
            str(group): [str(name) for name in members]
            for group, members in (self.constraint_groups or {}).items()
        }
        self.constraint_blocks = _validated_blocks(self.constraint_blocks)
        self.variable_groups = _normalized_variable_groups(self.variable_groups)
        self.variable_blocks = _validated_variable_blocks(
            self.variable_blocks,
            variable_names=self.variable_names,
            variable_groups=self.variable_groups,
        )
        if self.certificate is None:
            raise ValueError("QuadraticMatrixRepresentation requires a certificate.")
        # Validate against the base kind (not ``self.representation_kind``) so the
        # structured scenario subclass, which reuses the base matrix certificate,
        # constructs cleanly. This matches the linear base's convention.
        if self.certificate.representation_kind != QuadraticMatrixRepresentation.representation_kind:
            raise ValueError(
                "certificate.representation_kind must match the representation."
            )
        expected_problem_class = "miqp" if self.is_mip else "qp"
        if (
            self.certificate.status in {"verified", "asserted"}
            and self.certificate.problem_class != expected_problem_class
        ):
            raise ValueError(
                "certificate.problem_class must match variable_types; expected "
                f"{expected_problem_class!r}."
            )
        _validate_certificate(
            _certificate_with_kind(self.certificate, "linear_matrix"),
            constraint_blocks=self.constraint_blocks,
            n_inequality_constraints=self.n_inequality_constraints,
            n_equality_constraints=self.n_equality_constraints,
            n_variables=self.n_variables,
            bounds=self.bounds,
        )
        _validate_curvature(self.Q, sense=self.sense)
        self.objective_constant = float(self.objective_constant)
        if not np.isfinite(self.objective_constant):
            raise ValueError("objective_constant must be finite.")
        self.metadata = {
            **dict(self.metadata or {}),
            "quadratic_matrix_format": _matrix_format(self.Q),
            "inequality_matrix_format": _matrix_format(self.A_ub),
            "equality_matrix_format": _matrix_format(self.A_eq),
            "objective_convention": "0.5 * x.T @ Q @ x + c.T @ x + constant",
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

    def solve(
        self,
        options: SolveParameters | None = None,
        backend: SolverBackend | None = None,
    ) -> SolveResult:
        if backend is None:
            from pyoptexplain.solvers.defaults import default_backend_for

            backend = default_backend_for(self)
        return backend.solve(self, options)

    def with_perturbed_parameter_family(
        self,
        target: str,
        *,
        delta: float,
        mode: str = "relative",
        direction: Any | None = None,
    ) -> QuadraticMatrixRepresentation:
        """Return a derived QP with one supported parameter family perturbed."""
        solve_capability = "solve_miqp" if self.is_mip else "solve_qp"
        if not self.certificate.allows(solve_capability):
            raise ValueError(
                "Parameter-family perturbations require an analysis-ready "
                f"{solve_capability} certificate."
            )
        target = str(target)
        mode = str(mode)
        attributes = {
            "quadratic_objective": "Q",
            "objective": "c",
            "inequality_rhs": "b_ub",
            "equality_rhs": "b_eq",
            "inequality_lhs": "A_ub",
            "equality_lhs": "A_eq",
        }
        if target not in attributes:
            raise ValueError(
                f"Unknown perturbation target {target!r}; expected one of "
                f"{', '.join(attributes)}."
            )
        if mode not in {"relative", "absolute"}:
            raise ValueError("Perturbation mode must be 'relative' or 'absolute'.")
        attribute = attributes[target]
        value = getattr(self, attribute)
        if value is None:
            raise ValueError(
                f"Perturbation target {target!r} is unavailable in this representation."
            )
        if target == "quadratic_objective" and direction is not None:
            _validate_symmetric_direction(direction, shape=self.Q.shape)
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
        try:
            return replace(
                self,
                **{attribute: perturbed},
                certificate=certificate,
                block_observation_provider=None,
            )
        except ValueError as exc:
            if target == "quadratic_objective":
                raise _InvalidQuadraticPerturbationError(str(exc)) from exc
            raise

    def with_changed_block_rhs(
        self,
        block_name: str,
        *,
        delta: Any = 0.0,
        value: Any | None = None,
    ) -> QuadraticMatrixRepresentation:
        changed = self._linear_surrogate().with_changed_block_rhs(
            block_name,
            delta=delta,
            value=value,
        )
        return self._from_linear(changed)

    def with_relaxed_block(
        self,
        block_name: str,
        *,
        delta: Any = 0.0,
    ) -> QuadraticMatrixRepresentation:
        return self._from_linear(
            self._linear_surrogate().with_relaxed_block(block_name, delta=delta)
        )

    def with_objective_coefficient(self, variable_name: str, *, value: Any | None = None, delta: Any | None = None) -> QuadraticMatrixRepresentation:
        return self._from_linear(
            self._linear_surrogate().with_objective_coefficient(
                variable_name, value=value, delta=delta
            )
        )

    def with_variable_bounds(self, variable_name: str, *, lower: Any = None, upper: Any = None) -> QuadraticMatrixRepresentation:
        return self._from_linear(
            self._linear_surrogate().with_variable_bounds(
                variable_name, lower=lower, upper=upper
            )
        )

    def with_changed_variable_bounds(self, variable_name: str, *, lower_delta: Any = 0.0, upper_delta: Any = 0.0) -> QuadraticMatrixRepresentation:
        return self._from_linear(
            self._linear_surrogate().with_changed_variable_bounds(
                variable_name, lower_delta=lower_delta, upper_delta=upper_delta
            )
        )

    def with_scaled_quadratic_objective(self, factor: float) -> QuadraticMatrixRepresentation:
        """Return a derived representation with the whole matrix ``Q`` scaled by ``factor``.

        ``factor`` must be positive: a positive factor preserves the required
        semidefiniteness, while zero or a negative factor would remove or invert
        the curvature.
        """
        if not self.certificate.allows("block_experiments"):
            raise ValueError(
                "Scaling the quadratic objective requires an analysis-ready "
                "block_experiments certificate."
            )
        scale = _validated_scale_factor(factor)
        if scale <= 0.0:
            raise ValueError(
                "ScaleQuadraticObjective factor must be positive; a zero or "
                "negative factor removes or inverts the curvature."
            )
        scaled_Q = self.Q * scale
        certificate = _certificate_after_quadratic_transformation(
            self.certificate,
            operation="scale_quadratic_objective",
            parameters={"factor": scale},
        )
        return replace(
            self,
            Q=scaled_Q,
            certificate=certificate,
            block_observation_provider=None,
        )

    def with_scaled_quadratic_diagonal(self, factor: float) -> QuadraticMatrixRepresentation:
        """Return a derived representation with only the diagonal of ``Q`` scaled.

        A ``factor`` of at least one always preserves semidefiniteness. A smaller
        factor may not; :meth:`psd_safe_diagonal_scale_lower_bound` reports the
        lowest factor that does, and the exact semidefiniteness check is enforced
        on the derived representation.
        """
        if not self.certificate.allows("block_experiments"):
            raise ValueError(
                "Scaling the quadratic diagonal requires an analysis-ready "
                "block_experiments certificate."
            )
        scale = _validated_scale_factor(factor)
        if scale < 0.0:
            raise ValueError("ScaleQuadraticDiagonal factor must be nonnegative.")
        dense = (
            self.Q.toarray()
            if sparse.issparse(self.Q)
            else np.array(self.Q, dtype=float, copy=True)
        )
        np.fill_diagonal(dense, np.diag(dense) * scale)
        scaled_Q = sparse.csr_matrix(dense) if sparse.issparse(self.Q) else dense
        certificate = _certificate_after_quadratic_transformation(
            self.certificate,
            operation="scale_quadratic_diagonal",
            parameters={"factor": scale},
        )
        try:
            return replace(
                self,
                Q=scaled_Q,
                certificate=certificate,
                block_observation_provider=None,
            )
        except ValueError as exc:
            if "semidefinite" not in str(exc):
                raise
            bound = self.psd_safe_diagonal_scale_lower_bound()
            raise ValueError(
                f"Scaling the diagonal of Q by {scale:g} breaks the required "
                f"semidefiniteness. The lowest factor that preserves it is {bound:g}."
            ) from exc

    def psd_safe_diagonal_scale_lower_bound(self) -> float:
        """Return the lowest diagonal-scale factor that keeps ``Q`` semidefinite.

        Scaling the diagonal by ``s`` writes ``Q`` as ``Q - (1 - s) D`` with
        ``D = diag(Q)``. Congruence by ``D^{-1/2}`` shows this stays positive
        semidefinite exactly when ``s >= 1 - lambda_min(D^{-1/2} Q D^{-1/2})``, so
        that threshold is the smallest factor that preserves it: factors at or
        above it are safe, below it the matrix loses semidefiniteness.
        """
        dense = (
            self.Q.toarray()
            if sparse.issparse(self.Q)
            else np.asarray(self.Q, dtype=float)
        )
        diagonal = np.diag(dense)
        positive = diagonal > 0.0
        if not positive.any():
            return 0.0
        scale = np.sqrt(diagonal[positive])
        normalized = dense[np.ix_(positive, positive)] / np.outer(scale, scale)
        smallest_eigenvalue = float(np.linalg.eigvalsh(normalized)[0])
        return max(0.0, 1.0 - smallest_eigenvalue)

    def with_removed_block(self, block_name: str) -> QuadraticMatrixRepresentation:
        return self._from_linear(
            self._linear_surrogate().with_removed_block(block_name)
        )

    def with_removed_variable(self, variable_name: str, *, value: float):
        """Fix a variable to ``value``, folding its contribution into the model.

        Returns a :class:`QuadraticMatrixRepresentation` when a quadratic term
        survives, or a :class:`LinearMatrixRepresentation` when removing the
        variable leaves no quadratic terms (problem class QP -> LP).
        """
        if not self.certificate.allows("block_experiments"):
            raise ValueError(
                "Removing a variable requires an analysis-ready block_experiments certificate."
            )
        context = _variable_removal_context(self, variable_name, value)
        Q_dense = (
            self.Q.toarray() if sparse.issparse(self.Q) else np.asarray(self.Q, dtype=float)
        )
        index = context.index
        q_ii = float(Q_dense[index, index])
        remaining = [position for position in range(self.n_variables) if position != index]
        Q_remaining = Q_dense[np.ix_(remaining, remaining)]
        q_offdiagonal = Q_dense[index, remaining]
        new_c = context.c_remaining + context.value * q_offdiagonal
        new_constant = (
            self.objective_constant
            + context.c_i * context.value
            + 0.5 * q_ii * context.value * context.value
        )
        if not _has_quadratic_terms(Q_remaining):
            certificate = _certificate_after_removed_variable(
                self.certificate,
                removed_block=context.removed_variable_block,
                block_mappings=context.block_mappings,
                internal_mappings=context.internal_mappings,
                representation_kind="linear_matrix",
                problem_class=context.problem_class_linear,
                value=context.value,
            )
            return self._linear_counterpart(
                sense=self.sense,
                c=new_c,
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
                objective_constant=new_constant,
                metadata=self.metadata,
                variable_blocks=context.variable_blocks,
                variable_groups=context.variable_groups,
            )
        problem_class = "miqp" if context.problem_class_linear == "milp" else "qp"
        new_Q = (
            sparse.csr_matrix(Q_remaining) if sparse.issparse(self.Q) else Q_remaining
        )
        certificate = _certificate_after_removed_variable(
            self.certificate,
            removed_block=context.removed_variable_block,
            block_mappings=context.block_mappings,
            internal_mappings=context.internal_mappings,
            representation_kind="quadratic_matrix",
            problem_class=problem_class,
            value=context.value,
        )
        return replace(
            self,
            Q=new_Q,
            c=new_c,
            variable_types=context.variable_types,
            A_ub=context.A_ub,
            b_ub=context.b_ub,
            A_eq=context.A_eq,
            b_eq=context.b_eq,
            bounds=context.bounds,
            variable_names=context.variable_names,
            constraint_groups=context.constraint_groups,
            constraint_blocks=context.constraint_blocks,
            certificate=certificate,
            objective_constant=new_constant,
            variable_blocks=context.variable_blocks,
            variable_groups=context.variable_groups,
        )

    def with_removed_constraint_group(self, group_name: str):
        return _remove_constraint_group(self, group_name)

    def with_removed_variable_group(self, group_name: str, values: Mapping[str, float]):
        return _remove_variable_group(self, group_name, values)

    def with_relaxed_integrality(
        self,
        variable_names: Sequence[str] | None = None,
    ) -> QuadraticMatrixRepresentation:
        return self._from_linear(
            self._linear_surrogate().with_relaxed_integrality(variable_names)
        )

    def _linear_surrogate(self) -> LinearMatrixRepresentation:
        # Internal intermediate only: _from_linear immediately promotes the
        # result back to this class, so the plain linear class suffices here.
        return LinearMatrixRepresentation(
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
            constraint_blocks=self.constraint_blocks,
            certificate=_certificate_with_kind(self.certificate, "linear_matrix"),
            objective_constant=self.objective_constant,
            metadata=self.metadata,
            variable_blocks=self.variable_blocks,
            variable_groups=self.variable_groups,
        )

    def _from_linear(
        self,
        representation: LinearMatrixRepresentation,
    ) -> QuadraticMatrixRepresentation:
        # Copy of self (Q kept) with every linear field taken from the derived
        # linear representation.
        return replace(
            self,
            sense=representation.sense,
            c=representation.c,
            variable_types=representation.variable_types,
            A_ub=representation.A_ub,
            b_ub=representation.b_ub,
            A_eq=representation.A_eq,
            b_eq=representation.b_eq,
            bounds=representation.bounds,
            variable_names=representation.variable_names,
            inequality_names=representation.inequality_names,
            equality_names=representation.equality_names,
            constraint_groups=representation.constraint_groups,
            constraint_blocks=representation.constraint_blocks,
            certificate=_certificate_with_kind(
                representation.certificate,
                QuadraticMatrixRepresentation.representation_kind,
            ),
            objective_constant=representation.objective_constant,
            metadata=representation.metadata,
            variable_blocks=representation.variable_blocks,
            variable_groups=representation.variable_groups,
        )


def _certificate_with_kind(
    certificate: RepresentationCertificate,
    kind: str,
) -> RepresentationCertificate:
    capabilities = [
        capability
        for capability in certificate.capabilities
        if capability
        not in {"solve_lp", "lp_duals", "solve_mip", "solve_qp", "solve_miqp", "qp_duals"}
    ]
    if kind == "linear_matrix":
        if certificate.problem_class == "miqp":
            capabilities.extend(("solve_mip", "integrality_relaxation"))
            problem_class = "milp"
        else:
            capabilities.extend(("solve_lp", "lp_duals"))
            problem_class = "lp"
    else:
        if certificate.problem_class == "milp":
            capabilities.extend(("solve_miqp", "integrality_relaxation"))
            problem_class = "miqp"
        else:
            capabilities.extend(("solve_qp", "qp_duals"))
            problem_class = "qp"
    return replace(
        certificate,
        representation_kind=kind,
        problem_class=problem_class,
        capabilities=tuple(dict.fromkeys(capabilities)),
    )


def _validated_scale_factor(factor: Any) -> float:
    value = float(factor)
    if not np.isfinite(value):
        raise ValueError("scale factor must be finite.")
    return value


def _certificate_after_quadratic_transformation(certificate: RepresentationCertificate, *, operation: str, parameters: Mapping[str, Any]) -> RepresentationCertificate:
    metadata = dict(certificate.metadata)
    history = list(metadata.get("transformation_history", ()))
    history.append(
        {
            "operation": operation,
            "parameters": {
                str(name): _json_friendly_value(value)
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
    return replace(
        certificate,
        source="pyoptexplain_experiment",
        metadata=metadata,
    )


def _has_quadratic_terms(matrix: Any) -> bool:
    """Return whether a (dense) matrix carries a nonzero quadratic term."""
    dense = np.asarray(matrix, dtype=float)
    if dense.size == 0:
        return False
    scale = max(1.0, float(np.max(np.abs(dense))))
    return bool(np.any(np.abs(dense) > 1e-10 * scale))


def _validated_quadratic_matrix(value: Any, *, dimension: int):
    matrix = _validate_normalized_matrix(value, name="Q")
    if matrix.shape != (dimension, dimension):
        raise ValueError(
            f"Q must have shape ({dimension}, {dimension}); got {matrix.shape}."
        )
    dense = matrix.toarray() if sparse.issparse(matrix) else np.asarray(matrix)
    scale = max(1.0, float(np.max(np.abs(dense))))
    tolerance = 1e-10 * scale
    if not np.allclose(dense, dense.T, rtol=1e-10, atol=tolerance):
        raise ValueError("Q must be numerically symmetric.")
    if not np.any(np.abs(dense) > tolerance):
        raise ValueError(
            "Q must contain a nonzero quadratic term; use LinearMatrixRepresentation "
            "for a linear objective."
        )
    return sparse.csr_matrix(matrix) if sparse.issparse(matrix) else dense.astype(float)


def _validate_curvature(Q: Any, *, sense: str) -> None:
    dense = Q.toarray() if sparse.issparse(Q) else np.asarray(Q, dtype=float)
    eigenvalues = np.linalg.eigvalsh(dense)
    scale = max(1.0, float(np.max(np.abs(eigenvalues))))
    tolerance = 1e-9 * scale
    if sense == "min" and float(np.min(eigenvalues)) < -tolerance:
        raise ValueError("Minimization Q must be positive semidefinite.")
    if sense == "max" and float(np.max(eigenvalues)) > tolerance:
        raise ValueError("Maximization Q must be negative semidefinite.")


class _InvalidQuadraticPerturbationError(ValueError):
    """Raised when a Q perturbation leaves the supported QP problem class."""


def _validate_symmetric_direction(direction: Any, *, shape: tuple[int, int]) -> None:
    matrix = (
        direction.toarray()
        if sparse.issparse(direction)
        else np.asarray(direction, dtype=float)
    )
    if matrix.shape != shape:
        raise ValueError(
            "Perturbation direction for 'quadratic_objective' must have shape "
            f"{shape}; got {matrix.shape}."
        )
    if not np.all(np.isfinite(matrix)):
        raise ValueError(
            "Perturbation direction for 'quadratic_objective' must be finite."
        )
    scale = max(1.0, float(np.max(np.abs(matrix))))
    if not np.allclose(matrix, matrix.T, rtol=1e-10, atol=1e-10 * scale):
        raise ValueError(
            "Perturbation direction for 'quadratic_objective' must be symmetric."
        )
