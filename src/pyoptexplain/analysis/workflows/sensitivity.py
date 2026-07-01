"""Solver-native classical LP sensitivity diagnostics."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from pyoptexplain.core.results import SolveResult, UnsupportedFeature
from pyoptexplain.representations.linear_matrix import LinearMatrixRepresentation
from pyoptexplain.core.solvers import _ClassicalSensitivityData

_VARIABLE_BASIS_LABELS = {
    0: "basic",
    -1: "nonbasic_lower",
    -2: "nonbasic_upper",
    -3: "superbasic",
}
_ROW_BASIS_LABELS = {0: "basic", -1: "nonbasic"}


def reduced_cost_table(representation: object, result: SolveResult, backend: object, *, solve_source: str) -> pd.DataFrame | UnsupportedFeature:
    unsupported = _unsupported(
        "reduced_costs",
        representation,
        result,
        backend,
        required_capability="supports_lp_reduced_costs",
    )
    if unsupported is not None:
        return unsupported
    data = _sensitivity_data(representation, result, backend)
    if isinstance(data, UnsupportedFeature):
        return _with_feature(data, "reduced_costs")
    if data.reduced_costs is None:
        return _unavailable(
            "reduced_costs",
            backend,
            f"The solved {_backend_name(backend)} model does not expose reduced costs.",
        )
    rows = []
    for index, name in enumerate(representation.variable_names):
        basis_code = _code_at(data.variable_basis_codes, index)
        rows.append(
            {
                "name": name,
                "value": _value_at(result.primal_solution, index),
                "objective_coefficient": float(representation.c[index]),
                "reduced_cost": float(data.reduced_costs[index]),
                "basis_status": _basis_label(basis_code, _VARIABLE_BASIS_LABELS),
                "basis_status_code": basis_code,
                "lower_bound": representation.bounds[index][0],
                "upper_bound": representation.bounds[index][1],
                **_provenance(representation, backend, solve_source),
            }
        )
    return pd.DataFrame(rows)


def basis_status_table(representation: object, result: SolveResult, backend: object, *, solve_source: str) -> pd.DataFrame | UnsupportedFeature:
    unsupported = _unsupported(
        "basis_status",
        representation,
        result,
        backend,
        required_capability="supports_lp_basis_status",
    )
    if unsupported is not None:
        return unsupported
    data = _sensitivity_data(representation, result, backend)
    if isinstance(data, UnsupportedFeature):
        return _with_feature(data, "basis_status")
    if data.row_basis_codes is None or data.variable_basis_codes is None:
        return _basis_unavailable("basis_status", backend, data)
    provenance = _provenance(representation, backend, solve_source)
    variable_rows = [
        {
            "component_type": "variable",
            "block_id": None,
            "name": name,
            "group": None,
            "ref_kind": "variable",
            "ref_identifier": index,
            "detail_name": name,
            "basis_status": _basis_label(
                int(data.variable_basis_codes[index]),
                _VARIABLE_BASIS_LABELS,
            ),
            "basis_status_code": int(data.variable_basis_codes[index]),
            **provenance,
        }
        for index, name in enumerate(representation.variable_names)
    ]
    row_rows = [
            {
                "component_type": "row",
                **identity,
                "basis_status": _basis_label(
                    int(data.row_basis_codes[position]),
                    _ROW_BASIS_LABELS,
                ),
                "basis_status_code": int(data.row_basis_codes[position]),
                **provenance,
            }
            for position, identity in enumerate(_row_identities(representation))
        ]
    return pd.DataFrame([*variable_rows, *row_rows])


def rhs_range_table(representation: object, result: SolveResult, backend: object, *, solve_source: str) -> pd.DataFrame | UnsupportedFeature:
    unsupported = _unsupported(
        "rhs_ranges",
        representation,
        result,
        backend,
        required_capability="supports_lp_rhs_ranges",
    )
    if unsupported is not None:
        return unsupported
    data = _sensitivity_data(representation, result, backend)
    if isinstance(data, UnsupportedFeature):
        return _with_feature(data, "rhs_ranges")
    if (
        data.rhs_range_lower is None
        or data.rhs_range_upper is None
        or data.row_basis_codes is None
    ):
        return _basis_unavailable("rhs_ranges", backend, data)
    current = _current_rhs(representation)
    rows = []
    for position, identity in enumerate(_row_identities(representation)):
        value = float(current[position])
        lower = float(data.rhs_range_lower[position])
        upper = float(data.rhs_range_upper[position])
        basis_code = int(data.row_basis_codes[position])
        rows.append(
            {
                **identity,
                "current_rhs": value,
                "range_lower": lower,
                "range_upper": upper,
                "allowable_decrease": value - lower,
                "allowable_increase": upper - value,
                "basis_status": _basis_label(basis_code, _ROW_BASIS_LABELS),
                "basis_status_code": basis_code,
                **_provenance(representation, backend, solve_source),
            }
        )
    return pd.DataFrame(rows)


def objective_range_table(representation: object, result: SolveResult, backend: object, *, solve_source: str) -> pd.DataFrame | UnsupportedFeature:
    unsupported = _unsupported(
        "objective_ranges",
        representation,
        result,
        backend,
        required_capability="supports_lp_objective_ranges",
    )
    if unsupported is not None:
        return unsupported
    data = _sensitivity_data(representation, result, backend)
    if isinstance(data, UnsupportedFeature):
        return _with_feature(data, "objective_ranges")
    if (
        data.objective_range_lower is None
        or data.objective_range_upper is None
        or data.reduced_costs is None
        or data.variable_basis_codes is None
    ):
        return _basis_unavailable("objective_ranges", backend, data)
    rows = []
    for index, name in enumerate(representation.variable_names):
        current = float(representation.c[index])
        lower = float(data.objective_range_lower[index])
        upper = float(data.objective_range_upper[index])
        basis_code = int(data.variable_basis_codes[index])
        rows.append(
            {
                "name": name,
                "current_coefficient": current,
                "range_lower": lower,
                "range_upper": upper,
                "allowable_decrease": current - lower,
                "allowable_increase": upper - current,
                "reduced_cost": float(data.reduced_costs[index]),
                "basis_status": _basis_label(
                    basis_code,
                    _VARIABLE_BASIS_LABELS,
                ),
                "basis_status_code": basis_code,
                **_provenance(representation, backend, solve_source),
            }
        )
    return pd.DataFrame(rows)


def _unsupported(
    feature: str,
    representation: object,
    result: SolveResult,
    backend: object,
    *,
    required_capability: str,
) -> UnsupportedFeature | None:
    if not isinstance(representation, LinearMatrixRepresentation):
        return _unavailable(
            feature,
            backend,
            "Classical LP sensitivity requires LinearMatrixRepresentation.",
        )
    if representation.is_mip:
        return _unavailable(
            feature,
            backend,
            "Classical sensitivity is unavailable for a MILP optimum. Use "
            "analyzer.lp_relaxation() for explicitly derived LP-relaxation sensitivity.",
        )
    denial = representation.certificate.capability_denial_reason("solve_lp")
    if denial is not None:
        return _unavailable(feature, backend, denial)
    capabilities = getattr(backend, "capabilities", None)
    if capabilities is None or not getattr(capabilities, required_capability, False):
        return _unavailable(
            feature,
            backend,
            f"Backend {_backend_name(backend)!r} does not expose {feature}.",
        )
    if result.status != "optimal":
        return _unavailable(
            feature,
            backend,
            f"Classical LP sensitivity requires an optimal solve; got {result.status!r}.",
        )
    return None


def _sensitivity_data(
    representation: object,
    result: SolveResult,
    backend: object,
) -> _ClassicalSensitivityData | UnsupportedFeature:
    extractor = getattr(backend, "_extract_classical_sensitivity", None)
    if not callable(extractor):
        return _unavailable(
            "classical_lp_sensitivity",
            backend,
            f"Backend {_backend_name(backend)!r} does not implement normalized classical LP sensitivity extraction.",
        )
    data = extractor(representation, result)
    if not isinstance(data, _ClassicalSensitivityData):
        return _unavailable(
            "classical_lp_sensitivity",
            backend,
            f"Backend {_backend_name(backend)!r} returned invalid classical LP sensitivity data.",
        )
    if data.unavailable_reason is not None:
        return _unavailable("classical_lp_sensitivity", backend, data.unavailable_reason)
    return data


def _unavailable(feature: str, backend: object, reason: str) -> UnsupportedFeature:
    return UnsupportedFeature(
        feature=feature,
        backend=_backend_name(backend),
        reason=reason,
    )


def _with_feature(unavailable: UnsupportedFeature, feature: str) -> UnsupportedFeature:
    return UnsupportedFeature(
        feature=feature,
        backend=unavailable.backend,
        reason=unavailable.reason,
    )


def _basis_unavailable(
    feature: str,
    backend: object,
    data: _ClassicalSensitivityData,
) -> UnsupportedFeature:
    return _unavailable(
        feature,
        backend,
        data.basis_unavailable_reason
        or (
            f"The configured {_backend_name(backend)} solve did not produce the "
            "simplex basis and sensitivity data required for this table. Pass "
            "resolve_basis=True to explicitly run a separate basis-producing solve."
        ),
    )


def _row_identities(representation: LinearMatrixRepresentation) -> list[dict[str, object]]:
    by_ref: dict[tuple[str, int], tuple[Any, Any]] = {}
    for block in representation.constraint_blocks:
        for ref in representation.certificate.refs_for(block.id):
            if ref.kind in {"ineq_row", "eq_row"}:
                by_ref[(ref.kind, int(ref.identifier))] = (block, ref)
    rows = []
    for kind, names in (
        ("ineq_row", representation.inequality_names),
        ("eq_row", representation.equality_names),
    ):
        for identifier, detail_name in enumerate(names):
            block, ref = by_ref[(kind, identifier)]
            rows.append(
                {
                    "block_id": block.id,
                    "name": block.name,
                    "group": block.group,
                    "ref_kind": kind,
                    "ref_identifier": identifier,
                    "detail_name": ref.metadata.get("label", detail_name),
                }
            )
    return rows


def _current_rhs(representation: LinearMatrixRepresentation) -> np.ndarray:
    return np.concatenate(
        [
            representation.b_ub
            if representation.b_ub is not None
            else np.asarray([], dtype=float),
            representation.b_eq
            if representation.b_eq is not None
            else np.asarray([], dtype=float),
        ]
    )


def _provenance(representation: LinearMatrixRepresentation, backend: object, solve_source: str) -> dict[str, object]:
    return {
        "sensitivity_source": "solver_native",
        "sensitivity_method": "classical_lp_basis",
        "sensitivity_solve_source": solve_source,
        "explicit_basis_solve": solve_source == "basis_resolve",
        "backend": _backend_name(backend),
        "certificate_status": representation.certificate.status,
        "certificate_source": representation.certificate.source,
    }


def _basis_label(code: int | None, labels: dict[int, str]) -> str | None:
    if code is None:
        return None
    return labels.get(code, f"unknown_{code}")


def _code_at(values: np.ndarray | None, index: int) -> int | None:
    if values is None or index >= values.size:
        return None
    return int(values[index])


def _value_at(values: np.ndarray | None, index: int) -> float | None:
    if values is None or index >= values.size:
        return None
    return float(values[index])


def _backend_name(backend: object) -> str:
    return "unconfigured" if backend is None else getattr(
        backend,
        "name",
        type(backend).__name__,
    )
