"""Row builders for diagnostic tables.

Each function turns one representation/result/block combination into a row
dict that the corresponding ``*_table`` function shapes into a DataFrame.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from pyoptexplain.analysis.diagnostics._common import (
    _array_value,
    _block_for_reported_constraint,
    _block_index_by_name,
    _block_observations,
    _bound_value,
    _dual_source,
    _is_within_tolerance,
    _sound_block_dual,
    _with_block_observation,
)
from pyoptexplain.core.results import SolveResult
from pyoptexplain.representations.linear_matrix import LinearMatrixRepresentation


CONSTRAINT_COLUMNS = [
    "name",
    "type",
    "group",
    "lhs",
    "rhs",
    "slack",
    "dual",
    "binding",
]

VARIABLE_COLUMNS = [
    "name",
    "value",
    "objective_coefficient",
    "variable_type",
    "lower_bound",
    "upper_bound",
    "lower_bound_dual",
    "upper_bound_dual",
    "at_lower_bound",
    "at_upper_bound",
]


def linear_constraint_table(representation: Any, result: SolveResult, *, tol: float) -> pd.DataFrame:
    observations = _block_observations(representation, result)
    rows: list[dict[str, Any]] = []
    for block in representation.constraint_blocks:
        row = _linear_block_row(representation, result, block, tol=tol)
        rows.append(
            _with_block_observation(
                row,
                block_name=block.name,
                observations=observations,
                tol=tol,
            )
        )
    return pd.DataFrame(rows, columns=CONSTRAINT_COLUMNS)


def _linear_block_row(representation: LinearMatrixRepresentation, result: SolveResult, block, *, tol: float) -> dict[str, Any]:
    refs = representation.certificate.refs_for(block.id)
    if len(refs) == 1 and refs[0].kind == "ineq_row":
        return _linear_inequality_row(
            representation,
            result,
            block,
            int(refs[0].identifier),
            tol=tol,
        )
    if len(refs) == 1 and refs[0].kind == "eq_row":
        return _linear_equality_row(
            representation,
            result,
            block,
            int(refs[0].identifier),
            tol=tol,
        )
    if len(refs) == 1 and refs[0].kind == "variable_bound":
        return _linear_bound_row(representation, result, block, refs[0], tol=tol)
    if refs and all(ref.kind == "ineq_row" for ref in refs):
        return _linear_multi_inequality_row(
            representation,
            result,
            block,
            refs,
            tol=tol,
        )
    if refs and all(ref.kind == "eq_row" for ref in refs):
        return _linear_multi_equality_row(
            representation,
            result,
            block,
            refs,
            tol=tol,
        )
    return _constraint_row(block=block, binding=False)


def _linear_inequality_row(representation: LinearMatrixRepresentation, result: SolveResult, block, index: int, *, tol: float) -> dict[str, Any]:
    row_name = representation.inequality_names[index]
    lhs = result.constraint_activity.get(row_name, np.nan)
    rhs = result.constraint_rhs.get(
        row_name,
        _array_value(representation.b_ub, index),
    )
    slack = result.constraint_slack.get(row_name, np.nan)
    if np.isnan(slack) and not np.isnan(lhs) and not np.isnan(rhs):
        slack = rhs - lhs
    return _constraint_row(
        block=block,
        lhs=lhs,
        rhs=rhs,
        slack=slack,
        dual=result.constraint_duals.get(row_name, np.nan),
        binding=_is_within_tolerance(slack, tol, scale=(lhs, rhs)),
    )


def _linear_equality_row(representation: LinearMatrixRepresentation, result: SolveResult, block, index: int, *, tol: float) -> dict[str, Any]:
    row_name = representation.equality_names[index]
    lhs = result.constraint_activity.get(row_name, np.nan)
    rhs = result.constraint_rhs.get(
        row_name,
        _array_value(representation.b_eq, index),
    )
    slack = abs(lhs - rhs) if not np.isnan(lhs) and not np.isnan(rhs) else np.nan
    return _constraint_row(
        block=block,
        lhs=lhs,
        rhs=rhs,
        slack=slack,
        dual=result.constraint_duals.get(row_name, np.nan),
        binding=_is_within_tolerance(slack, tol, scale=(lhs, rhs)),
    )


def _linear_bound_row(representation: LinearMatrixRepresentation, result: SolveResult, block, ref, *, tol: float) -> dict[str, Any]:
    variable_name = str(ref.metadata["variable_name"])
    bound_type = str(ref.metadata["bound_type"])
    variable_index = int(ref.metadata["variable_index"])
    value = result.variable_values.get(variable_name, np.nan)
    if bound_type == "lower":
        rhs = _bound_value(representation.lower_bound_for(variable_index))
        slack = value - rhs if not np.isnan(value) and not np.isnan(rhs) else np.nan
        dual = result.lower_bound_duals.get(variable_name, np.nan)
    else:
        rhs = _bound_value(representation.upper_bound_for(variable_index))
        slack = rhs - value if not np.isnan(value) and not np.isnan(rhs) else np.nan
        dual = result.upper_bound_duals.get(variable_name, np.nan)
    return _constraint_row(
        block=block,
        lhs=value,
        rhs=rhs,
        slack=slack,
        dual=dual,
        binding=_is_within_tolerance(slack, tol, scale=(value, rhs)),
    )


def _linear_multi_inequality_row(representation: LinearMatrixRepresentation, result: SolveResult, block, refs, *, tol: float) -> dict[str, Any]:
    row_names = [
        representation.inequality_names[int(ref.identifier)]
        for ref in refs
    ]
    slacks = [result.constraint_slack.get(row_name, np.nan) for row_name in row_names]
    finite_slacks = [slack for slack in slacks if not np.isnan(slack)]
    slack = min(finite_slacks) if finite_slacks else np.nan
    binding = any(
        _is_within_tolerance(
            row_slack,
            tol,
            scale=(
                result.constraint_activity.get(row_name, np.nan),
                result.constraint_rhs.get(row_name, np.nan),
            ),
        )
        for row_name, row_slack in zip(row_names, slacks)
    )
    return _constraint_row(
        block=block,
        slack=slack,
        dual=_sound_block_dual(
            [result.constraint_duals.get(row_name, np.nan) for row_name in row_names],
            tol=tol,
        ),
        binding=binding,
    )


def _linear_multi_equality_row(representation: LinearMatrixRepresentation, result: SolveResult, block, refs, *, tol: float) -> dict[str, Any]:
    residuals = []
    scales = []
    for ref in refs:
        index = int(ref.identifier)
        row_name = representation.equality_names[index]
        lhs = result.constraint_activity.get(row_name, np.nan)
        rhs = result.constraint_rhs.get(
            row_name,
            _array_value(representation.b_eq, index),
        )
        residuals.append(
            lhs - rhs if not np.isnan(lhs) and not np.isnan(rhs) else np.nan
        )
        scales.append((lhs, rhs))
    finite_residuals = [residual for residual in residuals if not np.isnan(residual)]
    return _constraint_row(
        block=block,
        slack=max(abs(residual) for residual in finite_residuals)
        if finite_residuals
        else np.nan,
        binding=bool(residuals)
        and all(
            _is_within_tolerance(residual, tol, scale=scale)
            for residual, scale in zip(residuals, scales)
        ),
    )


def linear_dual_detail_rows(representation: Any, result: SolveResult) -> list[dict[str, Any]]:
    rows = []
    certificate = representation.certificate
    is_mip = bool(getattr(representation, "is_mip", False))
    for block in representation.constraint_blocks:
        for ref in certificate.refs_for(block.id):
            detail_name, dual = _linear_ref_dual(representation, result, ref)
            rows.append(
                _dual_detail_row(
                    representation,
                    result,
                    block=block,
                    ref_kind=ref.kind,
                    ref_identifier=ref.identifier,
                    detail_name=detail_name,
                    dual=dual,
                    mapped=True,
                    refs=(ref,),
                    is_mip=is_mip,
                )
            )
    for component_id, refs in representation.certificate.internal_mappings.items():
        for ref in refs:
            detail_name, dual = _linear_ref_dual(representation, result, ref)
            rows.append(
                _dual_detail_row(
                    representation,
                    result,
                    block=None,
                    ref_kind=ref.kind,
                    ref_identifier=ref.identifier,
                    detail_name=ref.metadata.get("label", detail_name),
                    dual=dual,
                    mapped=True,
                    refs=(ref,),
                    is_mip=is_mip,
                )
            )
    return rows


def _linear_ref_dual(representation: LinearMatrixRepresentation, result: SolveResult, ref) -> tuple[str, float]:
    if ref.kind == "ineq_row":
        name = representation.inequality_names[int(ref.identifier)]
        return name, result.constraint_duals.get(name, np.nan)
    if ref.kind == "eq_row":
        name = representation.equality_names[int(ref.identifier)]
        return name, result.constraint_duals.get(name, np.nan)
    variable_name = str(ref.metadata["variable_name"])
    bound_type = str(ref.metadata["bound_type"])
    if bound_type == "lower":
        return f"{variable_name}_lower_bound", result.lower_bound_duals.get(
            variable_name,
            np.nan,
        )
    return f"{variable_name}_upper_bound", result.upper_bound_duals.get(
        variable_name,
        np.nan,
    )


def linear_variable_table(representation: Any, result: SolveResult, *, tol: float) -> pd.DataFrame:
    rows = []
    variable_types = getattr(representation, "variable_types", None)
    for i, name in enumerate(representation.variable_names):
        value = result.variable_values.get(name, np.nan)
        lower = _bound_value(representation.lower_bound_for(i))
        upper = _bound_value(representation.upper_bound_for(i))
        rows.append(
            {
                "name": name,
                "value": value,
                "objective_coefficient": float(representation.c[i]),
                "variable_type": "continuous"
                if variable_types is None
                else str(variable_types[i]),
                "lower_bound": lower,
                "upper_bound": upper,
                "lower_bound_dual": result.lower_bound_duals.get(name, np.nan),
                "upper_bound_dual": result.upper_bound_duals.get(name, np.nan),
                "at_lower_bound": bool(abs(value - lower) <= tol)
                if not np.isnan(value) and not np.isnan(lower)
                else None,
                "at_upper_bound": bool(abs(value - upper) <= tol)
                if not np.isnan(value) and not np.isnan(upper)
                else None,
            }
        )
    return pd.DataFrame(rows, columns=VARIABLE_COLUMNS)


def block_constraint_table(representation: Any, result: SolveResult, *, tol: float) -> pd.DataFrame:
    rows = []
    for block in representation.constraint_blocks:
        lhs = result.constraint_activity.get(block.name, np.nan)
        rhs = result.constraint_rhs.get(block.name, np.nan)
        slack = result.constraint_slack.get(block.name, np.nan)
        residual = lhs - rhs if not np.isnan(lhs) and not np.isnan(rhs) else np.nan
        binding_value = slack if not np.isnan(slack) else residual
        rows.append(
            _constraint_row(
                block=block,
                lhs=lhs,
                rhs=rhs,
                slack=slack if not np.isnan(slack) else abs(residual),
                dual=result.constraint_duals.get(block.name, np.nan),
                binding=_is_within_tolerance(binding_value, tol, scale=(lhs, rhs)),
            )
        )
    return pd.DataFrame(rows, columns=CONSTRAINT_COLUMNS)


def backend_dual_detail_rows(representation: Any, result: SolveResult) -> list[dict[str, Any]]:
    rows = []
    certificate = representation.certificate
    block_index = _block_index_by_name(representation)
    is_mip = bool(getattr(representation, "is_mip", False))
    for detail_name, dual in result.constraint_duals.items():
        block = _block_for_reported_constraint(representation, detail_name, block_index)
        refs = certificate.refs_for(block.id) if block is not None else ()
        rows.append(
            _dual_detail_row(
                representation,
                result,
                block=block,
                ref_kind="backend_constraint_component",
                ref_identifier=detail_name,
                detail_name=detail_name,
                dual=dual,
                mapped=bool(refs),
                refs=refs,
                is_mip=is_mip,
            )
        )
    return rows


def backend_variable_table(result: SolveResult) -> pd.DataFrame:
    rows = [
        {
            "name": name,
            "value": value,
            "objective_coefficient": np.nan,
            "variable_type": "unknown",
            "lower_bound": np.nan,
            "upper_bound": np.nan,
            "lower_bound_dual": result.lower_bound_duals.get(name, np.nan),
            "upper_bound_dual": result.upper_bound_duals.get(name, np.nan),
            "at_lower_bound": None,
            "at_upper_bound": None,
        }
        for name, value in result.variable_values.items()
    ]
    return pd.DataFrame(rows, columns=VARIABLE_COLUMNS)


def _dual_detail_row(representation: Any, result: SolveResult, *, block, ref_kind: str, ref_identifier: Any, detail_name: str, dual: float, mapped: bool, refs, is_mip: bool | None = None) -> dict[str, Any]:
    certificate = representation.certificate
    return {
        "block_id": None if block is None else block.id,
        "name": None if block is None else block.name,
        "group": None if block is None else block.group,
        "ref_kind": ref_kind,
        "ref_identifier": ref_identifier,
        "detail_name": detail_name,
        "dual": dual,
        "dual_source": _dual_source(representation, result, refs, is_mip),
        "certificate_status": certificate.status,
        "problem_class": certificate.problem_class,
        "mapped_to_representation": mapped,
    }


def _constraint_row(
    *,
    block,
    lhs=np.nan,
    rhs=np.nan,
    slack=np.nan,
    dual=np.nan,
    binding: bool,
) -> dict[str, Any]:
    return {
        "name": block.name,
        "type": block.kind,
        "group": block.group,
        "lhs": lhs,
        "rhs": rhs,
        "slack": slack,
        "dual": dual,
        "binding": binding,
    }
