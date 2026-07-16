"""Public diagnostic tables consumed by ``Analyzer``."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from pyoptexplain.analysis.diagnostics._common import (
    _block_for_reported_constraint,
    _block_index_by_name,
    _dual_source,
)
from pyoptexplain.analysis.diagnostics.rows import (
    block_constraint_table,
    linear_constraint_table,
    linear_dual_detail_rows,
    linear_variable_table,
    backend_dual_detail_rows,
    backend_variable_table,
)
from pyoptexplain.core.results import SolveResult
from pyoptexplain.representations.linear_matrix import LinearMatrixRepresentation
from pyoptexplain.representations.quadratic_matrix import QuadraticMatrixRepresentation


SUMMARY_COLUMNS = [
    "representation_kind",
    "problem_class",
    "certificate_status",
    "certificate_source",
    "transformation_count",
    "status",
    "success",
    "objective_value",
    "best_bound",
    "mip_gap",
    "node_count",
    "n_variables",
    "n_constraint_blocks",
    "backend",
    "message",
]

DUAL_COLUMNS = [
    "name",
    "type",
    "group",
    "dual",
    "dual_source",
    "certificate_status",
    "problem_class",
    "mapped_to_representation",
]

DUAL_DETAIL_COLUMNS = [
    "block_id",
    "name",
    "group",
    "ref_kind",
    "ref_identifier",
    "detail_name",
    "dual",
    "dual_source",
    "certificate_status",
    "problem_class",
    "mapped_to_representation",
]

CONSTRAINT_BLOCK_COLUMNS = ["block_id", "name", "block_kind", "group"]

CONSTRAINT_GROUP_COLUMNS = ["group", "members", "size"]

VARIABLE_BLOCK_COLUMNS = ["block_id", "name", "block_kind", "group"]

VARIABLE_GROUP_COLUMNS = ["group", "members", "size"]

REPRESENTATION_MAPPING_COLUMNS = [
    "block_id",
    "name",
    "representation_kind",
    "ref_kind",
    "ref_identifier",
    "ref_label",
    "ref_role",
    "ref_metadata",
]


def summary_table(representation: Any, result: SolveResult) -> pd.DataFrame:
    certificate = representation.certificate
    return pd.DataFrame(
        [
            {
                "representation_kind": representation.representation_kind,
                "problem_class": certificate.problem_class,
                "certificate_status": certificate.status,
                "certificate_source": certificate.source,
                "transformation_count": len(
                    certificate.metadata.get("transformation_history", ())
                ),
                "status": result.status,
                "success": result.success,
                "objective_value": result.objective_value,
                "best_bound": result.best_bound,
                "mip_gap": result.mip_gap,
                "node_count": result.node_count,
                "n_variables": int(representation.n_variables)
                if hasattr(representation, "n_variables")
                else len(result.variable_values),
                "n_constraint_blocks": len(representation.constraint_blocks),
                "backend": result.solver_name,
                "message": result.message,
            }
        ],
        columns=SUMMARY_COLUMNS,
    )


def constraint_table(representation: Any, result: SolveResult, *, tol: float = 1e-7) -> pd.DataFrame:
    if isinstance(
        representation,
        (
            LinearMatrixRepresentation,
            QuadraticMatrixRepresentation,
        ),
    ):
        return linear_constraint_table(representation, result, tol=tol)
    return block_constraint_table(representation, result, tol=tol)


def variable_table(representation: Any, result: SolveResult, *, tol: float = 1e-7) -> pd.DataFrame:
    if isinstance(
        representation,
        (
            LinearMatrixRepresentation,
            QuadraticMatrixRepresentation,
        ),
    ):
        return linear_variable_table(representation, result, tol=tol)
    return backend_variable_table(result)


def dual_table(representation: Any, result: SolveResult) -> pd.DataFrame:
    constraints = constraint_table(representation, result)
    if constraints.empty:
        return pd.DataFrame(columns=DUAL_COLUMNS)
    certificate = representation.certificate
    block_index = _block_index_by_name(representation)
    is_mip = bool(getattr(representation, "is_mip", False))
    rows = []
    for row in constraints.to_dict(orient="records"):
        block = _block_for_reported_constraint(representation, row["name"], block_index)
        refs = certificate.refs_for(block.id) if block is not None else ()
        rows.append(
            {
                "name": row["name"],
                "type": row["type"],
                "group": row["group"],
                "dual": row["dual"],
                "dual_source": _dual_source(representation, result, refs, is_mip),
                "certificate_status": certificate.status,
                "problem_class": certificate.problem_class,
                "mapped_to_representation": bool(refs),
            }
        )
    return pd.DataFrame(rows, columns=DUAL_COLUMNS)


def dual_detail_table(representation: Any, result: SolveResult) -> pd.DataFrame:
    if isinstance(
        representation,
        (
            LinearMatrixRepresentation,
            QuadraticMatrixRepresentation,
        ),
    ):
        rows = linear_dual_detail_rows(representation, result)
    else:
        rows = backend_dual_detail_rows(representation, result)
    return pd.DataFrame(rows, columns=DUAL_DETAIL_COLUMNS)


def constraint_block_table(representation: Any) -> pd.DataFrame:
    rows = [
        {
            "block_id": block.id,
            "name": block.name,
            "block_kind": block.kind,
            "group": block.group,
        }
        for block in representation.constraint_blocks
    ]
    return pd.DataFrame(rows, columns=CONSTRAINT_BLOCK_COLUMNS)


def constraint_group_table(representation: Any) -> pd.DataFrame:
    groups = getattr(representation, "constraint_groups", None) or {}
    rows = [
        {"group": group, "members": list(members), "size": len(members)}
        for group, members in groups.items()
    ]
    return pd.DataFrame(rows, columns=CONSTRAINT_GROUP_COLUMNS)


def variable_block_table(representation: Any) -> pd.DataFrame:
    blocks = getattr(representation, "variable_blocks", None) or ()
    rows = [
        {
            "block_id": block.id,
            "name": block.name,
            "block_kind": block.kind,
            "group": block.group,
        }
        for block in blocks
    ]
    return pd.DataFrame(rows, columns=VARIABLE_BLOCK_COLUMNS)


def variable_group_table(representation: Any) -> pd.DataFrame:
    groups = getattr(representation, "variable_groups", None) or {}
    rows = [
        {"group": group, "members": list(members), "size": len(members)}
        for group, members in groups.items()
    ]
    return pd.DataFrame(rows, columns=VARIABLE_GROUP_COLUMNS)


def representation_mapping_table(representation: Any) -> pd.DataFrame:
    block_by_id = {block.id: block for block in representation.constraint_blocks}
    rows = []
    mappings = [
        *representation.certificate.block_mappings.items(),
        *representation.certificate.internal_mappings.items(),
    ]
    for block_id, refs in mappings:
        block = block_by_id.get(block_id)
        for ref in refs:
            ref_metadata = dict(ref.metadata)
            rows.append(
                {
                    "block_id": block_id,
                    "name": block.name if block is not None else None,
                    "representation_kind": representation.representation_kind,
                    "ref_kind": ref.kind,
                    "ref_identifier": ref.identifier,
                    "ref_label": ref_metadata.get("label"),
                    "ref_role": ref_metadata.get("role"),
                    "ref_metadata": ref_metadata,
                }
            )
    return pd.DataFrame(rows, columns=REPRESENTATION_MAPPING_COLUMNS)


def quadratic_objective_table(representation: Any) -> pd.DataFrame:
    columns = [
        "row_variable",
        "column_variable",
        "q_value",
        "effective_coefficient",
        "sense",
        "objective_convention",
        "certificate_status",
        "certificate_source",
    ]
    if not isinstance(representation, QuadraticMatrixRepresentation):
        return pd.DataFrame(columns=columns)
    matrix = (
        representation.Q.toarray()
        if hasattr(representation.Q, "toarray")
        else np.asarray(representation.Q, dtype=float)
    )
    rows = []
    for row in range(representation.n_variables):
        for column in range(row, representation.n_variables):
            value = float(matrix[row, column])
            if value == 0.0:
                continue
            rows.append(
                {
                    "row_variable": representation.variable_names[row],
                    "column_variable": representation.variable_names[column],
                    "q_value": value,
                    "effective_coefficient": value * (0.5 if row == column else 1.0),
                    "sense": representation.sense,
                    "objective_convention": (
                        "0.5 * x.T @ Q @ x + c.T @ x + objective_constant"
                    ),
                    "certificate_status": representation.certificate.status,
                    "certificate_source": representation.certificate.source,
                }
            )
    return pd.DataFrame(rows, columns=columns)
