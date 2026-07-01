"""Lightweight report helpers built from diagnostics DataFrames."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import numpy as np
import pandas as pd

REPORT_TABLES = [
    ("summary", "Summary"),
    ("variables", "Variables"),
    ("constraints", "Constraints"),
    ("binding_constraints", "Binding constraints"),
    ("duals", "Duals"),
    ("dual_details", "Dual details"),
    ("constraint_blocks", "Constraint blocks"),
    ("representation_mappings", "Representation mappings"),
    ("capabilities", "Capabilities"),
]
OPTIONAL_REPORT_TABLES = [
    ("quadratic_objective", "Quadratic objective"),
]


def tables_to_dict(tables: Mapping[str, pd.DataFrame]) -> dict[str, list[dict[str, Any]]]:
    """Convert report DataFrames to JSON-friendly row dictionaries."""

    return {
        key: _records(tables[key])
        for key, _ in _report_tables(tables)
    }


def tables_to_markdown(tables: Mapping[str, pd.DataFrame]) -> str:
    """Render report DataFrames as one Markdown document."""

    sections = ["# pyoptexplain report"]
    for key, title in _report_tables(tables):
        sections.extend(
            [
                "",
                f"## {title}",
                "",
                _dataframe_to_markdown(tables[key]),
            ]
        )
    return "\n".join(sections)


def _report_tables(tables: Mapping[str, pd.DataFrame]):
    return [
        *REPORT_TABLES,
        *[
            (key, title)
            for key, title in OPTIONAL_REPORT_TABLES
            if key in tables
        ],
    ]


def _records(dataframe: pd.DataFrame) -> list[dict[str, Any]]:
    records = dataframe.to_dict(orient="records")
    return [
        {key: _json_value(value) for key, value in record.items()}
        for record in records
    ]


def _json_value(value: Any) -> Any:
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, dict):
        return {key: _json_value(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_value(item) for item in value]
    if pd.isna(value):
        return None
    return value


def _dataframe_to_markdown(dataframe: pd.DataFrame) -> str:
    return _fallback_markdown_table(dataframe)


def _fallback_markdown_table(dataframe: pd.DataFrame) -> str:
    columns = [str(column) for column in dataframe.columns]
    rows = [
        [_markdown_value(value) for value in row]
        for row in dataframe.itertuples(index=False, name=None)
    ]
    table = [
        "| " + " | ".join(columns) + " |",
        "| " + " | ".join("---" for _ in columns) + " |",
    ]
    table.extend("| " + " | ".join(row) + " |" for row in rows)
    return "\n".join(table)


def _markdown_value(value: Any) -> str:
    if pd.isna(value):
        return ""
    return str(_json_value(value))
