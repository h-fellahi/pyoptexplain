"""Effective-capability table and its certificate/backend reasoners."""

from __future__ import annotations

from typing import Any

import pandas as pd


CAPABILITY_COLUMNS = [
    "capability",
    "effective",
    "certificate_allowed",
    "backend_supported",
    "backend",
    "reason",
]

CAPABILITY_ROWS = [
    "solve",
    "solve_lp",
    "solve_qp",
    "solve_mip",
    "solve_miqp",
    "lp_duals",
    "qp_duals",
    "block_report",
    "block_experiments",
    "scenario_analysis",
    "perturbation_robustness",
    "integrality_relaxation",
    "lp_relaxation_duals",
    "lp_relaxation_sensitivity",
    "qp_relaxation_duals",
    "reduced_costs",
    "basis_status",
    "rhs_ranges",
    "objective_ranges",
]


def capability_table(representation: Any, backend: Any) -> pd.DataFrame:
    """Report capabilities available from the representation/backend combination."""
    certificate = representation.certificate
    backend_name = getattr(backend, "name", None)
    capabilities = getattr(backend, "capabilities", None)
    rows = []
    rows_to_report = list(CAPABILITY_ROWS)
    rows_to_report.extend(
        capability
        for capability in certificate.capabilities
        if capability not in rows_to_report
    )
    for capability in rows_to_report:
        certificate_requirement = _certificate_requirement(capability, certificate)
        certificate_allowed = certificate.allows(certificate_requirement)
        backend_supported = _backend_supports_capability(
            capability,
            capabilities,
            certificate,
        )
        effective = certificate_allowed and backend_supported is not False
        reason = certificate.capability_denial_reason(certificate_requirement)
        if reason is None and backend_supported is False:
            reason = (
                f"Backend {backend_name!r} does not support capability "
                f"{capability!r}."
            )
        rows.append(
            {
                "capability": capability,
                "effective": effective,
                "certificate_allowed": certificate_allowed,
                "backend_supported": backend_supported,
                "backend": backend_name,
                "reason": reason,
            }
        )
    return pd.DataFrame(rows, columns=CAPABILITY_COLUMNS)


def _backend_supports_capability(
    capability: str,
    capabilities: Any,
    certificate: Any,
) -> bool | None:
    if capability in {
        "block_report",
        "block_experiments",
        "scenario_analysis",
        "perturbation_robustness",
        "integrality_relaxation",
        "basic_report",
    }:
        return None
    if capability == "solve":
        capability = _certificate_requirement(capability, certificate)
    attribute = {
        "solve_lp": "supports_lp",
        "solve_qp": "supports_qp",
        "solve_mip": "supports_mip",
        "solve_miqp": "supports_miqp",
        "lp_duals": "supports_lp_duals",
        "qp_duals": "supports_qp_duals",
        "reduced_costs": "supports_lp_reduced_costs",
        "basis_status": "supports_lp_basis_status",
        "rhs_ranges": "supports_lp_rhs_ranges",
        "objective_ranges": "supports_lp_objective_ranges",
        "lp_relaxation_duals": "supports_lp_duals",
        "lp_relaxation_sensitivity": "supports_lp_reduced_costs",
        "qp_relaxation_duals": "supports_qp_duals",
    }.get(capability)
    if attribute is None:
        return None
    available = bool(capabilities is not None and getattr(capabilities, attribute, False))
    if capability in {"lp_relaxation_duals", "lp_relaxation_sensitivity"}:
        return bool(available and getattr(capabilities, "supports_lp", False))
    if capability == "qp_relaxation_duals":
        return bool(available and getattr(capabilities, "supports_qp", False))
    return available


def _certificate_requirement(capability: str, certificate: Any) -> str:
    if capability == "solve":
        return {
            "lp": "solve_lp",
            "qp": "solve_qp",
            "milp": "solve_mip",
            "miqp": "solve_miqp",
        }.get(certificate.problem_class, "solve")
    if capability in {"reduced_costs", "basis_status", "rhs_ranges", "objective_ranges"}:
        return "solve_lp"
    if capability in {
        "lp_relaxation_duals",
        "lp_relaxation_sensitivity",
        "qp_relaxation_duals",
    }:
        return "integrality_relaxation"
    return capability
