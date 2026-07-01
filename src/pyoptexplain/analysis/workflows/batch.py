"""Internal batch solving for matrix representations."""

from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING, Any

from pyoptexplain.core.results import SolveResult

if TYPE_CHECKING:
    from pyoptexplain.core.solvers import SolveParameters, SolverBackend


def solve_matrix_batch(
    original: Any,
    representations: Sequence[Any],
    *,
    backend: SolverBackend | None,
    options: SolveParameters | None,
    reuse_sessions: bool,
) -> list[SolveResult]:
    """Solve an ordered matrix batch, reusing a backend session when available."""
    if not representations:
        return []
    resolved_backend = _resolved_backend(backend, original)
    create_session = getattr(resolved_backend, "_create_reusable_session", None)
    supports_sessions = bool(
        getattr(resolved_backend, "capabilities", None)
        and resolved_backend.capabilities.supports_reusable_sessions
        and callable(create_session)
    )
    if not reuse_sessions or not supports_sessions:
        reason = (
            "disabled_by_analyzer"
            if not reuse_sessions
            else "backend_does_not_support_reusable_sessions"
        )
        return [
            _mark_execution(
                resolved_backend.solve(representation, options),
                mode="independent",
                fallback_reason=reason,
            )
            for representation in representations
        ]

    session = create_session(original, options)
    try:
        results = []
        for representation in representations:
            incompatibility = session.incompatibility_reason(representation)
            if incompatibility is not None:
                result = resolved_backend.solve(representation, options)
                results.append(
                    _mark_execution(
                        result,
                        mode="independent_fallback",
                        fallback_reason=incompatibility,
                    )
                )
                continue
            results.append(session.solve(representation))
        return results
    finally:
        session.close()


def execution_provenance(result: SolveResult) -> dict[str, Any]:
    """Return the canonical execution provenance fields for a solve result."""
    metadata = result.metadata
    return {
        "execution_mode": metadata.get("execution_mode", "independent"),
        "session_reused": bool(metadata.get("session_reused", False)),
        "session_solver_state_reuse": metadata.get(
            "session_solver_state_reuse",
            "not_applicable",
        ),
        "session_fallback_reason": metadata.get("session_fallback_reason"),
    }


def mark_native_reuse(result: SolveResult, *, scope: str | None = None) -> SolveResult:
    """Record that a native scenario representation reused its live model."""
    marked = _mark_execution(
        result,
        mode="native_reuse",
        session_reused=True,
        solver_state_reuse="not_applicable",
    )
    marked.metadata["native_reuse_scope"] = scope
    return marked


def _resolved_backend(backend: SolverBackend | None, original: Any) -> SolverBackend:
    if backend is not None:
        return backend
    from pyoptexplain.solvers.defaults import default_backend_for

    return default_backend_for(original)


def _mark_execution(
    result: SolveResult,
    *,
    mode: str,
    session_reused: bool = False,
    solver_state_reuse: str = "not_applicable",
    fallback_reason: str | None = None,
) -> SolveResult:
    result.metadata.update(
        {
            "execution_mode": mode,
            "session_reused": session_reused,
            "session_solver_state_reuse": solver_state_reuse,
            "session_fallback_reason": fallback_reason,
        }
    )
    return result
