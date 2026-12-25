"""BEATS — Behavioral & Epistemic Analysis Test Suite for codi-engine.

Standardized diagnostic benchmark, pathology grader, pure-NumPy Mondrian
auto-calibration (v4.1 Power-Noisy-OR), regression comparator, CI gates, and
zero-dependency vector SVG + HTML dashboard generator.
"""
from __future__ import annotations

BEATS_NAME = "BEATS"
BEATS_FULL_NAME = "Behavioral & Epistemic Analysis Test Suite"
BEATS_VERSION = "1.0.0"

from .compare import compare_summaries, evaluate_ci_gates  # noqa: E402
from .grader import (  # noqa: E402
    compute_beats_health_score,
    compute_clause_coverage_gap,
    grade_run,
    load_beats_benchmark,
)

__all__ = [
    "BEATS_NAME",
    "BEATS_FULL_NAME",
    "BEATS_VERSION",
    "compare_summaries",
    "compute_beats_health_score",
    "compute_clause_coverage_gap",
    "evaluate_ci_gates",
    "grade_run",
    "load_beats_benchmark",
]
