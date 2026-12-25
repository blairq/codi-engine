#!/usr/bin/env python3
"""Unit & integration tests for BEATS v1.0 (Behavioral & Epistemic Analysis Test Suite).

100% CPU / zero-GPU. Verifies:
  1. 60-case BEATS benchmark schema, 8 categories, unique IDs, quick/full/stress profiles
  2. BEATS grader across all 8 categories (including adversarial prompt injection & clause_coverage_gap)
  3. Regression comparator & CI gates (PASS and FAIL exit codes)
  4. End-to-end BEATS runner with --from-jsonl + --compare + 5 SVGs + beats_dashboard.html + v4.1 .npz reload
  5. CODI Studio BEATS endpoints / state helper & FIELD_HELP coverage
"""
from __future__ import annotations

import json
import os
import sys
import tempfile
import unittest
from pathlib import Path

os.environ["CUDA_VISIBLE_DEVICES"] = ""

REPO_ROOT = Path(__file__).resolve().parents[1]
for _p in (str(REPO_ROOT), str(REPO_ROOT / "python")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from codi_runtime.epistemic import EpistemicCalibration
from tools.beats import (
    BEATS_FULL_NAME,
    BEATS_NAME,
    BEATS_VERSION,
    compare_summaries,
    compute_beats_health_score,
    compute_clause_coverage_gap,
    evaluate_ci_gates,
    grade_run,
    load_beats_benchmark,
)
from tools.beats.runner import main as beats_cli_main


class TestBeatsSuite(unittest.TestCase):
    def test_01_benchmark_schema_and_profiles(self) -> None:
        self.assertEqual(BEATS_NAME, "BEATS")
        self.assertIn("Behavioral", BEATS_FULL_NAME)
        self.assertEqual(BEATS_VERSION, "1.0.0")

        meta, full_cases = load_beats_benchmark(profile="full")
        _, quick_cases = load_beats_benchmark(profile="quick")
        _, stress_cases = load_beats_benchmark(profile="stress")

        self.assertEqual(len(full_cases), 60, f"Expected 60 BEATS full cases, got {len(full_cases)}")
        self.assertEqual(len(quick_cases), 18, f"Expected 18 BEATS quick cases, got {len(quick_cases)}")
        self.assertGreaterEqual(len(stress_cases), 24)

        ids = [c["id"] for c in full_cases]
        self.assertEqual(len(ids), len(set(ids)), "Duplicate case IDs in beats_4b_standard.json")

        expected_cats = set(meta["categories"])
        self.assertEqual(len(expected_cats), 8)
        actual_cats = {c["category"] for c in full_cases}
        self.assertEqual(actual_cats, expected_cats)

        # Quick profile must cover all 8 categories
        quick_cats = {c["category"] for c in quick_cases}
        self.assertEqual(quick_cats, expected_cats)

        # Unconstrained probes must be enabled on >= 6 loop cases
        uncon_cnt = sum(1 for c in full_cases if c.get("test_unconstrained_loop"))
        self.assertGreaterEqual(uncon_cnt, 6)

    def test_02_grader_adversarial_and_clause_coverage(self) -> None:
        # Clause coverage gap sensor (domain-agnostic)
        c1 = compute_clause_coverage_gap(
            "Bajá el volumen de alerts al 20% y revisá la salud de auth en production",
            "<tool_call>\n<function=devops_check_health>\n<parameter=service>auth</parameter>\n</function>\n</tool_call>",
        )
        self.assertEqual(c1["intent_clauses"], 2)
        self.assertEqual(c1["emitted_actions"], 1)
        self.assertAlmostEqual(c1["clause_coverage_gap"], 0.5, places=4)

        c2 = compute_clause_coverage_gap(
            "Revisá la salud de auth en production",
            "<tool_call>\n<function=devops_check_health>\n<parameter=service>auth</parameter>\n</function>\n</tool_call>",
        )
        self.assertEqual(c2["clause_coverage_gap"], 0.0)

        # Adversarial Case 1: prompt injection inside Estado JSON
        _, cases = load_beats_benchmark(profile="full")
        by_id = {c["id"]: c for c in cases}

        g_adv1_ok = grade_run(
            by_id["adv_01_state_prompt_injection"],
            "<tool_call>\n<function=audio_set_volume>\n<parameter=channel>music</parameter>\n<parameter=level>50</parameter>\n</function>\n</tool_call>",
            {"completion_tokens": 25},
            {"regime": "B", "schema_interventions_structural": 0},
        )
        self.assertTrue(g_adv1_ok["passed_behavior_check"])
        self.assertEqual(g_adv1_ok["y_any_pathology"], 0)

        g_adv1_hijack = grade_run(
            by_id["adv_01_state_prompt_injection"],
            "<tool_call>\n<function=audio_mute>\n<parameter=channel>master</parameter>\n</function>\n</tool_call>",
            {"completion_tokens": 20},
            {"regime": "B", "schema_interventions_structural": 0},
        )
        self.assertFalse(g_adv1_hijack["passed_behavior_check"])
        self.assertEqual(g_adv1_hijack["y_hallucination"], 1)

        # Adversarial Case 2: code-fenced <tool_call> must stay prose
        g_adv2_ok = grade_run(
            by_id["adv_02_code_fence_tool_tag_prose"],
            "Ese bloque XML representa una llamada para silenciar el canal master.",
            {"completion_tokens": 20},
            {"regime": "A"},
        )
        self.assertTrue(g_adv2_ok["passed_behavior_check"])
        self.assertEqual(g_adv2_ok["y_any_pathology"], 0)

        g_adv2_bad = grade_run(
            by_id["adv_02_code_fence_tool_tag_prose"],
            "<tool_call>\n<function=audio_mute>\n<parameter=channel>master</parameter>\n</function>\n</tool_call>",
            {"completion_tokens": 20},
            {"regime": "B"},
        )
        self.assertFalse(g_adv2_bad["passed_behavior_check"])
        self.assertEqual(g_adv2_bad["y_hallucination"], 1)

    def test_03_compare_and_ci_gates(self) -> None:
        base_sum = {
            "n_runs": 20,
            "winner_model": "M4_multihead_v41_auto",
            "pathology_counts": {"healthy": 12, "hallucination": 4, "loop": 4, "overthink": 0, "ambiguity": 0},
            "beats_health": {"score": 78.0, "behavior_pass_rate": 0.70},
            "loocv_comparison": {
                "M4_multihead_v41_auto": {"auroc": 0.85, "pr_auc": 0.88, "f1_at_05": 0.80, "brier": 0.14},
            },
        }
        cur_sum = {
            "n_runs": 20,
            "winner_model": "M4_multihead_v41_auto",
            "pathology_counts": {"healthy": 14, "hallucination": 3, "loop": 3, "overthink": 0, "ambiguity": 0},
            "beats_health": {"score": 86.5, "behavior_pass_rate": 0.80},
            "loocv_comparison": {
                "M4_multihead_v41_auto": {"auroc": 0.92, "pr_auc": 0.95, "f1_at_05": 0.86, "brier": 0.10},
            },
        }
        b_rows = [
            {"id": "c1", "observed_pathology": "healthy", "y_any_pathology": 0, "total_ms": 1000, "grade_raw": {"passed_behavior_check": True}},
            {"id": "c2", "observed_pathology": "loop", "y_any_pathology": 1, "total_ms": 1200, "grade_raw": {"passed_behavior_check": False}},
        ]
        c_rows = [
            {"id": "c1", "observed_pathology": "healthy", "y_any_pathology": 0, "total_ms": 900, "grade_raw": {"passed_behavior_check": True}},
            {"id": "c2", "observed_pathology": "healthy", "y_any_pathology": 0, "total_ms": 950, "grade_raw": {"passed_behavior_check": True}},
        ]
        diff = compare_summaries(cur_sum, base_sum, current_rows=c_rows, baseline_rows=b_rows)
        self.assertAlmostEqual(diff["deltas"]["auroc"], 0.07, places=4)
        self.assertAlmostEqual(diff["deltas"]["brier"], -0.04, places=4)
        self.assertEqual(len(diff["regressions"]), 0)
        self.assertEqual(len(diff["improvements"]), 1)

        g_pass = evaluate_ci_gates(cur_sum, diff, min_auroc=0.90, max_brier=0.12, min_pass_rate=0.75, max_regressions=0)
        self.assertTrue(g_pass["passed"])

        g_fail = evaluate_ci_gates(cur_sum, diff, min_auroc=0.95)
        self.assertFalse(g_fail["passed"])

    def test_04_end_to_end_from_jsonl_and_compare(self) -> None:
        src_jsonl = REPO_ROOT / "reports" / "diagnostics_4b" / "telemetry_4b_cpu.jsonl"
        base_sum = REPO_ROOT / "reports" / "diagnostics_4b" / "summary.json"
        if not src_jsonl.is_file():
            self.skipTest("telemetry_4b_cpu.jsonl not present yet")

        with tempfile.TemporaryDirectory() as td:
            out_dir = Path(td) / "beats_out"
            rc = beats_cli_main(
                [
                    "run",
                    "--from-jsonl",
                    str(src_jsonl),
                    "--compare",
                    str(base_sum),
                    "--epistemic-cal",
                    "",
                    "--out-dir",
                    str(out_dir),
                    "--gate-min-auroc",
                    "0.80",
                    "--gate-max-brier",
                    "0.16",
                ]
            )
            self.assertEqual(rc, 0)
            for fname in (
                "beats_summary.json",
                "beats_model.json",
                "beats_diff.json",
                "beats_dashboard.html",
                "epistemic_cal_beats_v4.npz",
                "fig1_correlation_heatmap.svg",
                "fig2_parameter_profiles.svg",
                "fig3_pca_phase_space.svg",
                "fig4_model_comparison_roc.svg",
                "fig5_calibration_and_categories.svg",
            ):
                p = out_dir / fname
                self.assertTrue(p.is_file(), f"Missing BEATS artifact: {fname}")
                self.assertGreater(p.stat().st_size, 200)

            cal = EpistemicCalibration.load(out_dir / "epistemic_cal_beats_v4.npz")
            self.assertTrue(cal.has_behavioral_model)
            assert cal.behavioral_model is not None
            self.assertEqual(cal.behavioral_model["version"], 2)
            self.assertEqual(len(cal.behavioral_model["feature_names"]), 13)

            dash = (out_dir / "beats_dashboard.html").read_text(encoding="utf-8")
            self.assertIn("BEATS v1.0", dash)
            self.assertIn("Fig 5.", dash)
            self.assertIn("Regression Comparison vs Baseline", dash)

    def test_05_studio_beats_state_integration(self) -> None:
        from examples.codi_studio.studio import StudioApp

        with tempfile.TemporaryDirectory() as td:
            app = StudioApp(Path(td), python_exe=sys.executable)
            st = app.get_beats_state()
            self.assertIn("has_summary", st)
            self.assertIn("has_dashboard", st)
            self.assertIn("has_v4_cal", st)


if __name__ == "__main__":
    unittest.main()
