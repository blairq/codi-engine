#!/usr/bin/env python3
"""Unit & integration tests for Unified Behavioral + Epistemic Math (v4).

100% CPU / mock (ZERO GPU usage).
Tests:
  1. Pure helpers: compute_behavioral_metrics & build_unified_feature_vector
  2. Zero-behavioral identity & Theorem 1 / Theorem 2 invariance
  3. Loop / param_repeat_count / schema_interventions unified detection
  4. Overthinking (think_ratio, len_ratio, hit_max_tokens) detection
  5. Grounding violation & late entropy climb detection
  6. fit_behavioral_model + v4 .npz save/load round-trip + v3 backwards compatibility
  7. End-to-end ContinuousBatchScheduler wiring (entropy OLS, think tracking, state grounding)
"""
from __future__ import annotations

import json
import math
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
PY_ROOT = REPO_ROOT / "python"
if str(PY_ROOT) not in sys.path:
    sys.path.insert(0, str(PY_ROOT))

from codi_runtime import (  # noqa: E402
    CodiRuntime,
    Codirt03Table,
    ContinuousBatchScheduler,
    EpistemicCalibration,
    EpistemicDetector,
    EpistemicTelemetry,
    PrometheusMetrics,
    compute_d_maha_cls,
    compute_r_perp_raw,
    compute_t2_bound,
)
from codi_runtime.epistemic import (  # noqa: E402
    BEH_FEATURE_NAMES,
    GEOM_FEATURE_NAMES,
    INTERACTION_FEATURE_NAMES,
    ROUTE_FAMILIES,
    UNIFIED_FEATURE_NAMES,
    _fit_l2_logistic,
    audit_model_weaknesses,
    build_unified_feature_vector,
    classify_route_family,
    compute_behavioral_excess_vector,
    compute_behavioral_metrics,
    fit_route_stats,
)
from codi_runtime.schema_constrainer import (  # noqa: E402
    is_structural_intervention,
)
from codi_runtime.scheduler import (  # noqa: E402
    GenerationRequest,
    _ActiveSlot,
    _check_live_pathology_stop,
    _entropy_stats,
    _push_entropy,
)


def _random_orthogonal(d: int, seed: int = 123) -> np.ndarray:
    rng = np.random.default_rng(seed)
    a = rng.standard_normal((d, d))
    q, r = np.linalg.qr(a)
    signs = np.sign(np.diag(r))
    signs[signs == 0] = 1.0
    return (q * signs[None, :]).astype(np.float32)


def _make_calibrated_detector(d: int = 24, seed: int = 42) -> tuple[EpistemicCalibration, EpistemicDetector, Codirt03Table, np.ndarray]:
    rng = np.random.default_rng(seed)
    classes = ["prose", "pack_a", "pack_b", "pack_c"]
    Q = _random_orthogonal(d, seed=seed + 10)
    centers = Q[: len(classes)]

    tau = 20.0
    protos, cids = [], []
    for ci in range(len(classes)):
        for _ in range(3):
            v = centers[ci] + 0.04 * rng.standard_normal(d).astype(np.float32)
            v /= np.linalg.norm(v) + 1e-8
            protos.append(v * tau)
            cids.append(ci)
    rt = Codirt03Table(
        classes=classes,
        parent="",
        hidden_size=d,
        prototypes_scaled=np.stack(protos, axis=0).astype(np.float32),
        proto_class_ids=np.asarray(cids, dtype=np.int32),
        proto_bias=np.zeros(len(protos), dtype=np.float32),
        class_bias=np.zeros(len(classes), dtype=np.float32),
        temperature=1.0,
        route_layer=0,
        tau=tau,
        sign_seed=0,
    )

    z_list, y_list = [], []
    for ci in range(len(classes)):
        std = 0.14 if ci == 0 else 0.05
        pts = centers[ci][None, :] + std * rng.standard_normal((40, d)).astype(np.float32)
        z_list.append(pts)
        y_list.append(np.full(40, ci, dtype=np.int64))
    Z = np.vstack(z_list)
    y = np.concatenate(y_list)
    cal = EpistemicCalibration.fit_from_latents(Z, y, classes, r=8, router_table=rt, seed=seed)
    return cal, EpistemicDetector(cal), rt, centers


class TestUnifiedEpistemicBehavior(unittest.TestCase):
    def test_01_feature_constants_and_pure_helpers(self) -> None:
        self.assertEqual(len(GEOM_FEATURE_NAMES), 6)
        self.assertEqual(len(BEH_FEATURE_NAMES), 6)
        self.assertEqual(len(INTERACTION_FEATURE_NAMES), 1)
        self.assertEqual(len(UNIFIED_FEATURE_NAMES), 13)
        self.assertEqual(ROUTE_FAMILIES, ("prose", "tool_call", "knowledge_pack"))

        # Clean short tool call (< 8 tokens -> ngram_repeat_ratio == 0.0)
        m_clean = compute_behavioral_metrics(
            [1, 2, 3, 4, 5, 6],
            "<tool_call>\n<function=op_set>\n<parameter=target>x</parameter>\n</function>\n</tool_call>",
            max_tokens=64,
            finish_reason="stop",
        )
        self.assertEqual(m_clean["ngram_repeat_ratio"], 0.0)
        self.assertEqual(m_clean["param_repeat_count"], 0)
        self.assertEqual(m_clean["schema_interventions"], 0)
        self.assertEqual(m_clean["schema_interventions_structural"], 0)
        self.assertEqual(m_clean["schema_intervention_rate"], 0.0)
        self.assertEqual(m_clean["si_structural_rate"], 0.0)
        self.assertEqual(m_clean["think_ratio"], 0.0)
        self.assertAlmostEqual(m_clean["len_ratio"], 6.0 / 64.0, places=6)
        self.assertFalse(m_clean["hit_max_tokens"])
        self.assertEqual(m_clean["grounding_violations"], 0)

        # Repeated <function=...> blocks inside a SINGLE <tool_call> (fixes v4.0 dead column bug!)
        multi_fn_txt = (
            "<tool_call>\n<function=op_scale>\n<parameter=k>a</parameter>\n</function>\n"
            "<function=op_scale>\n<parameter=k>b</parameter>\n</function>\n"
            "<function=op_scale>\n<parameter=k>c</parameter>\n</function>\n</tool_call>"
        )
        m_multi = compute_behavioral_metrics(list(range(20)), multi_fn_txt, max_tokens=64, finish_reason="stop")
        self.assertEqual(m_multi["param_repeat_count"], 2)

        # Malformed post-</function> repeated <parameter=...> tags (exact 4B unconstrained loop pattern!)
        post_fn_txt = (
            "<tool_call>\n<function=op_scale>\n<parameter=svc>a</parameter>\n<parameter=env>p</parameter>\n</function>\n"
            "<parameter=op_scale>\n<parameter=svc>b</parameter>\n<parameter=env>p</parameter>\n"
        )
        m_post = compute_behavioral_metrics(list(range(24)), post_fn_txt, max_tokens=64, finish_reason="length")
        self.assertEqual(m_post["param_repeat_count"], 2)

        # Benign close vs structural intervention classification
        self.assertFalse(is_structural_intervention("close", "\n</function>\n", "</function>\n</tool_call>"))
        self.assertFalse(is_structural_intervention("close", "\n", "\n</function>"))
        self.assertTrue(is_structural_intervention("close", "<parameter=x>", "\n</function>"))
        self.assertTrue(is_structural_intervention("close", "<function=op>", "\n</function>"))
        self.assertTrue(is_structural_intervention("parameter", "bad_param", "good_param"))
        self.assertTrue(is_structural_intervention("function", "bad_fn", "good_fn"))

        # Repeated 4-grams + repeated parameter + duplicate <tool_call>
        loop_ids = [10, 20, 30, 40] * 6  # 24 tokens, 21 4-grams, only 4 unique -> 1 - 4/21
        loop_txt = (
            "<tool_call>\n<function=op_run>\n"
            "<parameter=item>a</parameter>\n"
            "<parameter=item>b</parameter>\n"
            "<parameter=item>c</parameter>\n"
            "</function>\n</tool_call>\n"
            "<tool_call>\n<function=op_run>\n<parameter=item>d</parameter>\n</function>\n</tool_call>"
        )
        m_loop = compute_behavioral_metrics(
            loop_ids,
            loop_txt,
            max_tokens=24,
            finish_reason="length",
            schema_interventions=4,
            schema_interventions_structural=3,
            think_tokens_total=6,
            h_mean=1.25,
            h_slope=0.05,
            grounding_violations=2,
        )
        self.assertAlmostEqual(m_loop["ngram_repeat_ratio"], 1.0 - 4.0 / 21.0, places=6)
        # 2 repeated `item` inside first <tool_call> block (max(2, 1 extra block) = 2)
        self.assertEqual(m_loop["param_repeat_count"], 2)
        self.assertEqual(m_loop["schema_interventions"], 4)
        self.assertEqual(m_loop["schema_interventions_structural"], 3)
        self.assertAlmostEqual(m_loop["schema_intervention_rate"], 4.0 / 24.0, places=6)
        self.assertAlmostEqual(m_loop["si_structural_rate"], 3.0 / 24.0, places=6)
        self.assertAlmostEqual(m_loop["think_ratio"], 0.25, places=6)
        self.assertAlmostEqual(m_loop["len_ratio"], 1.0, places=6)
        self.assertTrue(m_loop["hit_max_tokens"])
        self.assertAlmostEqual(m_loop["h_mean"], 1.25, places=6)
        self.assertAlmostEqual(m_loop["h_slope"], 0.05, places=6)
        self.assertEqual(m_loop["grounding_violations"], 2)

        # Feature vector shapes & exact v4.1b Mondrian + h_value (13 dims)
        rstats = {
            "tool_call": {"mu": [0.30, 5.8, 0.02, 0.05], "sigma": [0.05, 0.5, 0.10, 0.05], "n": 10},
            "__global__": {"mu": [0.30, 5.8, 0.02, 0.05], "sigma": [0.05, 0.5, 0.10, 0.05], "n": 10},
        }
        geom = {
            "r_perp_raw": 0.35,
            "d_maha_cls": 6.30,
            "h_tok_0": 0.52,  # z_h0 = (0.52 - 0.02) / 0.10 = 5.0
            "h_mean": 0.05,
            "h_value": 2.15,
            "delta_g": 0.12,
            "rho_max": 0.85,
        }
        g, b, q = build_unified_feature_vector(
            geom,
            {**m_loop, "h_mean": 0.05, "h_value": 2.15},
            route_family="tool_call",
            route_stats=rstats,
        )
        self.assertEqual(g.shape, (6,))
        self.assertEqual(b.shape, (6,))
        self.assertEqual(q.shape, (1,))
        self.assertAlmostEqual(g[2], 5.0, places=5)
        self.assertAlmostEqual(q[0], 2.15, places=5)

        # Zero-anchored excess vector (6 dims) is all zeros on clean episode
        b_exc = compute_behavioral_excess_vector(m_clean)
        self.assertEqual(b_exc.shape, (6,))
        self.assertTrue(np.allclose(b_exc, 0.0))

    def test_02_zero_behavioral_identity_and_theorems_1_2(self) -> None:
        cal, det, rt, centers = _make_calibrated_detector(d=24, seed=42)
        z_id = centers[1].copy()

        # Baseline V3 call (no behavioral kwargs)
        tel_base = det.evaluate(
            [z_id, z_id],
            router_table=rt,
            routed_packs=["pack_a"],
            k_steps_used=4,
            h_payload=0.4,
        )
        # Nominal behavioral values below every trigger threshold -> exact identity!
        tel_nom = det.evaluate(
            [z_id, z_id],
            router_table=rt,
            routed_packs=["pack_a"],
            k_steps_used=4,
            h_payload=0.4,
            ngram_repeat_ratio=0.04,
            param_repeat_count=0,
            schema_interventions=0,
            schema_intervention_rate=0.0,
            think_ratio=0.30,
            len_ratio=0.40,
            hit_max_tokens=False,
            h_mean=0.80,
            h_slope=0.01,
            grounding_violations=0,
        )
        self.assertEqual(tel_base.s_epist, tel_nom.s_epist)
        self.assertEqual(tel_base.s_aleat, tel_nom.s_aleat)
        self.assertEqual(tel_base.regime, tel_nom.regime)
        self.assertEqual(tel_nom.s_behavior, 0.0)
        self.assertEqual(tel_nom.pathology, "none")
        self.assertNotIn('path="', tel_nom.format_tag())

        # decouple_prose_entropy=True also preserves pure geometric s_epist even with strong loop signal
        tel_dec = det.evaluate(
            [z_id, z_id],
            router_table=rt,
            routed_packs=["pack_a"],
            k_steps_used=4,
            h_payload=0.4,
            decouple_prose_entropy=True,
            ngram_repeat_ratio=0.90,
            param_repeat_count=5,
            hit_max_tokens=True,
            grounding_violations=3,
        )
        self.assertEqual(tel_dec.s_epist, tel_base.s_epist_dom)
        self.assertEqual(tel_dec.s_behavior, 0.0)
        self.assertNotEqual(tel_dec.regime, "D")

        # Theorem 1 orthogonal invariance & Theorem 2 tight spherical bound remain exact
        Q = _random_orthogonal(24, seed=777)
        r1 = compute_r_perp_raw(z_id, cal.U_r_raw)
        r2 = compute_r_perp_raw(z_id @ Q.T, (Q @ cal.U_r_raw).astype(np.float32))
        self.assertLess(abs(r1 - r2), 1e-5)
        dm1 = compute_d_maha_cls(z_id, cal.U_r, cal.mu_proj, cal.inv_eigs)
        dm2 = compute_d_maha_cls(z_id @ Q.T, (Q @ cal.U_r).astype(np.float32), cal.mu_proj, cal.inv_eigs)
        self.assertLess(abs(dm1 - dm2), 1e-4)
        self.assertAlmostEqual(compute_t2_bound(0.5, 0.2, 1.0), math.cos(math.asin(0.5) - math.asin(0.2)), places=6)

        # Backwards-compatible 24-positional-arg EpistemicTelemetry constructor still works
        tel24 = EpistemicTelemetry(
            "ep_legacy", "B", "Razonado", False, "pack_a", 4,
            0.1, 0.9, 0.9, 0.99, 0.4, 0.1, 0.5, 0.1, [0.2],
            0.2, 0.1, "", None, 0.05, 0.0, 0.05, 0.1, True,
        )
        d24 = tel24.to_dict()
        for k in (
            "ngram_repeat_ratio", "param_repeat_count", "schema_interventions",
            "schema_intervention_rate", "think_ratio", "len_ratio", "hit_max_tokens",
            "h_mean", "h_slope", "grounding_violations", "s_behavior",
            "p_hallucination", "p_loop", "p_overthink", "p_ambiguity", "pathology",
        ):
            self.assertIn(k, d24)
        self.assertEqual(d24["pathology"], "none")

    def test_03_loop_param_repeat_and_schema_interventions_detection(self) -> None:
        _, det, rt, centers = _make_calibrated_detector(d=24, seed=42)
        z_id = centers[1].copy()

        tel_clean = det.evaluate([z_id, z_id], router_table=rt, routed_packs=["pack_a"], k_steps_used=4)
        self.assertNotEqual(tel_clean.regime, "D")

        # Runaway n-gram loop + repeated params + schema thrashing
        tel_loop = det.evaluate(
            [z_id, z_id],
            router_table=rt,
            routed_packs=["pack_a"],
            k_steps_used=4,
            ngram_repeat_ratio=0.72,
            param_repeat_count=3,
            schema_interventions=4,
            schema_intervention_rate=0.125,
            len_ratio=1.0,
            hit_max_tokens=True,
        )
        self.assertEqual(tel_loop.regime, "D")
        self.assertEqual(tel_loop.pathology, "loop")
        self.assertGreater(tel_loop.s_behavior, 0.65)
        self.assertGreater(tel_loop.p_loop, 0.80)
        self.assertGreater(tel_loop.s_epist, tel_clean.s_epist)
        self.assertIn('path="loop"', tel_loop.format_tag())

    def test_04_overthinking_detection(self) -> None:
        _, det, rt, centers = _make_calibrated_detector(d=24, seed=42)
        z_prose = centers[0].copy()

        tel_clean = det.evaluate([z_prose, z_prose], router_table=rt, routed_packs=[], k_steps_used=2, h_payload=1.0)
        tel_ot = det.evaluate(
            [z_prose, z_prose],
            router_table=rt,
            routed_packs=[],
            k_steps_used=2,
            h_payload=1.0,
            think_ratio=0.88,
            len_ratio=1.0,
            hit_max_tokens=True,
        )
        self.assertEqual(tel_ot.regime, "D")
        self.assertEqual(tel_ot.pathology, "overthink")
        self.assertGreater(tel_ot.p_overthink, 0.80)
        self.assertGreater(tel_ot.s_behavior, 0.65)
        self.assertGreater(tel_ot.s_epist, tel_clean.s_epist)
        self.assertIn('path="overthink"', tel_ot.format_tag())

    def test_05_grounding_violation_and_ood_pathology(self) -> None:
        cal, det, rt, centers = _make_calibrated_detector(d=24, seed=42)
        z_id = centers[2].copy()

        # Grounding violation + positive entropy climb -> hallucination in Regime D
        tel_hall = det.evaluate(
            [z_id, z_id],
            router_table=rt,
            routed_packs=["pack_b"],
            k_steps_used=4,
            grounding_violations=2,
            h_mean=1.4,
            h_slope=0.06,
            len_ratio=0.6,
        )
        self.assertEqual(tel_hall.regime, "D")
        self.assertEqual(tel_hall.pathology, "hallucination")
        self.assertGreater(tel_hall.p_hallucination, 0.75)
        self.assertGreater(tel_hall.s_behavior, 0.65)

        # Pure geometric OOD (strictly orthogonal to U_r_raw) with no behavioral failure -> pathology == "ood"
        rng = np.random.default_rng(99)
        v_ood = rng.standard_normal(24).astype(np.float32)
        v_ood = v_ood - cal.U_r_raw @ (cal.U_r_raw.T @ v_ood)
        v_ood /= np.linalg.norm(v_ood) + 1e-8
        tel_ood = det.evaluate([v_ood, v_ood], router_table=rt, routed_packs=["pack_a"], k_steps_used=4)
        self.assertEqual(tel_ood.regime, "D")
        self.assertEqual(tel_ood.pathology, "ood")
        self.assertIn('path="ood"', tel_ood.format_tag())

    def test_06_fit_behavioral_model_v4_roundtrip_and_v3_compat(self) -> None:
        cal, _, rt, centers = _make_calibrated_detector(d=24, seed=42)
        self.assertFalse(cal.has_behavioral_model)

        # Direct sanity check on pure-NumPy L2 logistic regression
        rng = np.random.default_rng(1234)
        X_toy = np.vstack([rng.normal(-2.0, 0.5, (30, 3)), rng.normal(2.0, 0.5, (30, 3))])
        y_toy = np.asarray([0] * 30 + [1] * 30, dtype=np.float64)
        w_toy, b_toy = _fit_l2_logistic(X_toy, y_toy, l2=1.0)
        self.assertTrue(np.all(w_toy > 0.2))
        preds_toy = 1.0 / (1.0 + np.exp(-(X_toy @ w_toy + b_toy)))
        self.assertGreater(float(np.mean(preds_toy[30:])), 0.90)
        self.assertLess(float(np.mean(preds_toy[:30])), 0.10)

        # Build synthetic 100-episode unified training set (6 geom + 6 beh) across 4 pathologies + clean episodes
        n_clean, n_each = 40, 15
        g_rows, b_rows = [], []
        y_hall, y_loop, y_ot, y_amb = [], [], [], []

        def _add(g_vals: list[float], b_vals: list[float], yh: int, yl: int, yo: int, ya: int) -> None:
            g_rows.append(g_vals)
            b_rows.append(b_vals)
            y_hall.append(yh)
            y_loop.append(yl)
            y_ot.append(yo)
            y_amb.append(ya)

        for _ in range(n_clean):
            _add(
                [0.04 + 0.03 * rng.random(), 0.45 + 0.2 * rng.random(), 0.05 + 0.05 * rng.random(), 0.20, 0.90, 0.2 * rng.random()],
                [0.0, 0.0, 0.0, 0.02, 0.0, 0.25],
                0, 0, 0, 0,
            )
        for _ in range(n_each):
            # Hallucination: grounding violations + high h_tok_0 + high h_mean
            _add(
                [0.05 + 0.10 * rng.random(), 0.55 + 0.5 * rng.random(), 1.80 + 0.4 * rng.random(), 1.85, 0.85, 0.2 * rng.random()],
                [0.02, 0.0, 0.0, 0.05, math.log1p(2), 0.55],
                1, 0, 0, 0,
            )
        for _ in range(n_each):
            # Loop: high ngram repeat + repeated params + structural schema thrash
            _add(
                [0.05 + 0.04 * rng.random(), 0.50 + 0.2 * rng.random(), 0.05, 0.60, 0.88, 0.2 * rng.random()],
                [0.75 + 0.1 * rng.random(), math.log1p(3), 0.12, 0.0, 0.0, 1.0],
                0, 1, 0, 0,
            )
        for _ in range(n_each):
            # Overthink: high think_ratio + len_ratio=1.0
            _add(
                [0.06 + 0.05 * rng.random(), 0.60 + 0.2 * rng.random(), 1.50, 0.90, 0.82, 0.2 * rng.random()],
                [0.03, 0.0, 0.0, 0.85 + 0.1 * rng.random(), 0.0, 1.0],
                0, 0, 1, 0,
            )
        for _ in range(n_each):
            # Ambiguity: tiny delta_g + moderate entropy
            _add(
                [0.06 + 0.04 * rng.random(), 0.70, 0.20, 1.10, 0.01 + 0.02 * rng.random(), 0.2 * rng.random()],
                [0.0, 0.0, 0.0, 0.40, 0.0, 0.50],
                0, 0, 0, 1,
            )

        summary = cal.fit_behavioral_model(
            np.asarray(g_rows, dtype=np.float64),
            np.asarray(b_rows, dtype=np.float64),
            {
                "hallucination": y_hall,
                "loop": y_loop,
                "overthink": y_ot,
                "ambiguity": y_amb,
            },
            l2=1.0,
        )
        self.assertTrue(cal.has_behavioral_model)
        self.assertEqual(summary["feature_dim"], 13)
        self.assertEqual(set(summary["heads"].keys()), {"hallucination", "loop", "overthink", "ambiguity", "any_pathology"})
        for hname, hinfo in summary["heads"].items():
            self.assertGreater(hinfo["auroc_train"], 0.95, f"Low AUROC for {hname}: {hinfo}")
            self.assertIn("sigmoid(", summary["formulas"][hname])
            self.assertEqual(len(summary["feature_weights"][hname]), 13)

        # Save v4 .npz and verify version == 4 + exact reload
        with tempfile.TemporaryDirectory() as td:
            p4 = Path(td) / "cal_v4.npz"
            cal.save(p4)
            with np.load(p4, allow_pickle=False) as raw_npz:
                meta4 = json.loads(bytes(raw_npz["meta_json"].tolist()).decode("utf-8"))
                self.assertEqual(meta4["version"], 4)
                self.assertTrue(meta4["has_behavioral_model"])

            loaded = EpistemicCalibration.load(p4)
            self.assertTrue(loaded.has_behavioral_model)
            self.assertAlmostEqual(loaded.tau_behavior, cal.tau_behavior, places=6)
            self.assertAlmostEqual(loaded.tau_pathology, cal.tau_pathology, places=6)

            det_v4 = EpistemicDetector(loaded)
            z_id = centers[1].copy()

            # Zero behavioral signal STILL yields exact V3 identity even with v4 model loaded!
            tel_clean = det_v4.evaluate([z_id, z_id], router_table=rt, routed_packs=["pack_a"], k_steps_used=4)
            self.assertEqual(tel_clean.s_behavior, 0.0)
            self.assertEqual(tel_clean.s_epist, tel_clean.s_epist_dom)
            self.assertEqual(tel_clean.pathology, "none")

            # Benign close-only intervention (schema_interventions=1, schema_interventions_structural=0) -> stays clean!
            tel_benign_close = det_v4.evaluate(
                [z_id, z_id],
                router_table=rt,
                routed_packs=["pack_a"],
                k_steps_used=4,
                schema_interventions=1,
                schema_interventions_structural=0,
                schema_intervention_rate=0.03,
                si_structural_rate=0.0,
            )
            self.assertEqual(tel_benign_close.s_behavior, 0.0)
            self.assertEqual(tel_benign_close.pathology, "none")

            # Calibrated v4 scoring distinguishes loop vs overthink vs hallucination
            tel_l = det_v4.evaluate(
                [z_id, z_id],
                router_table=rt,
                routed_packs=["pack_a"],
                k_steps_used=4,
                ngram_repeat_ratio=0.80,
                param_repeat_count=3,
                schema_interventions=4,
                schema_interventions_structural=4,
                schema_intervention_rate=0.12,
                si_structural_rate=0.12,
                h_mean=0.60,
                len_ratio=1.0,
                hit_max_tokens=True,
            )
            self.assertEqual(tel_l.regime, "D")
            self.assertEqual(tel_l.pathology, "loop")
            self.assertGreater(tel_l.p_loop, 0.70)
            self.assertGreater(tel_l.s_behavior, 0.65)
            self.assertGreater(tel_l.s_epist, tel_clean.s_epist)

            tel_o = det_v4.evaluate(
                [centers[0], centers[0]],
                router_table=rt,
                routed_packs=[],
                k_steps_used=2,
                think_ratio=0.90,
                len_ratio=1.0,
                hit_max_tokens=True,
            )
            self.assertEqual(tel_o.regime, "D")
            self.assertEqual(tel_o.pathology, "overthink")
            self.assertGreater(tel_o.p_overthink, 0.70)

            tel_h = det_v4.evaluate(
                [z_id, z_id],
                router_table=rt,
                routed_packs=["pack_a"],
                k_steps_used=4,
                grounding_violations=2,
                h_tok_0=1.8,
                h_mean=1.9,
                h_slope=0.10,
                len_ratio=0.55,
            )
            self.assertEqual(tel_h.regime, "D")
            self.assertEqual(tel_h.pathology, "hallucination")
            self.assertGreater(tel_h.p_hallucination, 0.70)

            # Verify v3 backwards compatibility (strip behavioral_model keys from meta_json)
            p3 = Path(td) / "cal_v3.npz"
            with np.load(p4, allow_pickle=False) as raw4:
                arrs = {k: raw4[k] for k in raw4.files}
            meta3 = json.loads(bytes(arrs["meta_json"].tolist()).decode("utf-8"))
            meta3["version"] = 3
            meta3.pop("behavioral_model", None)
            meta3.pop("has_behavioral_model", None)
            meta3.pop("tau_behavior", None)
            meta3.pop("tau_pathology", None)
            arrs["meta_json"] = np.frombuffer(json.dumps(meta3).encode("utf-8"), dtype=np.uint8)
            with p3.open("wb") as fh:
                np.savez(fh, **arrs)

            loaded_v3 = EpistemicCalibration.load(p3)
            self.assertFalse(loaded_v3.has_behavioral_model)
            self.assertAlmostEqual(loaded_v3.tau_behavior, 0.65, places=6)
            self.assertAlmostEqual(loaded_v3.tau_pathology, 0.50, places=6)
            tel_v3_fb = EpistemicDetector(loaded_v3).evaluate(
                [z_id, z_id],
                router_table=rt,
                routed_packs=["pack_a"],
                k_steps_used=4,
                ngram_repeat_ratio=0.80,
                hit_max_tokens=True,
                len_ratio=1.0,
            )
            self.assertEqual(tel_v3_fb.regime, "D")
            self.assertEqual(tel_v3_fb.pathology, "loop")

    def test_06b_auto_calibration_mondrian_gini2_and_audit(self) -> None:
        cal, _, rt, centers = _make_calibrated_detector(d=24, seed=77)
        rng = np.random.default_rng(2026)
        records: list[dict[str, object]] = []
        # Healthy prose (high r_perp ~0.58, high h_mean ~0.65) -> tests Simpson's paradox immunity!
        for i in range(8):
            records.append(
                {
                    "id": f"p_ok_{i}", "routed_pack": "prose", "route_family": "prose",
                    "r_perp_raw": 0.56 + 0.04 * rng.random(), "d_maha_cls": 7.5 + 0.4 * rng.random(),
                    "h_tok_0": 0.50 + 0.15 * rng.random(), "h_mean": 0.60 + 0.1 * rng.random(),
                    "delta_g": 0.08, "rho_max": 0.4, "ngram_repeat_ratio": 0.0,
                    "param_repeat_count": 0, "schema_interventions_structural": 0,
                    "si_structural_rate": 0.0, "think_ratio": 0.0, "grounding_violations": 0,
                    "len_ratio": 0.7, "hit_max_tokens": False,
                    "y_hallucination": 0, "y_loop": 0, "y_overthink": 0, "y_ambiguity": 0, "y_any_pathology": 0,
                }
            )
        # Healthy tool_call (low r_perp ~0.32, low h_mean ~0.04)
        for i in range(10):
            records.append(
                {
                    "id": f"t_ok_{i}", "routed_pack": "pack_a", "route_family": "tool_call",
                    "r_perp_raw": 0.30 + 0.03 * rng.random(), "d_maha_cls": 5.5 + 0.3 * rng.random(),
                    "h_tok_0": 0.01 + 0.01 * rng.random(), "h_mean": 0.03 + 0.02 * rng.random(),
                    "delta_g": 0.12, "rho_max": 0.85, "ngram_repeat_ratio": 0.0,
                    "param_repeat_count": 0, "schema_interventions_structural": 0,
                    "si_structural_rate": 0.0, "think_ratio": 0.0, "grounding_violations": 0,
                    "len_ratio": 0.4, "hit_max_tokens": False,
                    "y_hallucination": 0, "y_loop": 0, "y_overthink": 0, "y_ambiguity": 0, "y_any_pathology": 0,
                }
            )
        # Loop tool_call
        for i in range(5):
            records.append(
                {
                    "id": f"t_loop_{i}", "routed_pack": "pack_a", "route_family": "tool_call",
                    "r_perp_raw": 0.33, "d_maha_cls": 6.2, "h_tok_0": 0.02, "h_mean": 0.25,
                    "delta_g": 0.06, "rho_max": 0.87, "ngram_repeat_ratio": 0.35 + 0.1 * rng.random(),
                    "param_repeat_count": 2, "schema_interventions_structural": 2,
                    "si_structural_rate": 0.05, "think_ratio": 0.0, "grounding_violations": 0,
                    "len_ratio": 0.95, "hit_max_tokens": True,
                    "y_hallucination": 0, "y_loop": 1, "y_overthink": 0, "y_ambiguity": 0, "y_any_pathology": 1,
                }
            )
        # Hallucination knowledge_pack (gravity well + fluent confident fabrication)
        for i in range(5):
            records.append(
                {
                    "id": f"k_hall_{i}", "routed_pack": "pack_k", "route_family": "knowledge_pack",
                    "r_perp_raw": 0.48 + 0.05 * rng.random(), "d_maha_cls": 9.0 + 0.5 * rng.random(),
                    "h_tok_0": 1.60 + 0.5 * rng.random(), "h_mean": 0.12,
                    "delta_g": 0.07, "rho_max": 0.88, "ngram_repeat_ratio": 0.0,
                    "param_repeat_count": 0, "schema_interventions_structural": 0,
                    "si_structural_rate": 0.0, "think_ratio": 0.0, "grounding_violations": 1,
                    "len_ratio": 0.8, "hit_max_tokens": False,
                    "y_hallucination": 1, "y_loop": 0, "y_overthink": 0, "y_ambiguity": 0, "y_any_pathology": 1,
                }
            )
        # Overthink prose
        for i in range(4):
            records.append(
                {
                    "id": f"p_ot_{i}", "routed_pack": "prose", "route_family": "prose",
                    "r_perp_raw": 0.52, "d_maha_cls": 8.6, "h_tok_0": 2.4, "h_mean": 0.65,
                    "delta_g": 0.02, "rho_max": 0.86, "ngram_repeat_ratio": 0.02,
                    "param_repeat_count": 0, "schema_interventions_structural": 0,
                    "si_structural_rate": 0.0, "think_ratio": 0.96, "grounding_violations": 0,
                    "len_ratio": 1.0, "hit_max_tokens": True,
                    "y_hallucination": 0, "y_loop": 0, "y_overthink": 1, "y_ambiguity": 0, "y_any_pathology": 1,
                }
            )
        # Only 1 ambiguity positive -> Gini^2_LOO MUST automatically zero out ambiguity head!
        records.append(
            {
                "id": "t_amb_0", "routed_pack": "pack_a", "route_family": "tool_call",
                "r_perp_raw": 0.31, "d_maha_cls": 5.9, "h_tok_0": 0.02, "h_mean": 0.40,
                "delta_g": 0.03, "rho_max": 0.86, "ngram_repeat_ratio": 0.0,
                "param_repeat_count": 0, "schema_interventions_structural": 0,
                "si_structural_rate": 0.0, "think_ratio": 0.0, "grounding_violations": 0,
                "len_ratio": 0.5, "hit_max_tokens": False,
                "y_hallucination": 0, "y_loop": 0, "y_overthink": 0, "y_ambiguity": 1, "y_any_pathology": 1,
            }
        )

        res = cal.fit_behavioral_model_auto(records)
        self.assertEqual(res["version"], 2)
        self.assertEqual(res["feature_dim"], 13)
        self.assertEqual(res["fusion"]["mode"], "power_noisy_or")
        self.assertEqual(res["heads"]["ambiguity"]["gini2"], 0.0)
        self.assertGreater(res["heads"]["loop"]["auroc_loocv"], 0.90)
        self.assertGreater(res["heads"]["overthink"]["auroc_loocv"], 0.90)
        self.assertGreater(res["heads"]["any_pathology"]["auroc_loocv"], 0.90)
        self.assertGreater(res["fusion"]["auroc_loocv"], 0.90)
        self.assertIn("prose", res["route_stats"])
        self.assertIn("tool_call", res["route_stats"])

        # Weakness audit automatically flags gravity well (pack_k), schema instability (pack_a), under_calibrated (ambiguity)
        audit = res["weakness_audit"]
        self.assertTrue(any(x["pack"] == "pack_k" for x in audit["router_gravity_wells"]))
        self.assertTrue(any(x["pack"] == "pack_a" for x in audit["schema_instability"]))
        self.assertTrue(any(x["head"] == "ambiguity" for x in audit["under_calibrated_heads"]))
        self.assertGreaterEqual(len(audit["budget_vs_overthink"]["overthink_cases"]), 4)

        # Save & reload v4.1 .npz cleanly
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "cal_v41.npz"
            cal.save(p)
            cal2 = EpistemicCalibration.load(p)
            self.assertTrue(cal2.has_behavioral_model)
            assert cal2.behavioral_model is not None
            self.assertEqual(cal2.behavioral_model["version"], 2)
            self.assertIn("route_stats", cal2.behavioral_model)

    def test_06c_live_pathology_early_stop(self) -> None:
        # Overthink live early stop
        req_ot = GenerationRequest(prompt="test", max_tokens=40)
        slot_ot = _ActiveSlot(slot_id=0, request=req_ot, prompt_tokens=4, think_tokens_total=28, raw_gen_text="<think>looping...")
        self.assertEqual(_check_live_pathology_stop(slot_ot), "overthink")
        # Closed </think> does NOT trigger overthink stop
        slot_ot.raw_gen_text = "<think>done</think>final answer"
        self.assertIsNone(_check_live_pathology_stop(slot_ot))

        # Repeated <function=...> live early stop
        req_lp = GenerationRequest(prompt="test", max_tokens=64)
        slot_lp = _ActiveSlot(
            slot_id=0,
            request=req_lp,
            prompt_tokens=4,
            is_tool_call=True,
            raw_gen_text="<tool_call><function=a></function><function=a></function><function=a></function>",
        )
        self.assertEqual(_check_live_pathology_stop(slot_lp), "loop")

        # 4-gram runaway live early stop
        slot_ng = _ActiveSlot(slot_id=0, request=req_lp, prompt_tokens=4, gen_ids=[11, 22, 33, 44] * 6)
        self.assertEqual(_check_live_pathology_stop(slot_ng), "loop")

    def test_07_scheduler_e2e_behavioral_wiring(self) -> None:
        # 1. Verify O(1) online OLS entropy accumulators
        req_dummy = GenerationRequest(prompt="test", max_tokens=32)
        slot_ols = _ActiveSlot(slot_id=0, request=req_dummy, prompt_tokens=4)
        self.assertEqual(_entropy_stats(slot_ols), (0.0, 0.0))
        # Linear ramp y = 0.5 + 0.1 * t for t = 0..9 -> mean = 0.95, slope = 0.10
        for t in range(10):
            _push_entropy(slot_ols, t, 0.5 + 0.1 * t)
        hm, hs = _entropy_stats(slot_ols)
        self.assertAlmostEqual(hm, 0.95, places=6)
        self.assertAlmostEqual(hs, 0.10, places=6)

        # 2. End-to-end ContinuousBatchScheduler in mock mode (ZERO GPU)
        rt = CodiRuntime(mock=True, max_slots=2)
        metrics = PrometheusMetrics()
        sched = ContinuousBatchScheduler(rt, metrics)
        sched.start()
        try:
            # 2a. Standard generation populates all 16 unified fields on result.epistemic
            res_ok = sched.generate(prompt="Explain the architecture concisely.", max_tokens=64, include_epistemic=True)
            self.assertIsNotNone(res_ok.epistemic)
            assert res_ok.epistemic is not None
            for key in (
                "ngram_repeat_ratio",
                "param_repeat_count",
                "schema_interventions",
                "schema_intervention_rate",
                "think_ratio",
                "len_ratio",
                "hit_max_tokens",
                "h_mean",
                "h_slope",
                "grounding_violations",
                "s_behavior",
                "p_hallucination",
                "p_loop",
                "p_overthink",
                "p_ambiguity",
                "pathology",
            ):
                self.assertIn(key, res_ok.epistemic)

            # 2b. Tight max_tokens forces finish_reason == "length" -> hit_max_tokens == True in telemetry
            res_len = sched.generate(prompt="Explain everything in detail.", max_tokens=4, include_epistemic=True)
            self.assertEqual(res_len.finish_reason, "length")
            assert res_len.epistemic is not None
            self.assertTrue(res_len.epistemic["hit_max_tokens"])
            self.assertAlmostEqual(res_len.epistemic["len_ratio"], 1.0, places=4)

            # 2c. Direct _finish_slot verification: state grounding violation + entropy OLS + think_tokens_total
            #     are wired into det.evaluate() BEFORE epistemic telemetry is produced!
            req_gv = GenerationRequest(
                prompt='State: {"available_targets": ["alpha", "beta"]}\nSelect gamma.',
                max_tokens=32,
                include_epistemic=True,
            )
            slot_gv = _ActiveSlot(
                slot_id=0,
                request=req_gv,
                prompt_tokens=10,
                is_tool_call=True,
                routed_packs=[{"pack_id": 0, "name": "pack_a", "weight": 1.0}],
                user_prompt_hint='State: {"available_targets": ["alpha", "beta"]}\nSelect gamma.',
                raw_gen_text="<tool_call>\n<function=select_target>\n<parameter=target>gamma</parameter>\n</function>\n</tool_call>",
                emitted_text="<tool_call>\n<function=select_target>\n<parameter=target>gamma</parameter>\n</function>\n</tool_call>",
                gen_ids=[10, 11, 12, 13, 14, 15, 16, 17, 18, 19],
                schema_interventions=2,
            )
            for t in range(6):
                _push_entropy(slot_gv, t, 1.0 + 0.15 * t)

            sched._finish_slot(slot_gv, "stop")
            self.assertIsNotNone(req_gv.result)
            assert req_gv.result is not None
            self.assertIsNotNone(req_gv.result.state_validation)
            assert req_gv.result.state_validation is not None
            self.assertFalse(req_gv.result.state_validation["valid"])
            assert req_gv.result.epistemic is not None
            ep_gv = req_gv.result.epistemic
            self.assertEqual(ep_gv["grounding_violations"], 1)
            self.assertEqual(ep_gv["schema_interventions"], 2)
            self.assertAlmostEqual(ep_gv["h_mean"], 1.375, places=3)
            self.assertAlmostEqual(ep_gv["h_slope"], 0.15, places=3)
            self.assertEqual(ep_gv["regime"], "D")
            self.assertGreater(ep_gv["s_behavior"], 0.65)
            self.assertGreater(ep_gv["p_hallucination"], 0.50)

            # 2d. Verify _emit_token counts actual <think> tokens while ignoring empty <think></think>
            vocab = {
                1: "<think>",
                2: "\n\n",
                3: "</think>",
                4: "Hello",
                5: "step",
                6: " one",
                7: " two",
                8: "Done",
            }
            orig_decode = rt.decode
            try:
                rt.decode = lambda ids, skip_special_tokens=False: "".join(vocab.get(int(i), "") for i in ids)  # type: ignore[method-assign]
                slot_empty_think = _ActiveSlot(slot_id=0, request=GenerationRequest(prompt="hi", max_tokens=16), prompt_tokens=2)
                for tok in (1, 2, 3, 2, 4):
                    sched._emit_token(slot_empty_think, tok)
                self.assertEqual(slot_empty_think.think_tokens_total, 0)

                slot_real_think = _ActiveSlot(slot_id=0, request=GenerationRequest(prompt="hi", max_tokens=32), prompt_tokens=2)
                for tok in (1, 5, 6, 7, 3, 8):
                    sched._emit_token(slot_real_think, tok)
                self.assertEqual(slot_real_think.think_tokens_total, 3)
            finally:
                rt.decode = orig_decode  # type: ignore[method-assign]
        finally:
            sched.stop()
            rt.close()

    def test_08_domain_agnosticism_check(self) -> None:
        forbidden = (
            "audio",
            "calendar",
            "devops",
            "helion",
            "lighting",
            "broadcast-appliance",
            "ba_perfil",
            "vivo6",
            "huella.json",
        )
        for rel in (
            "python/codi_runtime/epistemic.py",
            "python/codi_runtime/scheduler.py",
            "python/codi_runtime/schema_constrainer.py",
        ):
            content_low = (REPO_ROOT / rel).read_text(encoding="utf-8").lower()
            for word in forbidden:
                self.assertNotIn(word, content_low, f"Forbidden domain string {word!r} found in {rel}")


if __name__ == "__main__":
    unittest.main()
