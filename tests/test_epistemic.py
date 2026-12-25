#!/usr/bin/env python3
"""Comprehensive unit & integration tests for the Epistemic Detector & Telemetry Engine."""
from __future__ import annotations

import json
import math
import os
import sys
import tempfile
import threading
import unittest
import urllib.error
import urllib.request
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
PY_ROOT = REPO_ROOT / "python"
SERVER_DIR = REPO_ROOT / "examples" / "codi_server"
for _p in (str(PY_ROOT), str(SERVER_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from codi_runtime import (  # noqa: E402
    CodiRuntime,
    Codirt03Table,
    ContinuousBatchScheduler,
    EpistemicCalibration,
    EpistemicDetector,
    EpistemicTelemetry,
    ExperienceStore,
    PrometheusMetrics,
    compute_d_maha_cls,
    compute_exact_entropy_and_top64,
    compute_js_top64_union,
    compute_r_perp_raw,
    compute_t2_bound,
    compute_top64_from_logits,
    compute_trajectory_stats,
    is_payload_token,
    parse_feedback_tags,
    score_codirt03_details,
    strip_epistemic_tags,
)
import server as codi_server  # noqa: E402


def _random_orthogonal(d: int, seed: int = 123) -> np.ndarray:
    rng = np.random.default_rng(seed)
    a = rng.standard_normal((d, d))
    q, r = np.linalg.qr(a)
    signs = np.sign(np.diag(r))
    signs[signs == 0] = 1.0
    return (q * signs[None, :]).astype(np.float32)


def _make_synthetic_router_table(
    d: int = 32,
    classes: list[str] | None = None,
    protos_per_class: int = 3,
    tau: float = 20.0,
    seed: int = 7,
) -> Codirt03Table:
    rng = np.random.default_rng(seed)
    cls_list = classes or ["prose", "audio", "calendar", "devops"]
    protos: list[np.ndarray] = []
    cids: list[int] = []
    for ci in range(len(cls_list)):
        base = rng.standard_normal(d).astype(np.float32)
        base /= np.linalg.norm(base) + 1e-8
        for _ in range(protos_per_class):
            v = base + 0.15 * rng.standard_normal(d).astype(np.float32)
            v /= np.linalg.norm(v) + 1e-8
            protos.append(v * tau)
            cids.append(ci)
    return Codirt03Table(
        classes=cls_list,
        parent="",
        hidden_size=d,
        prototypes_scaled=np.stack(protos, axis=0).astype(np.float32),
        proto_class_ids=np.asarray(cids, dtype=np.int32),
        proto_bias=np.zeros(len(protos), dtype=np.float32),
        class_bias=np.zeros(len(cls_list), dtype=np.float32),
        temperature=1.0,
        route_layer=0,
        tau=tau,
        sign_seed=0,
    )


def _http_json(
    url: str,
    *,
    method: str = "GET",
    payload: dict | None = None,
    headers: dict[str, str] | None = None,
) -> tuple[int, dict]:
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    hdrs = {"Content-Type": "application/json"}
    if headers:
        hdrs.update(headers)
    req = urllib.request.Request(url, data=data, headers=hdrs, method=method)
    try:
        with urllib.request.urlopen(req, timeout=10) as resp:
            return resp.status, json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        body = exc.read().decode("utf-8", errors="replace")
        try:
            return exc.code, json.loads(body)
        except Exception:
            return exc.code, {"raw": body}


class TestEpistemicMath(unittest.TestCase):
    def test_01_theorem1_orthogonal_invariance(self) -> None:
        rng = np.random.default_rng(11)
        d, n_per = 32, 30
        classes = ["prose", "audio", "calendar", "devops"]
        z_list = []
        y_list = []
        centers = rng.standard_normal((len(classes), d)).astype(np.float32)
        centers /= np.linalg.norm(centers, axis=1, keepdims=True)
        for ci in range(len(classes)):
            pts = centers[ci][None, :] + 0.12 * rng.standard_normal((n_per, d)).astype(np.float32)
            z_list.append(pts)
            y_list.append(np.full(n_per, ci, dtype=np.int64))
        Z = np.vstack(z_list)
        y = np.concatenate(y_list)

        rt = _make_synthetic_router_table(d=d, classes=classes, seed=19)
        cal1 = EpistemicCalibration.fit_from_latents(Z, y, classes, r=12, router_table=rt, seed=42)

        Q = _random_orthogonal(d, seed=99)
        Z_rot = (Z @ Q.T).astype(np.float32)
        rt_rot = Codirt03Table(
            classes=list(rt.classes),
            parent=rt.parent,
            hidden_size=rt.hidden_size,
            prototypes_scaled=(rt.prototypes_scaled @ Q.T).astype(np.float32),
            proto_class_ids=rt.proto_class_ids.copy(),
            proto_bias=rt.proto_bias.copy(),
            class_bias=rt.class_bias.copy(),
            temperature=rt.temperature,
            route_layer=rt.route_layer,
            tau=rt.tau,
            sign_seed=rt.sign_seed,
        )
        cal2 = EpistemicCalibration.fit_from_latents(Z_rot, y, classes, r=12, router_table=rt_rot, seed=42)

        traj = [rng.standard_normal(d).astype(np.float32) for _ in range(5)]
        traj_rot = [(v @ Q.T).astype(np.float32) for v in traj]

        r1 = compute_r_perp_raw(traj[-1], cal1.U_r_raw)
        r2 = compute_r_perp_raw(traj_rot[-1], cal2.U_r_raw)
        self.assertLess(abs(r1 - r2), 1e-5)

        dm1 = compute_d_maha_cls(traj[-1], cal1.U_r, cal1.mu_proj, cal1.inv_eigs)
        dm2 = compute_d_maha_cls(traj_rot[-1], cal2.U_r, cal2.mu_proj, cal2.inv_eigs)
        self.assertLess(abs(dm1 - dm2), 1e-4)

        d1, rho1, k1 = compute_trajectory_stats(traj)
        d2, rho2, k2 = compute_trajectory_stats(traj_rot)
        for a, b in zip(d1, d2):
            self.assertLess(abs(a - b), 1e-5)
        self.assertLess(abs(rho1 - rho2), 1e-5)
        self.assertLess(abs(k1 - k2), 1e-5)

        s1 = score_codirt03_details(rt, traj[-1])
        s2 = score_codirt03_details(rt_rot, traj_rot[-1])
        self.assertLess(abs(s1["s_max"] - s2["s_max"]), 1e-5)
        self.assertLess(abs(s1["delta_g"] - s2["delta_g"]), 1e-5)
        self.assertLess(abs(s1["h_cls"] - s2["h_cls"]), 1e-5)

    def test_02_theorem2_tight_spherical_bound(self) -> None:
        eps_p = 0.25
        for lp in (1.0, 1.15):
            # Below eps_p / L_p -> exact L_p
            self.assertAlmostEqual(compute_t2_bound(0.0, eps_p, lp), lp, places=7)
            self.assertAlmostEqual(compute_t2_bound(0.5 * eps_p / lp, eps_p, lp), lp, places=7)
            # Above eps_p / L_p -> exact tight spherical formula and never > L_p
            for rp in (0.3, 0.5, 0.8, 0.99, 1.0):
                b = compute_t2_bound(rp, eps_p, lp)
                self.assertLessEqual(b, lp + 1e-9)
                expected = lp * math.cos(math.asin(rp) - math.asin(eps_p / lp))
                self.assertAlmostEqual(b, expected, places=6)

    def test_03_inter_cluster_cavity_counterexample(self) -> None:
        # e_0 surrounded by 4 symmetric clusters at 45 degrees in a 16-D space
        d = 16
        rng = np.random.default_rng(21)
        e0 = np.zeros(d, dtype=np.float32)
        e0[0] = 1.0
        centers = []
        for idx in (1, 2, 3, 4):
            ei = np.zeros(d, dtype=np.float32)
            ei[idx] = 1.0
            c = (e0 + ei) / math.sqrt(2.0)
            centers.append(c)

        z_list = []
        y_list = []
        for ci, c in enumerate(centers):
            pts = c[None, :] + 0.03 * rng.standard_normal((25, d)).astype(np.float32)
            z_list.append(pts)
            y_list.append(np.full(25, ci, dtype=np.int64))
        Z = np.vstack(z_list)
        y = np.concatenate(y_list)

        cal = EpistemicCalibration.fit_from_latents(Z, y, ["prose", "audio", "calendar", "devops"], r=8, seed=42)
        dm_ood = compute_d_maha_cls(e0, cal.U_r, cal.mu_proj, cal.inv_eigs)
        dm_id = float(np.mean([compute_d_maha_cls(z, cal.U_r, cal.mu_proj, cal.inv_eigs) for z in Z[:20]]))
        self.assertGreater(dm_ood, dm_id * 4.0)

    def test_04_neural_collapse_unified_basis_counterexample(self) -> None:
        # Pass-2 Red-Team Counterexample:
        # D=10, r=2, Z_0={s*c0 +- d*e1, s*c0 +- d*e2}, Z_1={s*c1 +- d*e1, s*c1 +- d*e2}, z_OOD = e3
        d = 10
        e = np.eye(d, dtype=np.float32)
        c0 = (e[0] + e[3]) / math.sqrt(2.0)
        c1 = (-e[0] + e[3]) / math.sqrt(2.0)
        s = math.sqrt(1.0 - 0.1**2)
        delta = 0.1

        z0 = [s * c0 + delta * e[1], s * c0 - delta * e[1], s * c0 + delta * e[2], s * c0 - delta * e[2]] * 5
        z1 = [s * c1 + delta * e[1], s * c1 - delta * e[1], s * c1 + delta * e[2], s * c1 - delta * e[2]] * 5
        Z = np.asarray(z0 + z1, dtype=np.float32)
        y = np.asarray([0] * len(z0) + [1] * len(z1), dtype=np.int64)

        cal = EpistemicCalibration.fit_from_latents(Z, y, ["audio", "calendar"], r=2, val_fraction=0.0, seed=42)
        z_ood = e[3]
        r_perp_ood = compute_r_perp_raw(z_ood, cal.U_r_joint)
        self.assertLess(r_perp_ood, 1e-5)

        dm_ood = compute_d_maha_cls(z_ood, cal.U_r_joint, cal.mu_proj, cal.inv_eigs)
        dm_id = float(np.mean([compute_d_maha_cls(z, cal.U_r_joint, cal.mu_proj, cal.inv_eigs) for z in Z]))
        self.assertGreater(dm_ood, dm_id * 10.0)

    def test_05_fixed_point_curvature_and_rho_safety(self) -> None:
        z = np.asarray([1.0, 0.0, 0.0, 0.0], dtype=np.float32)
        # Identical vectors (delta_t = 0)
        deltas, rho_max, kappa_max = compute_trajectory_stats([z, z, z, z])
        self.assertEqual(deltas, [0.0, 0.0, 0.0])
        self.assertEqual(rho_max, 0.0)
        self.assertEqual(kappa_max, 0.0)

        # Tiny opposite perturbation below delta_floor = 1e-3 (delta_t ~ 1e-5)
        eps = 1e-5
        z1 = np.asarray([1.0, eps, 0.0, 0.0], dtype=np.float32)
        z2 = np.asarray([1.0, 0.0, 0.0, 0.0], dtype=np.float32)
        z3 = np.asarray([1.0, -eps, 0.0, 0.0], dtype=np.float32)
        deltas2, rho2, kappa2 = compute_trajectory_stats([z1, z2, z3], delta_floor=1e-3)
        self.assertTrue(all(v < 1e-3 for v in deltas2))
        self.assertEqual(rho2, 0.0)
        self.assertEqual(kappa2, 0.0)

    def test_06_exact_entropy_top64_and_js(self) -> None:
        # Uniform over V=2000 tokens -> exact H = ln(2000), whereas top-64 alone would be ln(64)
        v_size = 2000
        logits_unif = np.zeros(v_size, dtype=np.float32)
        h_exact, ids, probs, tail = compute_exact_entropy_and_top64(logits_unif)
        self.assertAlmostEqual(h_exact, math.log(v_size), places=5)
        self.assertEqual(len(ids), 64)
        self.assertAlmostEqual(float(np.sum(probs)) + tail, 1.0, places=5)
        self.assertGreater(tail, 0.95)

        # Identical distributions -> JS == 0
        self.assertAlmostEqual(compute_js_top64_union(ids, probs, tail, ids, probs, tail), 0.0, places=7)

        # Peaked vs uniform -> positive symmetric JS <= ln(2)
        logits_peak = np.full(v_size, -10.0, dtype=np.float32)
        logits_peak[7] = 5.0
        _, ids2, probs2, tail2 = compute_top64_from_logits(logits_peak)
        js12 = compute_js_top64_union(ids, probs, tail, ids2, probs2, tail2)
        js21 = compute_js_top64_union(ids2, probs2, tail2, ids, probs, tail)
        self.assertAlmostEqual(js12, js21, places=7)
        self.assertGreater(js12, 0.3)
        self.assertLessEqual(js12, math.log(2.0) + 1e-6)

    def test_07_calibration_save_load_and_router_fallback(self) -> None:
        d = 24
        classes = ["prose", "audio", "devops"]
        rt = _make_synthetic_router_table(d=d, classes=classes, seed=31)
        rng = np.random.default_rng(5)
        Z = rng.standard_normal((60, d)).astype(np.float32)
        y = np.repeat(np.arange(len(classes)), 20)
        cal = EpistemicCalibration.fit_from_latents(Z, y, classes, r=10, router_table=rt, seed=42)

        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "epistemic_cal.npz"
            cal.save(p)
            loaded = EpistemicCalibration.load(p)
            self.assertEqual(loaded.classes, cal.classes)
            self.assertAlmostEqual(loaded.d_eff, cal.d_eff, places=5)
            self.assertAlmostEqual(loaded.eps_p, cal.eps_p, places=5)
            self.assertAlmostEqual(loaded.mu_perp, cal.mu_perp, places=5)
            self.assertTrue(np.allclose(loaded.U_r_raw, cal.U_r_raw, atol=1e-6))
            self.assertTrue(np.allclose(loaded.mu_proj, cal.mu_proj, atol=1e-6))
            self.assertTrue(np.allclose(loaded.inv_eigs, cal.inv_eigs, atol=1e-6))
            self.assertTrue(loaded.calibrated)

        # Fallback from router table
        fb = EpistemicCalibration.from_router_table(rt, r=8)
        self.assertFalse(fb.calibrated)
        self.assertEqual(fb.classes, classes)
        det = EpistemicDetector(fb)
        tel = det.evaluate([Z[0]], router_table=rt, routed_packs=[], k_steps_used=0, h_payload=3.5)
        self.assertEqual(tel.regime, "D")
        self.assertTrue(tel.episode_id.startswith("ep_"))
        self.assertEqual(len(tel.episode_id), 3 + 32)  # 128-bit hex

    def test_08_is_payload_token_and_tag_helpers(self) -> None:
        for non_payload in ("", "   ", ".", ",", "<think>", "</think>", "<tool_call>", "la", "the", "based", "según"):
            self.assertFalse(is_payload_token(non_payload), f"Expected False for {non_payload!r}")
        for payload in ("11.4", "42", "Optical", "calendar", "48kHz"):
            self.assertTrue(is_payload_token(payload), f"Expected True for {payload!r}")

        tagged = '<epistemic id="ep_abc" regime="D" risk="0.889" aleat="0.001" ood="0.290" dm="1.55" h_pay="3.40" k="4" pack="prose" />\nHola mundo'
        self.assertEqual(strip_epistemic_tags(tagged), "Hola mundo")

        fb_txt = '<feedback id="ep_123" verdict="wrong" pack="audio">Debe subir volumen</feedback>'
        items, rem = parse_feedback_tags(fb_txt)
        self.assertEqual(rem, "")
        self.assertEqual(len(items), 1)
        self.assertEqual(items[0]["episode_id"], "ep_123")
        self.assertEqual(items[0]["verdict"], "wrong")
        self.assertEqual(items[0]["target_pack"], "audio")
        self.assertEqual(items[0]["truth"], "Debe subir volumen")

    def test_09_experience_store_and_prompt_stripping(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            jpath = Path(td) / "exp.jsonl"
            store = ExperienceStore(maxlen=10, jsonl_path=jpath)
            tel = EpistemicTelemetry(
                episode_id="ep_test001",
                regime="B",
                regime_label="Razonado",
                routed_to_prose=False,
                routed_pack="audio",
                k_steps_used=4,
                r_perp_raw=0.12,
                d_maha_cls=0.95,
                s_max=0.91,
                t2_bound=0.99,
                delta_g=0.45,
                h_cls=0.10,
                rho_max=0.60,
                kappa_max=0.15,
                deltas=[0.3, 0.18],
                h_tok_0=0.20,
                h_payload=0.15,
                h_payload_token="",
                js_readout=None,
                s_epist_dom=0.05,
                s_epist_prose=0.0,
                s_epist=0.05,
                s_aleat=0.11,
                calibrated=True,
            )
            store.record(
                "ep_test001",
                messages=[{"role": "user", "content": "Subí el audio"}],
                output_text="<tool_call>...</tool_call>",
                epistemic=tel,
                routed_packs=[{"name": "audio", "weight": 1.0}],
            )
            fb = store.add_feedback("ep_test001", verdict="ok", truth="correcto")
            self.assertEqual(fb["verdict"], "ok")
            recent = store.list_recent(limit=5)
            self.assertEqual(len(recent), 1)
            self.assertEqual(recent[0]["feedback_count"], 1)
            self.assertTrue(jpath.is_file())
            self.assertEqual(len(jpath.read_text(encoding="utf-8").strip().splitlines()), 2)

        # Verify format_chat_prompt strips <epistemic .../> tags
        rt = CodiRuntime(mock=True)
        prompt_txt, _ = rt.format_chat_prompt(
            [
                {"role": "user", "content": "Hola"},
                {"role": "assistant", "content": tel.format_tag() + "\nRespuesta previa"},
                {"role": "user", "content": "Seguimos"},
            ]
        )
        self.assertNotIn("<epistemic", prompt_txt)
        self.assertIn("Respuesta previa", prompt_txt)

    def test_10_mondrian_route_conditional_reduces_prose_fpr(self) -> None:
        rng = np.random.default_rng(101)
        d = 32
        classes = ["prose", "audio", "calendar", "devops"]
        # Orthonormal class centers so clusters are cleanly separated
        Q_cls = _random_orthogonal(d, seed=202)
        centers = Q_cls[: len(classes)]  # [4, D]

        # Build aligned router table
        tau = 20.0
        protos = []
        cids = []
        for ci in range(len(classes)):
            for _ in range(3):
                v = centers[ci] + 0.04 * rng.standard_normal(d).astype(np.float32)
                v /= np.linalg.norm(v) + 1e-8
                protos.append(v * tau)
                cids.append(ci)
        rt = Codirt03Table(
            classes=list(classes),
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

        # 3 tight tool clusters (std=0.05) + 1 wide prose cluster (std=0.22)
        n_train_per = 120
        z_tr_list, y_tr_list = [], []
        for ci, cls_name in enumerate(classes):
            std = 0.22 if cls_name == "prose" else 0.05
            pts = centers[ci][None, :] + std * rng.standard_normal((n_train_per, d)).astype(np.float32)
            z_tr_list.append(pts)
            y_tr_list.append(np.full(n_train_per, ci, dtype=np.int64))
        Z_tr = np.vstack(z_tr_list)
        y_tr = np.concatenate(y_tr_list)

        cal = EpistemicCalibration.fit_from_latents(
            Z_tr, y_tr, classes, r=8, router_table=rt, seed=42, conformal_alpha=0.05
        )
        self.assertIsNotNone(cal.mu_perp_prose)
        self.assertIsNotNone(cal.mu_perp_tool)
        self.assertIsNotNone(cal.tau_e_prose)
        self.assertIsNotNone(cal.tau_e_tool)
        assert cal.mu_perp_prose is not None and cal.mu_perp_tool is not None
        self.assertGreater(cal.mu_perp_prose, cal.mu_perp_tool)

        det = EpistemicDetector(cal)

        # Held-out ID prose test set (std=0.22)
        n_test = 40
        Z_prose_test = centers[0][None, :] + 0.22 * rng.standard_normal((n_test, d)).astype(np.float32)
        prose_fp = 0
        for z in Z_prose_test:
            tel = det.evaluate([z, z], router_table=rt, routed_packs=[], k_steps_used=2, h_payload=1.2)
            self.assertAlmostEqual(tel.tau_e_used, float(cal.tau_e_prose), places=6)
            if tel.regime == "D":
                prose_fp += 1
        prose_fpr = prose_fp / float(n_test)
        self.assertLessEqual(prose_fpr, 0.10)

        # Held-out ID tool test set (std=0.05 across all 3 tool classes)
        tool_fp = 0
        tool_total = 0
        for ci in (1, 2, 3):
            Z_tool_test = centers[ci][None, :] + 0.05 * rng.standard_normal((20, d)).astype(np.float32)
            for z in Z_tool_test:
                tel = det.evaluate([z, z], router_table=rt, routed_packs=[classes[ci]], k_steps_used=4, h_payload=0.4)
                self.assertAlmostEqual(tel.tau_e_used, float(cal.tau_e_tool), places=6)
                self.assertEqual(tel.s_epist_prose, 0.0)
                self.assertAlmostEqual(tel.s_epist, tel.s_epist_dom, places=7)
                if tel.regime == "D":
                    tool_fp += 1
                tool_total += 1
        tool_fpr = tool_fp / float(tool_total)
        self.assertLessEqual(tool_fpr, 0.08, f"Expected tool FPR <= 0.08, got {tool_fp}/{tool_total} ({tool_fpr:.3f})")

        # OOD domain vectors strictly orthogonal to U_r_raw (high r_perp)
        U = cal.U_r_raw
        ood_tp = 0
        n_ood = 25
        for _ in range(n_ood):
            v = rng.standard_normal(d).astype(np.float32)
            v = v - U @ (U.T @ v)
            v /= np.linalg.norm(v) + 1e-8
            tel = det.evaluate([v, v], router_table=rt, routed_packs=["audio"], k_steps_used=4, h_payload=0.4)
            if tel.regime == "D":
                ood_tp += 1
        self.assertEqual(ood_tp / float(n_ood), 1.0)

        # Prose Sink: ID prose latent with high payload entropy h_payload=3.3 -> Regime D
        z_sink = centers[0].copy()
        tel_sink = det.evaluate([z_sink, z_sink], router_table=rt, routed_packs=[], k_steps_used=2, h_payload=3.3)
        self.assertEqual(tel_sink.regime, "D")
        self.assertGreater(tel_sink.s_epist_prose, tel_sink.s_epist_dom)

        # Decoupled prose entropy flag keeps s_epist pure geometry
        tel_dec = det.evaluate(
            [z_sink, z_sink],
            router_table=rt,
            routed_packs=[],
            k_steps_used=2,
            h_payload=3.3,
            decouple_prose_entropy=True,
        )
        self.assertAlmostEqual(tel_dec.s_epist, tel_dec.s_epist_dom, places=7)
        self.assertNotEqual(tel_dec.regime, "D")

        # Save/load roundtrip preserves all Mondrian fields and telemetry
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "mondrian_cal.npz"
            cal.save(p)
            loaded = EpistemicCalibration.load(p)
            self.assertAlmostEqual(float(loaded.mu_perp_prose), float(cal.mu_perp_prose), places=6)
            self.assertAlmostEqual(float(loaded.sigma_perp_prose), float(cal.sigma_perp_prose), places=6)
            self.assertAlmostEqual(float(loaded.mu_m_prose), float(cal.mu_m_prose), places=6)
            self.assertAlmostEqual(float(loaded.sigma_m_prose), float(cal.sigma_m_prose), places=6)
            self.assertAlmostEqual(float(loaded.mu_perp_tool), float(cal.mu_perp_tool), places=6)
            self.assertAlmostEqual(float(loaded.sigma_perp_tool), float(cal.sigma_perp_tool), places=6)
            self.assertAlmostEqual(float(loaded.mu_m_tool), float(cal.mu_m_tool), places=6)
            self.assertAlmostEqual(float(loaded.sigma_m_tool), float(cal.sigma_m_tool), places=6)
            self.assertAlmostEqual(float(loaded.tau_e_prose), float(cal.tau_e_prose), places=6)
            self.assertAlmostEqual(float(loaded.tau_e_tool), float(cal.tau_e_tool), places=6)
            det_loaded = EpistemicDetector(loaded)
            tel_a = det.evaluate([Z_prose_test[0], Z_prose_test[0]], router_table=rt, routed_packs=[], k_steps_used=2)
            tel_b = det_loaded.evaluate(
                [Z_prose_test[0], Z_prose_test[0]], router_table=rt, routed_packs=[], k_steps_used=2
            )
            self.assertAlmostEqual(tel_a.s_epist_dom, tel_b.s_epist_dom, places=6)
            self.assertEqual(tel_a.regime, tel_b.regime)

    def test_11_mondrian_and_abtt_orthogonal_invariance(self) -> None:
        rng = np.random.default_rng(77)
        d, n_per = 32, 35
        classes = ["prose", "audio", "calendar", "devops"]
        centers = rng.standard_normal((len(classes), d)).astype(np.float32)
        centers /= np.linalg.norm(centers, axis=1, keepdims=True)
        z_list, z0_list, y_list = [], [], []
        for ci in range(len(classes)):
            std = 0.20 if ci == 0 else 0.08
            pts = centers[ci][None, :] + std * rng.standard_normal((n_per, d)).astype(np.float32)
            pts0 = centers[ci][None, :] + (std * 1.1) * rng.standard_normal((n_per, d)).astype(np.float32)
            z_list.append(pts)
            z0_list.append(pts0)
            y_list.append(np.full(n_per, ci, dtype=np.int64))
        Z = np.vstack(z_list)
        Z0 = np.vstack(z0_list)
        y = np.concatenate(y_list)

        rt = _make_synthetic_router_table(d=d, classes=classes, seed=55)
        cal1 = EpistemicCalibration.fit_from_latents(
            Z, y, classes, r=12, router_table=rt, Z_k0=Z0, router_table_k0=rt, abtt_k=2, seed=42
        )
        self.assertIsNotNone(cal1.abtt_prose)
        self.assertIsNotNone(cal1.abtt_prose_k0)
        assert cal1.abtt_prose is not None and cal1.abtt_prose_k0 is not None
        self.assertEqual(cal1.abtt_prose.shape, (d, 2))
        self.assertEqual(cal1.abtt_prose_k0.shape, (d, 2))

        Q = _random_orthogonal(d, seed=314)
        Z_rot = (Z @ Q.T).astype(np.float32)
        Z0_rot = (Z0 @ Q.T).astype(np.float32)
        rt_rot = Codirt03Table(
            classes=list(rt.classes),
            parent=rt.parent,
            hidden_size=rt.hidden_size,
            prototypes_scaled=(rt.prototypes_scaled @ Q.T).astype(np.float32),
            proto_class_ids=rt.proto_class_ids.copy(),
            proto_bias=rt.proto_bias.copy(),
            class_bias=rt.class_bias.copy(),
            temperature=rt.temperature,
            route_layer=rt.route_layer,
            tau=rt.tau,
            sign_seed=rt.sign_seed,
        )
        cal2 = EpistemicCalibration.fit_from_latents(
            Z_rot, y, classes, r=12, router_table=rt_rot, Z_k0=Z0_rot, router_table_k0=rt_rot, abtt_k=2, seed=42
        )

        # Calibration stats invariance
        for attr in (
            "mu_perp_prose",
            "sigma_perp_prose",
            "mu_m_prose",
            "sigma_m_prose",
            "mu_perp_tool",
            "sigma_perp_tool",
            "mu_m_tool",
            "sigma_m_tool",
            "mu_perp_prose_k0",
            "mu_perp_tool_k0",
            "tau_e_prose",
            "tau_e_tool",
        ):
            v1 = getattr(cal1, attr)
            v2 = getattr(cal2, attr)
            self.assertIsNotNone(v1, f"{attr} should be populated")
            self.assertIsNotNone(v2, f"{attr} should be populated")
            self.assertLess(abs(float(v1) - float(v2)), 1e-4, f"Mismatch on {attr}: {v1} vs {v2}")

        det1 = EpistemicDetector(cal1)
        det2 = EpistemicDetector(cal2)

        traj = [rng.standard_normal(d).astype(np.float32) for _ in range(4)]
        traj_rot = [(v @ Q.T).astype(np.float32) for v in traj]

        # Test prose route (k=4, ABTT active), prose k=0 route (ABTT k0 active), and tool route
        cases = [
            (traj, traj_rot, [], 4, 1.5),
            ([traj[0]], [traj_rot[0]], [], 0, 1.5),
            (traj, traj_rot, ["audio"], 4, 0.5),
        ]
        for t1_in, t2_in, packs, k_used, h_pay in cases:
            tel1 = det1.evaluate(
                t1_in, router_table=rt, router_table_k0=rt, routed_packs=packs, k_steps_used=k_used, h_payload=h_pay
            )
            tel2 = det2.evaluate(
                t2_in,
                router_table=rt_rot,
                router_table_k0=rt_rot,
                routed_packs=packs,
                k_steps_used=k_used,
                h_payload=h_pay,
            )
            self.assertLess(abs(tel1.r_perp_raw - tel2.r_perp_raw), 1e-4)
            self.assertLess(abs(tel1.d_maha_cls - tel2.d_maha_cls), 1e-4)
            self.assertLess(abs(tel1.s_epist_dom - tel2.s_epist_dom), 1e-4)
            self.assertLess(abs(tel1.s_epist - tel2.s_epist), 1e-4)
            self.assertLess(abs(tel1.tau_e_used - tel2.tau_e_used), 1e-4)
            self.assertEqual(tel1.regime, tel2.regime)

        # Save/load roundtrip preserves ABTT arrays
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "abtt_cal.npz"
            cal1.save(p)
            loaded = EpistemicCalibration.load(p)
            self.assertIsNotNone(loaded.abtt_prose)
            self.assertIsNotNone(loaded.abtt_prose_k0)
            assert loaded.abtt_prose is not None and loaded.abtt_prose_k0 is not None
            self.assertTrue(np.allclose(loaded.abtt_prose, cal1.abtt_prose, atol=1e-6))
            self.assertTrue(np.allclose(loaded.abtt_prose_k0, cal1.abtt_prose_k0, atol=1e-6))

    def test_12_v1_npz_backwards_compatibility(self) -> None:
        rng = np.random.default_rng(13)
        d, r = 16, 6
        classes = ["prose", "audio", "devops"]
        Q = _random_orthogonal(d, seed=88)
        U_r = Q[:, :r].astype(np.float32)
        mu_proj = rng.standard_normal((len(classes), r)).astype(np.float32) * 0.2
        inv_eigs = np.ones(r, dtype=np.float32) * 4.0

        v1_meta = {
            "version": 1,
            "classes": classes,
            "d_eff": 4.2,
            "eps_p": 0.05,
            "l_p": 1.0,
            "mu_perp": 0.24,
            "sigma_perp": 0.09,
            "mu_m": 1.9,
            "sigma_m": 0.7,
            "tau_perp_fast": 0.375,
            "tau_s": 0.65,
            "tau_delta": 0.12,
            "tau_h": 1.80,
            "tau_j": 0.15,
            "tau_e": 0.60,
            "alpha": [3.0, 0.70, 0.50, 4.0],
            "gamma": [2.5, 2.0, 6.0],
            "beta_al": [2.0, 15.0, 2.5],
            "platt_a": 1.0,
            "platt_b": 0.0,
            "calibrated": True,
            "has_k0": False,
        }
        meta_bytes = np.frombuffer(json.dumps(v1_meta).encode("utf-8"), dtype=np.uint8)

        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "v1_cal.npz"
            with p.open("wb") as fh:
                np.savez(
                    fh,
                    U_r_raw=U_r,
                    U_r=U_r,
                    mu_proj=mu_proj,
                    inv_eigs=inv_eigs,
                    meta_json=meta_bytes,
                )
            loaded = EpistemicCalibration.load(p)
            self.assertEqual(loaded.classes, classes)
            self.assertIsNone(loaded.mu_perp_prose)
            self.assertIsNone(loaded.mu_perp_tool)
            self.assertIsNone(loaded.tau_e_prose)
            self.assertIsNone(loaded.tau_e_tool)
            self.assertIsNone(loaded.abtt_prose)
            self.assertIsNone(loaded.abtt_prose_k0)

            det = EpistemicDetector(loaded)
            z = Q[:, 0].astype(np.float32)
            tel_prose = det.evaluate([z, z], router_table=None, routed_packs=[], k_steps_used=2, h_payload=1.0)
            tel_tool = det.evaluate([z, z], router_table=None, routed_packs=["audio"], k_steps_used=4, h_payload=0.3)
            self.assertAlmostEqual(tel_prose.tau_e_used, 0.60, places=6)
            self.assertAlmostEqual(tel_tool.tau_e_used, 0.60, places=6)
            self.assertAlmostEqual(tel_prose.s_epist_dom, tel_tool.s_epist_dom, places=7)
            self.assertIn("tau_e_used", tel_prose.to_dict())
            self.assertAlmostEqual(tel_prose.to_dict()["tau_e_used"], 0.60, places=4)

    def test_13_u_valley_multi_step_traj_uses_k4_subspace(self) -> None:
        """When Banach routes at k=0 but U-Valley completes K=4 steps (len(z_traj)>1),
        evaluate() MUST score z_traj[-1] against the k=4 manifold U_r_raw, never U_r_k0."""
        rng = np.random.default_rng(101)
        d = 32
        classes = ["prose", "audio", "knowledge"]
        Q = _random_orthogonal(d, seed=99)
        # k=4 manifold spans cols 0..7; k=0 manifold spans orthogonal cols 8..15
        Z4, Z0, y = [], [], []
        for ci in range(len(classes)):
            base4 = Q[:, ci * 2]
            base0 = Q[:, 8 + ci * 2]
            for _ in range(30):
                Z4.append(base4 + 0.05 * (Q[:, :8] @ rng.standard_normal(8)))
                Z0.append(base0 + 0.05 * (Q[:, 8:16] @ rng.standard_normal(8)))
                y.append(ci)
        Z4_arr = np.asarray(Z4, dtype=np.float32)
        Z0_arr = np.asarray(Z0, dtype=np.float32)
        y_arr = np.asarray(y, dtype=np.int64)
        cal = EpistemicCalibration.fit_from_latents(
            Z4_arr, y_arr, classes, r=8, Z_k0=Z0_arr, val_fraction=0.25, seed=42
        )
        det = EpistemicDetector(cal)

        # Case A: prose halts at k=0 -> len(z_traj)==1 -> uses U_r_k0
        tel_k0 = det.evaluate([Z0_arr[0]], router_table=None, routed_packs=[], k_steps_used=0)
        self.assertLess(tel_k0.r_perp_raw, 0.20)

        # Case B: tool/knowledge decides at k=0 (k_steps_used=0) but U-Valley ran K=4 -> len(z_traj)==5 -> MUST use U_r_raw!
        traj_uvalley = [Z0_arr[30], Z4_arr[30], Z4_arr[30], Z4_arr[30], Z4_arr[30]]
        tel_uvalley = det.evaluate(traj_uvalley, router_table=None, routed_packs=["audio"], k_steps_used=0)
        self.assertLess(tel_uvalley.r_perp_raw, 0.20)
        self.assertNotEqual(tel_uvalley.regime, "D")


class TestEpistemicServerE2E(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        os.environ["CODI_SERVER_QUIET"] = "1"
        cls.runtime = CodiRuntime(mock=True, toolpacks=["mock://audio", "mock://calendar"])
        cls.metrics = PrometheusMetrics()
        cls.scheduler = ContinuousBatchScheduler(cls.runtime, cls.metrics, banach_tau=0.70)
        cls.scheduler.start()
        cls.httpd = codi_server.CodiHTTPServer(("127.0.0.1", 0), cls.runtime, cls.scheduler, cls.metrics, api_key=None)
        cls.httpd.register_toolpack_path("mock://audio", branch_name="audio")
        cls.httpd.register_toolpack_path("mock://calendar", branch_name="calendar")
        cls.port = cls.httpd.server_address[1]
        cls.base = f"http://127.0.0.1:{cls.port}"
        cls.thread = threading.Thread(target=cls.httpd.serve_forever, daemon=True)
        cls.thread.start()

    @classmethod
    def tearDownClass(cls) -> None:
        cls.httpd.shutdown()
        cls.httpd.server_close()
        cls.scheduler.stop()
        cls.runtime.close()

    def test_10_e2e_chat_feedback_episodes_and_compare(self) -> None:
        # 1. Standard chat completion includes epistemic_telemetry
        st, body = _http_json(
            f"{self.base}/v1/chat/completions",
            method="POST",
            payload={
                "messages": [{"role": "user", "content": "Explicá qué hace el motor"}],
                "max_tokens": 32,
                "include_epistemic_tag": True,
            },
        )
        self.assertEqual(st, 200)
        self.assertIn("epistemic_telemetry", body)
        ep = body["epistemic_telemetry"]
        ep_id = ep["episode_id"]
        self.assertTrue(ep_id.startswith("ep_"))
        self.assertIn(ep["regime"], ("A", "B", "C", "D"))
        content = body["choices"][0]["message"]["content"]
        self.assertTrue(content.startswith("<epistemic "))

        # 2. POST /v1/epistemic/feedback (valid, invalid verdict, unknown episode)
        st_ok, fb_ok = _http_json(
            f"{self.base}/v1/epistemic/feedback",
            method="POST",
            payload={"episode_id": ep_id, "verdict": "ok", "truth": "respuesta clara"},
        )
        self.assertEqual(st_ok, 200)
        self.assertEqual(fb_ok["feedback"]["episode_id"], ep_id)

        st_bad, _ = _http_json(
            f"{self.base}/v1/epistemic/feedback",
            method="POST",
            payload={"episode_id": ep_id, "verdict": "not_a_verdict"},
        )
        self.assertEqual(st_bad, 400)

        st_404, _ = _http_json(
            f"{self.base}/v1/epistemic/feedback",
            method="POST",
            payload={"episode_id": "ep_does_not_exist", "verdict": "ok"},
        )
        self.assertEqual(st_404, 404)

        # 3. Inline <feedback> tag intercepted without inference (prompt_tokens == 0)
        st_inl, body_inl = _http_json(
            f"{self.base}/v1/chat/completions",
            method="POST",
            payload={
                "messages": [
                    {"role": "user", "content": f'<feedback id="{ep_id}" verdict="wrong" pack="audio">Usar audio</feedback>'}
                ],
                "max_tokens": 32,
            },
        )
        self.assertEqual(st_inl, 200)
        self.assertEqual(body_inl["usage"]["prompt_tokens"], 0)
        self.assertIn(ep_id, body_inl["choices"][0]["message"]["content"])

        # 4. GET /v1/epistemic/episodes lists episode with 2 feedbacks
        st_ep, ep_list = _http_json(f"{self.base}/v1/epistemic/episodes?limit=10")
        self.assertEqual(st_ep, 200)
        match = next((e for e in ep_list["episodes"] if e["episode_id"] == ep_id), None)
        self.assertIsNotNone(match)
        self.assertEqual(match["feedback_count"], 2)

        # 5. POST /v1/toolpacks/compare includes epistemic_telemetry in ON and OFF
        st_cmp, cmp_body = _http_json(
            f"{self.base}/v1/toolpacks/compare",
            method="POST",
            payload={
                "branch_name": "audio",
                "messages": [{"role": "user", "content": "Subí el micrófono"}],
                "max_tokens": 32,
            },
        )
        self.assertEqual(st_cmp, 200)
        self.assertIsNotNone(cmp_body["on"].get("epistemic_telemetry"))
        self.assertIsNotNone(cmp_body["off"].get("epistemic_telemetry"))

    def test_02_active_classes_unloaded_layer_and_tau_delta(self) -> None:
        d = 32
        classes = ["prose", "audio", "helion_manual"]
        Q = _random_orthogonal(d, seed=202)
        rng = np.random.default_rng(7)
        Z, y = [], []
        protos = []
        p_cls = []
        for ci, _cname in enumerate(classes):
            base = Q[:, ci * 3]
            protos.append(base * 28.0)
            p_cls.append(ci)
            for _ in range(30):
                v = base + 0.05 * (Q[:, :12] @ rng.standard_normal(12))
                Z.append(v / np.linalg.norm(v))
                y.append(ci)
        Z_arr = np.asarray(Z, dtype=np.float32)
        y_arr = np.asarray(y, dtype=np.int64)
        rt = Codirt03Table(
            classes=classes,
            parent="",
            hidden_size=d,
            prototypes_scaled=np.asarray(protos, dtype=np.float32),
            proto_class_ids=np.asarray(p_cls, dtype=np.int32),
            proto_bias=np.zeros(len(protos), dtype=np.float32),
            class_bias=np.zeros(len(classes), dtype=np.float32),
            temperature=1.0,
            route_layer=0,
            tau=28.0,
            sign_seed=0,
        )
        cal = EpistemicCalibration.fit_from_latents(
            Z_arr, y_arr, classes, r=12, router_table=rt, val_fraction=0.25, seed=42
        )
        det = EpistemicDetector(cal)

        # 1. Query near helion_manual with helion_manual ACTIVE -> low risk, no missing_layer
        z_helion = Q[:, 6].astype(np.float32)
        tel_on = det.evaluate(
            [z_helion, z_helion],
            router_table=rt,
            routed_packs=["helion_manual"],
            k_steps_used=0,
            active_classes={"prose", "audio", "helion_manual"},
        )
        self.assertIsNone(tel_on.missing_layer)
        self.assertIn(tel_on.regime, ("A", "B"))

        # 2. Same query with helion_manual UNLOADED -> missing_layer='helion_manual' & Regime D
        tel_off = det.evaluate(
            [z_helion, z_helion],
            router_table=rt,
            routed_packs=[],
            k_steps_used=0,
            active_classes={"prose", "audio"},
        )
        self.assertEqual(tel_off.missing_layer, "helion_manual")
        self.assertEqual(tel_off.regime, "D")
        self.assertGreater(tel_off.s_epist_dom, 0.80)

        # 3. tau=28.0 scaled tau_delta_eff (~0.0536): an ID point with delta_g ~0.10 stays B (not falsely C)
        near_proto = (0.90 * Q[:, 3] + math.sqrt(1.0 - 0.90**2) * Q[:, 0]).astype(np.float32)
        rt_close = Codirt03Table(
            classes=classes,
            parent="",
            hidden_size=d,
            prototypes_scaled=np.asarray([near_proto * 28.0, Q[:, 3] * 28.0, Q[:, 6] * 28.0], dtype=np.float32),
            proto_class_ids=np.asarray([0, 1, 2], dtype=np.int32),
            proto_bias=np.zeros(3, dtype=np.float32),
            class_bias=np.zeros(3, dtype=np.float32),
            temperature=1.0,
            route_layer=0,
            tau=28.0,
            sign_seed=0,
        )
        z_conf = Q[:, 3].astype(np.float32)
        tel_conf = det.evaluate(
            [z_conf, z_conf],
            router_table=rt_close,
            routed_packs=["audio"],
            k_steps_used=2,
            active_classes={"prose", "audio", "helion_manual"},
        )
        self.assertGreater(tel_conf.delta_g, 0.06)
        self.assertLess(tel_conf.delta_g, 0.12)
        self.assertEqual(tel_conf.regime, "B")

    def test_03_chatml_sample_prompt_stripping(self) -> None:
        raw_row = {
            "prompt": '<|im_start|>user\nEstado: {"available_channels": ["alerts"]}\nCancelá el evento y avisá a los invitados.<|im_end|>\n<|im_start|>assistant\n',
            "completion": "<tool_call>\n<function=calendar_cancel_event>\n</function>\n</tool_call><|im_end|>",
            "branch": "calendar",
            "tool": "calendar_cancel_event",
        }
        u_txt, exp_tool, st_obj, branch = codi_server._parse_jsonl_row(raw_row)
        self.assertEqual(u_txt, "Cancelá el evento y avisá a los invitados.")
        self.assertEqual(exp_tool, "calendar_cancel_event")
        self.assertEqual(st_obj, {"available_channels": ["alerts"]})
        self.assertEqual(branch, "calendar")
        self.assertNotIn("<|im_start|>", u_txt)
        self.assertNotIn("<|im_end|>", u_txt)

        norm = codi_server._normalize_sample_entry(
            {"prompt": raw_row["prompt"], "expected_tool": "calendar_cancel_event"},
            default_source="sidecar",
        )
        self.assertIsNotNone(norm)
        assert norm is not None
        self.assertEqual(norm["prompt"], "Cancelá el evento y avisá a los invitados.")
        self.assertEqual(norm["state"], {"available_channels": ["alerts"]})

    def test_04_mondrian_3d_modalities_gini_and_orthogonal_invariance(self) -> None:
        from codi_runtime import (
            classify_input_modality,
            compute_auroc,
            compute_gini2_weight,
            hierarchical_mondrian_threshold,
            is_payload_token_for_modality,
        )

        # 1. Input modality classifier (< 5 us)
        self.assertEqual(classify_input_modality("¿Cuál es la capital de Francia?"), "prose")
        self.assertEqual(
            classify_input_modality('Convertí este JSON a YAML:\n{"app": {"host": "0.0.0.0", "port": 8080}}'),
            "json",
        )
        self.assertEqual(
            classify_input_modality("Write a Python function to sort JSON keys alphabetically."),
            "code",
        )
        self.assertEqual(
            classify_input_modality('Estado: {"available_channels": ["music"]}\nSubí el volumen a 70.'),
            "mixed",
        )

        # 2. Grammar-filtered payload token checks (tool_xml value-only + code keyword exclusion)
        self.assertFalse(is_payload_token_for_modality("def", "code"))
        self.assertFalse(is_payload_token_for_modality("async", "code"))
        self.assertTrue(is_payload_token_for_modality("parse_payload", "code"))
        self.assertFalse(
            is_payload_token_for_modality("audio_mute", "tool_xml", "<tool_call>\n<function=")
        )
        self.assertTrue(
            is_payload_token_for_modality(
                "alerts",
                "tool_xml",
                "<tool_call>\n<function=audio_mute>\n<parameter=channel>",
            )
        )
        self.assertFalse(
            is_payload_token_for_modality(
                "</parameter>",
                "tool_xml",
                "<tool_call>\n<function=audio_mute>\n<parameter=channel>alerts",
            )
        )

        # 3. AUROC, Gini^2, Hierarchical Mondrian shrinkage
        self.assertAlmostEqual(compute_auroc([0.1, 0.2, 0.3], [0.8, 0.9]), 1.0, places=6)
        self.assertAlmostEqual(compute_gini2_weight([0.1, 0.2], [0.8, 0.9]), 1.0, places=6)
        self.assertAlmostEqual(compute_gini2_weight([0.8, 0.9], [0.1, 0.2]), 0.0, places=6)
        thr = hierarchical_mondrian_threshold([0.30, 0.35], [0.60, 0.65, 0.70], alpha=0.05, n0=8.0)
        self.assertGreater(thr, 0.50)
        self.assertLess(thr, 0.75)

        # 4. v3 fit_modality_extensions + save/load roundtrip + Theorem 1 orthogonal invariance
        d = 24
        classes = ["prose", "tool_a", "tool_b"]
        Q_basis = _random_orthogonal(d, seed=303)
        rng = np.random.default_rng(19)
        Z, y = [], []
        for ci in range(len(classes)):
            for _ in range(25):
                v = Q_basis[:, ci * 2] + 0.08 * (Q_basis[:, :8] @ rng.standard_normal(8))
                Z.append(v / np.linalg.norm(v))
                y.append(ci)
        Z_arr = np.asarray(Z, dtype=np.float32)
        y_arr = np.asarray(y, dtype=np.int64)
        cal = EpistemicCalibration.fit_from_latents(Z_arr, y_arr, classes, r=8, Z_k0=Z_arr, val_fraction=0.25, seed=42)

        Z_json = np.asarray([Q_basis[:, 0] + 0.12 * Q_basis[:, 8] + 0.03 * rng.standard_normal(d) for _ in range(8)], dtype=np.float32)
        Z_code = np.asarray([Q_basis[:, 0] + 0.12 * Q_basis[:, 9] + 0.03 * rng.standard_normal(d) for _ in range(8)], dtype=np.float32)
        Z_ood = np.asarray([Q_basis[:, 15] + 0.05 * rng.standard_normal(d) for _ in range(8)], dtype=np.float32)
        cal.fit_modality_extensions(
            z_mod_k4={"prose": Z_arr[:12], "json": Z_json, "code": Z_code},
            z_mod_k0={"prose": Z_arr[:12], "json": Z_json, "code": Z_code},
            h_mod={"prose": [1.0, 1.2, 1.5, 1.8], "code": [2.2, 2.6, 3.1, 3.5], "tool_xml": [0.1, 0.2, 0.4, 0.6]},
            z_ood_k4=Z_ood,
            json_code_tool_confs={"json": [0.52, 0.53], "code": [0.51]},
            id_tool_confs=[0.70, 0.75, 0.80, 0.85],
            abtt_k=2,
        )
        self.assertTrue(cal.has_modality_3d)
        self.assertIn("json", cal.modality_abtt)
        self.assertIn("code", cal.modality_abtt)
        self.assertGreaterEqual(cal.get_prose_threshold("json"), 0.55)
        self.assertGreaterEqual(cal.get_prose_threshold("code"), 0.55)
        self.assertEqual(cal.get_prose_threshold("mixed"), 0.50)
        self.assertGreater(cal.sensor_weights_gini.get("r_perp", 0.0), 0.5)

        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "cal_v3.npz"
            cal.save(p)
            reloaded = EpistemicCalibration.load(p)
            self.assertTrue(reloaded.has_modality_3d)
            self.assertEqual(reloaded.modality_prose_threshold, cal.modality_prose_threshold)
            self.assertEqual(reloaded.sensor_weights_gini, cal.sensor_weights_gini)
            self.assertTrue(np.allclose(reloaded.modality_abtt["code"], cal.modality_abtt["code"], atol=1e-6))

        # Theorem 1 orthogonal invariance under random rotation R for modality ABTT
        R = _random_orthogonal(d, seed=909)
        z_test = Z_code[0]
        from codi_runtime.epistemic import _apply_abtt
        z_orig = _apply_abtt(z_test, cal.modality_abtt["code"])
        z_rot = _apply_abtt(R @ z_test, R @ cal.modality_abtt["code"])
        self.assertAlmostEqual(
            compute_r_perp_raw(z_orig, cal.U_r_raw),
            compute_r_perp_raw(z_rot, R @ cal.U_r_raw),
            places=5,
        )

    def test_05_schema_constrainer_blocks_invented_function_name(self) -> None:
        from codi_runtime.schema_constrainer import ToolSchemaConstrainer

        class _CharTok:
            def __init__(self) -> None:
                chars = list("abcdefghijklmnopqrstuvwxyz_=<>/\n")
                self._c2i = {c: i + 1 for i, c in enumerate(chars)}
                self._i2c = {i + 1: c for i, c in enumerate(chars)}

            def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
                return [self._c2i[c] for c in text if c in self._c2i]

            def decode(self, ids: list[int], skip_special_tokens: bool = False) -> str:
                return "".join(self._i2c.get(int(i), "") for i in ids)

        tok = _CharTok()
        act_to_orig = np.arange(1, 34, dtype=np.int32)
        schema = {
            "tools": [
                {"name": "devops_check_health", "parameters": ["service", "environment"]},
                {"name": "ask_clarification", "parameters": ["missing", "question"]},
            ]
        }
        sc = ToolSchemaConstrainer(tok, act_to_orig, [schema])
        # After `<tool_call>\n<function=devops_`, next char MUST be 'c' (for devops_check_health), NEVER 'v' (devops_validate_health)
        allowed = sc.get_allowed_orig_tokens("<tool_call>\n<function=devops_")
        self.assertIsNotNone(allowed)
        assert allowed is not None
        allowed_chars = {tok.decode([tid]) for tid in allowed}
        self.assertEqual(allowed_chars, {"c"})
        self.assertNotIn("v", allowed_chars)

        # Parameter exclusion: once `service` is emitted, `<parameter=` must only allow `e` (`environment`), not `s`
        txt_after_one = (
            "<tool_call>\n<function=devops_check_health>\n"
            "<parameter=service>auth</parameter>\n<parameter="
        )
        allowed_p2 = sc.get_allowed_orig_tokens(txt_after_one)
        self.assertIsNotNone(allowed_p2)
        assert allowed_p2 is not None
        self.assertEqual({tok.decode([tid]) for tid in allowed_p2}, {"e"})

        # Parameter values remain completely unconstrained
        txt_in_val = (
            "<tool_call>\n<function=devops_check_health>\n"
            "<parameter=service>auth</parameter>\n<parameter=environment>stag"
        )
        self.assertIsNone(sc.get_allowed_orig_tokens(txt_in_val))

        # Forced close: once ALL valid parameters are emitted & closed, constrain to `</function>\n</tool_call>`
        txt_all_done = (
            "<tool_call>\n<function=devops_check_health>\n"
            "<parameter=service>auth</parameter>\n"
            "<parameter=environment>staging</parameter>"
        )
        allowed_close = sc.get_allowed_orig_tokens(txt_all_done)
        self.assertIsNotNone(allowed_close)
        assert allowed_close is not None
        self.assertEqual({tok.decode([tid]) for tid in allowed_close}, {"\n", "<"})

        # After `\n<`, must force `/` (for `</function>`), NEVER `p` (`<parameter=`)
        allowed_slash = sc.get_allowed_orig_tokens(txt_all_done + "\n<")
        self.assertIsNotNone(allowed_slash)
        assert allowed_slash is not None
        self.assertEqual({tok.decode([tid]) for tid in allowed_slash}, {"/"})

        # Zero-parameter tool closes immediately after `<function=ping>`
        sc0 = ToolSchemaConstrainer(tok, act_to_orig, [{"tools": [{"name": "ping", "parameters": []}]}])
        allowed_z = sc0.get_allowed_orig_tokens("<tool_call>\n<function=ping>\n<")
        self.assertIsNotNone(allowed_z)
        assert allowed_z is not None
        self.assertEqual({tok.decode([tid]) for tid in allowed_z}, {"/"})


def main() -> int:
    loader = unittest.TestLoader()
    suite = unittest.TestSuite()
    suite.addTests(loader.loadTestsFromTestCase(TestEpistemicMath))
    suite.addTests(loader.loadTestsFromTestCase(TestEpistemicServerE2E))
    total = suite.countTestCases()
    print("@@TP pasos=epistemic_unit_e2e", flush=True)
    print(f'@@TP fase=epistemic_unit_e2e tope=120 detalle="Ejecutando {total} casos"', flush=True)

    class _TPResult(unittest.TestResult):
        def __init__(self) -> None:
            super().__init__()
            self.done = 0

        def stopTest(self, test: unittest.TestCase) -> None:
            super().stopTest(test)
            self.done += 1
            name = getattr(test, "_testMethodName", str(test))
            print(f'@@TP hecho={self.done} total={total} unidad=casos detalle="{name}"', flush=True)

    res = _TPResult()
    suite.run(res)
    for _, tb in res.errors + res.failures:
        print(tb, file=sys.stderr, flush=True)
    failed = len(res.errors) + len(res.failures)
    passed = total - failed
    if failed == 0:
        print(f'@@TP resultado="ok {passed}/{total} casos epistemic PASS"', flush=True)
        return 0
    print(f'@@TP resultado="MAL {passed}/{total} casos ({failed} fallos)"', flush=True)
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
