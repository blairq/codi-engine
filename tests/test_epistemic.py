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
