"""Unit & integration tests for El Sueño (sleep_consolidator), ExperienceStore, codi-server Hot-Swap/Reload, and Studio Sleep APIs."""
from __future__ import annotations

import json
import sys
import tempfile
import threading
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from unittest import mock

_REPO_ROOT = Path(__file__).resolve().parents[1]
for _p in (str(_REPO_ROOT), str(_REPO_ROOT / "python")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from codi_runtime import CodiRuntime, ContinuousBatchScheduler, ExperienceStore, PrometheusMetrics
from examples.codi_server.server import CodiHTTPServer
from examples.codi_studio import mcp_server
from examples.codi_studio.studio import StudioApp, make_handler
from tools.train.sleep_consolidator import (
    SleepStore,
    evaluate_dual_gate,
    exact_mcnemar_pvalue,
    sequential_alpha,
    sleep_assist_episode,
)


class DualGateMathTest(unittest.TestCase):
    def test_exact_mcnemar_and_alpha_spending(self):
        self.assertEqual(exact_mcnemar_pvalue(0, 0), 1.0)
        self.assertEqual(exact_mcnemar_pvalue(0, 5), 1.0)
        self.assertAlmostEqual(exact_mcnemar_pvalue(6, 0), 1 / 64, places=6)
        self.assertAlmostEqual(exact_mcnemar_pvalue(1, 0), 0.5, places=6)
        a1 = sequential_alpha(1, 0.05)
        a2 = sequential_alpha(2, 0.05)
        self.assertGreater(a1, a2)
        self.assertLess(sum(sequential_alpha(t, 0.05) for t in range(1, 200)), 0.05)

    def test_dual_gate_strict_approval_and_rejections(self):
        # 6 improvements, 0 regressions -> p = 0.015625 < alpha_1 = 0.0304 -> strict approved
        ok = evaluate_dual_gate(
            gold_old_scores=[1, 1, 0, 1],
            gold_new_scores=[1, 1, 1, 1],
            prose_anchor_score=0.95,
            prose_new_score=0.94,
            recent_old_scores=[0, 0, 0, 0, 0, 0],
            recent_new_scores=[1, 1, 1, 1, 1, 1],
            cycle_idx=1,
            alpha_fwer=0.05,
        )
        self.assertTrue(ok["approved"])
        self.assertTrue(ok["gate_a_ok"])
        self.assertTrue(ok["gate_b_strict_ok"])

        # Gate A branch regression -> rejected even if Gate B is strong
        bad_gold = evaluate_dual_gate(
            gold_old_scores=[1, 1, 1, 1],
            gold_new_scores=[1, 1, 0, 1],
            prose_anchor_score=0.95,
            prose_new_score=0.95,
            recent_old_scores=[0, 0, 0, 0, 0, 0],
            recent_new_scores=[1, 1, 1, 1, 1, 1],
            cycle_idx=1,
        )
        self.assertFalse(bad_gold["approved"])
        self.assertFalse(bad_gold["gate_a_branch_ok"])

        # Gate A prose regression beyond epsilon -> rejected
        bad_prose = evaluate_dual_gate(
            gold_old_scores=[1, 1],
            gold_new_scores=[1, 1],
            prose_anchor_score=0.95,
            prose_new_score=0.80,
            recent_old_scores=[0, 0, 0, 0, 0, 0],
            recent_new_scores=[1, 1, 1, 1, 1, 1],
            cycle_idx=1,
        )
        self.assertFalse(bad_prose["approved"])
        self.assertFalse(bad_prose["gate_a_prose_ok"])

        # Small sample (n01=2, n10=0): rejected in strict mode, approved when allow_small_sample=True
        strict_small = evaluate_dual_gate(
            gold_old_scores=[1, 1],
            gold_new_scores=[1, 1],
            prose_anchor_score=1.0,
            prose_new_score=1.0,
            recent_old_scores=[0, 0],
            recent_new_scores=[1, 1],
            allow_small_sample=False,
        )
        self.assertFalse(strict_small["approved"])
        demo_small = evaluate_dual_gate(
            gold_old_scores=[1, 1],
            gold_new_scores=[1, 1],
            prose_anchor_score=1.0,
            prose_new_score=1.0,
            recent_old_scores=[0, 0],
            recent_new_scores=[1, 1],
            allow_small_sample=True,
        )
        self.assertTrue(demo_small["approved"])


class ExperienceStorePersistenceTest(unittest.TestCase):
    def test_user_prompt_summary_and_jsonl_reload(self):
        with tempfile.TemporaryDirectory() as td:
            jpath = Path(td) / "episodes.jsonl"
            st = ExperienceStore(maxlen=50, jsonl_path=jpath)
            st.record(
                "ep_a1",
                messages=[{"role": "user", "content": "Hola como andas"}],
                output_text="Todo bien",
                epistemic={"episode_id": "ep_a1", "regime": "A", "routed_pack": "prose", "s_epist": 0.05},
                routed_packs=[],
            )
            st.record(
                "ep_d1",
                messages=[{"role": "user", "content": "Presion valvula ZT-900?"}],
                output_text="No estoy seguro",
                epistemic={"episode_id": "ep_d1", "regime": "D", "routed_pack": "prose", "s_epist": 0.92},
                routed_packs=[],
            )
            st.add_feedback("ep_d1", verdict="hallucination", truth="45 bar", target_pack="boreal_manual")

            recents = st.list_recent(10)
            self.assertEqual(recents[0]["user_prompt"], "Presion valvula ZT-900?")
            sm = st.summary()
            self.assertEqual(sm["total_episodes"], 2)
            self.assertEqual(sm["regimes"]["A"], 1)
            self.assertEqual(sm["regimes"]["D"], 1)
            self.assertEqual(sm["doubts_pending"], 1)

            # Reload from JSONL in fresh store
            st2 = ExperienceStore(maxlen=50, jsonl_path=jpath, load_existing=True)
            self.assertEqual(st2.summary()["total_episodes"], 2)
            ep_d = st2.get("ep_d1")
            self.assertIsNotNone(ep_d)
            self.assertEqual(ep_d["user_prompt"], "Presion valvula ZT-900?")
            self.assertEqual(len(ep_d["feedback"]), 1)
            self.assertEqual(ep_d["feedback"][0]["truth"], "45 bar")


class SleepStoreAndAssistantTest(unittest.TestCase):
    def test_sleep_store_buffer_and_triage(self):
        with tempfile.TemporaryDirectory() as td:
            pdir = Path(td)
            store = SleepStore(pdir)
            # Seed episodes.jsonl directly
            ep_file = store.episodes_path
            ep_file.write_text(
                "\n".join(
                    [
                        json.dumps({
                            "event": "episode", "episode_id": "ep_1", "timestamp": 100,
                            "messages": [{"role": "user", "content": "Bajá la música a 20"}],
                            "output_text": "<tool_call>...", "routed_packs": [{"name": "audio"}],
                            "epistemic": {"regime": "B", "routed_pack": "audio", "rho_max": 0.4, "kappa_max": 0.1, "s_epist": 0.08},
                        }),
                        json.dumps({
                            "event": "episode", "episode_id": "ep_2", "timestamp": 101,
                            "messages": [{"role": "user", "content": "Presión válvula ZT-900"}],
                            "output_text": "Ni idea", "routed_packs": [],
                            "epistemic": {"regime": "D", "routed_pack": "prose", "s_epist": 0.91, "h_payload": 3.4},
                        }),
                    ]
                ) + "\n",
                encoding="utf-8",
            )
            item = store.add_verified_item(
                user_prompt="Presión válvula ZT-900",
                truth="La presión nominal de ZT-900 es 45 bar.",
                target_pack="boreal_manual",
                pack_mode="knowledge",
                recommended_level="L3D",
                episode_id="ep_2",
            )
            # Dedup updates existing item rather than duplicating
            item2 = store.add_verified_item(
                user_prompt="presión válvula zt-900",
                truth="La presión nominal de ZT-900 es 45 bar (Boreal-4).",
                target_pack="boreal_manual",
                pack_mode="knowledge",
                recommended_level="L3D",
                episode_id="ep_2",
            )
            self.assertEqual(item["id"], item2["id"])
            snap = store.snapshot()
            self.assertEqual(snap["regimes"]["B"], 1)
            self.assertEqual(snap["regimes"]["D"], 1)
            self.assertEqual(snap["doubts_count"], 1)
            self.assertEqual(snap["l1_candidates_count"], 1)
            self.assertEqual(snap["pending_buffer_count"], 1)
            store.mark_consolidated([item["id"]], "sleep_l3d_001")
            self.assertEqual(store.snapshot()["pending_buffer_count"], 0)
            self.assertTrue(store.remove_buffer_item(item["id"]))
            self.assertEqual(len(store.load_buffer()), 0)

    def test_sleep_assist_heuristic_and_stub_llm(self):
        tree_spec = {
            "branches": {
                "audio": {"mode": "tool", "description": "Control de volumen y mute de audio", "tools": ["audio_mute"]},
                "helion_manual": {"mode": "knowledge", "description": "Manual de fallas HX del Helion-X9", "tools": []},
            }
        }
        tools_schema = [{"type": "function", "function": {"name": "audio_mute", "description": "Silencia canal", "parameters": {"type": "object", "properties": {"channel": {"type": "string"}}}}}]

        # Heuristic Prose Sink (D)
        h_d = sleep_assist_episode(
            user_prompt="¿Cuál es la presión de ZT-900?",
            output_text="Tal vez 10 bar",
            epistemic={"regime": "D", "routed_to_prose": True, "s_epist_prose": 0.89, "s_epist_dom": 0.12, "h_payload": 3.5},
            tree_spec=tree_spec,
            tools_schema=tools_schema,
        )
        self.assertEqual(h_d["source"], "heuristic")
        self.assertEqual(h_d["recommended_level"], "L3D")

        # Heuristic Ambiguous (C)
        h_c = sleep_assist_episode(
            user_prompt="Silenciá alertas del sistema",
            output_text="Ok",
            epistemic={"regime": "C", "routed_pack": "audio", "delta_g": 0.03, "kappa_max": 1.1},
            tree_spec=tree_spec,
            tools_schema=tools_schema,
        )
        self.assertEqual(h_c["recommended_level"], "L3C")

        # Stub OpenAI-compatible LLM
        class StubLLM(BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass

            def do_POST(self):
                n = int(self.headers.get("Content-Length", "0"))
                _ = self.rfile.read(n)
                reply = {
                    "diagnosis": "Frontera entre audio y devops; reforzar audio_mute.",
                    "recommended_level": "L2",
                    "recommended_branch": "audio",
                    "recommended_mode": "tool",
                    "suggested_truth": "<tool_call>\n<function=audio_mute>\n<parameter=channel>alerts</parameter>\n</function>\n</tool_call>",
                    "suggested_variants": [
                        {"user_prompt": "Callá las alertas de audio", "truth": "<tool_call>\n<function=audio_mute>\n<parameter=channel>alerts</parameter>\n</function>\n</tool_call>", "target_pack": "audio", "pack_mode": "tool"},
                        {"user_prompt": "Muteá el canal de avisos", "truth": "<tool_call>\n<function=audio_mute>\n<parameter=channel>alerts</parameter>\n</function>\n</tool_call>", "target_pack": "audio", "pack_mode": "tool"},
                    ],
                }
                body = json.dumps({"choices": [{"message": {"content": json.dumps(reply)}}]}).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

        srv = ThreadingHTTPServer(("127.0.0.1", 0), StubLLM)
        threading.Thread(target=srv.serve_forever, daemon=True).start()
        try:
            res = sleep_assist_episode(
                user_prompt="Silenciá alertas",
                output_text="No sé",
                epistemic={"regime": "C", "routed_pack": "audio"},
                tree_spec=tree_spec,
                tools_schema=tools_schema,
                api_base=f"http://127.0.0.1:{srv.server_port}/v1",
                model="stub-qwen",
            )
        finally:
            srv.shutdown()
            srv.server_close()
        self.assertEqual(res["source"], "llm")
        self.assertEqual(res["recommended_level"], "L2")
        self.assertEqual(len(res["suggested_variants"]), 2)


class ServerAndStudioSleepEndpointsTest(unittest.TestCase):
    def _req(self, port: int, method: str, path: str, body: dict | None = None, headers: dict | None = None) -> tuple[int, dict]:
        import urllib.request

        h = dict(headers or {})
        data = None
        if body is not None:
            data = json.dumps(body).encode("utf-8")
            h["Content-Type"] = "application/json"
        req = urllib.request.Request(f"http://127.0.0.1:{port}{path}", data=data, headers=h, method=method)
        with urllib.request.urlopen(req, timeout=10) as r:
            return r.status, json.loads(r.read().decode("utf-8"))

    def test_codi_server_hotswap_reload_and_summary(self):
        with tempfile.TemporaryDirectory() as td:
            tp_dir = Path(td) / "toolpacks"
            tp_dir.mkdir()
            tp_file = tp_dir / "audio.toolpack"
            tp_file.write_text(json.dumps({"branch_name": "audio", "pack_mode": "tool", "tools": ["audio_mute"]}), encoding="utf-8")

            rt = CodiRuntime(mock=True)
            metrics = PrometheusMetrics()
            sched = ContinuousBatchScheduler(rt, metrics)
            sched.start()
            httpd = CodiHTTPServer(("127.0.0.1", 0), rt, sched, metrics, api_key=None)
            httpd.toolpacks_dir = tp_dir
            t = threading.Thread(target=httpd.serve_forever, daemon=True)
            t.start()
            port = httpd.server_address[1]
            try:
                # Chat generates an episode
                st, chat = self._req(port, "POST", "/v1/chat/completions", {"messages": [{"role": "user", "content": "hola"}], "max_tokens": 16})
                self.assertEqual(st, 200)
                self.assertIn("epistemic_telemetry", chat)

                # Summary & episodes include user_prompt
                st, sm = self._req(port, "GET", "/v1/epistemic/summary")
                self.assertEqual(st, 200)
                self.assertGreaterEqual(sm["summary"]["total_episodes"], 1)

                st, eps = self._req(port, "GET", "/v1/epistemic/episodes?limit=5")
                self.assertEqual(st, 200)
                self.assertEqual(eps["episodes"][0]["user_prompt"], "hola")

                # Hot-swap toolpack
                st, hs = self._req(port, "POST", "/v1/toolpacks/hotswap", {"branch_name": "audio", "path": str(tp_file)})
                self.assertEqual(st, 200)
                self.assertEqual(hs["status"], "swapped")

                # Hot-reload router (no-op when no files configured, still 200 OK)
                st, rl = self._req(port, "POST", "/v1/router/reload", {})
                self.assertEqual(st, 200)
                self.assertEqual(rl["status"], "reloaded")
            finally:
                httpd.shutdown()
                httpd.server_close()
                sched.stop()
                rt.close()

    def test_studio_sleep_endpoints_and_mcp_routing(self):
        with tempfile.TemporaryDirectory() as td:
            app = StudioApp(Path(td), python_exe=sys.executable)
            srv = ThreadingHTTPServer(("127.0.0.1", 0), make_handler(app))
            t = threading.Thread(target=srv.serve_forever, daemon=True)
            t.start()
            port = srv.server_address[1]
            try:
                st, s0 = self._req(port, "GET", "/api/sleep/state")
                self.assertEqual(st, 200)
                self.assertEqual(s0["pending_buffer_count"], 0)

                st, cur = self._req(port, "POST", "/api/sleep/curate", {
                    "user_prompt": "Presión de ZT-900",
                    "truth": "45 bar",
                    "target_pack": "boreal",
                    "pack_mode": "knowledge",
                    "recommended_level": "L3D",
                })
                self.assertEqual(st, 200)
                self.assertEqual(cur["saved_count"], 1)
                bid = cur["items"][0]["id"]

                st, ast = self._req(port, "POST", "/api/sleep/assist", {
                    "user_prompt": "Presión de ZT-900",
                    "output_text": "No sé",
                    "epistemic": {"regime": "D", "routed_to_prose": True, "s_epist_prose": 0.9, "h_payload": 3.2},
                })
                self.assertEqual(st, 200)
                self.assertEqual(ast["recommended_level"], "L3D")

                st, dl = self._req(port, "POST", "/api/sleep/buffer/delete", {"id": bid})
                self.assertEqual(st, 200)
                self.assertTrue(dl["ok"])

                # MCP tool routing
                with mock.patch.object(mcp_server, "STUDIO_URL", f"http://127.0.0.1:{port}"):
                    mcp_state = mcp_server._call_tool("studio_sleep_state", {})
                    self.assertIn("regimes", mcp_state)
            finally:
                srv.shutdown()
                srv.server_close()


if __name__ == "__main__":
    unittest.main(verbosity=2)
