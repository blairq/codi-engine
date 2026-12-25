#!/usr/bin/env python3
"""CPU-only verification suite for Round-4 upgrades (0 GPU execution required).

Covers:
  1. Native CPU Session Prefix Snapshot Cache (save/restore/drop/clear) bit-exact logit parity
  2. Native CPU hibernate/wake round-trip parity
  3. Scheduler auto-hibernation (idle_hibernate_sec) + transparent wake on request
  4. Scheduler Session Prefix Cache (exact & shared Estado: prefix hit)
  5. Schema interventions telemetry -> ExperienceStore -> SleepConsolidator auto-flagging
  6. Live HTTP endpoints: POST /v1/engine/hibernate, /v1/engine/wake, /v1/epistemic/calibrate-pack
  7. ToolSpecTrie clarification templates & GenerationResult.metrics_dict() telemetry fields
"""
from __future__ import annotations

import json
import os
import socket
import sys
import tempfile
import threading
import time
import unittest
import urllib.error
import urllib.request
from pathlib import Path

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

ROOT = Path(__file__).resolve().parents[1]
for _p in (str(ROOT / "python"), str(ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import numpy as np  # noqa: E402

from codi_runtime import (  # noqa: E402
    CodiRuntime,
    ContinuousBatchScheduler,
    EpistemicCalibration,
    EpistemicDetector,
    ExperienceStore,
    GenerationResult,
    PrometheusMetrics,
    ToolSpecTrie,
)


def _find_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def _http_json(
    url: str,
    *,
    method: str = "GET",
    body: dict | None = None,
    headers: dict[str, str] | None = None,
) -> tuple[int, dict]:
    data = json.dumps(body).encode("utf-8") if body is not None else None
    hdrs = dict(headers or {})
    if data is not None:
        hdrs.setdefault("Content-Type", "application/json")
    req = urllib.request.Request(url, data=data, headers=hdrs, method=method)
    try:
        with urllib.request.urlopen(req, timeout=15) as resp:
            return int(resp.status), json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        raw = exc.read().decode("utf-8", errors="replace")
        try:
            return int(exc.code), json.loads(raw)
        except Exception:
            return int(exc.code), {"raw": raw}


def _build_mini_cpu_bacodi(tmp_dir: Path) -> Path:
    """Create a tiny valid w4_lm8_g32 .bacodi model on CPU for native CPU runtime tests."""
    import torch

    if str(ROOT / "tests") not in sys.path:
        sys.path.insert(0, str(ROOT / "tests"))
    from codi_dev.exporter import export_model_to_bacodi
    from test_hadamard_codi_oracle import MiniQwen35

    torch.manual_seed(1234)
    model = MiniQwen35().eval()
    out_path = tmp_dir / "mini_cpu_r4.bacodi"
    export_model_to_bacodi(
        model,
        out_path=out_path,
        profile="w4_lm8_g32",
        codi_k=2,
        rotate_hadamard=True,
        had_down_block=128,
        had_o_block=64,
        had_out_block=32,
    )
    # Minimal valid HuggingFace tokenizers.Tokenizer JSON so CodiRuntime needs zero external files
    tok_dir = tmp_dir / "tok"
    tok_dir.mkdir(exist_ok=True)
    vocab = {f"t{i}": i for i in range(256)}
    vocab["<|im_end|>"] = 255
    (tok_dir / "tokenizer.json").write_text(
        json.dumps(
            {
                "version": "1.0",
                "model": {"type": "WordLevel", "vocab": vocab, "unk_token": "t0"},
                "pre_tokenizer": {"type": "Whitespace"},
            }
        ),
        encoding="utf-8",
    )
    return out_path, tok_dir


class TestRound4Upgrades(unittest.TestCase):
    def test_01_native_cpu_session_snapshot_bit_exact(self) -> None:
        cpu_lib = ROOT / "build-cpu" / "libcodi_cpu.so"
        if not cpu_lib.is_file():
            self.skipTest("build-cpu/libcodi_cpu.so not built")
        with tempfile.TemporaryDirectory() as td:
            bacodi, tok_dir = _build_mini_cpu_bacodi(Path(td))
            with CodiRuntime(
                model_path=bacodi,
                tokenizer=tok_dir,
                backend="cpu",
                lib_path=cpu_lib,
                max_slots=2,
                max_context=512,
                threads=4,
                enable_trie=False,
            ) as rt:
                prefix_ids = [10, 20, 30, 40, 50, 60, 70, 80]
                suffix_ids = [90, 100, 110]

                # Reference: full prefill on slot 0 -> CODI -> logits
                rt.reset_slot(0, restore_prefix=False)
                rt.prefill_slot(0, prefix_ids + suffix_ids)
                tok_ref = rt.run_codi_batch([0], num_steps=2)[0]
                logits_ref = rt.copy_last_logits()

                # Save snapshot after prefix_ids on slot 0
                rt.reset_slot(0, restore_prefix=False)
                rt.prefill_slot(0, prefix_ids)
                state_id = rt.save_slot_state(0)
                self.assertIsNotNone(state_id)
                assert state_id is not None and state_id > 0

                # Clobber slot 0 with unrelated tokens
                rt.reset_slot(0, restore_prefix=False)
                rt.prefill_slot(0, [1, 2, 3, 4])

                # Restore snapshot into slot 1 (cross-slot!) + prefill suffix_ids -> CODI -> logits
                self.assertTrue(rt.restore_slot_state(1, state_id))
                rt.prefill_slot(1, suffix_ids)
                tok_snap = rt.run_codi_batch([1], num_steps=2)[0]
                logits_snap = rt.copy_last_logits()

                self.assertEqual(tok_ref, tok_snap)
                max_diff = float(np.max(np.abs(logits_ref - logits_snap)))
                self.assertEqual(max_diff, 0.0, f"Snapshot restore logits differed by {max_diff}")

                # Drop & verify restoring dropped state fails cleanly
                self.assertTrue(rt.drop_slot_state(state_id))
                self.assertFalse(rt.restore_slot_state(1, state_id))
                rt.clear_slot_states()

    def test_02_native_cpu_hibernate_wake_parity(self) -> None:
        cpu_lib = ROOT / "build-cpu" / "libcodi_cpu.so"
        if not cpu_lib.is_file():
            self.skipTest("build-cpu/libcodi_cpu.so not built")
        with tempfile.TemporaryDirectory() as td:
            bacodi, tok_dir = _build_mini_cpu_bacodi(Path(td))
            with CodiRuntime(
                model_path=bacodi,
                tokenizer=tok_dir,
                backend="cpu",
                lib_path=cpu_lib,
                max_slots=2,
                max_context=512,
                threads=4,
                enable_trie=False,
            ) as rt:
                ids = [11, 22, 33, 44, 55]
                rt.reset_slot(0, restore_prefix=False)
                rt.prefill_slot(0, ids)
                tok_before = rt.run_codi_batch([0], num_steps=2)[0]
                logits_before = rt.copy_last_logits()

                self.assertFalse(rt.is_hibernated())
                self.assertTrue(rt.hibernate())
                self.assertTrue(rt.is_hibernated())
                self.assertTrue(rt.wake())
                self.assertFalse(rt.is_hibernated())
                self.assertEqual(rt.max_slots, 2)

                rt.reset_slot(0, restore_prefix=False)
                rt.prefill_slot(0, ids)
                tok_after = rt.run_codi_batch([0], num_steps=2)[0]
                logits_after = rt.copy_last_logits()

                self.assertEqual(tok_before, tok_after)
                self.assertEqual(float(np.max(np.abs(logits_before - logits_after))), 0.0)

    def test_03_scheduler_auto_hibernate_and_transparent_wake(self) -> None:
        with CodiRuntime(mock=True, max_slots=2) as rt:
            sched = ContinuousBatchScheduler(
                rt,
                PrometheusMetrics(),
                idle_hibernate_sec=0.18,
                enable_session_cache=True,
            )
            sched.start()
            try:
                deadline = time.monotonic() + 2.0
                while time.monotonic() < deadline and not rt.is_hibernated():
                    time.sleep(0.05)
                self.assertTrue(rt.is_hibernated(), "Scheduler did not auto-hibernate when idle")
                pwr = sched.power_status()
                self.assertGreaterEqual(pwr["hibernate_count"], 1)
                self.assertEqual(pwr["last_hibernate_reason"], "idle_timeout")

                # Submit request while hibernated -> must transparently wake and complete
                res = sched.generate(prompt="Hola mundo", max_tokens=16)
                self.assertFalse(rt.is_hibernated())
                self.assertTrue(len(res.text) > 0)
                self.assertGreaterEqual(sched.power_status()["last_wake_ms"], 0.0)

                # Manual hibernate / wake
                st_h = sched.hibernate_now(reason="manual_test")
                self.assertFalse(st_h["busy"])
                self.assertTrue(st_h["hibernated"])
                st_w = sched.wake_now()
                self.assertFalse(st_w["hibernated"])
            finally:
                sched.stop()

    def test_04_scheduler_session_prefix_cache(self) -> None:
        with CodiRuntime(mock=True, max_slots=2) as rt:
            sched = ContinuousBatchScheduler(
                rt,
                PrometheusMetrics(),
                enable_session_cache=True,
                session_cache_min_tokens=4,
            )
            sched.start()
            try:
                shared_state = 'Estado: {"items": ["alpha", "beta", "gamma", "delta"], "mode": "live"}\n'
                r1 = sched.generate(prompt=shared_state + "Consultá el primer ítem", max_tokens=16)
                self.assertFalse(r1.prefix_cache_hit)

                # Exact repeat hits cache
                r2 = sched.generate(prompt=shared_state + "Consultá el primer ítem", max_tokens=16)
                self.assertTrue(r2.prefix_cache_hit)
                self.assertGreaterEqual(r2.prefix_cached_tokens, 4)

                # Different user intent sharing the exact same Estado: JSON prefix also hits cache!
                r3 = sched.generate(prompt=shared_state + "Cambiá el segundo ítem", max_tokens=16)
                self.assertTrue(r3.prefix_cache_hit)
                self.assertGreaterEqual(r3.prefix_cached_tokens, 4)

                stats = sched.session_cache_stats()
                self.assertTrue(stats["enabled"])
                self.assertGreaterEqual(stats["hits"], 2)
                self.assertGreater(stats["saved_tokens"], 0)
            finally:
                sched.stop()

    def test_05_schema_interventions_and_sleep_auto_flag(self) -> None:
        from tools.train.sleep_consolidator import (
            SleepStore,
            _passes_deterministic_live_admission,
        )

        with tempfile.TemporaryDirectory() as td:
            proj = Path(td)
            jpath = proj / "sleep" / "episodes.jsonl"
            store = ExperienceStore(maxlen=100, jsonl_path=jpath, load_existing=False)
            store.record(
                "ep_si_01",
                messages=[{"role": "user", "content": "Ejecutá la acción principal"}],
                output_text="<tool_call>\n<function=run_action>\n<parameter=target>main</parameter>\n</function>\n</tool_call>",
                epistemic={"episode_id": "ep_si_01", "regime": "B", "routed_pack": "ops", "rho_max": 0.1, "kappa_max": 0.1},
                routed_packs=[{"name": "ops", "weight": 1.0}],
                schema_interventions=2,
                schema_intervention_log=[{"step": 5, "orig_tok": 10, "fixed_tok": 11, "orig_text": "bad", "fixed_text": "target"}],
            )
            summ = store.summary()
            self.assertEqual(summ["schema_interventions_total"], 2)
            self.assertEqual(summ["episodes_with_schema_interventions"], 1)
            self.assertEqual(summ["doubts_pending"], 1)

            # Reload from JSONL
            store2 = ExperienceStore(maxlen=100, jsonl_path=jpath, load_existing=True)
            rec = store2.get("ep_si_01")
            self.assertIsNotNone(rec)
            assert rec is not None
            self.assertEqual(rec["schema_interventions"], 2)

            # SleepStore must auto-flag into doubts and reject from Level-0 unlabeled admission
            sc = SleepStore(proj)
            snap = sc.snapshot()
            self.assertEqual(snap["doubts_count"], 1)
            self.assertEqual(snap["doubts"][0]["auto_flagged_reason"], "schema_intervention")
            self.assertFalse(_passes_deterministic_live_admission(rec, {"run_action"}))

    def test_06_live_http_power_and_epistemic_calibrate_pack(self) -> None:
        from examples.codi_server.server import CodiHTTPServer

        port = _find_free_port()
        api_key = "test-r4-key"
        base_url = f"http://127.0.0.1:{port}"
        auth_hdr = {"Authorization": f"Bearer {api_key}"}

        with CodiRuntime(mock=True, max_slots=2) as rt:
            metrics = PrometheusMetrics()
            sched = ContinuousBatchScheduler(rt, metrics, enable_session_cache=True)
            sched.start()
            httpd = CodiHTTPServer(("127.0.0.1", port), rt, sched, metrics, api_key)
            th = threading.Thread(target=httpd.serve_forever, daemon=True)
            th.start()
            try:
                code, health = _http_json(f"{base_url}/health")
                self.assertEqual(code, 200)
                self.assertIn("hibernated", health)
                self.assertIn("session_cache", health)
                self.assertFalse(health["hibernated"])

                # Auth required on /v1/engine/hibernate
                code_unauth, _ = _http_json(f"{base_url}/v1/engine/hibernate", method="POST", body={})
                self.assertEqual(code_unauth, 401)

                # Hibernate via API
                code_h, body_h = _http_json(f"{base_url}/v1/engine/hibernate", method="POST", body={}, headers=auth_hdr)
                self.assertEqual(code_h, 200)
                self.assertTrue(body_h["hibernated"])

                # Wake via API
                code_w, body_w = _http_json(f"{base_url}/v1/engine/wake", method="POST", body={}, headers=auth_hdr)
                self.assertEqual(code_w, 200)
                self.assertFalse(body_w["hibernated"])

                # Live pack calibration endpoint
                code_c1, body_c1 = _http_json(
                    f"{base_url}/v1/epistemic/calibrate-pack",
                    method="POST",
                    body={
                        "branch": "branch_alpha",
                        "prompts": ["consulta uno", "consulta dos", "consulta tres"],
                    },
                    headers=auth_hdr,
                )
                self.assertEqual(code_c1, 200, f"calibrate-pack failed: {body_c1}")
                self.assertEqual(body_c1["calibration"]["branch"], "branch_alpha")
                self.assertEqual(body_c1["calibration"]["num_samples"], 3)
                self.assertIsNotNone(rt.get_epistemic_detector())

                # Incremental second branch expands subspace & classes
                c1_classes = int(body_c1["calibration"]["num_classes"])
                code_c2, body_c2 = _http_json(
                    f"{base_url}/v1/epistemic/calibrate-pack",
                    method="POST",
                    body={
                        "branch": "branch_beta",
                        "prompts": ["otra consulta uno", "otra consulta dos"],
                    },
                    headers=auth_hdr,
                )
                self.assertEqual(code_c2, 200, f"calibrate-pack #2 failed: {body_c2}")
                self.assertEqual(body_c2["calibration"]["num_classes"], c1_classes + 1)
                self.assertGreaterEqual(body_c2["calibration"]["subspace_rank"], 2)
                self.assertIn("branch_alpha", body_c2["calibration"]["classes"])
                self.assertIn("branch_beta", body_c2["calibration"]["classes"])
            finally:
                httpd.shutdown()
                httpd.server_close()
                sched.stop()

    def test_07_trie_clarification_templates_and_metrics_dict(self) -> None:
        class _BpeTok:
            def __init__(self) -> None:
                self._pieces = [
                    "<tool_call>", "\n", "<function=", "ask_clarification", "run_task",
                    ">", "<parameter=", "missing", "question", "target",
                    "</parameter>", "¿Qué objetivo?", "</function>", "</tool_call>",
                    "<|im_end|>",
                ]
                self._p2i = {p: i + 1 for i, p in enumerate(self._pieces)}
                self._i2p = {i + 1: p for i, p in enumerate(self._pieces)}

            def convert_tokens_to_ids(self, tok: str) -> int:
                return self._p2i.get(tok, -1)

            def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
                out: list[int] = []
                i = 0
                while i < len(text):
                    matched = False
                    for p in sorted(self._pieces, key=len, reverse=True):
                        if text.startswith(p, i):
                            out.append(self._p2i[p])
                            i += len(p)
                            matched = True
                            break
                    if not matched:
                        i += 1
                return out

            def decode(self, ids: list[int], skip_special_tokens: bool = False) -> str:
                return "".join(self._i2p.get(int(i), "") for i in ids)

        tok = _BpeTok()
        im_end = tok.convert_tokens_to_ids("<|im_end|>")
        spec = {
            "tools": [
                {"name": "ask_clarification", "parameters": ["missing", "question"]},
                {"name": "run_task", "parameters": ["target"]},
            ],
            "clarification_templates": [
                "<tool_call>\n<function=ask_clarification>\n<parameter=missing>target</parameter>\n<parameter=question>¿Qué objetivo?</parameter>\n</function>\n</tool_call>",
            ],
        }
        trie = ToolSpecTrie.from_json_spec(tok, spec, eos_id=im_end)
        hist = tok.encode(
            "<tool_call>\n<function=ask_clarification>\n<parameter=missing>target</parameter>",
            add_special_tokens=False,
        )
        draft = trie.propose(hist, max_draft=8)
        draft_txt = tok.decode(draft)
        self.assertIn("<parameter=question>¿Qué objetivo?</parameter>", draft_txt)

        res = GenerationResult(
            request_id="req-1",
            text="ok",
            token_ids=[1, 2],
            prompt_tokens=10,
            completion_tokens=2,
            finish_reason="stop",
            ttft_ms=10.0,
            total_ms=20.0,
            decode_tps=200.0,
            batch_mode="single_trie",
            slot_id=0,
            used_trie=True,
            trie_tokens_accepted=5,
            prefix_cache_hit=True,
            prefix_cached_tokens=32,
            schema_interventions=1,
            schema_intervention_log=[{"step": 1, "orig_tok": 2, "fixed_tok": 3}],
        )
        md = res.metrics_dict()
        self.assertTrue(md["used_trie"])
        self.assertEqual(md["trie_tokens_accepted"], 5)
        self.assertTrue(md["prefix_cache_hit"])
        self.assertEqual(md["prefix_cached_tokens"], 32)
        self.assertEqual(md["schema_interventions"], 1)
        self.assertEqual(len(md["schema_intervention_log"]), 1)


if __name__ == "__main__":
    unittest.main()
