#!/usr/bin/env python3
"""Unit and HTTP tests for non-tool Knowledge Cartridges (pack_mode == "knowledge")
and hot-unplug behavior across dataset, corpus splitting, ToolSpecTrie, codi_server,
and codi_studio.

Self-contained, domain-agnostic, zero GPU weights required.
"""
from __future__ import annotations

import json
import os
import re
import sys
import tempfile
import threading
import unittest
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
SERVER_DIR = ROOT / "examples" / "codi_server"
STUDIO_HTML = ROOT / "examples" / "codi_studio" / "static" / "index.html"

for _p in (str(ROOT), str(ROOT / "python"), str(SERVER_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from codi_runtime import CodiRuntime, ContinuousBatchScheduler, PrometheusMetrics  # noqa: E402
from codi_runtime.engine import ToolSpecTrie  # noqa: E402
from tools.train.corpus_tools import load_tree_spec, split_corpus_for_tree  # noqa: E402
from tools.train.dataset import normalize_kind, parse_row  # noqa: E402
import server as codi_server_mod  # noqa: E402

API_KEY = "knowledge-test-key"


class _DummyTokenizer:
    """Minimal tokenizer stub for ToolSpecTrie.from_json_spec."""

    def convert_tokens_to_ids(self, token: str) -> int:
        return 999 if token == "<|im_end|>" else -1

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        return [ord(ch) for ch in text]


def _http_req(
    url: str,
    *,
    method: str = "GET",
    headers: dict[str, str] | None = None,
    body: dict[str, Any] | None = None,
    timeout: float = 15.0,
) -> tuple[int, dict[str, str], bytes]:
    hdrs = dict(headers or {})
    data = None
    if body is not None:
        data = json.dumps(body).encode("utf-8")
        hdrs.setdefault("Content-Type", "application/json")
    req = urllib.request.Request(url, data=data, headers=hdrs, method=method)
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return resp.status, dict(resp.headers.items()), resp.read()
    except urllib.error.HTTPError as exc:
        return exc.code, dict(exc.headers.items()), exc.read()


class TestKnowledgeDataset(unittest.TestCase):
    def test_normalize_kind_preserves_knowledge(self) -> None:
        self.assertEqual(normalize_kind("knowledge", "Plain technical answer"), "knowledge")
        self.assertEqual(normalize_kind("KNOWLEDGE", "Procedure step 1: check gauge."), "knowledge")

    def test_parse_row_preserves_knowledge_kind(self) -> None:
        row = {
            "kind": "knowledge",
            "branch": "alpha_manual",
            "messages": [
                {"role": "user", "content": "What is the operating pressure for Alpha Valve 3?"},
                {"role": "assistant", "content": "Alpha Valve 3 operates between 4.2 and 5.0 bar."},
            ],
        }
        ex = parse_row(row, bake_tools=True)
        self.assertEqual(ex.kind, "knowledge")
        self.assertIn("4.2 and 5.0 bar", ex.completion)
        self.assertNotIn("<tool_call>", ex.completion)


class TestKnowledgeCorpusSplit(unittest.TestCase):
    def test_load_tree_spec_and_split_zero_leakage(self) -> None:
        with tempfile.TemporaryDirectory(prefix="codi_know_split_") as tmp:
            tmp_dir = Path(tmp)
            spec = {
                "branches": {
                    "ops": {
                        "parent": "",
                        "mode": "tool",
                        "description": "Operational commands",
                        "tools": ["run_check", "reset_node"],
                    },
                    "alpha_manual": {
                        "parent": "",
                        "mode": "knowledge",
                        "description": "Alpha technical specification manual",
                        "tools": [],
                    },
                }
            }
            spec_path = tmp_dir / "tree_spec.json"
            spec_path.write_text(json.dumps(spec, indent=2), encoding="utf-8")

            branches_meta, tool_to_branch = load_tree_spec(spec_path)
            self.assertIn("alpha_manual", branches_meta)
            self.assertEqual(branches_meta["alpha_manual"].get("mode"), "knowledge")
            self.assertEqual(tool_to_branch.get("run_check"), "ops")

            train_rows = [
                # Tool branch examples
                {
                    "kind": "tool",
                    "branch": "ops",
                    "messages": [
                        {"role": "user", "content": "Run diagnostics check on node A"},
                        {
                            "role": "assistant",
                            "content": "<tool_call>\n<function=run_check>\n<parameter=node>A</parameter>\n</function>\n</tool_call>",
                        },
                    ],
                },
                {
                    "kind": "tool",
                    "branch": "ops",
                    "messages": [
                        {"role": "user", "content": "Reset worker node B immediately"},
                        {
                            "role": "assistant",
                            "content": "<tool_call>\n<function=reset_node>\n<parameter=node>B</parameter>\n</function>\n</tool_call>",
                        },
                    ],
                },
                # Knowledge branch examples (no <tool_call>)
                {
                    "kind": "knowledge",
                    "branch": "alpha_manual",
                    "messages": [
                        {"role": "user", "content": "What is the torque spec for the Alpha coupler?"},
                        {"role": "assistant", "content": "Tighten the Alpha coupler to 38 Nm in a cross pattern."},
                    ],
                },
                {
                    "kind": "knowledge",
                    "branch": "alpha_manual",
                    "messages": [
                        {"role": "user", "content": "How often should Alpha filter cartridges be replaced?"},
                        {"role": "assistant", "content": "Replace Alpha filter cartridges every 500 operating hours."},
                    ],
                },
                # General prose negative examples
                {
                    "kind": "prose",
                    "messages": [
                        {"role": "user", "content": "Hello, how are you today?"},
                        {"role": "assistant", "content": "Hello! I am ready to help."},
                    ],
                },
                {
                    "kind": "prose",
                    "messages": [
                        {"role": "user", "content": "Explain what a prime number is."},
                        {"role": "assistant", "content": "A prime number is an integer greater than 1 with only two divisors."},
                    ],
                },
            ]

            eval_rows = [
                {
                    "kind": "tool",
                    "branch": "ops",
                    "messages": [
                        {"role": "user", "content": "Run diagnostics check on node Z"},
                        {
                            "role": "assistant",
                            "content": "<tool_call>\n<function=run_check>\n<parameter=node>Z</parameter>\n</function>\n</tool_call>",
                        },
                    ],
                },
                {
                    "kind": "knowledge",
                    "branch": "alpha_manual",
                    "messages": [
                        {"role": "user", "content": "What coolant grade does the Alpha spec require?"},
                        {"role": "assistant", "content": "The Alpha spec requires ISO-VG-32 synthetic coolant."},
                    ],
                },
                {
                    "kind": "prose",
                    "messages": [
                        {"role": "user", "content": "What is the capital of France?"},
                        {"role": "assistant", "content": "The capital of France is Paris."},
                    ],
                },
            ]

            train_path = tmp_dir / "train.jsonl"
            eval_path = tmp_dir / "eval.jsonl"
            split_dir = tmp_dir / "split"
            train_path.write_text("\n".join(json.dumps(r) for r in train_rows) + "\n", encoding="utf-8")
            eval_path.write_text("\n".join(json.dumps(r) for r in eval_rows) + "\n", encoding="utf-8")

            summary = split_corpus_for_tree(
                train_jsonl=train_path,
                eval_jsonl=eval_path,
                tree_spec_json=spec_path,
                output_dir=split_dir,
                prose_neg_max=50,
                router_cal_per_branch=20,
                missing_param_fn="ask_clarification",
                seed=7,
            )

            self.assertEqual(summary.get("eval_leakage_count", 0), 0)

            alpha_file = split_dir / "alpha_manual.jsonl"
            prose_file = split_dir / "prosa_neg.jsonl"
            router_cal_file = split_dir / "router_cal.jsonl"
            self.assertTrue(alpha_file.is_file(), "alpha_manual.jsonl must be generated")
            self.assertTrue(prose_file.is_file(), "prosa_neg.jsonl must be generated")
            self.assertTrue(router_cal_file.is_file(), "router_cal.jsonl must be generated")

            alpha_lines = [json.loads(ln) for ln in alpha_file.read_text(encoding="utf-8").splitlines() if ln.strip()]
            self.assertEqual(len(alpha_lines), 2)
            for row in alpha_lines:
                self.assertEqual(row.get("kind"), "knowledge")

            prose_lines = [json.loads(ln) for ln in prose_file.read_text(encoding="utf-8").splitlines() if ln.strip()]
            self.assertEqual(len(prose_lines), 2)

            cal_lines = [json.loads(ln) for ln in router_cal_file.read_text(encoding="utf-8").splitlines() if ln.strip()]
            cal_branches = {str(r.get("branch") or "") for r in cal_lines}
            self.assertIn("prose", cal_branches)
            self.assertIn("alpha_manual", cal_branches)
            self.assertIn("ops", cal_branches)


class TestKnowledgeTrie(unittest.TestCase):
    def test_knowledge_spec_returns_empty_proposals(self) -> None:
        tok = _DummyTokenizer()
        trie = ToolSpecTrie.from_json_spec(
            tok,
            {"pack_mode": "knowledge", "tools": [], "sequences": []},
            eos_id=999,
        )
        # No <tool_call> patterns should be injected for knowledge packs
        self.assertEqual(trie.propose([ord("<")], max_draft=6, min_conf=0.0), [])
        self.assertEqual(trie.propose(tok.encode("<tool_call>"), max_draft=6, min_conf=0.0), [])
        self.assertEqual(trie.propose([ord("A"), ord("l")], max_draft=6, min_conf=0.0), [])


class TestKnowledgeServerHTTP(unittest.TestCase):
    def test_toolpacks_and_compare_knowledge_pack(self) -> None:
        os.environ["CODI_SERVER_QUIET"] = "1"
        with tempfile.TemporaryDirectory(prefix="codi_know_srv_") as tmp:
            tp_dir = Path(tmp) / "toolpacks"
            tp_dir.mkdir(parents=True, exist_ok=True)

            # 1. Knowledge cartridge with sidecar samples.json
            know_tp = tp_dir / "alpha_manual.toolpack"
            know_tp.write_text(
                json.dumps({"branch_name": "alpha_manual", "parent_branch": "", "pack_mode": "knowledge", "tools": []}),
                encoding="utf-8",
            )
            (tp_dir / "alpha_manual.samples.json").write_text(
                json.dumps(
                    {
                        "pack_mode": "knowledge",
                        "samples": [
                            {"prompt": "What is the torque spec in alpha_manual?", "expected_tool": ""},
                            {"prompt": "Explain the alpha_manual maintenance interval.", "expected_tool": ""},
                        ],
                    },
                    indent=2,
                ),
                encoding="utf-8",
            )

            # 2. Standard tool cartridge
            tool_tp = tp_dir / "beta_ops.toolpack"
            tool_tp.write_text(
                json.dumps({"branch_name": "beta_ops", "parent_branch": "", "tools": ["run_diag"]}),
                encoding="utf-8",
            )

            runtime = CodiRuntime(mock=True, max_slots=4)
            metrics = PrometheusMetrics()
            scheduler = ContinuousBatchScheduler(runtime, metrics)
            scheduler.start()

            httpd = codi_server_mod.CodiHTTPServer(("127.0.0.1", 0), runtime, scheduler, metrics, API_KEY)
            httpd.toolpacks_dir = tp_dir
            httpd.samples_dir = tp_dir
            httpd.scan_toolpacks_dir()

            port = httpd.server_address[1]
            base_url = f"http://127.0.0.1:{port}"
            auth = {"Authorization": f"Bearer {API_KEY}"}
            srv_thread = threading.Thread(target=httpd.serve_forever, daemon=True)
            srv_thread.start()

            try:
                # 1. GET /v1/toolpacks exposes pack_mode for every entry
                code, _, raw = _http_req(f"{base_url}/v1/toolpacks", headers=auth)
                self.assertEqual(code, 200, raw.decode("utf-8", errors="replace"))
                tp_resp = json.loads(raw.decode("utf-8"))
                by_name = {c["name"]: c for c in tp_resp["catalog"]}
                self.assertEqual(by_name["alpha_manual"]["pack_mode"], "knowledge")
                self.assertEqual(by_name["beta_ops"]["pack_mode"], "tool")

                # 2. POST /v1/toolpacks/compare on knowledge cartridge verifies effect even with has_tool_call == False
                code, _, raw = _http_req(
                    f"{base_url}/v1/toolpacks/compare",
                    method="POST",
                    headers=auth,
                    body={
                        "path": str(know_tp),
                        "branch_name": "alpha_manual",
                        "messages": [{"role": "user", "content": "What is the torque spec in alpha_manual?"}],
                        "max_tokens": 64,
                        "filter_state": False,
                    },
                )
                self.assertEqual(code, 200, raw.decode("utf-8", errors="replace"))
                cmp_resp = json.loads(raw.decode("utf-8"))
                self.assertEqual(cmp_resp["pack_mode"], "knowledge")
                self.assertFalse(cmp_resp["on"]["has_tool_call"])
                self.assertFalse(cmp_resp["off"]["has_tool_call"])
                self.assertTrue(cmp_resp["layer_effect_verified"])
            finally:
                httpd.shutdown()
                httpd.server_close()
                scheduler.stop()
                runtime.close()


class TestStudioTooltipCoverage(unittest.TestCase):
    def test_branch_mode_input_and_tooltip_coverage(self) -> None:
        html = STUDIO_HTML.read_text(encoding="utf-8")
        self.assertIn('id="branchModeInput"', html)
        self.assertIn('"branchModeInput":', html)

        # Extract FIELD_HELP keys from JS
        m_fh = re.search(r"const FIELD_HELP\s*=\s*\{([\s\S]*?)\n\};", html)
        self.assertIsNotNone(m_fh, "FIELD_HELP object not found in studio index.html")
        fh_keys = set(re.findall(r'"([^"]+)"\s*:\s*\{', m_fh.group(1)))
        self.assertIn("branchModeInput", fh_keys)

        # Verify every static HTML control (input/select/textarea with id, excluding hidden) has a FIELD_HELP entry
        body_html = html.split("<script", 1)[0]
        control_tags = re.findall(r"<(?:input|select|textarea)\b[^>]*>", body_html, flags=re.IGNORECASE)
        missing: list[str] = []
        for tag in control_tags:
            if re.search(r'type\s*=\s*["\']hidden["\']', tag, flags=re.IGNORECASE):
                continue
            m_id = re.search(r'\bid\s*=\s*["\']([^"\']+)["\']', tag)
            if not m_id:
                continue
            cid = m_id.group(1)
            if cid not in fh_keys:
                missing.append(cid)
        self.assertEqual(missing, [], f"Visible Studio HTML controls missing FIELD_HELP tooltips: {missing}")


if __name__ == "__main__":
    unittest.main()
