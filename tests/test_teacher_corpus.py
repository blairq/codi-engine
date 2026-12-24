#!/usr/bin/env python3
"""Teacher corpus path: label validation, re-asking for the shortfall, and output shape (stub HTTP teacher)."""
from __future__ import annotations

import json
import sys
import tempfile
import threading
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from tools.train import gen_corpus  # noqa: E402
from tools.train.gen_corpus import _validate_teacher_call, generate_corpus  # noqa: E402

LAMP = {
    "name": "lamp_set",
    "description": "Set the brightness of a lamp.",
    "properties": {
        "room": {"type": "string", "enum": ["kitchen", "attic"]},
        "level": {"type": "integer", "minimum": 0, "maximum": 100},
        "label": {"type": "string", "description": "Free name."},
        "day": {"type": "string", "description": "Date in YYYY-MM-DD format."},
        "at": {"type": "string", "description": "Time in HH:MM format."},
    },
    "required": ["room", "level"],
}


class Validation(unittest.TestCase):
    def check(self, text, params, reason=""):
        clean, why = _validate_teacher_call(LAMP, text, params)
        self.assertEqual(why, reason, (text, params))
        return clean

    def test_accepts_natural_requests(self):
        self.check("bajá la cocina a 20", {"room": "kitchen", "level": 20})
        self.check("dejá el altillo a la mitad", {"room": "attic", "level": 50})
        self.check("cocina 20 el 3 de junio de 2026 a las 3 de la tarde",
                   {"room": "kitchen", "level": 20, "day": "2026-06-03", "at": "15:00"})
        self.check("cocina a 20, ponele Revisión", {"room": "kitchen", "level": 20, "label": "revision"})

    def test_drops_empty_optionals_and_orders_params(self):
        clean = self.check("cocina 20", {"level": 20, "label": None, "room": "kitchen"})
        self.assertEqual(list(clean), ["room", "level"])

    def test_rejects_unsupported_labels(self):
        ok = {"room": "kitchen", "level": 20}
        self.check("cocina 20", {**ok, "color": "red"}, "unknown_param")
        self.check("cocina", {"room": "kitchen"}, "missing_required")
        self.check("cocina 20", {**ok, "room": "garage"}, "bad_enum")
        self.check("cocina 200", {**ok, "level": 200}, "out_of_range")
        self.check("cocina bajita", ok, "ungrounded_number")
        self.check("cocina 200", ok, "ungrounded_number")
        self.check("cocina 20", {**ok, "label": "Sync"}, "ungrounded_string")
        self.check("cocina 20 mañana", {**ok, "day": "tomorrow"}, "bad_date")
        self.check("cocina 20 mañana", {**ok, "day": "2026-06-03"}, "ungrounded_date")
        self.check("cocina 20 el 31/2/2026", {**ok, "day": "2026-02-31"}, "bad_date")
        self.check("run lamp_set cocina 20", ok, "leaks_api_name")


class StubTeacher(BaseHTTPRequestHandler):
    calls = 0
    lock = threading.Lock()

    def log_message(self, *_):
        pass

    def do_GET(self):
        self.reply({"data": [{"id": "stub"}]})

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        prompt = body["messages"][1]["content"]
        with StubTeacher.lock:
            StubTeacher.calls += 1
            n = StubTeacher.calls
        assert body["marker"] == 7, "extra body must reach the teacher"
        if n == 1:
            text = "sorry, no JSON"  # must be re-asked, not crash the run
        elif "Messages:" in prompt:  # blind reading: disagrees on one message per batch
            text = json.dumps([self.judge(ln) for ln in prompt.split("Messages:\n")[1].split("\n\n")[0].splitlines()])
        elif '"known"' in prompt:
            text = json.dumps([
                {"user_message": f"subí la luz a {n + i} dale" if '"missing": "room"' in prompt else f"subí la cocina che {n}/{i}", "known": {"level": n + i} if '"missing": "room"' in prompt else {"room": "kitchen", "junk": 1},
                 "missing": "room" if '"missing": "room"' in prompt else "level", "question": "¿Cuál?"}
                for i in range(12)])
        elif '"answer"' in prompt:
            text = json.dumps([{"user_message": f"charla número {n}-{i}", "answer": "Dale."} for i in range(12)])
        else:
            text = json.dumps([
                {"user_message": f"cocina {(n * 12 + i) % 100} ya ({n}-{i})",
                 "parameters": {"room": "kitchen", "level": (n * 12 + i) % 100 if i % 3 else 999}}
                for i in range(12)])
        self.reply({"choices": [{"message": {"content": text}}]})

    @staticmethod
    def judge(line):
        n, msg = line.split(". ", 1)
        msg = json.loads(msg)
        num = [int(w) for w in msg.split() if w.isdigit()]
        if msg.startswith("charla"):
            return {"n": int(n), "action": "none", "natural": True}
        if msg.startswith("subí la cocina"):
            return {"n": int(n), "action": "lamp_set", "parameters": {"room": "kitchen"}, "natural": True}
        params = {"level": num[0]} if msg.startswith("subí") else {"room": "kitchen", "level": num[0]}
        if n == "2" and "room" in params:
            params["room"] = "attic"
        evidence = {"level": str(num[0]), "room": "" if n == "3" else "cocina"}
        return {"n": int(n), "action": "lamp_set", "parameters": params, "evidence": evidence, "natural": True}

    def reply(self, obj):
        data = json.dumps(obj).encode()
        self.send_response(200)
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)


class LookupParams(unittest.TestCase):
    def test_only_existing_entities_can_be_not_found(self):
        tool = {"required": ["service", "environment", "title", "event_id"],
                "properties": {"service": {"type": "string"}, "environment": {"type": "string", "enum": ["dev"]},
                               "title": {"type": "string"}, "event_id": {"type": "string"}}}
        self.assertEqual(gen_corpus._lookup_params(tool), ["service", "event_id"])


class EndToEnd(unittest.TestCase):
    def test_quota_is_met_with_valid_rows_only(self):
        srv = ThreadingHTTPServer(("127.0.0.1", 0), StubTeacher)
        threading.Thread(target=srv.serve_forever, daemon=True).start()
        try:
            with tempfile.TemporaryDirectory() as tmp:
                schema, out = Path(tmp) / "tools.json", Path(tmp) / "out.jsonl"
                schema.write_text(json.dumps([{"name": LAMP["name"], "description": LAMP["description"], "parameters": {
                    "type": "object", "properties": LAMP["properties"], "required": LAMP["required"]}}]))
                summary = generate_corpus(
                    tools_schema_path=schema, output_path=out, language="es_ar", model="stub",
                    api_base=f"http://127.0.0.1:{srv.server_port}/v1", per_tool=20, missing_per_tool=6,
                    escalate_count=0, prose_count=16, dedup_threshold=0, grounding_missing_ratio=0.0,
                    teacher_extra_body={"marker": 7},
                )
                rows = [json.loads(ln) for ln in out.read_text().splitlines()]
        finally:
            srv.shutdown()
            srv.server_close()
        self.assertEqual(summary["by_category"], {"tool": 20, "missing_param": 6, "prose": 16})
        self.assertGreater(summary["teacher_rejected"]["out_of_range"], 0)
        self.assertGreater(summary["teacher_rejected"]["judge_disagrees"], 0)
        self.assertGreater(summary["teacher_rejected"]["judge_no_evidence"], 0)
        self.assertFalse([r for r in rows if "999" in r["completion"]])
        with_state = [r for r in rows if r["category"] == "tool" and r["state"]]
        self.assertTrue(0 < len(with_state) < 20)


if __name__ == "__main__":
    unittest.main(verbosity=2)
