#!/usr/bin/env python3
"""Interactive Hot-Plug ON/OFF Test Server verification suite.

Tests:
1. Static verification: py_compile, node --check on index.html <script>, zero domain leaks.
2. Sample prompts discovery (sidecar JSON, split JSONL, synthetic fallback) via GET /v1/toolpacks
   and POST /v1/toolpacks/load.
3. End-to-end Hot-Plug ON -> chat -> OFF -> same prompt flow.
4. One-click POST /v1/toolpacks/compare ON vs OFF with exact prior-state restoration.

Emits @@TP linear progress compatible with `testspane-run`.
"""
from __future__ import annotations

import json
import os
import py_compile
import re
import subprocess
import sys
import tempfile
import threading
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
SERVER_DIR = ROOT / "examples" / "codi_server"
SERVER_PY = SERVER_DIR / "server.py"
INDEX_HTML = SERVER_DIR / "static" / "index.html"
API_KEY = "interactive-test-key"

# Ensure repo/python and examples/codi_server are importable
if str(ROOT / "python") not in sys.path:
    sys.path.insert(0, str(ROOT / "python"))
if str(SERVER_DIR) not in sys.path:
    sys.path.insert(0, str(SERVER_DIR))

from codi_runtime import CodiRuntime, ContinuousBatchScheduler, PrometheusMetrics  # noqa: E402
import server as codi_server_mod  # noqa: E402

FORBIDDEN_DOMAIN_TERMS = (
    "broadcast",
    "ptz",
    "graficos",
    "falta_dato",
    "noticiero",
    "microfono",
    "micrófono",
    "camara",
    "cámara",
    "videowall",
    "prompter",
)


def tp(msg: str) -> None:
    print(f"@@TP {msg}", flush=True)


def http_req(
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


def step_static_checks() -> None:
    tp('fase=static_checks tope=30 detalle="Verificando py_compile, JS syntax y ausencia de strings de dominio"')
    total = 4

    # 1. py_compile
    py_compile.compile(str(SERVER_PY), doraise=True)
    py_compile.compile(str(Path(__file__).resolve()), doraise=True)
    tp(f'hecho=1 total={total} unidad=checks detalle="py_compile OK"')

    # 2. Extract <script> from index.html and run node --check
    html_text = INDEX_HTML.read_text(encoding="utf-8")
    scripts = re.findall(r"<script[^>]*>([\s\S]*?)</script>", html_text, flags=re.IGNORECASE)
    assert scripts, "No <script> block found in index.html"
    with tempfile.NamedTemporaryFile("w", suffix=".js", encoding="utf-8", delete=False) as tf:
        tf.write("\n".join(scripts))
        js_path = Path(tf.name)
    try:
        proc = subprocess.run(["node", "--check", str(js_path)], capture_output=True, text=True, timeout=15)
        assert proc.returncode == 0, f"node --check failed:\n{proc.stderr}"
    finally:
        js_path.unlink(missing_ok=True)
    tp(f'hecho=2 total={total} unidad=checks detalle="node --check index.html <script> OK"')

    # 3. HTML UI markers
    for marker in (
        "<!DOCTYPE html>",
        "CODI ENGINE",
        "Tool Tree (Hot-Plug)",
        "toolpackPathInput",
        "/v1/toolpacks",
        "Preguntas típicas de capas",
        "v1/toolpacks/compare",
        "OFF (capa apagada)",
    ):
        assert marker in html_text, f"Missing expected UI marker in index.html: {marker!r}"
    tp(f'hecho=3 total={total} unidad=checks detalle="Marcadores UI en index.html OK"')

    # 4. Domain-agnostic check on server.py and index.html
    for fpath in (SERVER_PY, INDEX_HTML):
        low = fpath.read_text(encoding="utf-8").lower()
        for term in FORBIDDEN_DOMAIN_TERMS:
            assert term not in low, f"Forbidden domain term {term!r} found in {fpath}"
    tp(f'hecho=4 total={total} unidad=checks detalle="Cero leaks de dominio OK"')
    tp('resultado="ok static_checks (4/4)"')


def _create_fixture_workspace(tmp_root: Path) -> dict[str, Path]:
    tp_dir = tmp_root / "toolpacks"
    split_dir = tmp_root / "split"
    tp_dir.mkdir(parents=True, exist_ok=True)
    split_dir.mkdir(parents=True, exist_ok=True)

    # 1. calendar.toolpack + sidecar calendar.samples.json
    cal_tp = tp_dir / "calendar.toolpack"
    cal_tp.write_text(json.dumps({"branch_name": "calendar", "parent_branch": ""}), encoding="utf-8")
    cal_samples = tp_dir / "calendar.samples.json"
    cal_samples.write_text(
        json.dumps(
            [
                {
                    "prompt": "Schedule a calendar event for tomorrow at 10:00",
                    "expected_tool": "create_event",
                    "state": {"timezone": "UTC", "busy_slots": ["09:00"]},
                },
                {
                    "prompt": "Check my calendar agenda for Friday",
                    "expected_tool": "list_events",
                    "state": {"timezone": "UTC"},
                },
                "Delete the duplicate calendar reminder",
            ],
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )

    # 2. email.toolpack + split/email.jsonl (ChatML format)
    email_tp = tp_dir / "email.toolpack"
    email_tp.write_text(json.dumps({"branch_name": "email", "parent_branch": ""}), encoding="utf-8")
    email_jsonl = split_dir / "email.jsonl"
    email_rows = [
        {
            "text": (
                "<|im_start|>user\nSend an email to team@example.com with the weekly report<|im_end|>\n"
                "<|im_start|>assistant\n<tool_call>\n<function=send_email>\n</function>\n</tool_call><|im_end|>"
            )
        },
        {
            "text": (
                "<|im_start|>user\nSearch my email inbox for invoices from March<|im_end|>\n"
                "<|im_start|>assistant\n<tool_call>\n<function=search_inbox>\n</function>\n</tool_call><|im_end|>"
            )
        },
    ]
    email_jsonl.write_text("\n".join(json.dumps(r) for r in email_rows) + "\n", encoding="utf-8")

    # 3. devops.toolpack (no sidecar, no JSONL -> synthetic fallback)
    devops_tp = tp_dir / "devops.toolpack"
    devops_tp.write_text(json.dumps({"branch_name": "devops", "parent_branch": ""}), encoding="utf-8")

    return {
        "tp_dir": tp_dir,
        "split_dir": split_dir,
        "calendar": cal_tp,
        "email": email_tp,
        "devops": devops_tp,
    }


def step_interactive_server() -> None:
    tp('fase=interactive_server tope=60 detalle="Probando sample_prompts, ON->OFF hot-plug y /v1/toolpacks/compare"')
    total = 7
    done = 0

    def mark(label: str) -> None:
        nonlocal done
        done += 1
        tp(f'hecho={done} total={total} unidad=checks detalle="{label}"')

    os.environ["CODI_SERVER_QUIET"] = "1"
    with tempfile.TemporaryDirectory(prefix="codi_interactive_") as tmp:
        fx = _create_fixture_workspace(Path(tmp))

        runtime = CodiRuntime(mock=True, max_slots=4)
        metrics = PrometheusMetrics()
        scheduler = ContinuousBatchScheduler(runtime, metrics)
        scheduler.start()

        httpd = codi_server_mod.CodiHTTPServer(("127.0.0.1", 0), runtime, scheduler, metrics, API_KEY)
        httpd.samples_dir = fx["split_dir"]
        httpd.toolpacks_dir = fx["tp_dir"]
        httpd.scan_toolpacks_dir()

        port = httpd.server_address[1]
        base_url = f"http://127.0.0.1:{port}"
        auth = {"Authorization": f"Bearer {API_KEY}"}

        srv_thread = threading.Thread(target=httpd.serve_forever, daemon=True)
        srv_thread.start()

        try:
            # 1. GET /v1/toolpacks returns sample_prompts (>= 2) for all layers (sidecar, jsonl, synthetic)
            code, _, raw = http_req(f"{base_url}/v1/toolpacks", headers=auth)
            assert code == 200, f"GET /v1/toolpacks failed: {code} {raw!r}"
            tp_resp = json.loads(raw.decode("utf-8"))
            by_name = {c["name"]: c for c in tp_resp["catalog"]}
            assert {"calendar", "email", "devops"}.issubset(by_name.keys()), f"Missing layers: {by_name.keys()}"

            cal_prompts = by_name["calendar"]["sample_prompts"]
            email_prompts = by_name["email"]["sample_prompts"]
            devops_prompts = by_name["devops"]["sample_prompts"]

            assert len(cal_prompts) >= 2 and cal_prompts[0]["source"] == "sidecar", f"Bad calendar prompts: {cal_prompts}"
            assert cal_prompts[0]["state"] == {"timezone": "UTC", "busy_slots": ["09:00"]}
            assert len(email_prompts) >= 2 and email_prompts[0]["source"].startswith("jsonl:"), f"Bad email prompts: {email_prompts}"
            assert "<|im_start|>" not in email_prompts[0]["prompt"] and "<|im_end|>" not in email_prompts[0]["prompt"]
            assert email_prompts[0]["expected_tool"] == "send_email"
            assert len(devops_prompts) >= 2 and devops_prompts[0]["source"] == "synthetic", f"Bad devops prompts: {devops_prompts}"
            mark("GET /v1/toolpacks sample_prompts (sidecar + jsonl + synthetic) OK")

            # 2. POST /v1/toolpacks/load activates calendar and returns sample_prompts
            code, _, raw = http_req(
                f"{base_url}/v1/toolpacks/load",
                method="POST",
                headers=auth,
                body={"path": str(fx["calendar"])},
            )
            assert code == 200, f"Load calendar failed: {code} {raw!r}"
            load_data = json.loads(raw.decode("utf-8"))
            cal_pack_id = load_data["toolpack"]["pack_id"]
            assert len(load_data.get("sample_prompts") or []) >= 2
            assert len(load_data["toolpack"].get("sample_prompts") or []) >= 2
            mark("POST /v1/toolpacks/load devuelve sample_prompts OK")

            # 3. Chat completion with sample prompt while layer is ON -> routed_packs has calendar
            sample_prompt = cal_prompts[0]["prompt"]
            code, _, raw = http_req(
                f"{base_url}/v1/chat/completions",
                method="POST",
                headers=auth,
                body={"messages": [{"role": "user", "content": sample_prompt}], "max_tokens": 64, "stream": False},
            )
            assert code == 200, f"Chat ON failed: {code} {raw!r}"
            on_chat = json.loads(raw.decode("utf-8"))
            on_rp = on_chat["codi_metrics"]["routed_packs"]
            assert len(on_rp) == 1 and on_rp[0]["name"] == "calendar", f"Expected calendar route when ON, got {on_rp}"
            mark("Chat con capa ON enruta a calendar OK")

            # 4. Unload layer via DELETE /v1/toolpacks/{id} and repeat EXACT same prompt -> prose / no routed pack
            code, _, raw = http_req(f"{base_url}/v1/toolpacks/{cal_pack_id}", method="DELETE", headers=auth)
            assert code == 200, f"DELETE calendar failed: {code} {raw!r}"

            code, _, raw = http_req(
                f"{base_url}/v1/chat/completions",
                method="POST",
                headers=auth,
                body={"messages": [{"role": "user", "content": sample_prompt}], "max_tokens": 64, "stream": False},
            )
            assert code == 200, f"Chat OFF failed: {code} {raw!r}"
            off_chat = json.loads(raw.decode("utf-8"))
            off_rp = off_chat["codi_metrics"]["routed_packs"]
            assert off_rp == [], f"Expected empty routed_packs when OFF, got {off_rp}"
            assert "<tool_call>" not in off_chat["choices"][0]["message"]["content"]
            mark("Chat con capa OFF (mismo prompt) devuelve prosa sin routing OK")

            # 5. POST /v1/toolpacks/compare when layer is initially OFF -> verifies ON vs OFF and restores OFF
            code, _, raw = http_req(
                f"{base_url}/v1/toolpacks/compare",
                method="POST",
                headers=auth,
                body={
                    "path": str(fx["calendar"]),
                    "pack_id": None,
                    "messages": [{"role": "user", "content": sample_prompt}],
                    "max_tokens": 64,
                    "filter_state": False,
                },
            )
            assert code == 200, f"Compare (initially OFF) failed: {code} {raw!r}"
            cmp_off = json.loads(raw.decode("utf-8"))
            assert cmp_off["layer_effect_verified"] is True, f"Expected verified effect: {cmp_off}"
            assert any(p["name"] == "calendar" for p in cmp_off["on"]["routed_packs"])
            assert cmp_off["off"]["routed_packs"] == []
            assert "latency_ms" in cmp_off["on"] and "latency_ms" in cmp_off["off"]

            code, _, raw = http_req(f"{base_url}/v1/toolpacks", headers=auth)
            assert json.loads(raw.decode("utf-8"))["count"] == 0, "Expected calendar restored to OFF"
            mark("POST /v1/toolpacks/compare (estado inicial OFF -> restaurado OFF) OK")

            # 6. POST /v1/toolpacks/compare when layer is initially ON -> verifies ON vs OFF and restores ON
            code, _, raw = http_req(
                f"{base_url}/v1/toolpacks/load",
                method="POST",
                headers=auth,
                body={"path": str(fx["calendar"])},
            )
            assert code == 200
            new_pid = json.loads(raw.decode("utf-8"))["toolpack"]["pack_id"]

            code, _, raw = http_req(
                f"{base_url}/v1/toolpacks/compare",
                method="POST",
                headers=auth,
                body={
                    "path": str(fx["calendar"]),
                    "pack_id": new_pid,
                    "messages": [{"role": "user", "content": sample_prompt}],
                    "max_tokens": 64,
                    "filter_state": False,
                },
            )
            assert code == 200, f"Compare (initially ON) failed: {code} {raw!r}"
            cmp_on = json.loads(raw.decode("utf-8"))
            assert cmp_on["layer_effect_verified"] is True
            assert any(p["name"] == "calendar" for p in cmp_on["on"]["routed_packs"])
            assert cmp_on["off"]["routed_packs"] == []

            code, _, raw = http_req(f"{base_url}/v1/toolpacks", headers=auth)
            tp_after = json.loads(raw.decode("utf-8"))
            assert tp_after["count"] == 1 and tp_after["data"][0]["branch_name"] == "calendar", (
                f"Expected calendar restored to ON, got {tp_after}"
            )
            mark("POST /v1/toolpacks/compare (estado inicial ON -> restaurado ON) OK")

            # 7. Auth check on /v1/toolpacks/compare
            code, _, _ = http_req(
                f"{base_url}/v1/toolpacks/compare",
                method="POST",
                body={"path": str(fx["calendar"]), "messages": [{"role": "user", "content": sample_prompt}]},
            )
            assert code == 401, f"Expected 401 without auth on /v1/toolpacks/compare, got {code}"
            mark("Auth 401 en /v1/toolpacks/compare OK")
        finally:
            httpd.shutdown()
            httpd.server_close()
            scheduler.stop()
            runtime.close()

    tp(f'resultado="ok interactive_server ({done}/{total} checks)"')


def main() -> int:
    tp("pasos=static_checks,interactive_server")
    step_static_checks()
    step_interactive_server()
    print("ALL INTERACTIVE SERVER TESTS PASSED", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
