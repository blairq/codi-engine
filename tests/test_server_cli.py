#!/usr/bin/env python3
"""End-to-end verification suite for codi_runtime, codi_server and codi_cli.

Emits @@TP linear progress compatible with `testspane-run`.
"""
from __future__ import annotations

import concurrent.futures
import json
import os
import py_compile
import re
import socket
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SERVER_SCRIPT = ROOT / "examples" / "codi_server" / "server.py"
CLI_SCRIPT = ROOT / "examples" / "codi_cli.py"
API_KEY = "test-secret-key"


def tp(msg: str) -> None:
    print(f"@@TP {msg}", flush=True)


def find_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def http_req(
    url: str,
    *,
    method: str = "GET",
    headers: dict[str, str] | None = None,
    body: dict | None = None,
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


def step_py_compile() -> None:
    tp('fase=py_compile tope=30 detalle="Compilando archivos Python"')
    files = sorted([
        *(ROOT / "python" / "codi_runtime").rglob("*.py"),
        *(ROOT / "examples").rglob("*.py"),
        Path(__file__).resolve(),
    ])
    total = len(files)
    assert total > 0, "No .py files found to compile"
    for idx, fpath in enumerate(files, start=1):
        py_compile.compile(str(fpath), doraise=True)
        tp(f'hecho={idx} total={total} unidad=archivos detalle="py_compile {fpath.name}"')
    tp(f'resultado="ok py_compile ({total} archivos)"')


def wait_for_health(base_url: str, timeout: float = 15.0) -> dict:
    deadline = time.monotonic() + timeout
    last_err = None
    while time.monotonic() < deadline:
        try:
            code, _, raw = http_req(f"{base_url}/health", timeout=2.0)
            if code == 200:
                return json.loads(raw.decode("utf-8"))
        except Exception as exc:
            last_err = exc
        time.sleep(0.15)
    raise RuntimeError(f"Server did not become healthy in {timeout}s: {last_err}")


def step_server_http(base_url: str) -> None:
    tp('fase=server_http tope=60 detalle="Verificando callbacks, HTTP, auth, Tool Tree, SSE, telemetría, ráfaga x8 y Prometheus"')
    total_checks = 15
    done = 0

    def mark(label: str) -> None:
        nonlocal done
        done += 1
        tp(f'hecho={done} total={total_checks} unidad=checks detalle="{label}"')

    # 0. In-process callback verification on CodiRuntime + ContinuousBatchScheduler
    sys.path.insert(0, str(ROOT / "python"))
    from codi_runtime import CodiRuntime, ContinuousBatchScheduler, PrometheusMetrics, StepTelemetryEvent

    cb_events: list[StepTelemetryEvent] = []
    with CodiRuntime(mock=True, max_slots=2) as rt:
        rt.add_telemetry_callback(cb_events.append)
        sched = ContinuousBatchScheduler(rt, PrometheusMetrics())
        sched.start()
        try:
            res = sched.generate(prompt="Apagá las luces del estudio 2", max_tokens=32, include_telemetry=True)
            assert len(cb_events) >= 5, f"Expected >=5 callback telemetry events, got {len(cb_events)}"
            assert all(isinstance(e, StepTelemetryEvent) for e in cb_events)
            assert any(e.stage == "codi" and e.step_index == 3 and e.hidden_cos_prev is not None for e in cb_events)
            assert any(e.stage == "decode" and e.logit_margin > 0 for e in cb_events)
            assert len(res.telemetry) == len(cb_events)
        finally:
            rt.remove_telemetry_callback(cb_events.append)
            sched.stop()
    mark(f"add_telemetry_callback OK ({len(cb_events)} eventos)")

    # 1. GET /health
    health = wait_for_health(base_url)
    assert health["status"] == "ok", f"Unexpected health: {health}"
    assert health["max_slots"] == 8, f"Expected 8 slots: {health}"
    assert health["level2_batching"] is True, f"Expected L2 batching: {health}"
    mark("GET /health OK")

    # 2. GET /
    code, hdrs, raw = http_req(f"{base_url}/")
    assert code == 200, f"GET / returned {code}"
    html = raw.decode("utf-8")
    assert "<!DOCTYPE html>" in html and "CODI ENGINE" in html, "Invalid index.html"
    assert "Tool Tree (Hot-Plug)" in html and "toolpackPathInput" in html and "/v1/toolpacks" in html, (
        "Missing Tool Tree panel in index.html"
    )
    mark("GET / HTML + Tool Tree UI OK")

    # 3. GET /v1/models without API key -> 401
    code, _, _ = http_req(f"{base_url}/v1/models")
    assert code == 401, f"Expected 401 without API key, got {code}"
    mark("GET /v1/models 401 sin auth OK")

    # 4. GET /v1/models with Bearer -> 200
    code, _, raw = http_req(f"{base_url}/v1/models", headers={"Authorization": f"Bearer {API_KEY}"})
    assert code == 200, f"Expected 200 with Bearer, got {code}"
    models = json.loads(raw.decode("utf-8"))
    assert models["object"] == "list" and len(models["data"]) == 1
    mark("GET /v1/models 200 con Bearer OK")

    # 5. GET /api/stats with X-API-Key -> 200
    code, _, raw = http_req(f"{base_url}/api/stats", headers={"X-API-Key": API_KEY})
    assert code == 200, f"Expected 200 on /api/stats, got {code}"
    stats = json.loads(raw.decode("utf-8"))
    assert "hardware" in stats and "metrics" in stats and "tooltree" in stats["metrics"]
    mark("GET /api/stats con X-API-Key OK")

    # 5b. Tool Tree endpoints: auth 401, GET /v1/toolpacks, POST /v1/toolpacks/load, DELETE /v1/toolpacks/{id}
    code, _, _ = http_req(f"{base_url}/v1/toolpacks")
    assert code == 401, f"Expected 401 on GET /v1/toolpacks without auth, got {code}"
    code, _, _ = http_req(f"{base_url}/v1/toolpacks/load", method="POST", body={"path": "mock://audio"})
    assert code == 401, f"Expected 401 on POST /v1/toolpacks/load without auth, got {code}"
    code, _, _ = http_req(f"{base_url}/v1/toolpacks/1", method="DELETE")
    assert code == 401, f"Expected 401 on DELETE /v1/toolpacks/1 without auth, got {code}"
    code, _, raw = http_req(f"{base_url}/v1/toolpacks", headers={"Authorization": f"Bearer {API_KEY}"})
    assert code == 200
    tp_list = json.loads(raw.decode("utf-8"))
    assert tp_list["object"] == "list" and tp_list["count"] == 0
    mark("Tool Tree auth 401 + GET /v1/toolpacks vacío OK")

    # 5c. POST /v1/toolpacks/load (404 missing file, 200 valid mock packs, 422 duplicate)
    code, _, _ = http_req(
        f"{base_url}/v1/toolpacks/load",
        method="POST",
        headers={"Authorization": f"Bearer {API_KEY}"},
        body={"path": "/no/existe/rama.toolpack"},
    )
    assert code == 404, f"Expected 404 for nonexistent toolpack, got {code}"

    code, _, raw = http_req(
        f"{base_url}/v1/toolpacks/load",
        method="POST",
        headers={"Authorization": f"Bearer {API_KEY}"},
        body={"path": "mock://audio"},
    )
    assert code == 200, f"POST /v1/toolpacks/load audio failed: {code} {raw!r}"
    audio_pack = json.loads(raw.decode("utf-8"))["toolpack"]
    assert audio_pack["branch_name"] == "audio" and audio_pack["pack_id"] >= 1

    code, _, raw = http_req(
        f"{base_url}/v1/toolpacks/load",
        method="POST",
        headers={"Authorization": f"Bearer {API_KEY}"},
        body={"path": "mock://iluminacion"},
    )
    assert code == 200, f"POST /v1/toolpacks/load iluminacion failed: {code} {raw!r}"
    illum_pack = json.loads(raw.decode("utf-8"))["toolpack"]
    assert illum_pack["branch_name"] == "iluminacion"

    code, _, _ = http_req(
        f"{base_url}/v1/toolpacks/load",
        method="POST",
        headers={"Authorization": f"Bearer {API_KEY}"},
        body={"path": "mock://audio"},
    )
    assert code == 422, f"Expected 422 on duplicate branch load, got {code}"

    code, _, raw = http_req(f"{base_url}/v1/toolpacks", headers={"Authorization": f"Bearer {API_KEY}"})
    assert code == 200 and json.loads(raw.decode("utf-8"))["count"] == 2
    mark("POST /v1/toolpacks/load (audio + iluminacion + 404/422) OK")

    # 6. POST /v1/chat/completions non-streaming (with include_telemetry=True)
    code, _, raw = http_req(
        f"{base_url}/v1/chat/completions",
        method="POST",
        headers={"Authorization": f"Bearer {API_KEY}"},
        body={
            "messages": [{"role": "user", "content": "Apagá las luces del estudio 2"}],
            "max_tokens": 64,
            "stream": False,
            "include_telemetry": True,
        },
    )
    assert code == 200, f"Non-streaming completion failed: {code} {raw!r}"
    comp = json.loads(raw.decode("utf-8"))
    content = comp["choices"][0]["message"]["content"]
    assert "<tool_call>" in content and "control_iluminacion" in content, f"Unexpected content: {content!r}"
    assert "codi_metrics" in comp and comp["codi_metrics"]["total_ms"] > 0
    assert "codi_telemetry" in comp and len(comp["codi_telemetry"]) >= 5, f"Missing codi_telemetry: {comp.keys()}"
    rp = comp["codi_metrics"].get("routed_packs")
    assert isinstance(rp, list) and len(rp) == 1 and rp[0]["name"] == "iluminacion", f"Expected iluminacion route: {rp}"
    mark("POST /v1/chat/completions non-stream + routed_packs (top-1) OK")

    # 6b. POST /v1/chat/completions prose route (routed_packs == []) and multi-branch top-2
    code, _, raw = http_req(
        f"{base_url}/v1/chat/completions",
        method="POST",
        headers={"Authorization": f"Bearer {API_KEY}"},
        body={
            "messages": [{"role": "user", "content": "Explicame qué es CODI en una oración"}],
            "max_tokens": 64,
            "stream": False,
        },
    )
    assert code == 200
    prose_comp = json.loads(raw.decode("utf-8"))
    assert prose_comp["codi_metrics"]["routed_packs"] == [], f"Expected PROSA ([]), got {prose_comp['codi_metrics']}"

    code, _, raw = http_req(
        f"{base_url}/v1/chat/completions",
        method="POST",
        headers={"Authorization": f"Bearer {API_KEY}"},
        body={
            "messages": [{"role": "user", "content": "Apagá las luces del estudio y silenciá el micrófono"}],
            "max_tokens": 64,
            "stream": False,
        },
    )
    assert code == 200
    multi_comp = json.loads(raw.decode("utf-8"))
    multi_rp = multi_comp["codi_metrics"]["routed_packs"]
    assert len(multi_rp) == 2, f"Expected top-2 multi-branch route, got {multi_rp}"
    assert {p["name"] for p in multi_rp} == {"audio", "iluminacion"}
    mark("Tool Tree routing PROSA + top-2 multi-branch OK")

    # 7. POST /v1/chat/completions streaming SSE (with include_telemetry=True)
    req = urllib.request.Request(
        f"{base_url}/v1/chat/completions",
        data=json.dumps({
            "messages": [{"role": "user", "content": "Pasá a cámara 3 y subí el micrófono del conductor"}],
            "max_tokens": 64,
            "stream": True,
            "include_telemetry": True,
        }).encode("utf-8"),
        headers={"Content-Type": "application/json", "Authorization": f"Bearer {API_KEY}"},
        method="POST",
    )
    sse_text_parts: list[str] = []
    sse_metrics = None
    sse_telemetry = None
    saw_done = False
    with urllib.request.urlopen(req, timeout=15.0) as resp:
        assert resp.status == 200
        assert "text/event-stream" in resp.headers.get("Content-Type", "")
        for raw_line in resp:
            line = raw_line.decode("utf-8").strip()
            if not line.startswith("data:"):
                continue
            payload = line[5:].strip()
            if payload == "[DONE]":
                saw_done = True
                break
            evt = json.loads(payload)
            delta = evt.get("choices", [{}])[0].get("delta", {}).get("content")
            if delta:
                sse_text_parts.append(delta)
            if "codi_metrics" in evt:
                sse_metrics = evt["codi_metrics"]
            if "codi_telemetry" in evt:
                sse_telemetry = evt["codi_telemetry"]
    full_sse = "".join(sse_text_parts)
    assert saw_done, "SSE stream did not emit [DONE]"
    assert "switcher_video_audio" in full_sse, f"Unexpected SSE content: {full_sse!r}"
    assert sse_metrics is not None and sse_metrics["ttft_ms"] >= 0
    assert sse_metrics.get("routed_packs") and sse_metrics["routed_packs"][0]["name"] == "audio", (
        f"Expected audio route in SSE chunk: {sse_metrics}"
    )
    assert sse_telemetry is not None and len(sse_telemetry) >= 5
    mark("POST /v1/chat/completions SSE + routed_packs + codi_telemetry OK")

    # 7b. GET /api/telemetry?limit=60
    code, _, _ = http_req(f"{base_url}/api/telemetry?limit=60")
    assert code == 401, f"Expected 401 on /api/telemetry without key, got {code}"
    code, _, raw = http_req(f"{base_url}/api/telemetry?limit=60", headers={"Authorization": f"Bearer {API_KEY}"})
    assert code == 200, f"GET /api/telemetry failed: {code}"
    tel_resp = json.loads(raw.decode("utf-8"))
    assert tel_resp["count"] >= 5 and len(tel_resp["events"]) == tel_resp["count"]
    mark(f"GET /api/telemetry OK ({tel_resp['count']} eventos)")

    # 8. Concurrent burst of 8 parallel requests
    prompts = [
        f"Alerta {i}: apagá las luces del estudio 2" if i % 2 == 0 else f"Alerta {i}: activar emergencia en aire"
        for i in range(8)
    ]

    def fire(p: str) -> dict:
        c, _, r = http_req(
            f"{base_url}/v1/chat/completions",
            method="POST",
            headers={"Authorization": f"Bearer {API_KEY}"},
            body={"messages": [{"role": "user", "content": p}], "max_tokens": 64, "priority": 0, "stream": False},
            timeout=20.0,
        )
        assert c == 200, f"Burst req failed: {c} {r!r}"
        return json.loads(r.decode("utf-8"))

    with concurrent.futures.ThreadPoolExecutor(max_workers=8) as ex:
        burst_results = list(ex.map(fire, prompts))
    assert len(burst_results) == 8
    max_batch = max(r["codi_metrics"]["max_batch_seen"] for r in burst_results)
    assert max_batch >= 2, f"Expected continuous batching (max_batch_seen >= 2), got {max_batch}"
    mark(f"Ráfaga x8 paralela OK (max_batch={max_batch})")

    # 9. GET /metrics Prometheus validation
    code, hdrs, raw = http_req(f"{base_url}/metrics")
    assert code == 200, f"GET /metrics failed: {code}"
    prom = raw.decode("utf-8")
    required_metrics = [
        "codi_num_requests_running",
        "codi_num_requests_waiting",
        'codi_requests_total{status="ok"}',
        'codi_requests_total{status="error"}',
        'codi_requests_total{status="auth_failed"}',
        "codi_prompt_tokens_total",
        "codi_generation_tokens_total",
        "codi_batch_size_current",
        "codi_state_slots_used",
        "codi_state_slots_max",
        "codi_tokens_per_second_current",
        "codi_time_to_first_token_seconds_bucket",
        "codi_inter_token_latency_seconds_bucket",
        "codi_e2e_request_latency_seconds_bucket",
        "codi_model_weights_bytes",
        "codi_state_memory_bytes",
        "codi_trie_accepted_tokens_total",
        "codi_trie_steps_total",
        'codi_hidden_l2_norm{stage="codi"}',
        'codi_hidden_l2_norm{stage="decode"}',
        'codi_hidden_max_abs{stage="decode"}',
        'codi_latent_cosine_similarity{codi_step="1"}',
        'codi_latent_cosine_similarity{codi_step="2"}',
        'codi_latent_cosine_similarity{codi_step="3"}',
        "codi_logit_margin_bucket",
        "codi_logit_margin_last",
        "codi_logit_entropy",
        'codi_numerical_anomalies_total{kind="nan"}',
        'codi_numerical_anomalies_total{kind="inf"}',
        'codi_numerical_anomalies_total{kind="overflow"}',
        "codi_tooltree_loaded_packs",
        'codi_tooltree_routes_total{branch="prose"}',
        'codi_tooltree_routes_total{branch="audio"}',
        'codi_tooltree_routes_total{branch="iluminacion"}',
        "codi_tooltree_router_confidence_bucket",
        "codi_tooltree_multi_branch_total",
    ]
    for metric_name in required_metrics:
        assert metric_name in prom, f"Missing Prometheus metric: {metric_name}"

    m_ok = re.search(r'codi_requests_total\{status="ok"\}\s+(\d+)', prom)
    m_auth = re.search(r'codi_requests_total\{status="auth_failed"\}\s+(\d+)', prom)
    m_gen = re.search(r'codi_generation_tokens_total\s+(\d+)', prom)
    m_tp_loaded = re.search(r"codi_tooltree_loaded_packs\s+(\d+)", prom)
    m_tp_multi = re.search(r"codi_tooltree_multi_branch_total\s+(\d+)", prom)
    assert m_ok and int(m_ok.group(1)) >= 10, f"Expected ok >= 10, got {m_ok}"
    assert m_auth and int(m_auth.group(1)) >= 1, f"Expected auth_failed >= 1, got {m_auth}"
    assert m_gen and int(m_gen.group(1)) > 20, f"Expected generation_tokens > 20, got {m_gen}"
    assert m_tp_loaded and int(m_tp_loaded.group(1)) == 2, f"Expected 2 loaded toolpacks, got {m_tp_loaded}"
    assert m_tp_multi and int(m_tp_multi.group(1)) >= 1, f"Expected multi_branch_total >= 1, got {m_tp_multi}"
    mark("GET /metrics Prometheus 0.0.4 (+ Tool Tree) OK")

    # 10. DELETE /v1/toolpacks/{id}
    code, _, _ = http_req(
        f"{base_url}/v1/toolpacks/abc",
        method="DELETE",
        headers={"Authorization": f"Bearer {API_KEY}"},
    )
    assert code == 400, f"Expected 400 on invalid pack_id, got {code}"
    code, _, _ = http_req(
        f"{base_url}/v1/toolpacks/9999",
        method="DELETE",
        headers={"Authorization": f"Bearer {API_KEY}"},
    )
    assert code == 404, f"Expected 404 on unknown pack_id, got {code}"
    code, _, raw = http_req(
        f"{base_url}/v1/toolpacks/{illum_pack['pack_id']}",
        method="DELETE",
        headers={"Authorization": f"Bearer {API_KEY}"},
    )
    assert code == 200, f"DELETE /v1/toolpacks/{illum_pack['pack_id']} failed: {code} {raw!r}"
    code, _, raw = http_req(f"{base_url}/v1/toolpacks", headers={"Authorization": f"Bearer {API_KEY}"})
    assert code == 200 and json.loads(raw.decode("utf-8"))["count"] == 1
    mark("DELETE /v1/toolpacks/{id} OK")

    tp(f'resultado="ok server_http ({done}/{total_checks} checks, max_batch={max_batch}, ok_reqs={m_ok.group(1)})"')


def step_cli_e2e(base_url: str) -> None:
    tp('fase=cli_e2e tope=30 detalle="Probando examples/codi_cli.py remoto, REPL y local --mock (+ --toolpack / --show-route)"')
    total_cases = 4

    # Case 1: Remote one-shot with --stats and --show-route
    p1 = subprocess.run(
        [
            sys.executable,
            str(CLI_SCRIPT),
            "--url", base_url,
            "--api-key", API_KEY,
            "--stats",
            "--show-route",
            "Pasá a cámara 3 y subí el micrófono del conductor",
        ],
        capture_output=True,
        text=True,
        timeout=20,
    )
    assert p1.returncode == 0, f"CLI remote failed: {p1.stderr}"
    assert "switcher_video_audio" in p1.stdout, f"Unexpected CLI stdout: {p1.stdout!r}"
    assert "[stats]" in p1.stderr and "TTFT=" in p1.stderr, f"Missing --stats output: {p1.stderr!r}"
    assert "[route] audio" in p1.stderr, f"Missing --show-route audio output: {p1.stderr!r}"
    tp(f'hecho=1 total={total_cases} unidad=casos detalle="CLI remoto one-shot + --show-route OK"')

    # Case 2: Remote REPL (/stats + /toolpacks + prompt + /exit)
    p2 = subprocess.run(
        [
            sys.executable,
            str(CLI_SCRIPT),
            "--url", base_url,
            "--api-key", API_KEY,
            "--show-route",
        ],
        input="/stats\n/toolpacks\nExplicame en 2 líneas qué hace CODI\n/reset\n/exit\n",
        capture_output=True,
        text=True,
        timeout=20,
    )
    assert p2.returncode == 0, f"CLI REPL failed: {p2.stderr}"
    assert '"hardware"' in p2.stdout and '"audio"' in p2.stdout and "CODI" in p2.stdout, (
        f"Unexpected REPL output: {p2.stdout!r}"
    )
    assert "[route] PROSA" in p2.stderr, f"Missing PROSA route in REPL stderr: {p2.stderr!r}"
    tp(f'hecho=2 total={total_cases} unidad=casos detalle="CLI REPL remoto (/toolpacks + PROSA) OK"')

    # Case 3: Local direct --mock mode with --toolpack and --show-route
    p3 = subprocess.run(
        [
            sys.executable,
            str(CLI_SCRIPT),
            "--mock",
            "--toolpack", "mock://audio",
            "--show-route",
            "--stats",
            "Pasá a cámara 3 y subí el micrófono del conductor",
        ],
        capture_output=True,
        text=True,
        timeout=20,
    )
    assert p3.returncode == 0, f"CLI local --mock failed: {p3.stderr}"
    assert "switcher_video_audio" in p3.stdout, f"Unexpected local CLI stdout: {p3.stdout!r}"
    assert "[stats]" in p3.stderr, f"Missing local --stats output: {p3.stderr!r}"
    assert "[route] audio" in p3.stderr, f"Missing local --show-route output: {p3.stderr!r}"
    tp(f'hecho=3 total={total_cases} unidad=casos detalle="CLI local --mock --toolpack --show-route OK"')

    # Case 4: Local direct --mock mode with 2 toolpacks (top-2 multi-branch)
    p4 = subprocess.run(
        [
            sys.executable,
            str(CLI_SCRIPT),
            "--mock",
            "--toolpack", "mock://audio",
            "--toolpack", "mock://iluminacion",
            "--show-route",
            "Apagá las luces del estudio y silenciá el micrófono",
        ],
        capture_output=True,
        text=True,
        timeout=20,
    )
    assert p4.returncode == 0, f"CLI local multi-branch failed: {p4.stderr}"
    assert "[route]" in p4.stderr and "[top-2]" in p4.stderr, f"Missing top-2 route output: {p4.stderr!r}"
    tp(f'hecho=4 total={total_cases} unidad=casos detalle="CLI local --mock top-2 multi-branch OK"')

    tp('resultado="ok cli_e2e (4/4 casos)"')


def main() -> int:
    tp("pasos=py_compile,server_http,cli_e2e")
    step_py_compile()

    port = find_free_port()
    base_url = f"http://127.0.0.1:{port}"
    env = os.environ.copy()
    env["CODI_SERVER_QUIET"] = "1"

    server_proc = subprocess.Popen(
        [
            sys.executable,
            str(SERVER_SCRIPT),
            "--mock",
            "--host", "127.0.0.1",
            "--port", str(port),
            "--api-key", API_KEY,
            "--max-slots", "8",
        ],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        env=env,
    )

    try:
        step_server_http(base_url)
        step_cli_e2e(base_url)
    finally:
        server_proc.terminate()
        try:
            server_proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            server_proc.kill()
            server_proc.wait(timeout=5)

    print("ALL TESTS PASSED", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
