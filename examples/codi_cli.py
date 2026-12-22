#!/usr/bin/env python3
"""codi_cli.py — CLI simple y directa para consultar codi-engine (modo remoto HTTP o local directo).

Ejemplos:
  # Modo remoto contra codi-server:
  python3 examples/codi_cli.py --url http://127.0.0.1:8080 --api-key codi-dev-key "apagá las luces"

  # Modo local directo usando codi_runtime:
  python3 examples/codi_cli.py --model /ruta/al/modelo.bacodi "apagá las luces"

  # Modo interactivo REPL (sin pasar prompt):
  python3 examples/codi_cli.py --url http://127.0.0.1:8080 --api-key codi-dev-key
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

_REPO_ROOT = Path(__file__).resolve().parents[1]
_PY_ROOT = _REPO_ROOT / "python"
if str(_PY_ROOT) not in sys.path:
    sys.path.insert(0, str(_PY_ROOT))


def _remote_stream_chat(
    url: str,
    api_key: str | None,
    messages: list[dict[str, str]],
    max_tokens: int,
    priority: int,
) -> tuple[str, dict[str, Any] | None]:
    endpoint = url.rstrip("/") + "/v1/chat/completions"
    payload = json.dumps(
        {
            "messages": messages,
            "max_tokens": max_tokens,
            "priority": priority,
            "stream": True,
        }
    ).encode("utf-8")

    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"

    req = urllib.request.Request(endpoint, data=payload, headers=headers, method="POST")
    acc: list[str] = []
    final_metrics: dict[str, Any] | None = None

    with urllib.request.urlopen(req, timeout=120) as resp:
        for raw_line in resp:
            line = raw_line.decode("utf-8", errors="replace").strip()
            if not line.startswith("data:"):
                continue
            data_str = line[5:].strip()
            if data_str == "[DONE]":
                break
            evt = json.loads(data_str)
            if "error" in evt:
                raise RuntimeError(evt["error"].get("message", "Server error"))
            choices = evt.get("choices") or []
            if choices:
                delta = choices[0].get("delta") or {}
                content = delta.get("content")
                if content:
                    sys.stdout.write(content)
                    sys.stdout.flush()
                    acc.append(content)
            if "codi_metrics" in evt:
                final_metrics = evt["codi_metrics"]

    sys.stdout.write("\n")
    sys.stdout.flush()
    return "".join(acc), final_metrics


def _remote_get_stats(url: str, api_key: str | None) -> dict[str, Any]:
    endpoint = url.rstrip("/") + "/api/stats"
    headers: dict[str, str] = {}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    req = urllib.request.Request(endpoint, headers=headers, method="GET")
    with urllib.request.urlopen(req, timeout=15) as resp:
        return json.loads(resp.read().decode("utf-8"))


def _print_metrics_line(metrics: dict[str, Any] | None) -> None:
    if not metrics:
        return
    sys.stderr.write(
        f"[stats] TTFT={metrics.get('ttft_ms', 0)}ms | "
        f"Total={metrics.get('total_ms', 0)}ms | "
        f"{metrics.get('decode_tps', 0)} tok/s | "
        f"mode={metrics.get('batch_mode', 'unknown')}\n"
    )
    sys.stderr.flush()


class _LocalRunner:
    def __init__(self, args: argparse.Namespace):
        from codi_runtime import CodiRuntime, ContinuousBatchScheduler, PrometheusMetrics

        self.runtime = CodiRuntime(
            model_path=args.model,
            tokenizer=args.tokenizer,
            backend=args.backend,
            device_index=args.device,
            threads=args.threads,
            max_slots=1,
            enable_trie=not args.no_trie,
            mock=args.mock,
        )
        self.metrics = PrometheusMetrics()
        self.scheduler = ContinuousBatchScheduler(self.runtime, self.metrics)
        self.scheduler.start()

    def ask(self, messages: list[dict[str, str]], max_tokens: int, priority: int) -> tuple[str, dict[str, Any] | None]:
        acc: list[str] = []
        final_metrics: dict[str, Any] | None = None
        for chunk in self.scheduler.stream(messages=messages, max_tokens=max_tokens, priority=priority):
            if chunk.error:
                raise RuntimeError(chunk.error)
            if not chunk.done and chunk.text_delta:
                sys.stdout.write(chunk.text_delta)
                sys.stdout.flush()
                acc.append(chunk.text_delta)
            elif chunk.done and chunk.result is not None:
                final_metrics = chunk.result.metrics_dict()
        sys.stdout.write("\n")
        sys.stdout.flush()
        return "".join(acc), final_metrics

    def stats(self) -> dict[str, Any]:
        return {
            "hardware": self.runtime.hardware_info(),
            "metrics": self.metrics.snapshot_dict(),
        }

    def close(self) -> None:
        self.scheduler.stop()
        self.runtime.close()


def build_arg_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="codi_cli — CLI interactivo y one-shot para codi-engine")
    ap.add_argument("prompt", nargs="?", default=None, help="Prompt directo (si se omite, abre REPL interactivo)")
    ap.add_argument("--url", default=None, help="URL de codi-server (ej. http://127.0.0.1:8080)")
    ap.add_argument(
        "--api-key",
        default=os.environ.get("CODI_API_KEY", "codi-dev-key"),
        help="API key para modo remoto (default: $CODI_API_KEY o 'codi-dev-key')",
    )
    ap.add_argument("--model", default=None, help="Ruta a .bacodi para modo local directo")
    ap.add_argument("--tokenizer", default="Qwen/Qwen3.5-4B", help="Tokenizer para modo local")
    ap.add_argument("--backend", default="auto", help="Backend nativo para modo local (default: auto)")
    ap.add_argument("--device", type=int, default=0, help="GPU device index en modo local")
    ap.add_argument("--threads", type=int, default=16, help="Threads CPU en modo local")
    ap.add_argument("--no-trie", action="store_true", help="Desactivar Trie en modo local")
    ap.add_argument("--mock", action="store_true", help="Usar runtime mock local")
    ap.add_argument("--max-tokens", type=int, default=128, help="Máximo de tokens a generar")
    ap.add_argument("--priority", type=int, default=1, help="Prioridad (0=crítica, 1=normal)")
    ap.add_argument("--stats", action="store_true", help="Mostrar TTFT, Total y tok/s en stderr")
    return ap


def main(argv: list[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    local_runner: _LocalRunner | None = None

    if args.model or args.mock:
        local_runner = _LocalRunner(args)
        mode_label = f"local ({local_runner.runtime.backend_name})"
    else:
        if not args.url:
            args.url = os.environ.get("CODI_URL", "http://127.0.0.1:8080")
        mode_label = f"remoto ({args.url})"

    def run_turn(messages: list[dict[str, str]]) -> tuple[str, dict[str, Any] | None]:
        if local_runner is not None:
            return local_runner.ask(messages, args.max_tokens, args.priority)
        return _remote_stream_chat(args.url, args.api_key, messages, args.max_tokens, args.priority)

    try:
        # One-shot mode
        if args.prompt:
            _, m = run_turn([{"role": "user", "content": args.prompt}])
            if args.stats:
                _print_metrics_line(m)
            return 0

        # Interactive REPL mode
        print(f"CODI CLI [{mode_label}] — Comandos: /stats, /reset, /exit", flush=True)
        history: list[dict[str, str]] = []
        while True:
            try:
                user_in = input("codi> ").strip()
            except (EOFError, KeyboardInterrupt):
                print()
                break
            if not user_in:
                continue
            if user_in in ("/exit", "/quit"):
                break
            if user_in == "/reset":
                history.clear()
                print("[historial reiniciado]", flush=True)
                continue
            if user_in == "/stats":
                try:
                    st = local_runner.stats() if local_runner else _remote_get_stats(args.url, args.api_key)
                    print(json.dumps(st, ensure_ascii=False, indent=2), flush=True)
                except Exception as exc:
                    print(f"[error /stats] {exc}", file=sys.stderr, flush=True)
                continue

            history.append({"role": "user", "content": user_in})
            try:
                reply, m = run_turn(history)
                history.append({"role": "assistant", "content": reply.strip()})
                if args.stats:
                    _print_metrics_line(m)
            except urllib.error.HTTPError as exc:
                history.pop()
                body = exc.read().decode("utf-8", errors="replace")
                print(f"[HTTP {exc.code}] {body}", file=sys.stderr, flush=True)
            except Exception as exc:
                history.pop()
                print(f"[error] {exc}", file=sys.stderr, flush=True)
    finally:
        if local_runner is not None:
            local_runner.close()

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
