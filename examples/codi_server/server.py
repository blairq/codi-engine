#!/usr/bin/env python3
"""codi-server — OpenAI-compatible HTTP server with API key auth, SSE streaming,
Continuous Batching, Prometheus /metrics (vLLM-style) and built-in web console.

Zero external Python dependencies beyond the standard library (+ codi_runtime).
"""
from __future__ import annotations

import argparse
import hmac
import json
import os
import signal
import sys
import time
import urllib.parse
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

# Ensure repo/python is on sys.path when executed directly
_REPO_ROOT = Path(__file__).resolve().parents[2]
_PY_ROOT = _REPO_ROOT / "python"
if str(_PY_ROOT) not in sys.path:
    sys.path.insert(0, str(_PY_ROOT))

from codi_runtime import (  # noqa: E402
    CodiHubClient,
    CodiRuntime,
    ContinuousBatchScheduler,
    PrometheusMetrics,
    check_manifest_compatibility,
    inspect_bacodi,
)
from codi_runtime.state_filter import (  # noqa: E402
    filter_state_for_branch,
    rebuild_user_turn,
    split_state_and_intent,
)

STATIC_DIR = Path(__file__).resolve().parent / "static"


class CodiHTTPServer(ThreadingHTTPServer):
    allow_reuse_address = True
    daemon_threads = True

    def __init__(
        self,
        server_address: tuple[str, int],
        runtime: CodiRuntime,
        scheduler: ContinuousBatchScheduler,
        metrics: PrometheusMetrics,
        api_key: str | None,
    ):
        self.runtime = runtime
        self.scheduler = scheduler
        self.metrics = metrics
        self.api_key = api_key  # None => auth disabled
        self.created_ts = int(time.time())
        self.toolpacks_dir: Path | None = None
        self.known_toolpacks: dict[str, dict[str, Any]] = {}  # abs_path -> {name, path, file_bytes}
        self.hub_client = CodiHubClient()
        self._engine_compat_cache: dict[str, Any] | None = None
        super().__init__(server_address, CodiRequestHandler)

    def get_engine_compat_info(self) -> dict[str, Any]:
        """Build compatibility dict for validating codi-manifest.json against the loaded engine."""
        if self._engine_compat_cache is not None:
            return dict(self._engine_compat_cache)
        hw = self.runtime.hardware_info()
        info: dict[str, Any] = {
            "hidden_size": int(hw.get("hidden_size") or 0),
            "num_layers": int(hw.get("num_layers") or 0),
        }
        model_path = getattr(self.runtime, "model_path", None)
        if not hw.get("mock") and model_path and Path(model_path).is_file():
            try:
                binfo = inspect_bacodi(model_path, verify_sha256=False)
                info.update(
                    {
                        "arch": binfo.get("arch"),
                        "is_rotated": binfo.get("is_rotated"),
                        "sign_seed": binfo.get("sign_seed"),
                        "base_fingerprint_sha256": binfo.get("base_fingerprint_sha256"),
                    }
                )
            except Exception:
                pass
        self._engine_compat_cache = info
        return dict(info)

    @staticmethod
    def _peek_toolpack_meta(path: Path) -> tuple[str, list[str], str]:
        """Read (parent_branch, tools, description) from a .toolpack binary header."""
        try:
            from codi_runtime.hub import inspect_toolpack  # type: ignore

            info = inspect_toolpack(path, verify_sha256=False)
            pb = str(info.get("parent_branch") or "").strip()
            tools = [str(t) for t in (info.get("tools") or []) if str(t).strip()]
            desc = str(info.get("description") or "").strip()
            return pb, tools, desc
        except Exception:
            return "", [], ""

    def register_toolpack_path(
        self,
        path: str | Path,
        branch_name: str | None = None,
        parent_branch: str | None = None,
    ) -> None:
        p = Path(path).expanduser().resolve()
        key = str(p)
        prev = self.known_toolpacks.get(key) or {}
        size = p.stat().st_size if p.is_file() else prev.get("file_bytes", 0)
        peek_pb, peek_tools, peek_desc = ("", [], "")
        if p.is_file() and (not prev.get("tools") or (parent_branch is None and not prev.get("parent_branch"))):
            peek_pb, peek_tools, peek_desc = self._peek_toolpack_meta(p)
        pb = (
            parent_branch.strip()
            if parent_branch is not None and parent_branch.strip()
            else (prev.get("parent_branch") or peek_pb)
        )
        self.known_toolpacks[key] = {
            "name": branch_name or prev.get("name") or p.stem,
            "path": key,
            "file_bytes": size,
            "parent_branch": pb,
            "tools": prev.get("tools") or peek_tools,
            "description": prev.get("description") or peek_desc,
        }

    def scan_toolpacks_dir(self) -> None:
        if self.toolpacks_dir and self.toolpacks_dir.is_dir():
            for p in sorted(self.toolpacks_dir.glob("*.toolpack")):
                key = str(p.resolve())
                if key not in self.known_toolpacks:
                    self.register_toolpack_path(p)


class CodiRequestHandler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    server: CodiHTTPServer

    def log_message(self, fmt: str, *args: Any) -> None:
        if os.environ.get("CODI_SERVER_QUIET") == "1":
            return
        sys.stderr.write(f"[codi-server] {self.address_string()} - {fmt % args}\n")

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------
    def _send_cors_headers(self) -> None:
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Headers", "Authorization, Content-Type, X-API-Key")
        self.send_header("Access-Control-Allow-Methods", "GET, POST, DELETE, OPTIONS")

    def _send_json(self, status: int, payload: Any) -> None:
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self._send_cors_headers()
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _send_text(self, status: int, text: str, content_type: str = "text/plain; charset=utf-8") -> None:
        body = text.encode("utf-8")
        self.send_response(status)
        self._send_cors_headers()
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _check_auth(self, allow_query_param: bool = False) -> bool:
        expected = self.server.api_key
        if not expected:
            return True

        provided: str | None = None
        auth_hdr = self.headers.get("Authorization", "").strip()
        if auth_hdr.lower().startswith("bearer "):
            provided = auth_hdr[7:].strip()
        elif self.headers.get("X-API-Key"):
            provided = self.headers.get("X-API-Key", "").strip()
        elif allow_query_param:
            qs = urllib.parse.parse_qs(urllib.parse.urlsplit(self.path).query)
            if "api_key" in qs and qs["api_key"]:
                provided = qs["api_key"][0].strip()

        if provided and hmac.compare_digest(provided, expected):
            return True

        self.server.metrics.inc_request("auth_failed")
        self._send_json(
            HTTPStatus.UNAUTHORIZED,
            {
                "error": {
                    "message": "Invalid or missing API key. Provide 'Authorization: Bearer <key>' or 'X-API-Key: <key>'.",
                    "type": "authentication_error",
                    "code": "invalid_api_key",
                }
            },
        )
        return False

    def _read_json_body(self) -> dict[str, Any] | None:
        raw_len = self.headers.get("Content-Length")
        if raw_len is None:
            self._send_json(HTTPStatus.BAD_REQUEST, {"error": {"message": "Missing Content-Length header"}})
            return None
        try:
            length = int(raw_len)
        except ValueError:
            self._send_json(HTTPStatus.BAD_REQUEST, {"error": {"message": "Invalid Content-Length"}})
            return None
        if length <= 0 or length > 4 * 1024 * 1024:
            self._send_json(HTTPStatus.BAD_REQUEST, {"error": {"message": "Request body empty or too large"}})
            return None
        raw = self.rfile.read(length)
        try:
            data = json.loads(raw.decode("utf-8"))
        except Exception as exc:
            self._send_json(HTTPStatus.BAD_REQUEST, {"error": {"message": f"Invalid JSON: {exc}"}})
            return None
        if not isinstance(data, dict):
            self._send_json(HTTPStatus.BAD_REQUEST, {"error": {"message": "JSON body must be an object"}})
            return None
        return data

    # ------------------------------------------------------------------
    # HTTP verbs
    # ------------------------------------------------------------------
    def do_OPTIONS(self) -> None:
        self.send_response(HTTPStatus.NO_CONTENT)
        self._send_cors_headers()
        self.send_header("Content-Length", "0")
        self.end_headers()

    def do_GET(self) -> None:
        parsed = urllib.parse.urlsplit(self.path)
        route = parsed.path.rstrip("/") or "/"

        if route == "/":
            index_file = STATIC_DIR / "index.html"
            if not index_file.is_file():
                self._send_text(HTTPStatus.NOT_FOUND, "static/index.html not found")
                return
            html = index_file.read_text(encoding="utf-8")
            self._send_text(HTTPStatus.OK, html, "text/html; charset=utf-8")
            return

        if route == "/health":
            hw = self.server.runtime.hardware_info()
            self._send_json(
                HTTPStatus.OK,
                {
                    "status": "ok",
                    "backend": hw["backend"],
                    "model": hw["model"],
                    "max_slots": hw["max_slots"],
                    "level2_batching": hw["level2_batching"],
                    "auth_enabled": bool(self.server.api_key),
                    "mock": hw["mock"],
                    "router_format": getattr(self.server.runtime, "router_format", ""),
                    "router_route_layer": getattr(self.server.runtime, "router_route_layer", 0),
                    "mid_layer_routing": bool(self.server.runtime.uses_mid_layer_routing()) if hasattr(self.server.runtime, "uses_mid_layer_routing") else False,
                    "filter_state": bool(getattr(self.server, "filter_state", False)),
                    "banach_tau": float(getattr(self.server.scheduler, "banach_tau", 0.0)),
                },
            )
            return

        if route == "/metrics":
            prom_text = self.server.metrics.render_prometheus()
            self._send_text(HTTPStatus.OK, prom_text, "text/plain; version=0.0.4; charset=utf-8")
            return

        if route == "/api/stats":
            if not self._check_auth(allow_query_param=True):
                return
            self._send_json(
                HTTPStatus.OK,
                {
                    "status": "ok",
                    "hardware": self.server.runtime.hardware_info(),
                    "metrics": self.server.metrics.snapshot_dict(),
                },
            )
            return

        if route == "/api/telemetry":
            if not self._check_auth(allow_query_param=True):
                return
            qs = urllib.parse.parse_qs(parsed.query)
            try:
                limit = int(qs.get("limit", ["60"])[0])
            except ValueError:
                limit = 60
            events = self.server.scheduler.get_recent_telemetry(limit=limit)
            self._send_json(
                HTTPStatus.OK,
                {
                    "status": "ok",
                    "count": len(events),
                    "events": events,
                },
            )
            return

        if route == "/v1/models":
            if not self._check_auth():
                return
            self._send_json(
                HTTPStatus.OK,
                {
                    "object": "list",
                    "data": [
                        {
                            "id": self.server.runtime.model_name,
                            "object": "model",
                            "created": self.server.created_ts,
                            "owned_by": "codi-engine",
                            "codi_backend": self.server.runtime.backend_name,
                            "max_slots": self.server.runtime.max_slots,
                        }
                    ],
                },
            )
            return

        if route == "/v1/router/config":
            if not self._check_auth():
                return
            rcfg = self.server.runtime.get_router_config()
            self._send_json(HTTPStatus.OK, {"status": "ok", "router_config": rcfg.to_dict()})
            return

        if route == "/v1/toolpacks":
            if not self._check_auth():
                return
            self.server.scan_toolpacks_dir()
            packs = self.server.runtime.list_toolpacks()
            rcfg = self.server.runtime.get_router_config()
            loaded_by_name: dict[str, Any] = {}
            loaded_by_path: dict[str, Any] = {}
            for p in packs:
                loaded_by_name[p.branch_name] = p
                if getattr(p, "path", None):
                    rp = str(Path(p.path).expanduser().resolve())
                    loaded_by_path[rp] = p
                    self.server.register_toolpack_path(
                        rp, branch_name=p.branch_name, parent_branch=getattr(p, "parent_branch", "")
                    )
            catalog = []
            seen_names: set[str] = set()
            for kpath, meta in sorted(self.server.known_toolpacks.items(), key=lambda kv: kv[1]["name"]):
                lp = loaded_by_path.get(kpath) or loaded_by_name.get(meta["name"])
                seen_names.add(meta["name"])
                catalog.append(
                    {
                        "name": lp.branch_name if lp else meta["name"],
                        "path": kpath,
                        "file_bytes": lp.file_bytes if lp else meta["file_bytes"],
                        "loaded": lp is not None,
                        "pack_id": lp.pack_id if lp else None,
                        "lora_rank_max": lp.lora_rank_max if lp else 0,
                        "parent_branch": (lp.parent_branch if (lp and lp.parent_branch) else meta.get("parent_branch", "")),
                        "tools": meta.get("tools") or [],
                        "description": meta.get("description") or "",
                    }
                )
            for p in packs:
                if p.branch_name not in seen_names:
                    catalog.append(
                        {
                            "name": p.branch_name,
                            "path": getattr(p, "path", "") or "",
                            "file_bytes": p.file_bytes,
                            "loaded": True,
                            "pack_id": p.pack_id,
                            "lora_rank_max": p.lora_rank_max,
                            "parent_branch": p.parent_branch,
                        }
                    )
            self._send_json(
                HTTPStatus.OK,
                {
                    "object": "list",
                    "count": len(packs),
                    "router_config": rcfg.to_dict(),
                    "data": [p.to_dict() for p in packs],
                    "catalog": catalog,
                },
            )
            return

        self._send_json(HTTPStatus.NOT_FOUND, {"error": {"message": f"Unknown endpoint: {route}"}})

    def do_POST(self) -> None:
        parsed = urllib.parse.urlsplit(self.path)
        route = parsed.path.rstrip("/")

        if route == "/v1/chat/completions":
            if not self._check_auth():
                return
            self._handle_chat_completions()
            return

        if route == "/v1/router/config":
            if not self._check_auth():
                return
            self._handle_router_config_update()
            return

        if route == "/v1/toolpacks/load":
            if not self._check_auth():
                return
            self._handle_toolpack_load()
            return

        if route == "/v1/toolpacks/group":
            if not self._check_auth():
                return
            self._handle_toolpack_group()
            return

        if route == "/v1/hub/inspect":
            if not self._check_auth():
                return
            self._handle_hub_inspect()
            return

        if route == "/v1/hub/install":
            if not self._check_auth():
                return
            self._handle_hub_install()
            return

        self._send_json(HTTPStatus.NOT_FOUND, {"error": {"message": f"Unknown endpoint: {route}"}})

    def do_DELETE(self) -> None:
        parsed = urllib.parse.urlsplit(self.path)
        route = parsed.path.rstrip("/")

        if route.startswith("/v1/toolpacks/"):
            if not self._check_auth():
                return
            raw_id = route[len("/v1/toolpacks/") :].strip("/")
            try:
                pack_id = int(raw_id)
                if pack_id <= 0:
                    raise ValueError("pack_id must be positive")
            except ValueError:
                self._send_json(
                    HTTPStatus.BAD_REQUEST,
                    {"error": {"message": f"Invalid toolpack pack_id: {raw_id!r}"}},
                )
                return
            try:
                self.server.runtime.unload_toolpack(pack_id)
            except KeyError as exc:
                self._send_json(HTTPStatus.NOT_FOUND, {"error": {"message": str(exc)}})
                return
            except Exception as exc:
                self._send_json(HTTPStatus.INTERNAL_SERVER_ERROR, {"error": {"message": str(exc)}})
                return
            self.server.metrics.set_tooltree_loaded_packs(len(self.server.runtime.list_toolpacks()))
            self._send_json(HTTPStatus.OK, {"status": "unloaded", "pack_id": pack_id})
            return

        self._send_json(HTTPStatus.NOT_FOUND, {"error": {"message": f"Unknown endpoint: {route}"}})

    def _handle_toolpack_group(self) -> None:
        """Cascade-load or cascade-unload all .toolpacks under a parent_branch subtree."""
        body = self._read_json_body()
        if body is None:
            return
        parent = str(body.get("parent_branch") or "").strip().strip("/")
        if not parent:
            self._send_json(HTTPStatus.BAD_REQUEST, {"error": {"message": "Field 'parent_branch' is required."}})
            return
        want_loaded = bool(body.get("loaded", False))
        self.server.scan_toolpacks_dir()
        packs = self.server.runtime.list_toolpacks()
        for p in packs:
            if getattr(p, "path", None):
                self.server.register_toolpack_path(
                    p.path, branch_name=p.branch_name, parent_branch=getattr(p, "parent_branch", "")
                )

        def _in_subtree(pb: str) -> bool:
            c = str(pb or "").strip().strip("/")
            return c == parent or c.startswith(parent + "/")

        affected: list[str] = []
        errors: list[str] = []
        if not want_loaded:
            for p in packs:
                rp = str(Path(p.path).expanduser().resolve()) if getattr(p, "path", None) else ""
                pb = getattr(p, "parent_branch", "") or (self.server.known_toolpacks.get(rp) or {}).get("parent_branch", "")
                if _in_subtree(pb):
                    try:
                        self.server.runtime.unload_toolpack(p.pack_id)
                        affected.append(p.branch_name)
                    except Exception as exc:
                        errors.append(f"{p.branch_name}: {exc}")
        else:
            loaded_paths = {
                str(Path(p.path).expanduser().resolve())
                for p in packs
                if getattr(p, "path", None)
            }
            loaded_names = {p.branch_name for p in packs}
            for kpath, meta in sorted(self.server.known_toolpacks.items(), key=lambda kv: kv[1]["name"]):
                if _in_subtree(meta.get("parent_branch", "")):
                    if kpath in loaded_paths or meta["name"] in loaded_names:
                        continue
                    try:
                        lp = self.server.runtime.load_toolpack(kpath)
                        self.server.register_toolpack_path(
                            kpath, branch_name=lp.branch_name, parent_branch=getattr(lp, "parent_branch", "")
                        )
                        affected.append(lp.branch_name)
                    except Exception as exc:
                        errors.append(f"{meta['name']}: {exc}")

        now_packs = self.server.runtime.list_toolpacks()
        self.server.metrics.set_tooltree_loaded_packs(len(now_packs))
        self._send_json(
            HTTPStatus.OK,
            {
                "status": "ok",
                "parent_branch": parent,
                "loaded": want_loaded,
                "affected": affected,
                "errors": errors,
                "count": len(now_packs),
            },
        )

    def _handle_router_config_update(self) -> None:
        body = self._read_json_body()
        if body is None:
            return
        cur = self.server.runtime.get_router_config()
        try:
            if "prose_threshold" in body:
                cur.prose_threshold = float(body["prose_threshold"])
            if "multi_branch_tau" in body:
                cur.multi_branch_tau = float(body["multi_branch_tau"])
            if "multi_branch_ratio" in body:
                cur.multi_branch_ratio = float(body["multi_branch_ratio"])
            if "merge_gain" in body:
                cur.merge_gain = float(body["merge_gain"])
            if "max_active_packs" in body:
                cur.max_active_packs = int(body["max_active_packs"])
            if "commit_steps" in body:
                cur.commit_steps = int(body["commit_steps"])
            if "disable_prose" in body:
                cur.disable_prose = bool(body["disable_prose"])
            self.server.runtime.set_router_config(cur)
        except (TypeError, ValueError) as exc:
            self._send_json(HTTPStatus.BAD_REQUEST, {"error": {"message": f"Invalid router config: {exc}"}})
            return
        except Exception as exc:
            self._send_json(HTTPStatus.INTERNAL_SERVER_ERROR, {"error": {"message": str(exc)}})
            return
        updated = self.server.runtime.get_router_config()
        self._send_json(HTTPStatus.OK, {"status": "ok", "router_config": updated.to_dict()})

    def _handle_toolpack_load(self) -> None:
        body = self._read_json_body()
        if body is None:
            return
        path = body.get("path")
        if not isinstance(path, str) or not path.strip():
            self._send_json(
                HTTPStatus.BAD_REQUEST,
                {"error": {"message": "'path' must be a non-empty string pointing to a .toolpack file"}},
            )
            return
        try:
            info = self.server.runtime.load_toolpack(path.strip())
            self.server.register_toolpack_path(path.strip(), branch_name=info.branch_name)
        except FileNotFoundError as exc:
            self._send_json(HTTPStatus.NOT_FOUND, {"error": {"message": str(exc)}})
            return
        except ValueError as exc:
            self._send_json(HTTPStatus.UNPROCESSABLE_ENTITY, {"error": {"message": str(exc)}})
            return
        except Exception as exc:
            self._send_json(HTTPStatus.INTERNAL_SERVER_ERROR, {"error": {"message": str(exc)}})
            return
        self.server.metrics.set_tooltree_loaded_packs(len(self.server.runtime.list_toolpacks()))
        self._send_json(HTTPStatus.OK, {"status": "loaded", "toolpack": info.to_dict()})

    def _handle_hub_inspect(self) -> None:
        body = self._read_json_body()
        if body is None:
            return
        repo_id = body.get("repo_id")
        if not isinstance(repo_id, str) or not repo_id.strip():
            self._send_json(
                HTTPStatus.BAD_REQUEST,
                {"error": {"message": "'repo_id' must be a non-empty Hugging Face repository ID"}},
            )
            return
        revision = str(body.get("revision") or "main").strip() or "main"
        token = body.get("token")
        try:
            manifest = self.server.hub_client.fetch_manifest(repo_id.strip(), revision=revision, token=token)
        except ImportError as exc:
            self._send_json(HTTPStatus.SERVICE_UNAVAILABLE, {"error": {"message": str(exc)}})
            return
        except FileNotFoundError as exc:
            self._send_json(HTTPStatus.NOT_FOUND, {"error": {"message": str(exc)}})
            return
        except Exception as exc:
            self._send_json(HTTPStatus.BAD_GATEWAY, {"error": {"message": str(exc)}})
            return

        eng_info = self.server.get_engine_compat_info()
        compatible, reasons = check_manifest_compatibility(manifest, engine_info=eng_info)
        self._send_json(
            HTTPStatus.OK,
            {
                "repo_id": repo_id.strip(),
                "revision": revision,
                "compatible": compatible,
                "reasons": reasons,
                "engine_compat": manifest.get("engine_compat") or {},
                "releases": manifest.get("releases") or {},
                "toolpacks": manifest.get("toolpacks") or {},
                "routers": manifest.get("routers") or {},
            },
        )

    def _handle_hub_install(self) -> None:
        body = self._read_json_body()
        if body is None:
            return
        repo_id = body.get("repo_id")
        branch = body.get("branch")
        if not isinstance(repo_id, str) or not repo_id.strip():
            self._send_json(
                HTTPStatus.BAD_REQUEST,
                {"error": {"message": "'repo_id' must be a non-empty Hugging Face repository ID"}},
            )
            return
        if not isinstance(branch, str) or not branch.strip():
            self._send_json(
                HTTPStatus.BAD_REQUEST,
                {"error": {"message": "'branch' must be a non-empty toolpack branch name"}},
            )
            return

        version = str(body.get("version") or "latest").strip() or "latest"
        revision = str(body.get("revision") or "main").strip() or "main"
        load_now = bool(body.get("load", False))
        token = body.get("token")
        eng_info = self.server.get_engine_compat_info()

        try:
            tp_path = self.server.hub_client.download_toolpack(
                repo_id.strip(),
                branch.strip(),
                version=version,
                token=token,
                revision=revision,
                engine_info=eng_info,
            )
        except ImportError as exc:
            self._send_json(HTTPStatus.SERVICE_UNAVAILABLE, {"error": {"message": str(exc)}})
            return
        except (KeyError, FileNotFoundError) as exc:
            self._send_json(HTTPStatus.NOT_FOUND, {"error": {"message": str(exc)}})
            return
        except ValueError as exc:
            self._send_json(HTTPStatus.UNPROCESSABLE_ENTITY, {"error": {"message": str(exc)}})
            return
        except Exception as exc:
            self._send_json(HTTPStatus.BAD_GATEWAY, {"error": {"message": str(exc)}})
            return

        self.server.register_toolpack_path(tp_path, branch_name=branch.strip())
        loaded_info = None
        if load_now:
            try:
                loaded_info = self.server.runtime.load_toolpack(tp_path)
                self.server.register_toolpack_path(tp_path, branch_name=loaded_info.branch_name)
                self.server.metrics.set_tooltree_loaded_packs(len(self.server.runtime.list_toolpacks()))
            except ValueError as exc:
                self._send_json(HTTPStatus.UNPROCESSABLE_ENTITY, {"error": {"message": str(exc)}})
                return
            except Exception as exc:
                self._send_json(HTTPStatus.INTERNAL_SERVER_ERROR, {"error": {"message": str(exc)}})
                return

        self._send_json(
            HTTPStatus.OK,
            {
                "status": "loaded" if load_now else "installed",
                "repo_id": repo_id.strip(),
                "branch": branch.strip(),
                "version": version,
                "path": str(tp_path.resolve()),
                "loaded": load_now,
                "toolpack": loaded_info.to_dict() if loaded_info is not None else None,
            },
        )

    def _handle_chat_completions(self) -> None:
        body = self._read_json_body()
        if body is None:
            return

        messages = body.get("messages")
        if not isinstance(messages, list) or not messages:
            self._send_json(
                HTTPStatus.BAD_REQUEST,
                {"error": {"message": "'messages' must be a non-empty list of {role, content} objects"}},
            )
            return

        max_tokens = int(body.get("max_tokens", 128))
        max_tokens = max(1, min(2048, max_tokens))
        stream = bool(body.get("stream", False))
        priority = int(body.get("priority", 1))
        use_prefix = bool(body.get("use_prefix_snapshot", True))
        include_telemetry = bool(body.get("include_telemetry", False))
        filter_state = bool(body.get("filter_state", getattr(self.server, "filter_state", False)))
        model_id = str(body.get("model") or self.server.runtime.model_name)

        if filter_state and messages and isinstance(messages[-1], dict) and messages[-1].get("role") == "user":
            st_obj, st_lbl, clean_intent = split_state_and_intent(str(messages[-1].get("content") or ""))
            if st_obj and len(st_obj) > 2:
                active_tps = self.server.runtime.list_toolpacks()
                branch_names = [tp.branch_name for tp in active_tps]
                merged_st: dict[str, Any] = {}
                for bn in branch_names:
                    merged_st.update(filter_state_for_branch(st_obj, bn))
                if merged_st and len(merged_st) < len(st_obj):
                    messages = list(messages[:-1]) + [
                        {**messages[-1], "content": rebuild_user_turn(merged_st, st_lbl, clean_intent)}
                    ]

        if not stream:
            try:
                res = self.server.scheduler.generate(
                    messages=messages,
                    max_tokens=max_tokens,
                    priority=priority,
                    use_prefix_snapshot=use_prefix,
                    include_telemetry=include_telemetry,
                )
            except Exception as exc:
                self._send_json(HTTPStatus.INTERNAL_SERVER_ERROR, {"error": {"message": str(exc)}})
                return

            raw_text = res.text or ""
            msg_obj: dict[str, Any] = {"role": "assistant", "content": raw_text}
            if "<think>" in raw_text:
                import re as _re
                m_th = _re.match(r"^\s*<think>([\s\S]*?)</think>\s*([\s\S]*)$", raw_text)
                if m_th:
                    msg_obj["reasoning_content"] = m_th.group(1).strip()
                    msg_obj["content"] = m_th.group(2).strip()
                elif raw_text.lstrip().startswith("<think>"):
                    msg_obj["reasoning_content"] = raw_text.lstrip()[len("<think>"):].strip()
                    msg_obj["content"] = ""

            payload: dict[str, Any] = {
                "id": res.request_id,
                "object": "chat.completion",
                "created": int(time.time()),
                "model": model_id,
                "choices": [
                    {
                        "index": 0,
                        "message": msg_obj,
                        "finish_reason": res.finish_reason,
                    }
                ],
                "usage": {
                    "prompt_tokens": res.prompt_tokens,
                    "completion_tokens": res.completion_tokens,
                    "total_tokens": res.prompt_tokens + res.completion_tokens,
                },
                "codi_metrics": res.metrics_dict(),
            }
            if include_telemetry:
                payload["codi_telemetry"] = res.telemetry
            self._send_json(HTTPStatus.OK, payload)
            return

        # Streaming SSE response
        self.send_response(HTTPStatus.OK)
        self._send_cors_headers()
        self.send_header("Content-Type", "text/event-stream; charset=utf-8")
        self.send_header("Cache-Control", "no-cache")
        self.send_header("Connection", "close")
        self.end_headers()
        self.close_connection = True

        created = int(time.time())
        sent_role = False
        req_id = f"chatcmpl-{int(time.time() * 1000)}"

        try:
            for chunk in self.server.scheduler.stream(
                messages=messages,
                max_tokens=max_tokens,
                priority=priority,
                use_prefix_snapshot=use_prefix,
                include_telemetry=include_telemetry,
            ):
                if chunk.error:
                    err_evt = {"error": {"message": chunk.error}}
                    self.wfile.write(f"data: {json.dumps(err_evt, ensure_ascii=False)}\n\n".encode("utf-8"))
                    self.wfile.flush()
                    break

                if not chunk.done:
                    delta: dict[str, Any] = {}
                    if not sent_role:
                        delta["role"] = "assistant"
                        sent_role = True
                    if chunk.text_delta:
                        delta["content"] = chunk.text_delta
                    if not delta:
                        continue
                    evt = {
                        "id": req_id,
                        "object": "chat.completion.chunk",
                        "created": created,
                        "model": model_id,
                        "choices": [{"index": 0, "delta": delta, "finish_reason": None}],
                    }
                    self.wfile.write(f"data: {json.dumps(evt, ensure_ascii=False)}\n\n".encode("utf-8"))
                    self.wfile.flush()
                else:
                    res = chunk.result
                    final_evt: dict[str, Any] = {
                        "id": res.request_id if res else req_id,
                        "object": "chat.completion.chunk",
                        "created": created,
                        "model": model_id,
                        "choices": [
                            {
                                "index": 0,
                                "delta": {},
                                "finish_reason": res.finish_reason if res else "stop",
                            }
                        ],
                    }
                    if res is not None:
                        final_evt["usage"] = {
                            "prompt_tokens": res.prompt_tokens,
                            "completion_tokens": res.completion_tokens,
                            "total_tokens": res.prompt_tokens + res.completion_tokens,
                        }
                        final_evt["codi_metrics"] = res.metrics_dict()
                        if include_telemetry:
                            final_evt["codi_telemetry"] = res.telemetry
                    self.wfile.write(f"data: {json.dumps(final_evt, ensure_ascii=False)}\n\n".encode("utf-8"))
                    self.wfile.write(b"data: [DONE]\n\n")
                    self.wfile.flush()
        except (BrokenPipeError, ConnectionResetError):
            pass


def build_arg_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="codi-server — OpenAI-compatible HTTP server for codi-engine")
    ap.add_argument("--model", default=None, help="Path to .bacodi model file (not required with --mock)")
    ap.add_argument("--tokenizer", default="Qwen/Qwen3.5-4B", help="HuggingFace model ID or local tokenizer dir")
    ap.add_argument(
        "--backend",
        default="auto",
        choices=["auto", "cuda", "cpu", "cpu-avx2", "cpu-scalar", "vulkan", "metal"],
        help="Native backend to load (default: auto)",
    )
    ap.add_argument("--device", type=int, default=0, help="GPU device index (default: 0)")
    ap.add_argument("--threads", type=int, default=16, help="CPU threads for CPU backend (default: 16)")
    ap.add_argument("--max-slots", type=int, default=8, help="Max concurrent slots for Continuous Batching (default: 8)")
    ap.add_argument("--host", default="0.0.0.0", help="Bind host (default: 0.0.0.0)")
    ap.add_argument("--port", type=int, default=8080, help="Bind port (default: 8080)")
    ap.add_argument(
        "--api-key",
        default=os.environ.get("CODI_API_KEY", "codi-dev-key"),
        help="API key for Bearer / X-API-Key auth (default: $CODI_API_KEY or 'codi-dev-key')",
    )
    ap.add_argument("--no-auth", action="store_true", help="Disable API key authentication")
    ap.add_argument("--no-trie", action="store_true", help="Disable lossless Trie speculative decoding")
    ap.add_argument("--codi-k", type=int, default=None, help="Override CODI latent steps K (default: model header)")
    ap.add_argument(
        "--toolpack",
        action="append",
        default=[],
        help="Path to .toolpack file to preload at startup (repeatable)",
    )
    ap.add_argument(
        "--toolpacks-dir",
        default=None,
        help="Directory of .toolpack files to expose as toggleable checkboxes in the Web UI",
    )
    ap.add_argument(
        "--router",
        default=None,
        help="Optional CODIRT01 MLP router file (.codirouter) to load at startup",
    )
    ap.add_argument(
        "--no-prose",
        action="store_true",
        help="Block free-form prose at the root router (mask class 0; force tool/escalation branch)",
    )
    ap.add_argument(
        "--filter-state",
        action="store_true",
        help="Filter large Estado/State JSON blocks to active branch-relevant keys before prefill (-5x..-10x prefill)",
    )
    ap.add_argument(
        "--route-margin",
        type=float,
        default=0.0,
        help="Margin-adaptive top-2 routing threshold (e.g. 0.25): activates 2nd pack only when p1 - p2 < margin (default: 0.0).",
    )
    ap.add_argument(
        "--banach-tau",
        type=float,
        default=0.70,
        help="Anytime Adaptive Banach Halting confidence threshold (default: 0.70; 0.0 disables).",
    )
    ap.add_argument("--mock", action="store_true", help="Run lightweight mock runtime (no .bacodi weights needed)")
    return ap


def main(argv: list[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    if not args.mock and not args.model:
        sys.stderr.write("Error: --model es obligatorio (o usá --mock para modo simulación).\n")
        return 2

    runtime = CodiRuntime(
        model_path=args.model,
        tokenizer=args.tokenizer,
        backend=args.backend,
        device_index=args.device,
        threads=args.threads,
        max_slots=args.max_slots,
        enable_trie=not args.no_trie,
        codi_k_override=args.codi_k,
        toolpacks=args.toolpack,
        mock=args.mock,
    )
    if args.router:
        rp = Path(args.router).expanduser()
        if rp.is_dir():
            for rf in sorted(rp.glob("*.codirouter")):
                runtime.load_router(rf)
        else:
            runtime.load_router(rp)
    if args.no_prose:
        rcfg = runtime.get_router_config()
        rcfg.disable_prose = True
        runtime.set_router_config(rcfg)
    metrics = PrometheusMetrics()
    scheduler = ContinuousBatchScheduler(
        runtime,
        metrics,
        banach_tau=float(getattr(args, "banach_tau", 0.70)),
    )
    scheduler.route_margin = float(getattr(args, "route_margin", 0.0) or 0.0)
    scheduler.start()

    api_key = None if args.no_auth else args.api_key
    httpd = CodiHTTPServer((args.host, args.port), runtime, scheduler, metrics, api_key)
    httpd.filter_state = bool(args.filter_state)
    for tp_p in args.toolpack:
        httpd.register_toolpack_path(tp_p)
    if args.toolpacks_dir:
        httpd.toolpacks_dir = Path(args.toolpacks_dir).expanduser().resolve()
        httpd.scan_toolpacks_dir()

    def _shutdown(signum: int, _frame: Any) -> None:
        sys.stderr.write(f"\n[codi-server] Señal {signum} recibida, cerrando...\n")
        raise KeyboardInterrupt

    signal.signal(signal.SIGTERM, _shutdown)

    hw = runtime.hardware_info()
    print(
        f"[codi-server] ONLINE http://{args.host}:{args.port} | "
        f"backend={hw['backend']} model={hw['model']} slots={hw['max_slots']} "
        f"L2={hw['level2_batching']} auth={'ON' if api_key else 'OFF'}",
        flush=True,
    )

    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        httpd.server_close()
        scheduler.stop()
        runtime.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
