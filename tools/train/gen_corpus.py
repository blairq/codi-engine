#!/usr/bin/env python3
"""Generic, domain-agnostic JSONL corpus generator for codi-engine Tool Trees.

Generates balanced training/evaluation JSONL corpora from ANY standard OpenAI
`tools_schema.json` in any language (`es`, `en`, `pt`, etc.) using either:
  1. An OpenAI-compatible teacher LLM endpoint (`--api-base`, `--api-key`, `--model`), OR
  2. Deterministic `--offline-template` mode (zero API key required, ideal for tests
     and instant scaffolding).

Generated categories (all with 0 `<tools>` and 0 default system prompt):
  - Exact tool calls (`<tool_call>\\n<function=...>\\n<parameter=...>...</parameter>\\n</function>\\n</tool_call><|im_end|>`)
    with dynamic `Estado: {...}` / `State: {...}` context.
  - Missing-parameter clarification cases (`--missing-param-fn falta_dato` / `ask_clarification`)
    tagged with `"tool": "<original_tool>"` so `split-tree` assigns them to the right leaf branch.
  - Derivation / escalation cases (`--escalate-fn derivar` / `escalate`).
  - General prose negatives (`kind="prose"`, `branch="prose"`).

Includes n-gram Jaccard near-duplicate filtering and mandatory linear `@@TP` progress reporting.
"""
from __future__ import annotations

import argparse
import copy
import datetime
import json
import math
import os
import random
import re
import struct
import sys
import threading
import time
import unicodedata
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Iterator, Optional, Sequence

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tools.train.corpus_tools import deduplicate_by_jaccard, load_tree_spec
from tools.train.dataset import CHATML_IM_END, CHATML_IM_START


def _tp(msg: str) -> None:
    print(f"@@TP {msg}", flush=True)


# ---------------------------------------------------------------------------
# OpenAI tools_schema.json loader
# ---------------------------------------------------------------------------


def load_tools_schema(path: str | Path) -> list[dict[str, Any]]:
    """Load an OpenAI-style `tools_schema.json` into normalized function definitions.

    Accepts:
      - `[{"type": "function", "function": {"name": ..., "description": ..., "parameters": {...}}}]`
      - `{"tools": [...]}`
      - `[{"name": ..., "description": ..., "parameters": {...}}]`
    """
    p = Path(path).expanduser()
    if not p.is_file():
        raise FileNotFoundError(f"Tools schema file not found: {p}")
    raw = json.loads(p.read_text(encoding="utf-8"))
    if isinstance(raw, dict) and isinstance(raw.get("tools"), list):
        raw_list = raw["tools"]
    elif isinstance(raw, list):
        raw_list = raw
    else:
        raise ValueError("tools_schema.json must be a list of tool definitions or {'tools': [...]}")

    tools: list[dict[str, Any]] = []
    for idx, entry in enumerate(raw_list):
        if not isinstance(entry, dict):
            raise ValueError(f"Invalid tool entry at index {idx}: expected dict")
        fn = entry.get("function") if isinstance(entry.get("function"), dict) else entry
        name = str(fn.get("name") or "").strip()
        if not name:
            raise ValueError(f"Tool entry at index {idx} is missing 'name'")
        params = fn.get("parameters") if isinstance(fn.get("parameters"), dict) else {}
        props = params.get("properties") if isinstance(params.get("properties"), dict) else {}
        required = [str(r) for r in (params.get("required") or []) if str(r) in props]
        tool_entry: dict[str, Any] = {
            "name": name,
            "description": str(fn.get("description") or "").strip(),
            "properties": props,
            "required": required,
        }
        branch = str(fn.get("branch") or entry.get("branch") or "").strip()
        if branch:
            tool_entry["branch"] = branch
        tools.append(tool_entry)
    if not tools:
        raise ValueError("tools_schema.json contains no tool definitions")
    return tools


# ---------------------------------------------------------------------------
# Pre-generation group capacity audit scaled by model hidden_size D (1D)
# ---------------------------------------------------------------------------


def _read_bacodi_hidden_size(bacodi_path: str | Path, fallback: int = 2560) -> int:
    """Read `hidden_size` cleanly from a `.bacodi` header/manifest with safe fallback."""
    try:
        p = Path(bacodi_path).expanduser()
        if not p.is_file() or p.stat().st_size < 256:
            return int(fallback)
        with p.open("rb") as fh:
            hdr = fh.read(256)
            if len(hdr) < 256:
                return int(fallback)
            vals = struct.unpack("<4sIIIQ14Q32s88s", hdr)
            if vals[0] != b"CODI":
                return int(fallback)
            manifest_off = int(vals[5])
            manifest_len = int(vals[6])
            if manifest_off > 0 and manifest_len > 0:
                fh.seek(manifest_off)
                manifest = json.loads(fh.read(manifest_len).decode("utf-8"))
                hs = manifest.get("hidden_size")
                if isinstance(hs, (int, float)) and int(hs) > 0:
                    return int(hs)
            had_off = int(vals[9])
            had_len = int(vals[10])
            if had_off > 0 and had_len >= 32:
                fh.seek(had_off)
                had_hdr = fh.read(32)
                if len(had_hdr) == 32:
                    hvals = struct.unpack("<6IfI", had_hdr)
                    if int(hvals[0]) > 0:
                        return int(hvals[0])
    except Exception:
        pass
    return int(fallback)


def _normalize_tool_entry(entry: dict[str, Any]) -> dict[str, Any]:
    """Normalize either an OpenAI-format tool entry or a pre-normalized tool dict."""
    if "properties" in entry and "name" in entry:
        props = entry.get("properties") if isinstance(entry.get("properties"), dict) else {}
        req = [str(r) for r in (entry.get("required") or []) if str(r) in props]
        return {
            "name": str(entry.get("name") or "").strip(),
            "description": str(entry.get("description") or "").strip(),
            "properties": props,
            "required": req,
            "branch": str(entry.get("branch") or "").strip(),
        }
    fn = entry.get("function") if isinstance(entry.get("function"), dict) else entry
    raw_params = fn.get("parameters")
    if isinstance(raw_params, list):
        props = {str(p): {"type": "string"} for p in raw_params if str(p).strip()}
        req = list(props.keys())
    else:
        params = raw_params if isinstance(raw_params, dict) else {}
        props = params.get("properties") if isinstance(params.get("properties"), dict) else {}
        req = [str(r) for r in (params.get("required") or []) if str(r) in props]
    return {
        "name": str(fn.get("name") or "").strip(),
        "description": str(fn.get("description") or "").strip(),
        "properties": props,
        "required": req,
        "branch": str(fn.get("branch") or entry.get("branch") or "").strip(),
    }


def audit_group_capacity(
    tools: Sequence[dict[str, Any]],
    tree_spec_path: Optional[str | Path] = None,
    model_hidden_size: int = 2560,
) -> dict[str, Any]:
    """Audit tool & parameter counts per group against latent-dim D capacity budgets.

    Calibrated at D=2560 (4B): soft_max_tools=14, hard_max_tools=20,
    soft_max_params=42, hard_max_params=64; scaled by s = (D / 2560.0) ** 1.15.
    """
    d_dim = max(256, int(model_hidden_size or 2560))
    scale = (d_dim / 2560.0) ** 1.15
    soft_max_tools = max(1, int(round(14 * scale)))
    hard_max_tools = max(soft_max_tools + 1, int(round(20 * scale)))
    soft_max_params = max(1, int(round(42 * scale)))
    hard_max_params = max(soft_max_params + 1, int(round(64 * scale)))

    raw_tools: Sequence[Any] = tools.get("tools", []) if isinstance(tools, dict) else tools
    norm_tools = [_normalize_tool_entry(t) for t in raw_tools if isinstance(t, dict)]
    grouped: dict[str, list[dict[str, Any]]] = {}

    if tree_spec_path:
        spec_raw = json.loads(Path(tree_spec_path).expanduser().read_text(encoding="utf-8"))
        by_name = {t["name"]: t for t in norm_tools if t.get("name")}
        assigned: set[str] = set()
        raw_branches = spec_raw.get("branches") if isinstance(spec_raw, dict) else None
        branch_items: list[tuple[str, list[str]]] = []
        if isinstance(raw_branches, dict):
            for bname, bobj in raw_branches.items():
                if isinstance(bobj, dict):
                    branch_items.append((str(bname), [str(x) for x in (bobj.get("tools") or [])]))
                elif isinstance(bobj, list):
                    branch_items.append((str(bname), [str(x) for x in bobj]))
        elif isinstance(raw_branches, list):
            for bobj in raw_branches:
                if isinstance(bobj, dict) and bobj.get("name"):
                    branch_items.append((str(bobj["name"]), [str(x) for x in (bobj.get("tools") or [])]))
        for bname, tnames in branch_items:
            seen_in_b: set[str] = set()
            blist: list[dict[str, Any]] = []
            for tn in tnames:
                if tn in seen_in_b:
                    continue
                seen_in_b.add(tn)
                assigned.add(tn)
                blist.append(by_name.get(tn, {"name": tn, "properties": {}, "required": []}))
            grouped[bname] = blist
        leftovers = [t for t in norm_tools if t.get("name") not in assigned]
        if leftovers:
            grouped["ungrouped"] = leftovers
    else:
        if any(t.get("branch") for t in norm_tools):
            for t in norm_tools:
                b = t.get("branch") or "default"
                grouped.setdefault(b, []).append(t)
        else:
            grouped["default"] = list(norm_tools)

    severity_rank = {"ok": 0, "warn": 1, "high": 2}
    overall_severity = "ok"
    groups_out: list[dict[str, Any]] = []
    warnings: list[str] = []

    for gname, gtools in grouped.items():
        n_tools = len(gtools)
        n_params = sum(len(t.get("properties") or {}) for t in gtools)
        if n_tools > hard_max_tools or n_params > hard_max_params:
            sev = "high"
        elif n_tools > soft_max_tools or n_params > soft_max_params:
            sev = "warn"
        else:
            sev = "ok"

        if severity_rank[sev] > severity_rank[overall_severity]:
            overall_severity = sev

        recommendation = ""
        if sev != "ok":
            suggested_splits = max(
                2,
                math.ceil(n_tools / float(soft_max_tools)),
                math.ceil(n_params / float(soft_max_params)),
            )
            recommendation = (
                f"[{sev.upper()}] Group '{gname}' has {n_tools} tools / {n_params} params "
                f"(budget for D={d_dim}: soft={soft_max_tools} tools / {soft_max_params} params, "
                f"hard={hard_max_tools} tools / {hard_max_params} params). "
                f"Recommend splitting '{gname}' into {suggested_splits} smaller branches."
            )
            warnings.append(recommendation)

        groups_out.append(
            {
                "group": gname,
                "num_tools": n_tools,
                "total_params": n_params,
                "severity": sev,
                "recommendation": recommendation,
            }
        )

    return {
        "model_hidden_size": d_dim,
        "scale_factor": round(scale, 4),
        "budgets": {
            "soft_max_tools": soft_max_tools,
            "hard_max_tools": hard_max_tools,
            "soft_max_params": soft_max_params,
            "hard_max_params": hard_max_params,
        },
        "overall_severity": overall_severity,
        "groups": groups_out,
        "warnings": warnings,
    }


# ---------------------------------------------------------------------------
# Formatting helpers
# ---------------------------------------------------------------------------


def format_tool_call(fn_name: str, params: dict[str, Any]) -> str:
    """Format a deterministic `<tool_call>` XML completion ending with `<|im_end|>`."""
    lines = ["<tool_call>", f"<function={fn_name}>"]
    for k, v in params.items():
        if v is None:
            continue
        if isinstance(v, bool):
            val_str = "true" if v else "false"
        elif isinstance(v, (dict, list)):
            val_str = json.dumps(v, ensure_ascii=False)
        else:
            val_str = str(v)
        lines.append(f"<parameter={k}>{val_str}</parameter>")
    lines.append("</function>")
    lines.append(f"</tool_call>{CHATML_IM_END}")
    return "\n".join(lines)


def _state_label(language: str) -> str:
    lang = (language or "en").strip().lower().replace("-", "_").split("_")[0]
    return "Estado" if lang in ("es", "pt") else "State"


_LANGUAGE_ALIASES: dict[str, str] = {
    "es_arg": "es_ar",
    "es_ar": "es_ar",
    "es": "es",
    "en_us": "en_us",
    "en": "en_us",
    "en_gb": "en_gb",
    "en_uk": "en_gb",
    "pt_br": "pt_br",
    "pt": "pt_br",
}

# Grammar and register only. Never list topic vocabulary here: it would leak into every schema's corpus.
_LANGUAGE_PROFILES: dict[str, str] = {
    "es_ar": (
        "es_ar — español rioplatense de Argentina. Voseo siempre, bien conjugado en imperativo, presente y pronombres; "
        "nunca 'tú' ni 'vosotros'"
    ),
    "es": "es — español neutro de Latinoamérica. Tuteo siempre, bien conjugado; nunca voseo ni 'vosotros'",
    "en_us": "en_us — American English, with US spelling and the usual contractions",
    "en_gb": "en_gb — British English, with UK spelling, phrasing and the usual contractions",
    "pt_br": (
        "pt_br — português do Brasil. 'Você' e imperativo coloquial brasileiro; nunca construções de Portugal nem palavras "
        "em espanhol"
    ),
}

_REGISTER_RULES = (
    "Write as native speakers of exactly this variety talk or text every day: relaxed, plain and correct. "
    "Choose the everyday word used in that country, not the one of another country that shares the language. "
    "Spelling, gender and agreement are always right. No caricature, no slang piled up, no documentation tone, and nothing that "
    "sounds translated"
)


def _language_instruction(lang_code: str) -> str:
    norm = _LANGUAGE_ALIASES.get(lang_code.strip().lower().replace("-", "_"), lang_code.strip().lower())
    return f"{_LANGUAGE_PROFILES.get(norm, f'{lang_code} — the everyday variety of {lang_code}')}. {_REGISTER_RULES}."


def format_chatml_prompt(user_message: str, state: Optional[dict[str, Any]], language: str) -> str:
    """Build a clean ChatML user prompt (0 `<tools>`, 0 default system prompt)."""
    if state:
        prefix = f"{_state_label(language)}: {json.dumps(state, ensure_ascii=False)}\n"
    else:
        prefix = ""
    return f"{CHATML_IM_START}user\n{prefix}{user_message.strip()}{CHATML_IM_END}\n{CHATML_IM_START}assistant\n"


# ---------------------------------------------------------------------------
# Schema-driven synthetic value & state generator (100% domain-agnostic)
# ---------------------------------------------------------------------------

_STRING_POOLS: dict[str, dict[str, list[str]]] = {
    "en": {
        "title": [
            "Design review",
            "Architecture sync",
            "Sprint planning",
            "Budget check-in",
            "Quarterly roadmap",
            "Onboarding session",
            "Release retrospective",
            "Security audit",
            "API walkthrough",
            "Customer demo",
            "Infra triage",
            "Weekly standup",
        ],
        "date": [
            "2026-05-01",
            "2026-05-04",
            "2026-05-08",
            "2026-05-12",
            "2026-05-15",
            "2026-05-19",
            "2026-05-22",
        ],
        "time": [
            "08:30",
            "09:00",
            "09:45",
            "10:15",
            "11:00",
            "13:30",
            "14:00",
            "15:15",
            "16:00",
            "17:30",
            "18:00",
            "19:15",
        ],
        "channel": ["master", "music", "voice", "alerts", "ambient", "headphones"],
        "repo": ["api-core", "web-client", "cli-tools", "infra-ops", "docs-site", "worker-svc"],
        "branch": ["feat/auth", "fix/timeout", "chore/deps", "release/v2", "perf/cache", "docs/guide"],
        "query": ["open issues", "recent logs", "active alerts", "pending reviews", "build status", "error spike"],
        "name": ["alpha", "beta", "gamma", "delta", "staging", "canary", "primary", "backup"],
    },
    "es": {
        "title": [
            "Revisión de diseño",
            "Sync de arquitectura",
            "Planificación de sprint",
            "Control de presupuesto",
            "Hoja de ruta trimestral",
            "Sesión de inducción",
            "Retrospectiva de release",
            "Auditoría de seguridad",
            "Recorrido de API",
            "Demo con cliente",
            "Triaje de infraestructura",
            "Daily semanal",
        ],
        "date": [
            "2026-05-01",
            "2026-05-04",
            "2026-05-08",
            "2026-05-12",
            "2026-05-15",
            "2026-05-19",
            "2026-05-22",
        ],
        "time": [
            "08:30",
            "09:00",
            "09:45",
            "10:15",
            "11:00",
            "13:30",
            "14:00",
            "15:15",
            "16:00",
            "17:30",
            "18:00",
            "19:15",
        ],
        "channel": ["master", "music", "voice", "alerts", "ambient", "headphones"],
        "repo": ["api-core", "web-client", "cli-tools", "infra-ops", "docs-site", "worker-svc"],
        "branch": ["feat/auth", "fix/timeout", "chore/deps", "release/v2", "perf/cache", "docs/guide"],
        "query": ["incidencias abiertas", "logs recientes", "alertas activas", "revisiones pendientes", "estado de build", "picos de error"],
        "name": ["alfa", "beta", "gamma", "delta", "staging", "canary", "principal", "respaldo"],
    },
    "pt": {
        "title": [
            "Revisão de design",
            "Sync de arquitetura",
            "Planejamento de sprint",
            "Revisão de orçamento",
            "Roadmap trimestral",
            "Sessão de integração",
            "Retrospectiva de release",
            "Auditoria de segurança",
            "Revisão de API",
            "Demo para cliente",
            "Triagem de infra",
            "Daily semanal",
        ],
        "date": [
            "2026-05-01",
            "2026-05-04",
            "2026-05-08",
            "2026-05-12",
        ],
        "time": ["08:30", "09:00", "10:15", "11:00", "14:00", "15:30", "16:45", "18:00"],
        "channel": ["master", "music", "voice", "alerts", "ambient", "headphones"],
        "repo": ["api-core", "web-client", "cli-tools", "infra-ops", "docs-site", "worker-svc"],
        "branch": ["feat/auth", "fix/timeout", "chore/deps", "release/v2", "perf/cache", "docs/guide"],
        "query": ["issues abertas", "logs recentes", "alertas ativos", "revisões pendentes", "status de build"],
        "name": ["alfa", "beta", "gama", "delta", "staging", "canary", "principal", "reserva"],
    },
}

_LANG_TEMPLATES: dict[str, dict[str, Any]] = {
    "en": {
        "tool_phrasings": [
            "Please run {action} with {kv_text}.",
            "Can you handle {action} using {kv_text}?",
            "Go ahead and {action}: {kv_text}.",
            "I need to {action} ({kv_text}).",
            "Execute {action} right now — {kv_text}.",
            "Could you take care of {action} for {kv_text}?",
            "Quick request: {action} with {kv_text}.",
            "Update via {action} setting {kv_text}.",
            "Apply {action} now using {kv_text}.",
            "Perform {action} with parameters {kv_text}.",
            "Help me {action}: {kv_text}.",
            "Trigger {action} — details are {kv_text}.",
            "Switch/configure {action} so that {kv_text}.",
            "Schedule or apply {action} with {kv_text}.",
            "Do {action} immediately with {kv_text}.",
            "Let's {action}, specifically {kv_text}.",
        ],
        "missing_phrasings": [
            "Please {action} with {kv_text}, thanks.",
            "Can you {action} ({kv_text})?",
            "I want to {action} right now, using {kv_text}.",
            "Go ahead and {action} for {kv_text}.",
            "Could you trigger {action} — {kv_text}?",
            "Quick task: {action} with {kv_text}.",
            "Run {action} for me ({kv_text}).",
            "Help me {action} using {kv_text}.",
        ],
        "missing_no_other": [
            "Please {action} for me.",
            "Can you run {action} right now?",
            "I need to {action}.",
            "Go ahead and trigger {action}.",
            "Could you handle {action}?",
            "Help me execute {action}.",
        ],
        "missing_question": "Which value should I use for '{param}' in {tool}?",
        "missing_state_question": "I can't find '{val}' among the available options. Which one should I use?",
        "escalate_prompts": [
            ("Compare our last three architecture proposals and draft a risk mitigation plan.", "multi_step_analysis"),
            ("Design a complete disaster-recovery strategy across three cloud regions with cost estimates.", "complex_planning"),
            ("Audit our microservice dependencies and recommend an incremental migration roadmap.", "deep_reasoning"),
            ("Write a formal post-mortem summarizing root causes, timeline, and organizational action items.", "long_form_synthesis"),
            ("Analyze quarterly capacity trends and forecast hardware procurement for next year.", "forecasting_required"),
            ("Review this compliance checklist and produce an executive summary for legal counsel.", "policy_review"),
            ("Evaluate trade-offs between event sourcing and CRUD for our billing ledger.", "architecture_tradeoff"),
            ("Draft a multi-team rollout checklist covering feature flags, canary metrics, and rollback criteria.", "cross_team_plan"),
            ("Investigate why latency spikes only during end-of-month batch settlements and propose fixes.", "root_cause_investigation"),
            ("Prepare an RFC comparing zero-trust mesh solutions with latency and operational overhead.", "rfc_authoring"),
            ("Synthesize customer feedback from support tickets into prioritized product themes.", "qualitative_synthesis"),
            ("Build a negotiation brief outlining SLA tiers, escalation paths, and renewal terms.", "business_strategy"),
            ("Design an A/B testing framework with statistical power calculations and guardrail metrics.", "experimental_design"),
            ("Create a training curriculum for new backend engineers spanning four weeks.", "curriculum_design"),
            ("Formulate a benchmark methodology to compare three distributed storage engines.", "benchmark_design"),
            ("Diagnose recurring memory fragmentation across worker pods and outline a profiling plan.", "deep_diagnostics"),
            ("Draft a vendor evaluation matrix with weighted scoring for observability platforms.", "vendor_evaluation"),
            ("Propose a data retention and anonymization policy compliant with international standards.", "governance_policy"),
            ("Refactor this legacy monolith decomposition plan into quarterly deliverables.", "roadmap_decomposition"),
            ("Explain how to align SLO budgets across product, platform, and incident-response teams.", "org_slo_alignment"),
        ],
        "prose_pairs": [
            ("What is the difference between TCP and UDP?", "TCP is connection-oriented and guarantees ordered, reliable delivery, whereas UDP is connectionless and prioritizes low latency over reliability."),
            ("Why is the sky blue during a clear day?", "Short blue wavelengths of sunlight scatter more strongly off air molecules in the atmosphere than longer red wavelengths, a process called Rayleigh scattering."),
            ("Explain what a hash table does in one sentence.", "A hash table maps keys to array buckets via a hash function to provide average O(1) lookup, insertion, and deletion."),
            ("What is the capital of Japan?", "The capital of Japan is Tokyo."),
            ("How does binary search achieve logarithmic time complexity?", "Binary search halves the remaining sorted search interval on every comparison, completing in at most log2(N) steps."),
            ("Give me a concise definition of idempotency in APIs.", "An operation is idempotent if executing it multiple times produces the same final state as executing it once."),
            ("What does ACID stand for in databases?", "ACID stands for Atomicity, Consistency, Isolation, and Durability."),
            ("How many bytes are in a kibibyte?", "One kibibyte equals 1,024 bytes."),
            ("Briefly explain what a deadlock is.", "A deadlock occurs when two or more processes wait indefinitely for resources held by each other."),
            ("What is the boiling point of water at sea level?", "At standard sea-level atmospheric pressure, water boils at 100 degrees Celsius (212 degrees Fahrenheit)."),
            ("Why do we use version control systems like Git?", "Version control tracks history, enables parallel branching and collaboration, and lets teams revert safely when bugs appear."),
            ("What is the difference between concurrency and parallelism?", "Concurrency structures multiple tasks to make progress over overlapping periods, while parallelism executes multiple tasks simultaneously on separate hardware cores."),
            ("Name three common lossless compression algorithms.", "Common lossless algorithms include DEFLATE (gzip), Zstandard (zstd), and LZMA."),
            ("What is a foreign key in a relational database?", "A foreign key is a column or set of columns referencing the primary key of another table to enforce referential integrity."),
            ("Why is HTTPS preferred over plain HTTP?", "HTTPS encrypts traffic with TLS, authenticating the server and preventing eavesdropping or tampering in transit."),
            ("Explain big-O notation briefly.", "Big-O notation describes an upper bound on how an algorithm's time or memory usage grows as input size increases."),
            ("What is a unit test?", "A unit test verifies the behavior of a small, isolated piece of code such as a single function or class."),
            ("How does garbage collection help programmers?", "Garbage collection automatically reclaims heap memory that is no longer reachable, reducing memory leaks and dangling pointers."),
            ("What is the role of DNS on the internet?", "DNS translates human-readable domain names into IP addresses that network routers use to deliver packets."),
            ("What makes a prime number special?", "A prime number is an integer greater than 1 whose only positive divisors are 1 and itself."),
            ("Why do solid-state drives outperform spinning hard disks?", "SSDs use flash memory with no moving mechanical parts, providing much lower seek latency and higher random I/O throughput."),
            ("What is a RESTful API?", "A RESTful API exposes resources over HTTP using stateless requests and standard verbs such as GET, POST, PUT, and DELETE."),
            ("How does memoization speed up recursive functions?", "Memoization caches results of previous function calls so repeated subproblems are returned directly instead of recomputed."),
            ("What is the purpose of an index in SQL?", "An index maintains an auxiliary lookup structure that speeds up queries and joins at the cost of extra storage and write overhead."),
            ("Explain latency versus throughput.", "Latency measures the time taken to complete a single operation, while throughput measures how many operations finish per unit of time."),
            ("What is a container image?", "A container image is a lightweight, immutable package bundling an application with its libraries, runtime, and configuration."),
            ("Why do floating-point numbers sometimes show rounding errors?", "Binary IEEE-754 floating-point cannot represent every base-10 fraction exactly, introducing tiny rounding differences."),
            ("What is the Fibonacci sequence?", "The Fibonacci sequence starts with 0 and 1, and each subsequent term equals the sum of the two preceding terms."),
            ("How does a CDN improve website performance?", "A CDN caches static and edge assets on servers geographically close to users, reducing round-trip latency."),
            ("What is semantic versioning?", "Semantic versioning uses MAJOR.MINOR.PATCH numbers to signal breaking changes, backward-compatible features, and bug fixes."),
            ("What does CPU cache locality mean?", "Cache locality refers to accessing memory addresses close in time (temporal) or space (spatial) so data stays in fast CPU caches."),
            ("Why are cryptographic hash functions one-way?", "They are designed to be computationally infeasible to invert, meaning you cannot recover the original input from the digest alone."),
            ("What is a webhook?", "A webhook is an HTTP callback triggered automatically by an event in one system to notify another system in real time."),
            ("How do you describe a directed acyclic graph?", "A directed acyclic graph (DAG) is a graph with directed edges and no cycles, commonly used for build pipelines and schedulers."),
            ("What is rate limiting used for?", "Rate limiting caps the number of requests a client can make in a time window to protect services from overload or abuse."),
            ("What is the difference between a process and a thread?", "A process has its own isolated memory space, whereas threads within the same process share memory and file descriptors."),
            ("Explain what JSON is.", "JSON (JavaScript Object Notation) is a lightweight, text-based data interchange format built on key-value objects and ordered arrays."),
            ("What is the purpose of a load balancer?", "A load balancer distributes incoming client traffic across multiple backend servers to improve availability and throughput."),
            ("Why do compilers perform dead-code elimination?", "Removing unreachable or unused code shrinks binary size and can unlock further optimization passes."),
            ("What is a regular expression?", "A regular expression is a concise pattern syntax used to match, extract, or replace structured substrings within text."),
        ],
    },
    "es": {
        "tool_phrasings": [
            "Por favor ejecutá {action} con {kv_text}.",
            "¿Podés hacer {action} usando {kv_text}?",
            "Dale, aplicá {action}: {kv_text}.",
            "Necesito {action} ({kv_text}).",
            "Corré {action} ahora mismo — {kv_text}.",
            "¿Te encargás de {action} para {kv_text}?",
            "Pedido rápido: {action} con {kv_text}.",
            "Actualizá mediante {action} fijando {kv_text}.",
            "Aplicá {action} ahora usando {kv_text}.",
            "Realizá {action} con parámetros {kv_text}.",
            "Ayudame a {action}: {kv_text}.",
            "Dispará {action}, los datos son {kv_text}.",
            "Configurá {action} dejando {kv_text}.",
            "Registrá o aplicá {action} con {kv_text}.",
            "Hacé {action} de inmediato con {kv_text}.",
            "Vamos a {action}, puntualmente {kv_text}.",
        ],
        "missing_phrasings": [
            "Por favor {action} con {kv_text}, gracias.",
            "¿Podés {action} ({kv_text})?",
            "Quiero {action} ahora mismo usando {kv_text}.",
            "Dale, ejecutá {action} para {kv_text}.",
            "¿Podrías disparar {action} — {kv_text}?",
            "Tarea rápida: {action} con {kv_text}.",
            "Corré {action} por mí ({kv_text}).",
            "Ayudame a {action} con {kv_text}.",
        ],
        "missing_no_other": [
            "Por favor ejecutá {action}.",
            "¿Podés correr {action} ahora?",
            "Necesito hacer {action}.",
            "Dale, dispará {action}.",
            "¿Te encargás de {action}?",
            "Ayudame a ejecutar {action}.",
        ],
        "missing_question": "¿Qué valor querés usar para '{param}' en {tool}?",
        "missing_state_question": "No encuentro '{val}' entre las opciones disponibles. ¿Cuál querés usar?",
        "escalate_prompts": [
            ("Compará nuestras últimas tres propuestas de arquitectura y redactá un plan de mitigación de riesgos.", "analisis_multietapa"),
            ("Diseñá una estrategia completa de recuperación ante desastres en tres regiones con estimación de costos.", "planificacion_compleja"),
            ("Auditá las dependencias entre microservicios y proponé una hoja de ruta de migración gradual.", "razonamiento_profundo"),
            ("Escribí un post-mortem formal resumiendo causa raíz, línea de tiempo y acciones por equipo.", "sintesis_extensa"),
            ("Analizá la tendencia trimestral de capacidad y proyectá compras de hardware para el año próximo.", "proyeccion_capacidad"),
            ("Revisá este checklist de cumplimiento y prepará un resumen ejecutivo para legales.", "revision_politicas"),
            ("Evaluá ventajas y desventajas entre event sourcing y CRUD para nuestro libro contable.", "tradeoff_arquitectura"),
            ("Armá un checklist multi-equipo de despliegue con feature flags, métricas canary y rollback.", "plan_transversal"),
            ("Investigá por qué la latencia sube solo en cierres de fin de mes y proponé correcciones.", "investigacion_causa_raiz"),
            ("Prepará un RFC comparando soluciones de red zero-trust con su costo operativo.", "redaccion_rfc"),
            ("Sintetizá los reclamos de soporte del trimestre en temas priorizados de producto.", "sintesis_cualitativa"),
            ("Redactá un documento de negociación con niveles de SLA, escalamiento y renovación.", "estrategia_comercial"),
            ("Diseñá un framework de pruebas A/B con cálculo de potencia estadística y métricas de resguardo.", "diseno_experimental"),
            ("Creá un plan de capacitación de cuatro semanas para nuevos ingenieros backend.", "diseno_curricular"),
            ("Formulá una metodología de benchmark para comparar tres motores de almacenamiento distribuido.", "diseno_benchmark"),
            ("Diagnosticá la fragmentación de memoria recurrente en workers y armá un plan de profiling.", "diagnostico_profundo"),
            ("Armá una matriz ponderada de evaluación de proveedores de observabilidad.", "evaluacion_proveedores"),
            ("Proponé una política de retención y anonimización de datos acorde a estándares internacionales.", "politica_gobernanza"),
            ("Dividí este plan de descomposición de monolito en entregables trimestrales.", "planificacion_roadmap"),
            ("Explicá cómo alinear presupuestos de SLO entre producto, plataforma y respuesta a incidentes.", "alineacion_slo"),
        ],
        "prose_pairs": [
            ("¿Cuál es la diferencia entre TCP y UDP?", "TCP está orientado a conexión y garantiza entrega ordenada y confiable, mientras que UDP es sin conexión y prioriza baja latencia."),
            ("¿Por qué el cielo se ve azul en un día despejado?", "Las longitudes de onda cortas (azules) de la luz solar se dispersan mucho más en las moléculas del aire que las rojas, fenómeno llamado dispersión de Rayleigh."),
            ("Explicá qué hace una tabla hash en una oración.", "Una tabla hash asigna claves a posiciones de un arreglo mediante una función hash para lograr búsquedas e inserciones en O(1) promedio."),
            ("¿Cuál es la capital de Japón?", "La capital de Japón es Tokio."),
            ("¿Cómo logra la búsqueda binaria complejidad logarítmica?", "La búsqueda binaria descarta la mitad del intervalo ordenado en cada comparación, terminando en a lo sumo log2(N) pasos."),
            ("Definí brevemente idempotencia en APIs.", "Una operación es idempotente si ejecutarla varias veces produce el mismo estado final que ejecutarla una sola vez."),
            ("¿Qué significan las siglas ACID en bases de datos?", "ACID significa Atomicidad, Consistencia, Aislamiento y Durabilidad."),
            ("¿Cuántos bytes tiene un kibibyte?", "Un kibibyte equivale a 1.024 bytes."),
            ("Explicá brevemente qué es un deadlock.", "Un deadlock ocurre cuando dos o más procesos esperan indefinidamente recursos bloqueados entre sí."),
            ("¿A qué temperatura hierve el agua al nivel del mar?", "A presión atmosférica estándar al nivel del mar, el agua hierve a 100 grados Celsius."),
            ("¿Por qué usamos control de versiones como Git?", "El control de versiones registra el historial, facilita el trabajo en ramas paralelas y permite revertir cambios de forma segura."),
            ("¿Qué diferencia hay entre concurrencia y paralelismo?", "La concurrencia organiza múltiples tareas para avanzar en intervalos superpuestos; el paralelismo las ejecuta simultáneamente en núcleos distintos."),
            ("Nombrá tres algoritmos comunes de compresión sin pérdida.", "Tres algoritmos habituales sin pérdida son DEFLATE (gzip), Zstandard (zstd) y LZMA."),
            ("¿Qué es una clave foránea en una base relacional?", "Es una columna o conjunto de columnas que referencia la clave primaria de otra tabla para garantizar integridad referencial."),
            ("¿Por qué se prefiere HTTPS sobre HTTP?", "HTTPS cifra el tráfico con TLS, autentica al servidor y evita interceptación o modificación en tránsito."),
            ("Explicá brevemente la notación Big-O.", "La notación Big-O expresa una cota superior del crecimiento en tiempo o memoria de un algoritmo al crecer la entrada."),
            ("¿Qué es una prueba unitaria?", "Una prueba unitaria verifica el comportamiento de una unidad pequeña y aislada de código, como una función o clase."),
            ("¿Cómo ayuda la recolección de basura a los programadores?", "Libera automáticamente memoria del heap que dejó de ser alcanzable, reduciendo fugas y punteros colgantes."),
            ("¿Qué función cumple el DNS en Internet?", "El DNS traduce nombres de dominio legibles por humanos a direcciones IP usadas por la red."),
            ("¿Qué define a un número primo?", "Un número primo es un entero mayor que 1 cuyos únicos divisores positivos son 1 y sí mismo."),
            ("¿Por qué un SSD es más rápido que un disco rígido mecánico?", "Los SSD usan memoria flash sin partes móviles, ofreciendo latencias de acceso mucho menores y mayor I/O aleatorio."),
            ("¿Qué es una API RESTful?", "Es una API que expone recursos sobre HTTP con peticiones sin estado y verbos estándar como GET, POST, PUT y DELETE."),
            ("¿Cómo acelera la memoización a una función recursiva?", "Guarda en caché los resultados ya calculados para devolver subproblemas repetidos sin volver a computarlos."),
            ("¿Para qué sirve un índice en SQL?", "Un índice mantiene una estructura auxiliar de búsqueda que acelera consultas y joins a cambio de espacio adicional."),
            ("Explicá latencia frente a throughput.", "La latencia mide cuánto tarda una operación individual; el throughput mide cuántas operaciones se completan por unidad de tiempo."),
            ("¿Qué es una imagen de contenedor?", "Es un paquete liviano e inmutable que agrupa una aplicación junto con sus librerías, runtime y configuración."),
            ("¿Por qué los números de punto flotante muestran pequeños errores de redondeo?", "El formato binario IEEE-754 no puede representar exactamente todas las fracciones decimales."),
            ("¿Qué es la sucesión de Fibonacci?", "Comienza con 0 y 1, y cada término siguiente es la suma de los dos anteriores."),
            ("¿Cómo mejora una CDN el rendimiento de un sitio web?", "Cachea recursos cerca geográficamente de los usuarios, reduciendo la latencia de red."),
            ("¿Qué es el versionado semántico?", "Usa números MAYOR.MENOR.PARCHE para indicar cambios incompatibles, nuevas funciones compatibles y correcciones."),
            ("¿Qué significa localidad de caché en CPU?", "Es el acceso a datos cercanos en tiempo o memoria para maximizar los aciertos en las cachés rápidas del procesador."),
            ("¿Por qué las funciones hash criptográficas son unidireccionales?", "Están diseñadas para que resulte computacionalmente inviable reconstruir la entrada original a partir del resumen."),
            ("¿Qué es un webhook?", "Es una llamada HTTP automática disparada por un evento en un sistema para notificar a otro en tiempo real."),
            ("¿Qué es un grafo acíclico dirigido (DAG)?", "Es un grafo con aristas dirigidas y sin ciclos, muy usado en pipelines y planificadores de tareas."),
            ("¿Para qué sirve el rate limiting?", "Limita cuántas solicitudes puede hacer un cliente en una ventana de tiempo para proteger el servicio."),
            ("¿En qué se diferencian un proceso y un hilo?", "Un proceso tiene espacio de memoria aislado, mientras que los hilos de un mismo proceso comparten memoria."),
            ("Explicá qué es JSON.", "JSON es un formato ligero de intercambio de datos basado en texto con objetos clave-valor y listas ordenadas."),
            ("¿Cuál es la función de un balanceador de carga?", "Distribuye el tráfico entrante entre varios servidores backend para mejorar disponibilidad y capacidad."),
            ("¿Por qué los compiladores eliminan código muerto?", "Quitar código inalcanzable reduce el tamaño del binario y habilita más optimizaciones."),
            ("¿Qué es una expresión regular?", "Es una sintaxis compacta de patrones para buscar, extraer o reemplazar subcadenas estructuradas en texto."),
        ],
    },
    "pt": {
        "tool_phrasings": [
            "Por favor execute {action} com {kv_text}.",
            "Você pode fazer {action} usando {kv_text}?",
            "Aplique {action}: {kv_text}.",
            "Preciso {action} ({kv_text}).",
            "Dispare {action} agora — {kv_text}.",
            "Pode cuidar de {action} para {kv_text}?",
            "Pedido rápido: {action} com {kv_text}.",
            "Atualize via {action} definindo {kv_text}.",
            "Configure {action} deixando {kv_text}.",
            "Realize {action} com os parâmetros {kv_text}.",
            "Me ajude a {action}: {kv_text}.",
            "Rode {action} imediatamente com {kv_text}.",
        ],
        "missing_phrasings": [
            "Por favor {action} com {kv_text}.",
            "Pode fazer {action} ({kv_text})?",
            "Quero {action} agora usando {kv_text}.",
            "Execute {action} para {kv_text}.",
            "Me ajude a {action} usando {kv_text}.",
            "Tarefa rápida: {action} com {kv_text}.",
        ],
        "missing_no_other": [
            "Por favor execute {action}.",
            "Pode rodar {action} agora?",
            "Preciso fazer {action}.",
            "Dispare {action} por favor.",
            "Pode cuidar de {action}?",
        ],
        "missing_question": "Qual valor devo usar para '{param}' em {tool}?",
        "missing_state_question": "Não encontrei '{val}' entre as opções disponíveis. Qual devo usar?",
        "escalate_prompts": [
            ("Compare nossas três propostas de arquitetura e escreva um plano de mitigação de riscos.", "analise_multietapa"),
            ("Desenhe uma estratégia completa de recuperação de desastres em três regiões com custos.", "planejamento_complexo"),
            ("Audite dependências de microsserviços e proponha um roadmap incremental de migração.", "raciocinio_profundo"),
            ("Escreva um post-mortem formal com causa raiz, linha do tempo e ações por equipe.", "sintese_extensa"),
            ("Analise tendências trimestrais de capacidade e projete compras de hardware.", "projecao_capacidade"),
            ("Prepare um RFC comparando soluções zero-trust com latência e custo operacional.", "redacao_rfc"),
            ("Avalie vantagens e desvantagens entre event sourcing e CRUD para nosso sistema financeiro.", "tradeoff_arquitectura"),
            ("Monte um checklist multi-equipe de deploy com feature flags, métricas canary e rollback.", "plano_transversal"),
            ("Investigue por que a latência aumenta no fechamento mensal e proponha correções.", "investigacao_causa_raiz"),
            ("Crie um plano de treinamento de quatro semanas para novos engenheiros backend.", "plano_treinamento"),
        ],
        "prose_pairs": [
            ("Qual é a diferença entre TCP e UDP?", "TCP é orientado a conexão e garante entrega ordenada e confiável; UDP não tem conexão e prioriza baixa latência."),
            ("Qual é a capital do Japão?", "A capital do Japão é Tóquio."),
            ("O que significa ACID em bancos de dados?", "ACID significa Atomicidade, Consistência, Isolamento e Durabilidade."),
            ("Quantos bytes existem em um kibibyte?", "Um kibibyte equivale a 1.024 bytes."),
            ("Explique brevemente o que é um deadlock.", "Um deadlock ocorre quando dois ou mais processos aguardam indefinidamente recursos retidos uns pelos outros."),
            ("O que é uma API RESTful?", "Uma API RESTful expõe recursos via HTTP usando requisições sem estado e verbos como GET, POST, PUT e DELETE."),
            ("Por que o céu é azul em um dia limpo?", "Os comprimentos de onda curtos (azuis) da luz solar sofrem mais espalhamento Rayleigh nas moléculas do ar do que os vermelhos."),
            ("O que é idempotência em APIs?", "Uma operação é idempotente quando executá-la várias vezes produz o mesmo estado final que executá-la uma única vez."),
            ("Por que usamos controle de versão como o Git?", "O controle de versão registra o histórico, permite trabalho paralelo em branches e facilita reverter mudanças com segurança."),
            ("Qual é a diferença entre concorrência e paralelismo?", "Concorrência organiza várias tarefas em intervalos sobrepostos; paralelismo executa tarefas simultaneamente em núcleos distintos."),
            ("Para que serve um índice em SQL?", "Um índice mantém uma estrutura auxiliar que acelera consultas e joins ao custo de espaço extra."),
            ("O que é um webhook?", "Um webhook é uma chamada HTTP automática disparada por um evento em um sistema para notificar outro em tempo real."),
        ],
    },
}


def _lang_pack(language: str) -> tuple[str, dict[str, Any], dict[str, list[str]]]:
    code = (language or "en").strip().lower().replace("-", "_").split("_")[0]
    if code not in _LANG_TEMPLATES:
        code = "en"
    return code, _LANG_TEMPLATES[code], _STRING_POOLS.get(code, _STRING_POOLS["en"])


def _numeric_coverage_grid(lo: float, hi: float, is_int: bool) -> list[int | float]:
    """Build a deterministic boundary + interior coverage grid respecting [lo, hi] and negatives."""
    if hi < lo:
        hi = lo + (10 if is_int else 10.0)
    span = float(hi - lo)
    candidates = [
        lo,
        hi,
        lo + 0.5 * span,
        lo + 0.1 * span,
        lo + 0.8 * span,
        lo + 0.25 * span,
        lo + 0.65 * span,
    ]
    if lo <= 0.0 <= hi:
        candidates.append(0.0)
    if lo < 0.0 < hi:
        candidates.append(0.5 * lo)
        candidates.append(0.5 * hi)

    grid: list[int | float] = []
    seen: set[int | float] = set()
    if is_int:
        lo_i = int(math.ceil(lo)) if math.ceil(lo) <= math.floor(hi) else int(round(lo))
        hi_i = int(math.floor(hi)) if math.ceil(lo) <= math.floor(hi) else int(round(hi))
        for val in candidates:
            iv = max(lo_i, min(hi_i, int(round(val))))
            if iv not in seen:
                seen.add(iv)
                grid.append(iv)
        return grid

    prec = 3 if span <= 0.5 else (2 if span <= 20.0 else 1)
    for val in candidates:
        fv = round(max(lo, min(hi, float(val))), prec)
        if fv < lo:
            fv = lo
        elif fv > hi:
            fv = hi
        if fv not in seen:
            seen.add(fv)
            grid.append(fv)
    return grid


def _synthesize_param_value(
    pname: str,
    pspec: dict[str, Any],
    rng: random.Random,
    pools: dict[str, list[str]],
    variant_idx: int,
) -> Any:
    if isinstance(pspec.get("enum"), list) and pspec["enum"]:
        choices = pspec["enum"]
        return choices[variant_idx % len(choices)]

    ptype = str(pspec.get("type") or "string").lower()
    if ptype == "boolean":
        return bool((variant_idx % 2) == 0)
    if ptype == "integer":
        lo = float(pspec.get("minimum", 1))
        hi = float(pspec.get("maximum", 100))
        grid = _numeric_coverage_grid(lo, hi, is_int=True)
        if variant_idx < len(grid) or (variant_idx % 3 != 2):
            return grid[variant_idx % len(grid)]
        lo_i = int(grid[0])
        hi_i = int(grid[1]) if len(grid) > 1 else lo_i
        return rng.randint(min(lo_i, hi_i), max(lo_i, hi_i))
    if ptype == "number":
        lo = float(pspec.get("minimum", 0.0))
        hi = float(pspec.get("maximum", 100.0))
        if hi < lo:
            hi = lo + 10.0
        grid = _numeric_coverage_grid(lo, hi, is_int=False)
        if variant_idx < len(grid) or (variant_idx % 3 != 2):
            return grid[variant_idx % len(grid)]
        span = hi - lo
        prec = 3 if span <= 0.5 else (2 if span <= 20.0 else 1)
        return max(lo, min(hi, round(rng.uniform(lo, hi), prec)))
    if ptype == "array":
        item_spec = pspec.get("items") if isinstance(pspec.get("items"), dict) else {"type": "string"}
        n_items = rng.randint(1, 2)
        return [_synthesize_param_value(pname, item_spec, rng, pools, variant_idx + j) for j in range(n_items)]

    # String synthesis matched loosely by common parameter name stems
    low = pname.lower()
    for key, pool in pools.items():
        if key in low:
            return pool[variant_idx % len(pool)]
    if "id" in low:
        return f"{low}-{rng.randint(100, 999)}"
    if "path" in low or "file" in low:
        return f"/workspace/{low}_{rng.randint(1, 30)}.txt"
    return f"{pname}_{rng.randint(10, 999)}"


_DATE_OR_TIME_RE = re.compile(r"\d{4}-\d{2}-\d{2}|\d{2}:\d{2}")


def _synthesize_dynamic_state(
    tools: Sequence[dict[str, Any]],
    focus_tool: Optional[dict[str, Any]],
    rng: random.Random,
    pools: dict[str, list[str]],
    step_idx: int,
    selected_params: Optional[dict[str, Any]] = None,
) -> dict[str, Any]:
    """Build a realistic dynamic `State`/`Estado` JSON object with randomized list sizes & key order."""
    items: list[tuple[str, Any]] = []
    candidate_tools = [focus_tool] if focus_tool else list(tools[:2])
    entity_list_added = False

    for t in candidate_tools:
        if not t:
            continue
        props = t["properties"]
        keys = list(props.keys())
        rng.shuffle(keys)
        if selected_params:
            # Prioritize parameters present in selected_params so list grounding matches cleanly
            keys.sort(key=lambda k: 0 if k in selected_params else 1)
            # Re-shuffle within the selected_params subset so entity key choice varies
            sel_count = sum(1 for k in keys if k in selected_params)
            if sel_count > 1:
                head = keys[:sel_count]
                rng.shuffle(head)
                keys = head + keys[sel_count:]

        for k in keys[:4]:
            ps = props[k]
            ptype = str(ps.get("type") or "string").lower()
            has_enum = isinstance(ps.get("enum"), list) and bool(ps["enum"])

            if not entity_list_added and (ptype == "string" or has_enum):
                target_val: Optional[str] = None
                if selected_params is not None:
                    raw_v = selected_params.get(k)
                    if isinstance(raw_v, str) and raw_v.strip():
                        target_val = raw_v.strip()
                else:
                    synth = _synthesize_param_value(k, ps, rng, pools, step_idx + 3)
                    if isinstance(synth, str) and synth.strip():
                        target_val = synth.strip()

                if target_val is not None and not _DATE_OR_TIME_RE.fullmatch(target_val):
                    list_size = rng.randint(2, 6)
                    candidates: list[str] = [target_val]
                    seen_low = {target_val.lower()}
                    if has_enum:
                        for ev in ps["enum"]:
                            s_ev = str(ev).strip()
                            if s_ev and s_ev.lower() not in seen_low:
                                candidates.append(s_ev)
                                seen_low.add(s_ev.lower())
                    attempts = 0
                    while len(candidates) < list_size and attempts < 24:
                        cand = _synthesize_param_value(k, ps, rng, pools, step_idx + 7 + attempts)
                        s_cand = str(cand).strip()
                        if s_cand and s_cand.lower() not in seen_low:
                            candidates.append(s_cand)
                            seen_low.add(s_cand.lower())
                        attempts += 1
                    while len(candidates) < list_size:
                        fallback = f"{k}_alt_{len(candidates) + rng.randint(10, 99)}"
                        if fallback.lower() not in seen_low:
                            candidates.append(fallback)
                            seen_low.add(fallback.lower())
                    rng.shuffle(candidates)

                    if (step_idx + rng.randint(0, 2)) % 4 == 0:
                        ent_list: Any = [
                            {"id": f"e{idx + 1}", "name": val}
                            for idx, val in enumerate(candidates)
                        ]
                    else:
                        ent_list = candidates
                    items.append((f"available_{k}s", ent_list))
                    entity_list_added = True
                    continue

            if has_enum:
                items.append((f"active_{k}", rng.choice(ps["enum"])))
            elif ptype == "boolean":
                items.append((k, bool(rng.randint(0, 1))))
            elif ptype in ("integer", "number"):
                lo = float(ps.get("minimum", 0))
                hi = float(ps.get("maximum", 100))
                if hi < lo:
                    hi = lo + 10
                if ptype == "integer":
                    lo_i = int(math.ceil(lo)) if math.ceil(lo) <= math.floor(hi) else int(round(lo))
                    hi_i = int(math.floor(hi)) if math.ceil(lo) <= math.floor(hi) else int(round(hi))
                    items.append((f"current_{k}", rng.randint(min(lo_i, hi_i), max(lo_i, hi_i))))
                else:
                    items.append((f"current_{k}", round(rng.uniform(lo, hi), 2)))
            else:
                items.append((f"last_{k}", _synthesize_param_value(k, ps, rng, pools, step_idx + 3)))
        if len(items) >= 3:
            break

    if not items:
        items = [
            ("session_id", f"s-{rng.randint(100, 999)}"),
            ("mode", rng.choice(["normal", "focus", "quiet"])),
        ]

    rng.shuffle(items)
    return dict(items)


def _humanize_tool_name(name: str) -> str:
    return re.sub(r"[_\-]+", " ", name).strip()


def _format_kv_natural(params: dict[str, Any], language: str) -> str:
    sep = " y " if language == "es" else (" e " if language == "pt" else " and ")
    parts = []
    for k, v in params.items():
        if isinstance(v, bool):
            v_str = ("true" if v else "false") if language == "en" else ("sí" if v else "no")
        else:
            v_str = str(v)
        parts.append(f"{_humanize_tool_name(k)} {v_str}")
    if len(parts) <= 1:
        return parts[0] if parts else ""
    return ", ".join(parts[:-1]) + sep + parts[-1]


# ---------------------------------------------------------------------------
# Offline template generators
# ---------------------------------------------------------------------------


def _generate_tool_examples_offline(
    tools: Sequence[dict[str, Any]],
    per_tool: int,
    language: str,
    rng: random.Random,
) -> list[dict[str, Any]]:
    lang, pack, pools = _lang_pack(language)
    phrasings: list[str] = pack["tool_phrasings"]
    rows: list[dict[str, Any]] = []
    total = max(1, len(tools) * per_tool)
    done = 0
    for tool in tools:
        tname = tool["name"]
        props = tool["properties"]
        req = list(tool["required"])
        opt = [k for k in props if k not in req]
        action_variants = [_humanize_tool_name(tname)]
        if tool["description"]:
            short_desc = tool["description"].rstrip(".").split(".")[0].strip()
            if 4 <= len(short_desc) <= 64:
                action_variants.append(short_desc[0].lower() + short_desc[1:])

        param_use_count: dict[str, int] = {k: 0 for k in props}
        target_opt = min(per_tool, max(1, math.ceil(0.40 * per_tool))) if per_tool > 0 else 0
        opt_schedule: dict[str, set[int]] = {}
        for opt_idx, k in enumerate(opt):
            opt_schedule[k] = {
                ((j * per_tool) // target_opt + opt_idx) % per_tool
                for j in range(target_opt)
            } if target_opt > 0 else set()

        for i in range(per_tool):
            params: dict[str, Any] = {}
            for k in req:
                params[k] = _synthesize_param_value(k, props[k], rng, pools, param_use_count[k])
                param_use_count[k] += 1
            # Guarantee >= 35% (target ~40%) inclusion for every optional parameter
            for k in opt:
                if i in opt_schedule[k]:
                    params[k] = _synthesize_param_value(k, props[k], rng, pools, param_use_count[k])
                    param_use_count[k] += 1

            state = _synthesize_dynamic_state(tools, tool, rng, pools, i, selected_params=params)
            action = action_variants[i % len(action_variants)]
            kv_text = _format_kv_natural(params, lang) if params else action
            tmpl = phrasings[i % len(phrasings)]
            utterance = tmpl.format(action=action, kv_text=kv_text)
            prompt = format_chatml_prompt(utterance, state, lang)
            completion = format_tool_call(tname, params)
            rows.append(
                {
                    "prompt": prompt,
                    "completion": completion,
                    "kind": "tool",
                    "tool": tname,
                    "category": "tool",
                    "user_text": f"{_state_label(lang)}: {json.dumps(state, ensure_ascii=False)}\n{utterance}",
                    "state": state,
                }
            )
            done += 1
            if done % max(1, total // 20) == 0 or done == total:
                _tp(f'hecho={done} total={total} unidad=items detalle="{tname} ({i + 1}/{per_tool})"')
    return rows


def _generate_missing_examples_offline(
    tools: Sequence[dict[str, Any]],
    missing_per_tool: int,
    missing_param_fn: str,
    language: str,
    rng: random.Random,
) -> list[dict[str, Any]]:
    if missing_per_tool <= 0 or not missing_param_fn:
        _tp('hecho=1 total=1 unidad=items detalle="Missing-param generation skipped"')
        return []

    lang, pack, pools = _lang_pack(language)
    phrasings: list[str] = pack["missing_phrasings"]
    no_other_phrasings: list[str] = pack["missing_no_other"]
    q_tmpl: str = pack["missing_question"]

    eligible = [t for t in tools if t["required"] or t["properties"]]
    total = max(1, len(eligible) * missing_per_tool)
    done = 0
    rows: list[dict[str, Any]] = []

    for tool in eligible:
        tname = tool["name"]
        props = tool["properties"]
        req = list(tool["required"]) or list(props.keys())
        action = _humanize_tool_name(tname)

        for i in range(missing_per_tool):
            omitted = req[i % len(req)]
            kept_params = {
                k: _synthesize_param_value(k, props[k], rng, pools, i + 7)
                for k in req
                if k != omitted
            }
            state = _synthesize_dynamic_state(tools, tool, rng, pools, i + 11, selected_params=kept_params)
            if kept_params:
                kv_text = _format_kv_natural(kept_params, lang)
                utterance = phrasings[i % len(phrasings)].format(action=action, kv_text=kv_text)
            else:
                utterance = no_other_phrasings[i % len(no_other_phrasings)].format(action=action)

            question = q_tmpl.format(param=omitted, tool=tname)
            completion = format_tool_call(
                missing_param_fn,
                {"missing": omitted, "question": question},
            )
            prompt = format_chatml_prompt(utterance, state, lang)
            rows.append(
                {
                    "prompt": prompt,
                    "completion": completion,
                    "kind": "tool",
                    "tool": tname,
                    "called_function": missing_param_fn,
                    "category": "missing_param",
                    "user_text": f"{_state_label(lang)}: {json.dumps(state, ensure_ascii=False)}\n{utterance}",
                    "state": state,
                }
            )
            done += 1
            if done % max(1, total // 10) == 0 or done == total:
                _tp(f'hecho={done} total={total} unidad=items detalle="missing({tname})"')
    if not eligible:
        _tp('hecho=1 total=1 unidad=items detalle="No tools with parameters"')
    return rows


def _generate_escalate_examples_offline(
    tools: Sequence[dict[str, Any]],
    escalate_count: int,
    escalate_fn: str,
    language: str,
    rng: random.Random,
) -> list[dict[str, Any]]:
    if escalate_count <= 0 or not escalate_fn:
        _tp('hecho=1 total=1 unidad=items detalle="Escalation generation skipped"')
        return []

    lang, pack, pools = _lang_pack(language)
    base_items: list[tuple[str, str]] = list(pack["escalate_prompts"])
    suffix_en = ["Please include concrete milestones.", "Summarize trade-offs clearly.", "Highlight top risks first.", "Provide an executive view."]
    suffix_es = ["Incluí hitos concretos.", "Resumí compromisos claramente.", "Destacá los riesgos principales.", "Agregá una vista ejecutiva."]
    suffix_pt = ["Inclua marcos concretos.", "Resuma os trade-offs.", "Destaque os principais riscos.", "Adicione uma visão executiva."]
    suffixes = suffix_es if lang == "es" else (suffix_pt if lang == "pt" else suffix_en)

    rows: list[dict[str, Any]] = []
    for i in range(escalate_count):
        utt, reason = base_items[i % len(base_items)]
        if i >= len(base_items):
            utt = f"{utt} {suffixes[(i // len(base_items) - 1) % len(suffixes)]}"
        state = _synthesize_dynamic_state(tools, None, rng, pools, i + 23)
        prompt = format_chatml_prompt(utt, state, lang)
        completion = format_tool_call(escalate_fn, {"reason": reason})
        rows.append(
            {
                "prompt": prompt,
                "completion": completion,
                "kind": "tool",
                "tool": escalate_fn,
                "called_function": escalate_fn,
                "category": "escalate",
                "user_text": f"{_state_label(lang)}: {json.dumps(state, ensure_ascii=False)}\n{utt}",
                "state": state,
            }
        )
        if (i + 1) % max(1, escalate_count // 10) == 0 or (i + 1) == escalate_count:
            _tp(f'hecho={i + 1} total={escalate_count} unidad=items detalle="{escalate_fn}"')
    return rows


def _generate_prose_examples_offline(
    tools: Sequence[dict[str, Any]],
    prose_count: int,
    language: str,
    rng: random.Random,
) -> list[dict[str, Any]]:
    if prose_count <= 0:
        _tp('hecho=1 total=1 unidad=items detalle="Prose generation skipped"')
        return []

    lang, pack, pools = _lang_pack(language)
    pairs: list[tuple[str, str]] = list(pack["prose_pairs"])
    prefixes_en = ["Briefly: ", "In simple terms, ", "Quick question: ", "Could you clarify: "]
    prefixes_es = ["Brevemente: ", "En términos simples, ", "Consulta rápida: ", "¿Podés aclarar: "]
    prefixes_pt = ["Brevemente: ", "Em termos simples, ", "Pergunta rápida: ", "Pode esclarecer: "]
    prefixes = prefixes_es if lang == "es" else (prefixes_pt if lang == "pt" else prefixes_en)

    rows: list[dict[str, Any]] = []
    for i in range(prose_count):
        q, ans = pairs[i % len(pairs)]
        if i >= len(pairs):
            pref = prefixes[(i // len(pairs) - 1) % len(prefixes)]
            q = f"{pref}{q[0].lower() + q[1:]}"
        # Mix stateful and stateless prose so router handles both cleanly
        state = _synthesize_dynamic_state(tools, None, rng, pools, i + 41) if (i % 2 == 0) else None
        prompt = format_chatml_prompt(q, state, lang)
        user_txt = (
            f"{_state_label(lang)}: {json.dumps(state, ensure_ascii=False)}\n{q}" if state else q
        )
        rows.append(
            {
                "prompt": prompt,
                "completion": f"{ans}{CHATML_IM_END}",
                "kind": "prose",
                "branch": "prose",
                "category": "prose",
                "user_text": user_txt,
            }
        )
        if (i + 1) % max(1, prose_count // 10) == 0 or (i + 1) == prose_count:
            _tp(f'hecho={i + 1} total={prose_count} unidad=items detalle="prose"')
    return rows


# ---------------------------------------------------------------------------
# OpenAI-compatible teacher LLM mode
# ---------------------------------------------------------------------------


def _resolve_teacher_model(
    api_base: str,
    api_key: str,
    requested_model: str,
    timeout: float = 10.0,
) -> str:
    """Query {api_base}/models and auto-select the active served model if requested_model is missing."""
    req_m = (requested_model or "").strip()
    url = api_base.rstrip("/") + "/models"
    headers = {"Accept": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    try:
        req = urllib.request.Request(url, headers=headers, method="GET")
        with urllib.request.urlopen(req, timeout=min(float(timeout), 10.0)) as resp:
            body = json.loads(resp.read().decode("utf-8", errors="replace"))
        served = [
            str(m.get("id") or "").strip()
            for m in (body.get("data") or [])
            if isinstance(m, dict) and str(m.get("id") or "").strip()
        ]
        if served:
            if req_m and req_m in served:
                return req_m
            chosen = served[0]
            print(
                f"[gen_corpus] Teacher model '{req_m or '(empty)'}' not in {url} "
                f"(served: {served}) -> auto-using '{chosen}'",
                flush=True,
            )
            return chosen
    except Exception:
        pass
    return req_m


_LOGGED_CMPL_FALLBACK: bool = False


def _fmt_eta(elapsed: float, done: int, total: int) -> str:
    if done <= 0 or total <= done:
        return "0s"
    rem = (elapsed / done) * (total - done)
    return f"{rem / 60.0:.1f} min" if rem >= 90 else f"{rem:.0f}s"


def _call_openai_chat(
    *,
    api_base: str,
    api_key: str,
    model: str,
    system_prompt: str,
    user_prompt: str,
    temperature: float = 0.7,
    max_tokens: int = 2048,
    timeout: float = 180.0,
    retries: int = 2,
    extra_body: Optional[dict[str, Any]] = None,
) -> str:
    url = api_base.rstrip("/") + "/chat/completions"
    payload = {
        "model": model,
        "temperature": float(temperature),
        "max_tokens": int(max_tokens),
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
        **(extra_body or {}),
    }
    data = json.dumps(payload).encode("utf-8")
    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"

    last_err: str = ""
    for _attempt in range(max(1, int(retries) + 1)):
        req = urllib.request.Request(url, data=data, headers=headers, method="POST")
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                body = json.loads(resp.read().decode("utf-8"))
                return str(body["choices"][0]["message"]["content"] or "")
        except urllib.error.HTTPError as exc:
            detail = ""
            try:
                detail = exc.read().decode("utf-8", errors="replace").strip()[:400]
            except Exception:
                pass
            if exc.code == 400 and any(k in detail.lower() for k in ("tokenizer_mode", "chat_template", "native chat encoding")):
                # Automatic fallback to /v1/completions with ChatML (skip empty thinking block so JSON starts immediately)
                global _LOGGED_CMPL_FALLBACK
                if not _LOGGED_CMPL_FALLBACK:
                    print("[gen_corpus] Info: endpoint usa /v1/completions (ChatML directo sin <think>) para mayor velocidad.", flush=True)
                    _LOGGED_CMPL_FALLBACK = True
                cmpl_url = api_base.rstrip("/") + "/completions"
                cmpl_prompt = (
                    f"{CHATML_IM_START}system\n{system_prompt}{CHATML_IM_END}\n"
                    f"{CHATML_IM_START}user\n{user_prompt}{CHATML_IM_END}\n"
                    f"{CHATML_IM_START}assistant\n<think>\n</think>\n["
                )
                cmpl_data = json.dumps({
                    "model": model,
                    "prompt": cmpl_prompt,
                    "temperature": float(temperature),
                    "max_tokens": int(max_tokens),
                    "stop": [CHATML_IM_END],
                }).encode("utf-8")
                try:
                    creq = urllib.request.Request(cmpl_url, data=cmpl_data, headers=headers, method="POST")
                    with urllib.request.urlopen(creq, timeout=timeout) as cresp:
                        cbody = json.loads(cresp.read().decode("utf-8"))
                        return "[" + str(cbody["choices"][0]["text"] or "")
                except Exception as cexc:
                    last_err = f"HTTP 400 chat ({detail}); /completions fallback also failed: {cexc}"
                    continue
            last_err = f"HTTP {exc.code} {exc.reason}" + (f" — {detail}" if detail else "")
        except (urllib.error.URLError, TimeoutError, KeyError, json.JSONDecodeError) as exc:
            last_err = str(exc)
    raise RuntimeError(f"OpenAI-compatible teacher request failed ({url}, model='{model}'): {last_err}")


def _extract_json_array(text: str) -> list[dict[str, Any]]:
    text = re.sub(r"<think>[\s\S]*?</think>", "", text or "").strip()
    if text.startswith("[") or re.match(r"^```(?:json)?\s*\[", text):
        m = re.search(r"\[.*\]", text, re.DOTALL)
        if m:
            try:
                parsed = json.loads(m.group(0))
                if isinstance(parsed, list):
                    return [x for x in parsed if isinstance(x, dict)]
            except json.JSONDecodeError:
                pass
    # Salvage complete JSON objects from a truncated array response
    dec = json.JSONDecoder()
    items: list[dict[str, Any]] = []
    pos = text.find("{")
    while pos != -1 and pos < len(text):
        try:
            obj, end = dec.raw_decode(text, pos)
            if isinstance(obj, dict):
                items.append(obj)
            pos = text.find("{", end)
        except json.JSONDecodeError:
            pos = text.find("{", pos + 1)
    if items:
        return items
    raise ValueError("Teacher response did not contain a valid JSON array or objects")


def _build_teacher_coverage_hint(tool: dict[str, Any]) -> str:
    """Build a concise, domain-agnostic schema coverage instruction for teacher LLM prompts (1A)."""
    props = tool.get("properties") or {}
    req = set(tool.get("required") or [])
    opt = [k for k in props if k not in req]
    hints: list[str] = []

    num_specs: list[str] = []
    bool_params: list[str] = []
    enum_params: list[str] = []
    for k, ps in props.items():
        if not isinstance(ps, dict):
            continue
        if isinstance(ps.get("enum"), list) and ps["enum"]:
            enum_params.append(f"{k}={ps['enum']}")
        ptype = str(ps.get("type") or "").lower()
        if ptype == "boolean":
            bool_params.append(k)
        elif ptype in ("integer", "number"):
            lo = ps.get("minimum")
            hi = ps.get("maximum")
            if lo is not None or hi is not None:
                num_specs.append(f"{k}[{lo}..{hi}]")
            else:
                num_specs.append(k)

    if num_specs:
        hints.append(
            "Numeric coverage (" + ", ".join(num_specs) + "): cover minimum/maximum extremes, "
            "negative/zero values when allowed, and intermediate decimal/interior values; "
            "mix explicit numbers with natural-language intensity or degree expressions in user_message."
        )
    if bool_params:
        hints.append(
            "Boolean coverage (" + ", ".join(bool_params) + "): include both true and false roughly 50/50 across examples."
        )
    if enum_params:
        hints.append("Enum coverage: cycle evenly across all allowed values (" + "; ".join(enum_params) + ").")
    if opt:
        hints.append(
            f"Optional parameters ({', '.join(opt)}): explicitly include each optional parameter in at least 35% of examples."
        )
    return "\n".join(hints)


_TOOL_CALL_FN_RE = re.compile(r"<function=([^>\n]+)>")
_TOOL_CALL_PARAM_RE = re.compile(r"<parameter=([^>\n]+)>(.*?)</parameter>", re.DOTALL)
_ENTITY_DICT_KEYS = ("name", "nombre", "title", "titulo", "id")


def _parse_tool_call_from_completion(completion: str) -> tuple[str, dict[str, str]]:
    fn_m = _TOOL_CALL_FN_RE.search(completion or "")
    fn_name = fn_m.group(1).strip() if fn_m else ""
    params: dict[str, str] = {}
    for pm in _TOOL_CALL_PARAM_RE.finditer(completion or ""):
        params[pm.group(1).strip()] = pm.group(2).strip()
    return fn_name, params


def _extract_utterance_from_row(row: dict[str, Any]) -> str:
    ut = str(row.get("user_text") or "").strip()
    if not ut:
        p = str(row.get("prompt") or "")
        start_tok = f"{CHATML_IM_START}user\n"
        end_tok = f"{CHATML_IM_END}"
        if start_tok in p:
            p = p.split(start_tok, 1)[1]
        if end_tok in p:
            p = p.split(end_tok, 1)[0]
        ut = p.strip()
    if "\n" in ut:
        first_line, rest = ut.split("\n", 1)
        if re.match(r"^(State|Estado)\s*:\s*\{", first_line.strip()):
            return rest.strip()
    return ut


def _shuffle_state_dict(state: dict[str, Any], rng: random.Random) -> dict[str, Any]:
    """Deep-copy a state dict and randomize entity list ordering + top-level key insertion order (1C)."""
    cloned = copy.deepcopy(state)
    items = list(cloned.items())
    for _, val in items:
        if isinstance(val, list) and len(val) > 1:
            rng.shuffle(val)
    rng.shuffle(items)
    return dict(items)


def _match_entity_in_list(val: str, items: Sequence[Any]) -> Optional[int]:
    """Return index of matching entity item (str or dict with name/nombre/title/titulo/id), or None."""
    needle = val.strip().lower()
    if not needle:
        return None
    for idx, item in enumerate(items):
        if isinstance(item, str):
            if item.strip().lower() == needle:
                return idx
        elif isinstance(item, dict):
            for ek in _ENTITY_DICT_KEYS:
                ev = item.get(ek)
                if isinstance(ev, str) and ev.strip().lower() == needle:
                    return idx
    return None


_FREE_TEXT_PARAM_RE = re.compile(r"(^|_)(title|text|message|body|description|notes?|version|revision|query|prompt)$")


def _lookup_params(tool: dict[str, Any]) -> list[str]:
    """Required parameters naming something that must already exist (an id, a service).

    Enum values are valid by schema and free text is new by nature: "I can't find it" makes no sense for them.
    """
    return [
        k for k in tool["required"]
        if not (tool["properties"].get(k) or {}).get("enum") and not _FREE_TEXT_PARAM_RE.search(k)
    ]


def _generate_state_grounding_contrastive_pairs(
    tool_rows: Sequence[dict[str, Any]],
    missing_param_fn: str,
    language: str,
    rng: random.Random,
    ratio: float,
    required_by_tool: Optional[dict[str, Sequence[str]]] = None,
) -> list[dict[str, Any]]:
    """Build entity-missing-from-state contrastive pairs without extra API calls (1B).

    Scans `tool_rows` whose `state` has an entity list (`list[str]` or `list[dict]`) matching
    a string parameter in the tool call, clones up to `int(len(tool_rows) * ratio)` (stratified
    across tools), removes the matched entity from the cloned `state` list, and emits a
    `missing_state_entity` clarification via `missing_param_fn`.
    """
    if not tool_rows or not missing_param_fn or float(ratio) <= 0.0:
        return []
    target_total = int(len(tool_rows) * float(ratio))
    if target_total <= 0:
        return []

    by_tool: dict[str, list[tuple[dict[str, Any], str, str, str]]] = {}
    for row in tool_rows:
        state = row.get("state")
        if not isinstance(state, dict) or not state:
            continue
        fn_name, params = _parse_tool_call_from_completion(str(row.get("completion") or ""))
        if not params:
            continue
        tname = str(row.get("tool") or fn_name or "").strip()
        if not tname:
            continue

        best_match: Optional[tuple[str, str, str, int]] = None
        for skey, sval in state.items():
            if not isinstance(sval, list) or not sval:
                continue
            for pk, pv in params.items():
                if not isinstance(pv, str) or not pv.strip():
                    continue
                # Asking back about an optional extra is worse than running the call without it.
                if required_by_tool is not None and pk not in required_by_tool.get(tname, ()):
                    continue
                if pv.strip().lower() in ("true", "false"):
                    continue
                if _match_entity_in_list(pv, sval) is not None:
                    score = 1 if len(sval) >= 2 else 0
                    if best_match is None or score > best_match[3]:
                        best_match = (skey, pk, pv, score)
        if best_match is not None:
            skey, pk, pv, _ = best_match
            by_tool.setdefault(tname, []).append((row, skey, pk, pv))

    if not by_tool:
        return []

    tool_keys = sorted(by_tool.keys())
    rng.shuffle(tool_keys)
    for tk in tool_keys:
        rng.shuffle(by_tool[tk])

    selected: list[tuple[dict[str, Any], str, str, str]] = []
    cursors = {tk: 0 for tk in tool_keys}
    while len(selected) < target_total:
        progressed = False
        for tk in tool_keys:
            if len(selected) >= target_total:
                break
            cands = by_tool[tk]
            idx = cursors[tk]
            if idx < len(cands):
                selected.append(cands[idx])
                cursors[tk] = idx + 1
                progressed = True
        if not progressed:
            break

    out_rows: list[dict[str, Any]] = []
    for row, skey, pk, pv in selected:
        row_lang = str(row.get("language") or language or "en")
        _, pack, _ = _lang_pack(row_lang)
        utterance = _extract_utterance_from_row(row)
        if not utterance:
            continue

        cloned_state = copy.deepcopy(row["state"])
        target_list = cloned_state.get(skey)
        if not isinstance(target_list, list):
            continue
        cloned_state[skey] = [
            item for item in target_list
            if _match_entity_in_list(pv, [item]) is None
        ]
        cloned_state = _shuffle_state_dict(cloned_state, rng)

        tname = str(row.get("tool") or "").strip()
        question = pack["missing_state_question"].format(val=pv, param=pk, tool=tname)
        prompt = format_chatml_prompt(utterance, cloned_state, row_lang)
        completion = format_tool_call(missing_param_fn, {"missing": pk, "question": question})
        out_row: dict[str, Any] = {
            "prompt": prompt,
            "completion": completion,
            "kind": "tool",
            "tool": tname,
            "called_function": missing_param_fn,
            "category": "missing_state_entity",
            "user_text": f"{_state_label(row_lang)}: {json.dumps(cloned_state, ensure_ascii=False)}\n{utterance}",
            "state": cloned_state,
        }
        if row.get("language"):
            out_row["language"] = row["language"]
        out_rows.append(out_row)

    return out_rows


# Batches stay small so a truncated or malformed reply costs a few rows, not a whole tool.
_TEACHER_BATCH = 12
_TEACHER_ROUNDS = 4

# One register per batch: a single generic prompt collapses into "Set X to Y" phrasing.
_TEACHER_STYLES: tuple[str, ...] = (
    "dry orders, 3 to 8 words",
    "relaxed spoken orders, 5 to 12 words",
    "a mix of questions and favours, 5 to 14 words",
    "the problem or the reason in a few words and then the order, 8 to 16 words",
    "in a hurry: straight to the point, 3 to 7 words",
    "a mix: some orders, some questions, some with a bit of context, 4 to 16 words",
)

_MAGNITUDE_WORDS_RE = re.compile(
    r"\b(mitad|media|medio|cuarto|hora|horas|m[aá]xim\w*|m[ií]nim\w*|tope|cero|todo|un[ao]?|uma?|par|dos|tres|cuatro|cinco|seis|"
    r"siete|ocho|nueve|diez|doce|quince|veinte|treinta|cuarenta|cincuenta|sesenta|setenta|ochenta|noventa|cien|segundos?|"
    r"half|quarter|couple|pair|hours?|max\w*|min\w*|full|zero|one|two|three|four|five|six|seven|eight|nine|ten|twelve|fifteen|"
    r"twenty|thirty|forty|fifty|sixty|seventy|eighty|ninety|hundred|seconds?|metade|meia|meio|duas|dois|tr[eê]s|quatro|sete|oito|nove|dez|quinze|vinte|trinta|quarenta|cinquenta|sessenta|"
    r"setenta|oitenta|noventa|cem)\b",
    re.I,
)


def _fold(text: str) -> str:
    """Lowercase, accent-free, separator-free text for tolerant value lookups."""
    norm = unicodedata.normalize("NFKD", text.lower())
    return re.sub(r"[\s_\-]+", " ", "".join(c for c in norm if not unicodedata.combining(c))).strip()


def _internal_wording(tools: Sequence[dict[str, Any]], utterance: str, spoken: dict[str, list[str]]) -> bool:
    """True when the text shows identifiers a user cannot know: tool or field names, code quotes, unspoken raw values.

    `spoken` maps each enum value to the ways people say it; a raw value is fine only if it is one of them.
    """
    if "`" in utterance:
        return True
    low = utterance.lower()

    def has(word: str) -> bool:
        return re.search(rf"(?<![\w-]){re.escape(word.lower())}(?![\w-])", low) is not None

    for tool in tools:
        if has(tool["name"]):
            return True
        for name, spec in tool["properties"].items():
            if "_" in name and has(name):
                return True
            for value in map(str, spec.get("enum") or []):
                if not has(value):
                    continue
                forms = spoken.get(value)
                if "_" in value or (forms and not any(has(f) and value.lower() in f.lower() for f in forms)):
                    return True
    return False


def _validate_teacher_call(tool: dict[str, Any], utterance: str, params: dict[str, Any]) -> tuple[Optional[dict[str, Any]], str]:
    """Return `(clean_params, "")`, or `(None, reason)` when the label is not supported by schema and text."""
    props, required = tool["properties"], list(tool["required"])
    params = {k: v for k, v in params.items() if v is not None and v != ""}
    unknown = [k for k in params if k not in props]
    if unknown:
        return None, "unknown_param"
    if any(k not in params for k in required):
        return None, "missing_required"
    text = _fold(utterance)
    # Internal identifiers in the text mean the teacher described the API instead of speaking.
    if tool["name"].lower() in utterance.lower() or any("_" in k and k.lower() in utterance.lower() for k in props):
        return None, "leaks_api_name"

    clean: dict[str, Any] = {}
    for k, v in params.items():
        spec = props[k]
        ptype = str(spec.get("type") or "string").lower()
        if isinstance(spec.get("enum"), list) and spec["enum"]:
            if v not in spec["enum"]:
                return None, "bad_enum"
        elif ptype == "boolean":
            if not isinstance(v, bool):
                return None, "bad_type"
        elif ptype in ("integer", "number"):
            if isinstance(v, bool) or not isinstance(v, (int, float)) or (ptype == "integer" and float(v) != int(v)):
                return None, "bad_type"
            if v < spec.get("minimum", v) or v > spec.get("maximum", v):
                return None, "out_of_range"
            v = int(v) if float(v) == int(v) else v
            digits = f"{abs(v):g}"
            if not re.search(rf"(?<!\d){re.escape(digits)}(?!\d)", utterance.replace(",", ".")) and not _MAGNITUDE_WORDS_RE.search(utterance):
                return None, "ungrounded_number"
        elif ptype == "string":
            v = str(v).strip()
            desc = str(spec.get("description") or "")
            if "YYYY-MM-DD" in desc:
                m = re.fullmatch(r"(\d{4})-(\d{2})-(\d{2})", v)
                if not m:
                    return None, "bad_date"
                try:
                    datetime.date(*(int(g) for g in m.groups()))
                except ValueError:
                    return None, "bad_date"
                if v not in utterance and not (m.group(1) in utterance and re.search(rf"(?<!\d)0?{int(m.group(3))}(?!\d)", utterance)):
                    return None, "ungrounded_date"
            elif "HH:MM" in desc:
                m = re.fullmatch(r"([01]\d|2[0-3]):([0-5]\d)", v)
                if not m:
                    return None, "bad_time"
                hour = int(m.group(1))
                if not re.search(rf"(?<!\d)0?({hour}|{hour % 12 or 12})(?!\d)", utterance) and not re.search(r"mediod[ií]a|medianoche|meio[- ]dia|meia[- ]noite|midday|noon|midnight", utterance, re.I):
                    return None, "ungrounded_time"
            elif _fold(v) not in text:
                return None, "ungrounded_string"
        clean[k] = v
    # Keep schema order so equal calls always serialize identically.
    return {k: clean[k] for k in props if k in clean}, ""


def _teacher_rounds(
    label: str,
    want: int,
    make_prompt: Any,
    accept: Any,
    ask: Any,
    concurrency: int,
    judge: Any = None,
) -> list[Any]:
    """Collect `want` accepted items, re-asking for the shortfall.

    `accept(item)` returns a row or None; `judge(rows)` returns the rows that survive a blind second reading.
    """
    kept: list[Any] = []
    seen: set[str] = set()
    for rnd in range(_TEACHER_ROUNDS):
        short = want - len(kept)
        if short <= 0:
            break
        n_batches = max(1, math.ceil(short * 1.25 / _TEACHER_BATCH))
        avoid = [r["utterance"] for r in kept[-12:]]
        size = min(_TEACHER_BATCH, math.ceil(short * 1.25 / n_batches) + 2)  # do not pay for 12 when 1 is missing
        prompts = [make_prompt(size, rnd * 7 + b, avoid) for b in range(n_batches)]
        with ThreadPoolExecutor(max_workers=max(1, concurrency)) as ex:
            replies = list(ex.map(lambda text: ask(text, limit=160 * size + 100), prompts))
        fresh: list[Any] = []
        for raw in replies:
            try:
                items = _extract_json_array(raw)
            except ValueError:
                continue  # an unusable batch is re-asked in the next round
            for item in items:
                row = accept(item)
                key = _fold(row["utterance"]) if row else ""
                if row and key and key not in seen:
                    seen.add(key)
                    fresh.append(row)
        if judge and fresh:
            chunks = [fresh[i:i + _TEACHER_BATCH] for i in range(0, len(fresh), _TEACHER_BATCH)]
            with ThreadPoolExecutor(max_workers=max(1, concurrency)) as ex:
                fresh = [row for part in ex.map(judge, chunks) for row in part]
        kept.extend(fresh)
    if len(kept) < want:
        print(f"[gen_corpus] WARNING {label}: only {len(kept)}/{want} valid examples after {_TEACHER_ROUNDS} rounds", flush=True)
    return kept[:want]


def _generate_with_teacher_api(
    *,
    tools: Sequence[dict[str, Any]],
    per_tool: int | dict[str, int],
    missing_per_tool: int | dict[str, int],
    escalate_count: int,
    prose_count: int | dict[str, int],
    missing_param_fn: str,
    escalate_fn: str,
    language: str,
    api_base: str,
    api_key: str,
    model: str,
    temperature: float,
    max_tokens: int,
    timeout: float,
    retries: int,
    rng: random.Random,
    state_ratio: float = 0.5,
    concurrency: int = 6,
    extra_body: Optional[dict[str, Any]] = None,
    rejected: Optional[dict[str, int]] = None,
    verify: bool = True,
    review: Optional[list[dict[str, Any]]] = None,
    prompt_pack: Optional[dict[str, Any]] = None,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    """Ask the teacher for utterances and labels only; validation and `State` are done here.

    Counts are per tool (or per prose topic) and may be dicts. With `review`, those existing rows are read blind
    first: the ones that fail are removed from the list in place and the counts become their replacements.
    """
    sys_msg = (
        "You are someone who asks an assistant for things and has no idea how it is programmed: you talk to it the way you talk. "
        "You never describe an API. Return ONLY JSON objects, one per line, with no markdown or commentary."
    )
    lang = (language or "en_us").strip()
    pack_helpers: Any = None
    pack_persona_block = ""
    pack_styles: list[str] = []
    pack_spoken: dict[str, list[str]] = {}
    pack_judge_block = ""
    pack_proofread_block = ""
    if isinstance(prompt_pack, dict):
        from tools.train import corpus_prompt_pack as _cpp

        pack_helpers = _cpp
        pack_persona_block = _cpp.format_pack_persona_block(prompt_pack, lang)
        pack_styles = _cpp.get_pack_styles(prompt_pack, lang)
        pack_spoken = _cpp.get_pack_spoken_glossary(prompt_pack, lang)
        pack_judge_block = _cpp.format_pack_judge_block(prompt_pack, lang)
        pack_proofread_block = _cpp.format_pack_proofread_block(prompt_pack, lang)
        print(
            f"[gen_corpus] Using Corpus Prompt Pack ({lang}): source={prompt_pack.get('source', '?')}, "
            f"glossary={len(pack_spoken)}, styles={len(pack_styles)}, "
            f"tool_guides={len(prompt_pack.get('per_tool_guides') or {})}",
            flush=True,
        )
    persona = f"Target language & regional persona: {_language_instruction(lang)}\n{pack_persona_block}"
    state_lbl = _state_label(lang)
    _, _, base_pools = _lang_pack(lang)
    rejected = rejected if rejected is not None else {}
    lock = threading.Lock()
    slots = threading.Semaphore(max(1, concurrency))  # tools run in parallel but share one request budget

    def ask(prompt: str, temp: Optional[float] = None, system: str = sys_msg, limit: Optional[int] = None) -> str:
        """`limit` caps the answer: a teacher that starts rambling would otherwise hold a slot up to `max_tokens`."""
        base = temperature if temp is None else temp
        reply = ""
        for attempt in range(3):
            try:
                with slots:
                    reply = _call_openai_chat(
                        api_base=api_base, api_key=api_key, model=model, system_prompt=system, user_prompt=prompt,
                        temperature=base + 0.2 * attempt, max_tokens=min(max_tokens, limit or max_tokens), timeout=timeout,
                        retries=retries, extra_body=extra_body,
                    )
            except RuntimeError:  # one lost request must not end a long run; a dead endpoint still does
                if attempt == 2:
                    raise
                drop("failed_request")
                continue
            if "{" in reply and "}" in reply:
                break
            drop("empty_reply")  # some teachers stop right after opening the answer; the same prompt works again
        return reply

    catalog = "\n".join(
        f"- {t['name']}: {t['description']} Schema: {json.dumps(t['properties'], ensure_ascii=False)}" for t in tools
    )

    def spoken_forms() -> dict[str, list[str]]:
        """How people name each closed value in this language, so raw schema values stay out of the messages."""
        all_values = {str(e): f"{k} of: {t['description']}" for t in tools for k, s in t["properties"].items() for e in (s.get("enum") or [])}
        fields = {k: str(s.get("description") or f"detail of: {t['description']}") for t in tools for k, s in t["properties"].items()}
        all_values = {**{k: f"field, {d}" for k, d in fields.items()}, **all_values}
        values = {k: v for k, v in all_values.items() if k not in pack_spoken}
        if not values:
            return dict(pack_spoken)
        prompt = (
            f"Language: {_language_instruction(lang)}\n\nInternal values and where they are used:\n{json.dumps(values, ensure_ascii=False)}\n\n"
            "The user has never seen these values. For each one list 1 to 3 ways a native speaker of exactly this regional variety names "
            "that thing out loud: the everyday word used there, never the word of another country. Keep the original word only when speakers of this language really say it (jargon, brands, connectors); "
            "translate everything else. Never use underscores.\n"
            "Every noun in its correct grammatical number and spelling, as it would appear in the middle of a sentence. "
            'Return one JSON object from each value to its list: {"<value>": ["...", "..."], ...}.'
        )
        votes: dict[str, dict[str, int]] = {}

        def read(temp: float) -> str:
            return ask(prompt, temp=temp, limit=40 * len(values) + 100,
                       system="You are a native-speaker localisation editor. Return ONLY a valid JSON object.")

        # One reading may come back cut or garbled; a form counts when two independent readings give it.
        with ThreadPoolExecutor(max_workers=4) as ex:
            replies = list(ex.map(read, (0.0, 0.3, 0.5, 0.7)))
        for raw in replies:
            for key, forms in re.findall(r'"([^"]+)"\s*:\s*\[([^\]]*)\]', raw):
                said = [f.strip() for f in re.findall(r'"([^"]*)"', forms) if f.strip() and "_" not in f]
                if key in values:
                    for form in dict.fromkeys(said):
                        votes.setdefault(key, {})[form] = votes.get(key, {}).get(form, 0) + 1
        agreed = {k: [f for f, n in forms.items() if n >= 2] for k, forms in votes.items()}
        merged = {k: forms for k, forms in agreed.items() if forms}
        merged.update(pack_spoken)
        return merged

    spoken = spoken_forms()
    if tools and not spoken:
        print(f"[gen_corpus] WARNING ({lang}): no spoken-value glossary; raw values may leak into the messages", flush=True)
    print(f"[gen_corpus] spoken values ({lang}): {json.dumps(spoken, ensure_ascii=False)}", flush=True)

    def glossary_of(tool: dict[str, Any]) -> str:
        own = {str(e): spoken[str(e)] for s in tool["properties"].values() for e in (s.get("enum") or []) if spoken.get(str(e))}
        named = {k: spoken[k] for k in tool["properties"] if spoken.get(k)}
        return (
            (f"The user does not know the internal values; this is how people say them (vary): {json.dumps(own, ensure_ascii=False)}\n" if own else "")
            + (f"If a detail needs a noun, use the everyday one: {json.dumps(named, ensure_ascii=False)}\n" if named else "")
        )

    def blind_read(rows: list[Any], agrees: Any, retry: bool = True) -> list[Any]:
        """Label the bare messages again without showing the first label; keep only what both readings support."""
        listing = "\n".join(f"{n}. {json.dumps(r['utterance'], ensure_ascii=False)}" for n, r in enumerate(rows, 1))
        raw = ask(
            f"Actions an assistant can execute:\n{catalog}\n\nMessages:\n{listing}\n\n"
            "For each message decide which single action the user orders right now, or \"none\" when it is conversation, a question "
            "about a topic, or anything no action covers. Extract only parameters the message states, using schema values "
            "(dates YYYY-MM-DD, times HH:MM); leave out what is not stated, never assume a default. In evidence copy the exact words "
            "of the message that state each parameter. Set natural=false when no real person would say it, it is convoluted, "
            "contradicts itself, reads like a command line or a filled-in form, has misspelled, misconjugated or nonexistent words or wrong gender or agreement, "
            f"stops before the sentence is finished, makes no sense, "
            f"or is not written in the expected language ({lang}; technical loanwords are fine). Set clear=false when someone reading only this message could hesitate between an "
            "order and plain conversation, or about which action is meant: bare fragments, and questions about the current state or "
            "contents of the user's own systems, devices or agenda that you labelled \"none\". General questions, opinions, "
            "anecdotes and how-to questions are clear conversation. A missing detail alone does not make an order unclear.\n"
            f"{pack_judge_block}"
            'Return one JSON object per line, one line per message, no list and nothing else: {"n": 1, "action": "...", "parameters": {...}, "evidence": {"<param>": "<exact words>"}, "natural": true, "clear": true}.',
            temp=0.0,
            limit=150 * len(rows) + 100,
            system="You are a strict annotator. Return ONLY JSON objects, one per line.",
        )
        try:
            verdicts = {int(v["n"]): v for v in _extract_json_array(raw) if str(v.get("n", "")).isdigit()}
        except ValueError:
            verdicts = {}
        out = []
        silent = [row for n, row in enumerate(rows, 1) if n not in verdicts]
        if silent and retry:
            half = max(1, len(silent) // 2)
            for part in (silent[:half], silent[half:]):
                out.extend(blind_read(part, agrees, retry=False) if part else [])
        for n, row in enumerate(rows, 1):
            v = verdicts.get(n)
            if v is None:
                if not retry:
                    drop("judge_no_answer")
            elif v.get("natural") is False:
                drop("judge_unnatural")
            elif v.get("clear") is False:
                drop("judge_unclear")
            elif not agrees(row, str(v.get("action") or "none"), v.get("parameters") if isinstance(v.get("parameters"), dict) else {}):
                drop("judge_disagrees")
            elif not has_evidence(row, v.get("evidence")):
                drop("judge_no_evidence")
            else:
                out.append(row)
        return out

    def proofread(rows: list[Any]) -> list[Any]:
        """Language only: a reader who also checks labels lets misspellings through."""
        if not rows:
            return rows
        listing = "\n".join(f"{n}. {r['utterance']}" for n, r in enumerate(rows, 1))
        raw = ask(
            f"Variety: {_language_instruction(lang)}\n\nMessages:\n{listing}\n\n"
            "Read each message as a native speaker of that variety. List the numbers of the ones with a word that does not exist or is "
            "not used with that meaning, a wrong verb form for what is being said, wrong gender or agreement, a missing word that breaks "
            "the sentence, words of another language that are not common loanwords, or grammar of another variety. Informal style, "
            "lowercase, missing accents or missing final punctuation are fine, and so are codes and names.\n"
            f"{pack_proofread_block}"
            'Return only this JSON object: {"bad": [numbers]}.',
            temp=0.0, limit=80, system="You are a meticulous native proofreader. Return ONLY a valid JSON object.",
        )
        m = re.search(r'"bad"\s*:\s*\[([\d,\s]*)\]', raw)
        bad = {int(x) for x in re.findall(r"\d+", m.group(1))} if m else set()
        for n in bad:
            if n <= len(rows):
                drop("bad_language")
        return [row for n, row in enumerate(rows, 1) if n not in bad]

    def same_params(a: dict[str, Any], b: dict[str, Any]) -> bool:
        def norm(d: dict[str, Any]) -> dict[str, str]:
            return {k: _fold(f"{v:g}" if isinstance(v, (int, float)) and not isinstance(v, bool) else str(v))
                    for k, v in d.items() if v is not None and v != ""}
        return norm(a) == norm(b)

    def has_evidence(row: dict[str, Any], evidence: Any) -> bool:
        """Every parameter must be backed by words of the message, each value by its own words."""
        quotes = {k: _fold(str((evidence if isinstance(evidence, dict) else {}).get(k) or "")) for k in row.get("params", {})}
        text = _fold(row["utterance"])
        return all(q and q in text for q in quotes.values()) and len(set(quotes.values())) == len(quotes)

    def judge_with(agrees: Any) -> Any:
        return (lambda rows: proofread(blind_read(rows, agrees))) if verify else None

    def review_rows(rows: list[dict[str, Any]]) -> tuple[dict[str, int], dict[str, int], dict[str, int]]:
        """Judge existing rows in place; return how many calls, omissions and prose rows must be replaced."""
        items = []
        for row in rows:
            _, params = _parse_tool_call_from_completion(str(row.get("completion") or ""))
            cat = "prose" if row.get("kind") == "prose" else str(row.get("category") or "tool")
            items.append({"row": row, "cat": cat, "utterance": _extract_utterance_from_row(row),
                          "omitted": params.get("missing") if cat.startswith("missing") else None,
                          "params": params if cat == "tool" else {}})

        def agrees(it: dict[str, Any], action: str, params: dict[str, Any]) -> bool:
            if it["cat"] == "prose":
                return action == "none"
            if action != it["row"].get("tool"):
                return False
            if it["cat"] == "missing_param":
                return params.get(it["omitted"]) in (None, "")
            return it["cat"] != "tool" or same_params(params, it["params"])

        total = len(items)
        worded = [it for it in items if it["cat"] != "prose" and _internal_wording(tools, it["utterance"], spoken)]
        for _ in worded:
            drop("internal_wording")
        worded_ids = {id(it) for it in worded}
        readable = [it for it in items if id(it) not in worded_ids]
        _tp(f'fase=revisar detalle="Blind review of {total} existing examples ({lang})"')
        chunks = [readable[i:i + _TEACHER_BATCH] for i in range(0, len(readable), _TEACHER_BATCH)]
        good: set[int] = set()
        with ThreadPoolExecutor(max_workers=max(1, concurrency)) as ex:
            for n, (chunk, ok) in enumerate(zip(chunks, ex.map(lambda c: proofread(blind_read(c, agrees)), chunks)), 1):
                good.update(id(it["row"]) for it in ok)
                _tp(f'hecho={n} total={len(chunks)} unidad=lotes detalle="review ({lang})"')
        calls: dict[str, int] = {}
        omissions: dict[str, int] = {}
        prose: dict[str, int] = {}
        for it in items:
            if id(it["row"]) in good:
                continue
            if it["cat"] == "prose":
                topic = str(it["row"].get("topic") or "")
                topic = topic if topic in {t for t, _, _ in topics} else "small_talk"
                prose[topic] = prose.get(topic, 0) + 1
            else:
                dest = omissions if it["cat"] == "missing_param" else calls
                dest[it["row"]["tool"]] = dest.get(it["row"]["tool"], 0) + 1
        rows[:] = [row for row in rows if id(row) in good]
        _tp(f'resultado="ok revisar: {len(good)}/{len(items)} kept ({lang})"')
        return calls, omissions, prose

    def per_tool_parallel(items: Sequence[dict[str, Any]], fn: Any) -> Iterator[tuple[int, dict[str, Any], list[Any]]]:
        with ThreadPoolExecutor(max_workers=max(1, concurrency)) as ex:
            for n, (tool, got) in enumerate(zip(items, ex.map(fn, items)), start=1):
                yield n, tool, got

    def style_of(i: int) -> str:
        active_styles = pack_styles if pack_styles else _TEACHER_STYLES
        return f"Register for this batch: {active_styles[i % len(active_styles)]}.\n"

    def avoid_of(avoid: list[str]) -> str:
        return f"Do not repeat or lightly reword any of these: {json.dumps(avoid, ensure_ascii=False)}\n" if avoid else ""

    def drop(reason: str) -> None:
        with lock:
            rejected[reason] = rejected.get(reason, 0) + 1

    def build_row(utt: str, state: Optional[dict[str, Any]], completion: str, **extra: Any) -> dict[str, Any]:
        return {
            "prompt": format_chatml_prompt(utt, state, lang),
            "completion": completion,
            "kind": "tool",
            **extra,
            "user_text": f"{state_lbl}: {json.dumps(state, ensure_ascii=False)}\n{utt}" if state else utt,
            "state": state or {},
        }

    speech_rules = (
        "Rules:\n"
        "- The user has never seen this API: no function names, field names, internal values or code quotes. "
        "Say it as you would to a person who knows nothing about the system.\n"
        "- What the user does know (their own codes, ids, names, titles, versions) must appear word for word in the message "
        "whenever it is in the parameters: a code that is not in the message is an error.\n"
        "- Every parameter value must be recoverable from the message alone. Omit optional parameters the message does not state.\n"
        "- Copy names, titles, ids and versions verbatim into the parameters. Invent varied, believable ones.\n"
        "- Calendar dates: always absolute with day, month and year (vary '3 de junio de 2026', '2026-06-03', '3/6/2026'); never relative.\n"
        "- Use the verbs people really use for this action, as an order or a request, never as a plain statement or a bare infinitive.\n"
        "- One message, one action. Name the thing it acts on; a verb with many meanings needs that noun to be understood.\n"
        "- Say what tells this action apart from the similar ones, the way a person would.\n"
        "- Finished and self-contained, at most 16 words: no rhetorical questions, contradictions, side stories or loose fragments.\n"
        "- Truly different messages: other words, another shape, another motive; changing two words is not a new message.\n"
    )

    actions = [t["description"] for t in tools]
    topics = (
        ("small_talk", 3, "relaxed small talk: greetings, how is it going, jokes, teasing, mood, everyday complaints, thanks, goodbyes, slang"),
        ("general", 3, "everyday and general-knowledge questions: cooking, travel, history, science, sports, health, language, work"),
        ("near_domain", 3, f"questions or comments that share vocabulary with these actions but ask for NO action, "
                        f"such as definitions, opinions, anecdotes, general how-to questions or past events; full sentences that nobody "
                        f"could take for an order, and never about the current state of the user's own systems, devices or agenda: {actions}"),
        ("writing", 1, "writing, coding, translation, summarizing and brainstorming favours"),
    )

    if review is not None:
        per_tool, missing_per_tool, prose_count = review_rows(review)

    def want_of(spec: int | dict[str, int], key: str) -> int:
        return int(spec.get(key, 0)) if isinstance(spec, dict) else int(spec)

    # 1. Exact tool calls
    n_calls = sum(want_of(per_tool, t["name"]) for t in tools)
    _tp(f'fase=generar_tools detalle="Generating {n_calls} exact tool examples ({lang}) via {model}"')
    tool_rows: list[dict[str, Any]] = []
    t_stage = time.time()
    others = {t["name"]: "; ".join(f"{o['name']}: {o['description']}" for o in tools if o is not t) for t in tools}

    def collect_calls(tool: dict[str, Any]) -> list[Any]:
        hint = _build_teacher_coverage_hint(tool)

        literal = [k for k in tool["required"] if str(tool["properties"][k].get("type") or "string") == "string"
                   and not tool["properties"][k].get("enum") and not re.search(r"YYYY|HH:MM", str(tool["properties"][k].get("description") or ""))]
        must_say = (
            f"Every message must contain, word for word, its own invented value for: {literal}. For example, with an 'order_code' the "
            'message "cancel order B-2041, please" goes with {"order_code": "B-2041"}.\n' if literal else ""
        )

        def tool_prompt(n: int, i: int, avoid: list[str]) -> str:
            pack_tool_block = pack_helpers.format_pack_tool_block(prompt_pack, tool["name"], lang) if pack_helpers else ""
            return (
                f"{persona}{style_of(i)}"
                f"Write {n} messages asking for this single action: {tool['description']}\n"
                f"Parameters schema: {json.dumps({'properties': tool['properties'], 'required': tool['required']}, ensure_ascii=False)}\n"
                f"Each message must be unmistakably about this action and not one of these: {others[tool['name']]}\n"
                f"{glossary_of(tool)}{pack_tool_block}{must_say}{speech_rules}{hint}\n{avoid_of(avoid)}"
                f'Return one JSON object per line, one line per message, no list and nothing else: {{"user_message": "...", "parameters": {{...}}}}.'
            )

        def tool_accept(item: dict[str, Any]) -> Optional[dict[str, Any]]:
            utt = str(item.get("user_message") or "").strip()
            raw_params = item.get("parameters")
            if not utt or not isinstance(raw_params, dict):
                drop("malformed")
                return None
            params, why = _validate_teacher_call(tool, utt, raw_params)
            if params is not None and _internal_wording(tools, utt, spoken):
                params, why = None, "internal_wording"
            if params is None:
                drop(why)
                return None
            return {"utterance": utt, "params": params}

        return _teacher_rounds(
            f"{tool['name']} ({lang})", want_of(per_tool, tool["name"]), tool_prompt, tool_accept, ask, concurrency,
            judge_with(lambda row, action, params: action == tool["name"] and same_params(params, row["params"])),
        )

    for idx, tool, items in per_tool_parallel(tools, collect_calls):
        # Distractors in `State` come from values the teacher really used, not `service_430` fillers.
        pools = {
            **{k: sorted({str(r["params"][k]) for r in items if k in r["params"]}) for k, s in tool["properties"].items()
               if str(s.get("type") or "string") == "string" and not s.get("enum")},
        }
        pools = {**{k: v for k, v in pools.items() if len(v) >= 3}, **base_pools}
        for i, it in enumerate(items):
            state = (
                _synthesize_dynamic_state(tools, tool, rng, pools, i, selected_params=it["params"])
                if rng.random() < state_ratio else None
            )
            tool_rows.append(build_row(
                it["utterance"], state, format_tool_call(tool["name"], it["params"]), tool=tool["name"], category="tool",
            ))
        eta = _fmt_eta(time.time() - t_stage, idx, len(tools))
        print(f"[gen_corpus] [{idx}/{len(tools)}] ({lang}) {tool['name']} +{len(items)}/{want_of(per_tool, tool['name'])} | ej: {items[0]['utterance'][:80] if items else '-'}", flush=True)
        _tp(f'hecho={idx} total={len(tools)} unidad=herramientas detalle="({lang}) {tool["name"]} (+{len(items)}, ETA ~{eta})"')
    _tp(f'resultado="ok generar_tools: {len(tool_rows)} examples ({lang}) in {time.time() - t_stage:.1f}s"')

    # 2. Missing parameter cases
    _tp(f'fase=generar_missing detalle="Generating missing-parameter examples ({missing_param_fn}, {lang})"')
    missing_rows: list[dict[str, Any]] = []
    eligible = [t for t in tools if t["required"] and want_of(missing_per_tool, t["name"]) > 0] if missing_param_fn else []

    def collect_missing(tool: dict[str, Any]) -> list[Any]:
        quotas = _split_count(want_of(missing_per_tool, tool["name"]), len(tool["required"]))
        return [row for omit, n in zip(tool["required"], quotas) if n > 0 for row in collect_omitting(tool, omit, n)]

    def collect_omitting(tool: dict[str, Any], omit: str, want: int) -> list[Any]:
        def miss_prompt(n: int, i: int, avoid: list[str]) -> str:
            # The caller decides what is left out: asked to choose, teachers state everything and mislabel it.
            rest = {k: v for k, v in tool["properties"].items() if k != omit}
            must = [k for k in tool["required"] if k != omit]
            pack_miss_block = pack_helpers.format_pack_missing_block(prompt_pack, tool["name"], lang) if pack_helpers else ""
            return (
                f"{persona}{style_of(i)}"
                f"Write {n} messages asking for this action: {tool['description']}\n"
                f"In every message the user forgot to say the {omit} ({tool['properties'][omit].get('description') or omit}). "
                f"The message must not contain it, imply it, or comment on its absence: the user does not notice. "
                f"It is still a finished sentence that sounds complete, never cut off before the forgotten detail.\n"
                + (f"The user does state: {must}. Schema of what may be stated: {json.dumps(rest, ensure_ascii=False)}\n" if rest else "")
                + "- Apart from that detail, it must be unmistakable that this action is being ordered: no loose fragments.\n"
                "- The user has never seen this API: no function names, field names, internal values or code quotes. "
                "At most 16 words. Truly different messages: other words, another shape.\n"
                f"{glossary_of(tool)}{pack_miss_block}"
                "- Calendar dates: always absolute with day, month and year.\n"
                f"{avoid_of(avoid)}"
                f"'known' holds only what the message states, using exact schema types and enum values.\n"
                f"'question' is the short, friendly question an assistant asks back to get the {omit}, in the target language, "
                f"without internal names.\n"
                f'Return one JSON object per line, one line per message, no list and nothing else: {{"user_message": "...", "known": {{...}}, "missing": "{omit}", "question": "..."}}.'
            )

        def miss_accept(item: dict[str, Any]) -> Optional[dict[str, Any]]:
            utt, miss, q = (str(item.get(k) or "").strip() for k in ("user_message", "missing", "question"))
            known = item.get("known") if isinstance(item.get("known"), dict) else {}
            if not utt or not q or miss != omit or known.get(miss) not in (None, ""):
                drop("bad_missing")
                return None
            # The stated part must be as solid as a full call, minus the omitted parameter.
            partial = {**tool, "required": [r for r in tool["required"] if r != miss]}
            params, why = _validate_teacher_call(partial, utt, {k: v for k, v in known.items() if k != miss and k in tool["properties"]})
            if params is not None and _internal_wording(tools, utt, spoken):
                params, why = None, "internal_wording"
            if params is None:
                drop(f"missing_{why}")
                return None
            enum = tool["properties"][miss].get("enum") or []
            if any(re.search(rf"\b{re.escape(_fold(str(e)))}\b", _fold(utt)) for e in enum):
                drop("missing_is_stated")
                return None
            return {"utterance": utt, "missing": miss, "question": q}

        return _teacher_rounds(
            f"missing {omit} in {tool['name']} ({lang})", want, miss_prompt, miss_accept, ask, concurrency,
            judge_with(lambda row, action, params: action == tool["name"] and params.get(row["missing"]) in (None, "")),
        )

    for idx, tool, items in per_tool_parallel(eligible, collect_missing):
        for it in items:
            missing_rows.append(build_row(
                it["utterance"], None,
                format_tool_call(missing_param_fn, {"missing": it["missing"], "question": it["question"]}),
                tool=tool["name"], called_function=missing_param_fn, category="missing_param",
            ))
        _tp(f'hecho={idx} total={len(eligible)} unidad=herramientas detalle="({lang}) {tool["name"]} (+{len(items)})"')
    if not eligible:
        _tp('hecho=1 total=1 unidad=herramientas detalle="Skipped"')
    _tp(f'resultado="ok generar_missing: {len(missing_rows)} examples ({lang})"')

    # 3. Escalation cases
    _tp(f'fase=generar_escalate detalle="Generating {escalate_count} escalation examples ({escalate_fn}, {lang})"')
    escalate_rows: list[dict[str, Any]] = []
    if escalate_count > 0 and escalate_fn:
        def esc_prompt(n: int, i: int, avoid: list[str]) -> str:
            return (
                f"{persona}{style_of(i)}"
                f"Write {n} complex, multi-step or out-of-scope requests that no single one of these actions can solve: "
                f"{[t['description'] for t in tools]}\n{avoid_of(avoid)}"
                f'Return one JSON object per line, one line per message, no list and nothing else: {{"user_message": "...", "reason": "<short_snake_case_reason>"}}.'
            )

        def esc_accept(item: dict[str, Any]) -> Optional[dict[str, Any]]:
            utt = str(item.get("user_message") or "").strip()
            return {"utterance": utt, "reason": str(item.get("reason") or "complex_request").strip()} if utt else None

        for it in _teacher_rounds(f"escalate ({lang})", escalate_count, esc_prompt, esc_accept, ask, concurrency):
            escalate_rows.append(build_row(
                it["utterance"], None, format_tool_call(escalate_fn, {"reason": it["reason"]}),
                tool=escalate_fn, called_function=escalate_fn, category="escalate",
            ))
    _tp('hecho=1 total=1 unidad=etapas detalle="escalate"')
    _tp(f'resultado="ok generar_escalate: {len(escalate_rows)} examples ({lang})"')

    # 4. Prose negatives: small talk, general questions, and look-alikes that mention the tools' world
    _tp(f'fase=generar_prosa detalle="Generating prose negative examples ({lang})"')
    prose_rows: list[dict[str, Any]] = []
    if isinstance(prose_count, dict):
        quotas = [prose_count.get(name, 0) for name, _, _ in topics]
    else:
        total_w = sum(w for _, w, _ in topics)
        quotas = [prose_count * w // total_w for _, w, _ in topics]
        quotas[0] += prose_count - sum(quotas)
    n_prose = sum(quotas)
    if n_prose > 0:
        for (topic, _, desc), n_topic in zip(topics, quotas):
            if n_topic <= 0:
                continue

            def prose_prompt(n: int, i: int, avoid: list[str], desc: str = desc, topic_name: str = topic) -> str:
                pack_prose_block = pack_helpers.format_pack_prose_block(prompt_pack, topic_name, lang) if pack_helpers else ""
                return (
                    f"{persona}{style_of(i)}"
                    f"Write {n} messages of this kind: {desc}.\n"
                    f"None may ask an assistant to carry out any of these actions: {actions}\n"
                    f"{pack_prose_block}"
                    "Never mention politics, current events or real public figures, and never let the answer claim to have seen, "
                    f"heard or lived something.\n{avoid_of(avoid)}"
                    f'Return one JSON object per line, one line per message, no list and nothing else: {{"user_message": "...", "answer": "<natural 1-2 sentence reply in the same language>"}}.'
                )

            def prose_accept(item: dict[str, Any]) -> Optional[dict[str, Any]]:
                utt, ans = str(item.get("user_message") or "").strip(), str(item.get("answer") or "").strip()
                return {"utterance": utt, "answer": ans} if utt and ans else None

            for it in _teacher_rounds(f"prose/{topic} ({lang})", n_topic, prose_prompt, prose_accept, ask, concurrency,
                                      judge_with(lambda row, action, params: action == "none")):
                prose_rows.append({
                    "prompt": format_chatml_prompt(it["utterance"], None, lang),
                    "completion": f"{it['answer']}{CHATML_IM_END}",
                    "kind": "prose", "branch": "prose", "category": "prose", "topic": topic, "user_text": it["utterance"],
                })
            _tp(f'hecho={len(prose_rows)} total={n_prose} unidad=ejemplos detalle="({lang}) {topic}"')
    _tp(f'resultado="ok generar_prosa: {len(prose_rows)} examples ({lang})"')

    return tool_rows, missing_rows, escalate_rows, prose_rows


# ---------------------------------------------------------------------------
# Main orchestration
# ---------------------------------------------------------------------------


def _parse_languages(language: str) -> list[str]:
    langs: list[str] = []
    for part in re.split(r"[,;\s]+", str(language or "en_us")):
        raw = part.strip().lower().replace("-", "_")
        if not raw:
            continue
        code = _LANGUAGE_ALIASES.get(raw, raw)
        if code not in langs:
            langs.append(code)
    return langs or ["en_us"]


def _split_count(total: int, n_parts: int) -> list[int]:
    if n_parts <= 0:
        return []
    if total <= 0:
        return [0] * n_parts
    base, rem = divmod(int(total), n_parts)
    return [base + (1 if i < rem else 0) for i in range(n_parts)]


def repair_corpus(
    *,
    tools_schema_path: str | Path,
    corpus_paths: Sequence[str | Path],
    languages: Sequence[str],
    missing_param_fn: str,
    api_base: str,
    api_key: str,
    model: str,
    temperature: float = 0.9,
    max_tokens: int = 2048,
    timeout: float = 180.0,
    retries: int = 2,
    concurrency: int = 6,
    teacher_extra_body: Optional[dict[str, Any]] = None,
    state_ratio: float = 0.5,
    seed: int = 42,
    prompt_pack_path: Optional[str | Path] = None,
) -> dict[str, Any]:
    """Re-read an existing corpus blind, drop mislabelled, unclear or unnatural rows and generate as many new ones.

    Each file keeps its role, so replacements never cross between train and eval. Knowledge rows are left alone.
    The previous version stays next to each file as `<name>.before-repair`; new rows carry `repaired: true`.
    """
    _tp("pasos=revisar,generar_tools,generar_missing,generar_escalate,generar_prosa,escribir")
    tools = load_tools_schema(tools_schema_path)
    loaded_pack: Optional[dict[str, Any]] = None
    if prompt_pack_path:
        from tools.train.corpus_prompt_pack import load_prompt_pack

        loaded_pack = load_prompt_pack(prompt_pack_path, tools=tools, validate=True)
    rng = random.Random(int(seed))
    key = api_key or os.environ.get("OPENAI_API_KEY", "")
    served = _resolve_teacher_model(api_base, key, model, timeout=timeout)
    langs = [str(x) for x in languages]
    tool_names = {t["name"] for t in tools}
    all_rows = [
        [json.loads(ln) for ln in Path(p).read_text(encoding="utf-8").splitlines() if ln.strip()] for p in corpus_paths
    ]
    seen = {_fold(_extract_utterance_from_row(r)) for rows in all_rows for r in rows}
    summary: dict[str, Any] = {"mode": "repair", "files": {}, "teacher_rejected": {}}
    if prompt_pack_path:
        summary["prompt_pack"] = str(Path(prompt_pack_path).expanduser())
    for path, rows in zip(corpus_paths, all_rows):
        fixed = [
            r for r in rows
            if (r.get("kind") != "prose" and r.get("tool") not in tool_names)
            or (r.get("language") and r.get("language") not in langs)
        ]
        out, dropped, added = list(fixed), 0, 0
        fixed_ids = {id(r) for r in fixed}
        for lang in langs:
            group = [r for r in rows if id(r) not in fixed_ids
                     and (r.get("language") or langs[0]) == lang]
            if not group:
                continue
            before = len(group)
            produced = _generate_with_teacher_api(
                tools=tools, per_tool=0, missing_per_tool=0, escalate_count=0, prose_count=0,
                missing_param_fn=missing_param_fn, escalate_fn="", language=lang, api_base=api_base, api_key=key,
                model=served, temperature=temperature, max_tokens=max_tokens, timeout=timeout, retries=retries, rng=rng,
                state_ratio=state_ratio, concurrency=concurrency, extra_body=teacher_extra_body,
                rejected=summary["teacher_rejected"], review=group, prompt_pack=loaded_pack,
            )
            dropped += before - len(group)
            out.extend(group)
            for row in (r for part in produced for r in part):
                k = _fold(_extract_utterance_from_row(row))
                if k in seen:
                    continue
                seen.add(k)
                out.append({**row, "language": lang, "repaired": True})
                added += 1
        rng.shuffle(out)
        summary["files"][str(path)] = {"before": len(rows), "dropped": dropped, "added": added, "after": len(out)}
        dst = Path(path)
        backup = dst.with_name(dst.name + ".before-repair")
        if not backup.exists():
            backup.write_bytes(dst.read_bytes())
        dst.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in out), encoding="utf-8")
    _tp(f'resultado="ok escribir: {json.dumps(summary["files"]).replace(chr(34), "")}"')
    return summary


def generate_corpus(
    *,
    tools_schema_path: str | Path,
    output_path: str | Path,
    eval_output_path: Optional[str | Path] = None,
    eval_ratio: float = 0.0,
    language: str = "en",
    offline_template: bool = False,
    api_base: str = "https://api.openai.com/v1",
    api_key: str = "",
    model: str = "gpt-4o-mini",
    temperature: float = 0.7,
    max_tokens: int = 2048,
    timeout: float = 180.0,
    retries: int = 2,
    per_tool: int = 20,
    missing_per_tool: int = 4,
    escalate_count: int = 20,
    prose_count: int = 40,
    missing_param_fn: str = "falta_dato",
    escalate_fn: str = "derivar",
    dedup_threshold: float = 0.85,
    dedup_ngram: int = 3,
    dedup_mode: str = "char",
    seed: int = 42,
    tree_spec_path: Optional[str | Path] = None,
    model_hidden_size: Optional[int] = None,
    bacodi_path: Optional[str | Path] = None,
    grounding_missing_ratio: float = 0.15,
    mini_encoder_path: Optional[str | Path] = None,
    online_dedup_cos: float = 0.97,
    tokenizer_id: Optional[str] = None,
    state_ratio: float = 0.5,
    concurrency: int = 6,
    teacher_extra_body: Optional[dict[str, Any]] = None,
    teacher_verify: bool = True,
    prompt_pack_path: Optional[str | Path] = None,
) -> dict[str, Any]:
    """Generate a balanced, deduplicated JSONL corpus for any `tools_schema.json`.

    Supports single (`es`) or multi-language (`es,en,pt`) generation by splitting
    per-category budgets evenly across all selected languages.
    """
    rng = random.Random(int(seed))
    langs = _parse_languages(language)
    lang_str = ",".join(langs)
    _tp("pasos=cargar_schema,generar_tools,generar_missing,generar_escalate,generar_prosa,deduplicar,escribir")

    # Stage 1: Load schema & run pre-generation capacity audit (1D)
    _tp(f'fase=cargar_schema detalle="Loading {Path(tools_schema_path).name} (langs={lang_str})"')
    tools = load_tools_schema(tools_schema_path)
    if model_hidden_size is not None:
        resolved_hidden_size = int(model_hidden_size)
    elif bacodi_path:
        resolved_hidden_size = _read_bacodi_hidden_size(bacodi_path, fallback=2560)
    else:
        resolved_hidden_size = 2560
    capacity_audit = audit_group_capacity(
        tools,
        tree_spec_path=tree_spec_path,
        model_hidden_size=resolved_hidden_size,
    )
    if capacity_audit["overall_severity"] != "ok":
        b = capacity_audit["budgets"]
        print(
            f"\n[gen_corpus] CAPACITY WARNING ({capacity_audit['overall_severity'].upper()}) "
            f"for D={capacity_audit['model_hidden_size']} "
            f"(soft={b['soft_max_tools']} tools/{b['soft_max_params']} params, "
            f"hard={b['hard_max_tools']} tools/{b['hard_max_params']} params):",
            flush=True,
        )
        for warn_msg in capacity_audit["warnings"]:
            print(f"[gen_corpus]   {warn_msg}", flush=True)
        print("", flush=True)
    _tp(f'hecho=1 total=1 unidad=archivos detalle="{len(tools)} tools loaded ({lang_str})"')
    _tp(f'resultado="ok cargar_schema: {len(tools)} tools ({lang_str})"')

    pt_splits = _split_count(per_tool, len(langs))
    mp_splits = _split_count(missing_per_tool, len(langs))
    esc_splits = _split_count(escalate_count, len(langs))
    pr_splits = _split_count(prose_count, len(langs))

    tool_rows: list[dict[str, Any]] = []
    missing_rows: list[dict[str, Any]] = []
    escalate_rows: list[dict[str, Any]] = []
    prose_rows: list[dict[str, Any]] = []

    rejected: dict[str, int] = {}

    # Stages 2..5: Generate categories across all selected languages
    if offline_template:
        print(
            "[gen_corpus] WARNING: --offline-template builds sentences out of function names. It is meant for tests and "
            "scaffolding; models trained on it miss natural requests. Use a teacher endpoint for a real corpus.",
            flush=True,
        )
        _tp(f'fase=generar_tools detalle="Synthesizing {len(tools) * per_tool} exact tool examples ({lang_str})"')
        for lcode, n_pt in zip(langs, pt_splits):
            if n_pt > 0:
                rows = _generate_tool_examples_offline(tools, n_pt, lcode, rng)
                for r in rows:
                    r["language"] = lcode
                tool_rows.extend(rows)
        _tp(f'resultado="ok generar_tools: {len(tool_rows)} examples ({lang_str})"')

        _tp(f'fase=generar_missing detalle="Synthesizing missing-param examples ({missing_param_fn}, {lang_str})"')
        for lcode, n_mp in zip(langs, mp_splits):
            if n_mp > 0:
                rows = _generate_missing_examples_offline(tools, n_mp, missing_param_fn, lcode, rng)
                for r in rows:
                    r["language"] = lcode
                missing_rows.extend(rows)
        _tp(f'resultado="ok generar_missing: {len(missing_rows)} examples ({lang_str})"')

        _tp(f'fase=generar_escalate detalle="Synthesizing {escalate_count} escalation examples ({escalate_fn}, {lang_str})"')
        for lcode, n_esc in zip(langs, esc_splits):
            if n_esc > 0:
                rows = _generate_escalate_examples_offline(tools, n_esc, escalate_fn, lcode, rng)
                for r in rows:
                    r["language"] = lcode
                escalate_rows.extend(rows)
        _tp(f'resultado="ok generar_escalate: {len(escalate_rows)} examples ({lang_str})"')

        _tp(f'fase=generar_prosa detalle="Synthesizing {prose_count} prose negative examples ({lang_str})"')
        for lcode, n_pr in zip(langs, pr_splits):
            if n_pr > 0:
                rows = _generate_prose_examples_offline(tools, n_pr, lcode, rng)
                for r in rows:
                    r["language"] = lcode
                prose_rows.extend(rows)
        _tp(f'resultado="ok generar_prosa: {len(prose_rows)} examples ({lang_str})"')
    else:
        resolved_key = api_key or os.environ.get("OPENAI_API_KEY", "")
        is_local = any(h in api_base for h in ("127.0.0.1", "localhost", "0.0.0.0"))
        if not resolved_key and not is_local:
            raise SystemExit(
                "Missing --api-key (or OPENAI_API_KEY). Pass --offline-template to generate without an API key."
            )
        effective_model = _resolve_teacher_model(api_base, resolved_key, model, timeout=timeout)
        loaded_pack: Optional[dict[str, Any]] = None
        if prompt_pack_path:
            from tools.train.corpus_prompt_pack import load_prompt_pack

            loaded_pack = load_prompt_pack(prompt_pack_path, tools=tools, validate=True)
        print(f"[gen_corpus] Teacher API: {api_base} | model: {effective_model} | languages: {lang_str}", flush=True)
        for lcode, n_pt, n_mp, n_esc, n_pr in zip(langs, pt_splits, mp_splits, esc_splits, pr_splits):
            tr, mr, er, pr = _generate_with_teacher_api(
                tools=tools,
                per_tool=n_pt,
                missing_per_tool=n_mp,
                escalate_count=n_esc,
                prose_count=n_pr,
                missing_param_fn=missing_param_fn,
                escalate_fn=escalate_fn,
                language=lcode,
                api_base=api_base,
                api_key=resolved_key,
                model=effective_model,
                temperature=temperature,
                max_tokens=max_tokens,
                timeout=timeout,
                retries=retries,
                rng=rng,
                state_ratio=state_ratio,
                concurrency=concurrency,
                extra_body=teacher_extra_body,
                rejected=rejected,
                verify=teacher_verify,
                prompt_pack=loaded_pack,
            )
            for grp, dest in ((tr, tool_rows), (mr, missing_rows), (er, escalate_rows), (pr, prose_rows)):
                for r in grp:
                    r["language"] = lcode
                dest.extend(grp)

    mini_encoder_stats: Optional[dict[str, Any]] = None
    if mini_encoder_path:
        from tools.train.mini_encoder import MiniEncoder, filter_online_corpus_examples

        mini_enc = MiniEncoder.load(mini_encoder_path, tokenizer_id=tokenizer_id)
        tool_rows, raw_me_stats = filter_online_corpus_examples(
            mini_enc,
            tool_rows,
            dedup_cos_threshold=float(online_dedup_cos),
        )
        mini_encoder_stats = {
            "checkpoint": str(Path(mini_encoder_path).expanduser()),
            "total_candidates": int(raw_me_stats["total_candidates"]),
            "kept": int(raw_me_stats["kept"]),
            "rejected_dedup": int(raw_me_stats["rejected_dedup"]),
            "rejected_collision": int(raw_me_stats["rejected_collision"]),
            "dedup_cos_threshold": float(raw_me_stats["dedup_cos_threshold"]),
        }

    combined = tool_rows + missing_rows + escalate_rows + prose_rows

    # Stage 6: Deduplicate with n-gram Jaccard, then synthesize contrastive state-grounding pairs (1B)
    _tp(f'fase=deduplicar detalle="Deduplicating {len(combined)} examples (Jaccard >= {dedup_threshold})"')
    kept_base, dedup_stats = deduplicate_by_jaccard(
        combined,
        threshold=dedup_threshold,
        ngram_size=dedup_ngram,
        mode=dedup_mode,
        strip_state=False,
        emit_progress=True,
    )
    kept_tool_rows = [r for r in kept_base if r.get("category") == "tool"]
    grounding_missing_rows = _generate_state_grounding_contrastive_pairs(
        kept_tool_rows,
        missing_param_fn=missing_param_fn,
        language=langs[0],
        rng=rng,
        ratio=grounding_missing_ratio,
        required_by_tool={t["name"]: _lookup_params(t) for t in tools},
    )
    kept = list(kept_base) + grounding_missing_rows
    _tp(
        f'resultado="ok deduplicar: kept={dedup_stats["kept"]}/{dedup_stats["input"]} '
        f'(exact={dedup_stats["removed_exact"]}, near={dedup_stats["removed_near"]}, '
        f'grounding_missing={len(grounding_missing_rows)})"'
    )

    # Stage 7: Write train (and optional stratified eval split)
    _tp('fase=escribir detalle="Writing output JSONL file(s)"')
    out_p = Path(output_path).expanduser()
    out_p.parent.mkdir(parents=True, exist_ok=True)

    train_out_rows: list[dict[str, Any]]
    eval_out_rows: list[dict[str, Any]] = []

    if eval_output_path:
        eff_ratio = eval_ratio if eval_ratio > 0.0 else 0.2
        buckets: dict[str, list[dict[str, Any]]] = {}
        for r in kept:
            key = f"{r.get('category', 'other')}::{r.get('tool', r.get('branch', ''))}::{r.get('language', '')}"
            buckets.setdefault(key, []).append(r)
        train_out_rows = []
        for bkey in sorted(buckets.keys()):
            items = buckets[bkey]
            rng.shuffle(items)
            if len(items) >= 2:
                n_ev = max(1, int(round(len(items) * eff_ratio)))
                n_ev = min(n_ev, len(items) - 1)
                eval_out_rows.extend(items[:n_ev])
                train_out_rows.extend(items[n_ev:])
            else:
                train_out_rows.extend(items)
        rng.shuffle(train_out_rows)
        rng.shuffle(eval_out_rows)
    else:
        train_out_rows = list(kept)
        rng.shuffle(train_out_rows)

    total_files = 2 if eval_output_path else 1
    with out_p.open("w", encoding="utf-8") as fh:
        for r in train_out_rows:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    _tp(f'hecho=1 total={total_files} unidad=archivos detalle="{out_p.name} ({len(train_out_rows)})"')

    if eval_output_path:
        ev_p = Path(eval_output_path).expanduser()
        ev_p.parent.mkdir(parents=True, exist_ok=True)
        with ev_p.open("w", encoding="utf-8") as fh:
            for r in eval_out_rows:
                fh.write(json.dumps(r, ensure_ascii=False) + "\n")
        _tp(f'hecho=2 total={total_files} unidad=archivos detalle="{ev_p.name} ({len(eval_out_rows)})"')

    _tp(
        f'resultado="ok escribir: train={len(train_out_rows)}'
        + (f', eval={len(eval_out_rows)}' if eval_output_path else '')
        + '"'
    )

    by_category: dict[str, int] = {}
    for r in kept:
        cat = str(r.get("category") or "other")
        by_category[cat] = by_category.get(cat, 0) + 1

    summary: dict[str, Any] = {
        "output": str(out_p),
        "eval_output": str(Path(eval_output_path).expanduser()) if eval_output_path else None,
        "language": language,
        "mode": "offline_template" if offline_template else "teacher_api",
        "num_tools": len(tools),
        "train_count": len(train_out_rows),
        "eval_count": len(eval_out_rows),
        "state_grounding_missing": len(grounding_missing_rows),
        "by_category": by_category,
        "dedup": dedup_stats,
        "teacher_rejected": rejected,
        "capacity_audit": capacity_audit,
    }
    if prompt_pack_path:
        summary["prompt_pack"] = str(Path(prompt_pack_path).expanduser())
    if mini_encoder_stats is not None:
        summary["mini_encoder_filter"] = mini_encoder_stats
    return summary


class _ExplicitIntAction(argparse.Action):
    """Store an integer value and record that the flag was explicitly provided."""

    def __call__(self, parser, namespace, values, option_string=None):
        setattr(namespace, self.dest, int(values))
        setattr(namespace, f"_{self.dest}_explicit", True)


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        prog="gen_corpus.py",
        description=(
            "Generic, domain-agnostic JSONL corpus generator for codi-engine Tool Trees. "
            "Supports OpenAI-compatible teacher endpoints and deterministic --offline-template mode."
        ),
    )
    ap.add_argument("--tools-schema", required=True, help="Path to OpenAI-format tools_schema.json.")
    ap.add_argument("--output", required=True, help="Output JSONL file path (e.g. train.jsonl).")
    ap.add_argument("--eval-out", default=None, help="Optional disjoint stratified eval JSONL file path.")
    ap.add_argument("--eval-ratio", type=float, default=0.2, help="Eval split fraction when --eval-out is set (default: 0.2).")
    ap.add_argument("--language", default="en", help="Language code(s), comma-separated: es, en, pt, es,en,pt (default: en).")
    ap.add_argument(
        "--offline-template",
        action="store_true",
        help="Generate deterministically from JSON Schema templates with zero API calls.",
    )
    ap.add_argument(
        "--api-base",
        default=os.environ.get("OPENAI_BASE_URL", "https://api.openai.com/v1"),
        help="OpenAI-compatible API base URL.",
    )
    ap.add_argument("--api-key", default=os.environ.get("OPENAI_API_KEY", ""), help="API key for teacher endpoint.")
    ap.add_argument("--model", default="gpt-4o-mini", help="Teacher model ID (default: gpt-4o-mini).")
    ap.add_argument("--temperature", type=float, default=0.7, help="Teacher sampling temperature (default: 0.7).")
    ap.add_argument("--max-tokens", type=int, default=2048, help="Teacher max tokens per batch (default: 2048).")
    ap.add_argument("--timeout", type=float, default=180.0, help="HTTP timeout in seconds (default: 180).")
    ap.add_argument("--retries", type=int, default=2, help="HTTP retry count (default: 2).")
    ap.add_argument("--concurrency", type=int, default=4, help="Parallel teacher requests; some local engines garble text under heavier load (default: 4).")
    ap.add_argument(
        "--state-ratio", type=float, default=0.5,
        help="Fraction of teacher tool examples that carry a State block (default: 0.5).",
    )
    ap.add_argument(
        "--teacher-verify", action=argparse.BooleanOptionalAction, default=True,
        help="Have the teacher re-label every message blind and keep only matching labels (default: on).",
    )
    ap.add_argument(
        "--teacher-extra-body", type=json.loads, default=None,
        help='Extra JSON merged into teacher requests, e.g. \'{"chat_template_kwargs": {"enable_thinking": false}}\'.',
    )
    ap.add_argument("--per-tool", type=int, default=20, help="Exact tool-call examples per tool (default: 20).")
    ap.add_argument("--missing-per-tool", type=int, default=4, help="Missing-parameter examples per tool (default: 4).")
    ap.add_argument("--escalate-count", type=int, default=20, help="Escalation/derivation examples (default: 20).")
    ap.add_argument("--prose-count", type=int, default=40, help="General prose negative examples (default: 40).")
    ap.add_argument(
        "--missing-param-fn",
        default="falta_dato",
        help="Function name for missing-parameter clarification (e.g. falta_dato, ask_clarification).",
    )
    ap.add_argument(
        "--escalate-fn",
        default="derivar",
        help="Function name for escalation/derivation (e.g. derivar, escalate).",
    )
    ap.add_argument(
        "--dedup-threshold",
        type=float,
        default=0.85,
        help="N-gram Jaccard near-duplicate cutoff in (0, 1]; 0 disables near-dedup (default: 0.85).",
    )
    ap.add_argument("--dedup-ngram", type=int, default=3, help="N-gram length for Jaccard dedup (default: 3).")
    ap.add_argument("--dedup-mode", choices=["char", "word"], default="char", help="N-gram mode (default: char).")
    ap.add_argument("--seed", type=int, default=42, help="Random seed (default: 42).")
    ap.add_argument("--tree-spec", default=None, help="Optional tree_spec.json path for per-branch capacity audit.")
    ap.add_argument(
        "--model-hidden-size",
        action=_ExplicitIntAction,
        type=int,
        default=2560,
        help="Target model hidden_size D for group capacity warning (default: 2560).",
    )
    ap.add_argument(
        "--bacodi",
        default=None,
        help="Optional .bacodi path to auto-read hidden_size D when --model-hidden-size is not explicitly set.",
    )
    ap.add_argument(
        "--grounding-missing-ratio",
        type=float,
        default=0.15,
        help="Fraction of valid tool rows cloned as entity-missing-from-state contrastive pairs (default: 0.15, 0.0=disabled).",
    )
    ap.add_argument(
        "--mini-encoder",
        default=None,
        help="Optional MiniEncoder .pt checkpoint for online latent near-duplicate filtering of generated tool rows.",
    )
    ap.add_argument(
        "--online-dedup-cos",
        type=float,
        default=0.97,
        help="Cosine similarity threshold for --mini-encoder online near-duplicate filtering (default: 0.97).",
    )
    ap.add_argument(
        "--audit-cdnv-bacodi",
        default=None,
        help="Optional frozen base .bacodi: after generating the corpus, immediately run directional CDNV using codi-engine on the exact target model.",
    )
    ap.add_argument(
        "--audit-backend",
        choices=["auto", "cuda", "cpu", "vulkan", "metal", "pytorch"],
        default="auto",
        help="Backend for --audit-cdnv-bacodi (default: auto -> codi-engine native).",
    )
    ap.add_argument("--audit-cdnv-json", default=None, help="Optional path to save the CDNV audit JSON report.")
    ap.add_argument("--tokenizer", default="Qwen/Qwen3.5-4B", help="Tokenizer ID when running --audit-cdnv-bacodi.")
    ap.add_argument(
        "--prompt-pack",
        default=None,
        help="Optional Corpus Prompt Pack JSON (specs/corpus_prompts.json) injecting domain guides, spoken glossary, styles, prose rules, and judge/proofread rubrics.",
    )
    ap.add_argument(
        "--repair", action="store_true",
        help="Do not generate from scratch: re-read --output (and --eval-out) blind, drop bad rows and replace only those.",
    )
    ap.add_argument("--json", dest="as_json", action="store_true", help="Print generation summary as JSON.")
    return ap


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    if args.repair:
        if args.offline_template:
            raise SystemExit("--repair needs a teacher endpoint; it cannot run with --offline-template.")
        summary = repair_corpus(
            tools_schema_path=args.tools_schema,
            corpus_paths=[p for p in (args.output, args.eval_out) if p],
            languages=_parse_languages(args.language),
            missing_param_fn=args.missing_param_fn,
            api_base=args.api_base, api_key=args.api_key, model=args.model, temperature=args.temperature,
            max_tokens=args.max_tokens, timeout=args.timeout, retries=args.retries, concurrency=args.concurrency,
            teacher_extra_body=args.teacher_extra_body, state_ratio=args.state_ratio, seed=args.seed,
            prompt_pack_path=args.prompt_pack,
        )
        print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)
        return 0
    explicit_hs = getattr(args, "_model_hidden_size_explicit", False)
    eff_hidden_size = args.model_hidden_size if (explicit_hs or not args.bacodi) else None
    summary = generate_corpus(
        tools_schema_path=args.tools_schema,
        output_path=args.output,
        eval_output_path=args.eval_out,
        eval_ratio=args.eval_ratio,
        language=args.language,
        offline_template=args.offline_template,
        api_base=args.api_base,
        api_key=args.api_key,
        model=args.model,
        temperature=args.temperature,
        max_tokens=args.max_tokens,
        timeout=args.timeout,
        retries=args.retries,
        per_tool=args.per_tool,
        missing_per_tool=args.missing_per_tool,
        escalate_count=args.escalate_count,
        prose_count=args.prose_count,
        missing_param_fn=args.missing_param_fn,
        escalate_fn=args.escalate_fn,
        dedup_threshold=args.dedup_threshold,
        dedup_ngram=args.dedup_ngram,
        dedup_mode=args.dedup_mode,
        seed=args.seed,
        tree_spec_path=args.tree_spec,
        model_hidden_size=eff_hidden_size,
        bacodi_path=args.bacodi,
        grounding_missing_ratio=args.grounding_missing_ratio,
        mini_encoder_path=args.mini_encoder,
        online_dedup_cos=args.online_dedup_cos,
        state_ratio=args.state_ratio,
        concurrency=args.concurrency,
        teacher_extra_body=args.teacher_extra_body,
        teacher_verify=args.teacher_verify,
        prompt_pack_path=args.prompt_pack,
    )
    if args.audit_cdnv_bacodi:
        from .corpus_tools import format_cdnv_report, run_cdnv_diagnostic
        cdnv_report = run_cdnv_diagnostic(
            base_model=args.tokenizer,
            bacodi_path=args.audit_cdnv_bacodi,
            data_path=args.output,
            label_field="tool",
            engine_backend=args.audit_backend,
            out_json=args.audit_cdnv_json,
        )
        summary["cdnv_audit"] = cdnv_report["summary"]
        if not args.as_json:
            print("\n" + format_cdnv_report(cdnv_report), flush=True)

    if args.as_json:
        print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)
    else:
        print(
            f"[gen_corpus] mode={summary['mode']} lang={summary['language']} "
            f"tools={summary['num_tools']} train={summary['train_count']} eval={summary['eval_count']} "
            f"kept={summary['dedup']['kept']}/{summary['dedup']['input']}",
            flush=True,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
