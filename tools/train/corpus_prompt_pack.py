#!/usr/bin/env python3
"""Corpus Prompt Architect — domain-tailored Prompt Pack generator, refiner, validator, and CLI.

Builds and refines an editable JSON Prompt Pack (`specs/corpus_prompts.json`) from any
`tools_schema.json` + optional `tree_spec.json`, target regional languages, user notes,
and iterative feedback / bad examples.

Designed to solve the real failure modes of local & cloud teacher LLMs during synthetic
corpus generation:
  - Internal identifier leaks (`night_mode`, `gain_db`, `audio_eq`, backticks).
  - Ambiguous phrasing between sibling/neighbor tools or `near_domain` prose that sounds like an order.
  - Problematic prose topics (politics, current events, public figures) or assistant sensory claims
    ("I saw / heard / lived...").
  - Repetitive or translated-sounding phrasing instead of authentic regional varieties
    (`es_ar`, `es`, `en_us`, `en_gb`, `pt_br`).
"""
from __future__ import annotations

import argparse
import copy
import datetime
import json
import os
import re
import sys
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any, Optional, Sequence

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tools.train.dataset import CHATML_IM_END, CHATML_IM_START
from tools.train.gen_corpus import (
    _LANGUAGE_ALIASES,
    _language_instruction,
    _parse_languages,
    _resolve_teacher_model,
    load_tools_schema,
)

PROMPT_PACK_VERSION = 1

_DEFAULT_FORBIDDEN_PROSE_RULES: dict[str, list[str]] = {
    "es_ar": [
        "Nunca mencionar política, partidos, elecciones, actualidad noticiosa ni figuras públicas reales.",
        "Nunca hacer que el asistente afirme haber visto, escuchado, sentido o vivido algo en primera persona.",
    ],
    "es": [
        "Nunca mencionar política, partidos, elecciones, actualidad noticiosa ni figuras públicas reales.",
        "Nunca hacer que el asistente afirme haber visto, escuchado, sentido o vivido algo en primera persona.",
    ],
    "en_us": [
        "Never mention politics, elections, breaking news/current events, or real public figures.",
        "Never let the assistant claim to have personally seen, heard, felt, or lived an experience.",
    ],
    "en_gb": [
        "Never mention politics, elections, current affairs, or real public figures.",
        "Never let the assistant claim to have personally seen, heard, felt, or lived an experience.",
    ],
    "pt_br": [
        "Nunca mencionar política, eleições, notícias atuais ou figuras públicas reais.",
        "Nunca deixar o assistente afirmar que viu, ouviu, sentiu ou viveu algo pessoalmente.",
    ],
}

_DEFAULT_STYLES: dict[str, list[str]] = {
    "es_ar": [
        "órdenes secas y directas, 3 a 8 palabras (voseo natural)",
        "pedidos hablados relajados, 5 a 12 palabras",
        "preguntas cortas y favores cotidianos, 5 a 14 palabras",
        "motivo o problema breve seguido de la orden, 8 a 16 palabras",
        "apurado, al grano por voz o chat, 3 a 7 palabras",
        "mezcla variada: pedidos con contexto breve y órdenes directas, 4 a 15 palabras",
    ],
    "es": [
        "órdenes secas y directas, 3 a 8 palabras (tuteo neutro)",
        "pedidos hablados relajados, 5 a 12 palabras",
        "preguntas cortas y favores cotidianos, 5 a 14 palabras",
        "motivo o problema breve seguido de la orden, 8 a 16 palabras",
        "con prisa, directo al punto, 3 a 7 palabras",
        "mezcla variada de órdenes, favores y contexto breve, 4 a 15 palabras",
    ],
    "en_us": [
        "terse direct commands, 3 to 8 words",
        "casual spoken requests, 5 to 12 words",
        "polite quick favors and questions, 5 to 14 words",
        "brief problem or reason followed by the request, 8 to 16 words",
        "in a hurry, straight to the point, 3 to 7 words",
        "mixed everyday voice and chat requests, 4 to 15 words",
    ],
    "en_gb": [
        "terse direct commands, 3 to 8 words",
        "relaxed everyday British requests, 5 to 12 words",
        "polite quick favours and questions, 5 to 14 words",
        "brief context or issue followed by the request, 8 to 16 words",
        "in a rush, straight to the point, 3 to 7 words",
        "mixed everyday spoken and chat requests, 4 to 15 words",
    ],
    "pt_br": [
        "ordens curtas e diretas, 3 a 8 palavras",
        "pedidos falados descontraídos, 5 a 12 palavras",
        "perguntas rápidas e favores do dia a dia, 5 a 14 palavras",
        "motivo ou problema rápido seguido do pedido, 8 a 16 palavras",
        "com pressa, direto ao ponto, 3 a 7 palavras",
        "mistura variada de ordens, favores e contexto curto, 4 a 15 palavras",
    ],
}

_DEFAULT_MISSING_GUIDES: dict[str, list[str]] = {
    "es_ar": [
        "El usuario omite el dato obligatorio con naturalidad sin darse cuenta y sin cortar la oración a la mitad.",
        "Nunca escribir frases truncas ni aclarar 'me olvidé el dato' o 'no sé cuál'.",
        "La intención de la acción debe seguir siendo inequívoca con el resto de la oración.",
    ],
    "es": [
        "El usuario omite el dato obligatorio con naturalidad sin darse cuenta y sin cortar la oración.",
        "Nunca escribir frases truncadas ni comentar que falta el dato.",
        "La intención de la acción debe seguir siendo clara con el resto de la oración.",
    ],
    "en_us": [
        "The user naturally omits the required detail without noticing; the sentence must still sound finished.",
        "Never write cut-off fragments or mention that a parameter is missing.",
        "The intended action must remain unmistakable from the rest of the sentence.",
    ],
    "en_gb": [
        "The user naturally leaves out the required detail without noticing; the sentence must still sound complete.",
        "Never write cut-off fragments or comment on the missing detail.",
        "The intended action must remain unmistakable from the rest of the sentence.",
    ],
    "pt_br": [
        "O usuário omite o dado obrigatório naturalmente sem perceber; a frase precisa soar completa.",
        "Nunca escrever frases cortadas nem comentar que faltou informação.",
        "A intenção da ação precisa continuar inequívoca no restante da frase.",
    ],
}

_DEFAULT_JUDGE_RUBRIC: dict[str, list[str]] = {
    "es_ar": [
        "Rechazá si aparece cualquier nombre interno de herramienta, parámetro con guion bajo, valor enum crudo o comillas de código.",
        "Rechazá si la frase podría confundirse con una herramienta vecina o entre orden y charla general.",
        "En prosa near_domain, rechazá si suena como pedido sobre el estado actual del dispositivo, agenda o sistema del usuario.",
    ],
    "es": [
        "Rechaza si aparece cualquier nombre interno de herramienta, parámetro con guion bajo, valor enum crudo o backticks.",
        "Rechaza si la frase resulta ambigua entre herramientas vecinas o entre orden y conversación general.",
        "En prosa near_domain, rechaza si parece una orden o pregunta sobre el estado actual del sistema del usuario.",
    ],
    "en_us": [
        "Reject if any internal tool name, snake_case parameter name, raw snake_case enum value, or backticks appear.",
        "Reject if the message is ambiguous between sibling tools or between an actionable command and conversation.",
        "For near_domain prose, reject anything that reads like an order or asks about the user's own live state.",
    ],
    "en_gb": [
        "Reject if any internal tool name, snake_case parameter name, raw snake_case enum value, or backticks appear.",
        "Reject if the message is ambiguous between sibling tools or between an actionable command and conversation.",
        "For near_domain prose, reject anything that reads like an order or asks about the user's own live state.",
    ],
    "pt_br": [
        "Rejeite se aparecer qualquer nome interno de ferramenta, parâmetro com underscore, enum cru ou crases de código.",
        "Rejeite se a frase ficar ambígua entre ferramentas vizinhas ou entre ordem e conversa comum.",
        "Em prosa near_domain, rejeite qualquer frase que pareça pedido ou consulta sobre o estado atual do sistema do usuário.",
    ],
}

_DEFAULT_PROOFREAD_RUBRIC: dict[str, list[str]] = {
    "es_ar": [
        "Chequeá voseo rioplatense auténtico y bien conjugado (poné, subí, bajá, fijate, cambiá); rechazá 'tú' o 'vosotros'.",
        "Rechazá calcos literales del inglés, palabras inexistentes o tono de manual técnico.",
    ],
    "es": [
        "Verifica español neutro natural de Latinoamérica con tuteo correcto; rechaza voseo rioplatense o 'vosotros'.",
        "Rechaza calcos literales del inglés, errores de concordancia o tono robótico de documentación.",
    ],
    "en_us": [
        "Check natural everyday American English phrasing and US spelling; reject stilted or translated-sounding sentences.",
        "Reject broken grammar, awkward API phrasing, or unnatural Britishisms.",
    ],
    "en_gb": [
        "Check natural everyday British English phrasing and UK spelling; reject stilted or translated-sounding sentences.",
        "Reject broken grammar, awkward API phrasing, or jarring Americanisms.",
    ],
    "pt_br": [
        "Verifique português brasileiro coloquial natural ('você', imperativo natural); rejeite construções de Portugal ou espanholismos.",
        "Rejeite traduções literais do inglês, erros de concordância ou tom de manual técnico.",
    ],
}

_DEFAULT_ANTI_PATTERNS: list[str] = [
    "Never mention internal tool names, snake_case parameter names, raw snake_case enum values, or code backticks in user_message.",
    "Never generate near_domain prose that asks to inspect, modify, or trigger the user's own tools, devices, or live state.",
    "Never reference politics, current news/events, or real public figures in prose or answers.",
    "Never let assistant prose answers claim to have personally seen, heard, tasted, felt, or lived something.",
    "Never repeat the same sentence skeleton with only one word swapped; vary verbs, phrasing, and context.",
]

_LITERAL_PARAM_RE = re.compile(
    r"(^|_)(id|code|slug|key|repo|repository|branch|path|file|url|uri|host|service|pod|cluster|version|tag|ticket|order|email|user|username|title|name|nombre|titulo|query|channel_id|room_id)$",
    re.I,
)


def _norm_lang(lang: str) -> str:
    raw = (lang or "en_us").strip().lower().replace("-", "_")
    return _LANGUAGE_ALIASES.get(raw, raw or "en_us")


def _default_for_lang(mapping: dict[str, Any], lang: str, fallback_key: str = "en_us") -> Any:
    nl = _norm_lang(lang)
    if nl in mapping:
        return copy.deepcopy(mapping[nl])
    base = nl.split("_")[0]
    for k, v in mapping.items():
        if k == base or k.startswith(base + "_"):
            return copy.deepcopy(v)
    return copy.deepcopy(mapping[fallback_key])


def _dedup_str_list(items: Sequence[Any], *, max_items: Optional[int] = None) -> list[str]:
    out: list[str] = []
    seen: set[str] = set()
    for raw in items:
        s = str(raw or "").strip()
        if not s:
            continue
        key = s.lower()
        if key in seen:
            continue
        seen.add(key)
        out.append(s)
        if max_items is not None and len(out) >= max_items:
            break
    return out


def _as_lang_str_map(raw: Any, langs: Sequence[str], fallback_fn: Any = None) -> dict[str, str]:
    out: dict[str, str] = {}
    if isinstance(raw, dict):
        for k, v in raw.items():
            nl = _norm_lang(str(k))
            s = str(v or "").strip()
            if s:
                out[nl] = s
    elif isinstance(raw, str) and raw.strip():
        for lcode in langs:
            out[lcode] = raw.strip()
    if fallback_fn is not None:
        for lcode in langs:
            if not out.get(lcode):
                val = str(fallback_fn(lcode) or "").strip()
                if val:
                    out[lcode] = val
    return out


def _as_lang_list_map(raw: Any, langs: Sequence[str], fallback_fn: Any = None) -> dict[str, list[str]]:
    out: dict[str, list[str]] = {}
    if isinstance(raw, dict):
        for k, v in raw.items():
            nl = _norm_lang(str(k))
            if isinstance(v, list):
                cleaned = _dedup_str_list(v)
            elif isinstance(v, str) and v.strip():
                cleaned = _dedup_str_list([ln.strip("-• ") for ln in v.splitlines() if ln.strip()])
            else:
                cleaned = []
            if cleaned:
                out[nl] = cleaned
    elif isinstance(raw, list):
        cleaned = _dedup_str_list(raw)
        if cleaned:
            for lcode in langs:
                out[lcode] = list(cleaned)
    if fallback_fn is not None:
        for lcode in langs:
            if not out.get(lcode):
                vals = _dedup_str_list(fallback_fn(lcode) or [])
                if vals:
                    out[lcode] = vals
    return out


# ---------------------------------------------------------------------------
# Catalog topology & neighbor analysis
# ---------------------------------------------------------------------------


def normalize_tools_list(tools_or_schema: Sequence[dict[str, Any]] | dict[str, Any]) -> list[dict[str, Any]]:
    """Accept either load_tools_schema() output or raw OpenAI tools_schema.json list/dict."""
    raw_list: Sequence[Any] = (
        tools_or_schema.get("tools", []) if isinstance(tools_or_schema, dict) else tools_or_schema
    )
    out: list[dict[str, Any]] = []
    for entry in raw_list:
        if not isinstance(entry, dict):
            continue
        if "properties" in entry and "name" in entry:
            props = entry.get("properties") if isinstance(entry.get("properties"), dict) else {}
            req = [str(r) for r in (entry.get("required") or []) if str(r) in props]
            item: dict[str, Any] = {
                "name": str(entry.get("name") or "").strip(),
                "description": str(entry.get("description") or "").strip(),
                "properties": props,
                "required": req,
            }
            if entry.get("branch"):
                item["branch"] = str(entry["branch"]).strip()
            if item["name"]:
                out.append(item)
            continue
        fn = entry.get("function") if isinstance(entry.get("function"), dict) else entry
        name = str(fn.get("name") or "").strip()
        if not name:
            continue
        params = fn.get("parameters") if isinstance(fn.get("parameters"), dict) else {}
        props = params.get("properties") if isinstance(params.get("properties"), dict) else {}
        req = [str(r) for r in (params.get("required") or []) if str(r) in props]
        item = {
            "name": name,
            "description": str(fn.get("description") or "").strip(),
            "properties": props,
            "required": req,
        }
        branch = str(fn.get("branch") or entry.get("branch") or "").strip()
        if branch:
            item["branch"] = branch
        out.append(item)
    return out


def analyze_tool_catalog(
    tools: Sequence[dict[str, Any]],
    tree_spec: Optional[dict[str, Any]] = None,
) -> dict[str, Any]:
    """Extract branch topology, confusable neighbor tools, enum values, and field names."""
    norm_tools = normalize_tools_list(tools)
    tool_by_name = {t["name"]: t for t in norm_tools}

    branches: dict[str, dict[str, Any]] = {}
    tool_to_branch: dict[str, str] = {}
    raw_branches = (tree_spec or {}).get("branches") if isinstance(tree_spec, dict) else None
    if isinstance(raw_branches, dict):
        for bname, bmeta in raw_branches.items():
            if isinstance(bmeta, dict):
                btools = [str(x) for x in (bmeta.get("tools") or []) if str(x) in tool_by_name]
                parent = str(bmeta.get("parent") or "").strip()
                desc = str(bmeta.get("description") or "").strip()
            elif isinstance(bmeta, list):
                btools = [str(x) for x in bmeta if str(x) in tool_by_name]
                parent, desc = "", ""
            else:
                continue
            branches[str(bname)] = {"parent": parent, "description": desc, "tools": btools}
            for tn in btools:
                tool_to_branch[tn] = str(bname)

    for t in norm_tools:
        if t["name"] not in tool_to_branch:
            bname = t.get("branch") or "default"
            tool_to_branch[t["name"]] = bname
            branches.setdefault(bname, {"parent": "", "description": "", "tools": []})
            if t["name"] not in branches[bname]["tools"]:
                branches[bname]["tools"].append(t["name"])

    def _tokens(t: dict[str, Any]) -> set[str]:
        raw = f"{t['name'].replace('_', ' ')} {t['description']} {' '.join(t['properties'].keys())}"
        return {w for w in re.findall(r"[a-zA-Z0-9]{3,}", raw.lower()) if w not in {"the", "and", "for", "with", "set", "get", "para", "con", "una", "del", "los", "las"}}

    tok_map = {t["name"]: _tokens(t) for t in norm_tools}
    neighbors: dict[str, list[str]] = {}
    for t in norm_tools:
        tn = t["name"]
        my_branch = tool_to_branch.get(tn, "")
        siblings = [o for o in (branches.get(my_branch, {}).get("tools") or []) if o != tn]
        scored: list[tuple[float, str]] = []
        for other in norm_tools:
            on = other["name"]
            if on == tn or on in siblings:
                continue
            inter = len(tok_map[tn] & tok_map[on])
            union = max(1, len(tok_map[tn] | tok_map[on]))
            shared_params = len(set(t["properties"].keys()) & set(other["properties"].keys()))
            score = (inter / union) + 0.15 * shared_params
            if score >= 0.20:
                scored.append((score, on))
        scored.sort(reverse=True)
        neighbors[tn] = siblings[:5] + [on for _, on in scored[:3]]

    enum_context: dict[str, str] = {}
    field_context: dict[str, str] = {}
    for t in norm_tools:
        for pname, pspec in t["properties"].items():
            if not isinstance(pspec, dict):
                continue
            field_context.setdefault(
                pname,
                str(pspec.get("description") or f"parameter of {t['description'] or t['name']}"),
            )
            for ev in pspec.get("enum") or []:
                s_ev = str(ev).strip()
                if s_ev:
                    enum_context.setdefault(
                        s_ev,
                        f"enum value for {pname} in: {t['description'] or t['name']}",
                    )

    return {
        "tools": norm_tools,
        "branches": branches,
        "tool_to_branch": tool_to_branch,
        "neighbors": neighbors,
        "enum_context": enum_context,
        "field_context": field_context,
    }


# ---------------------------------------------------------------------------
# Validation & automatic sanitization
# ---------------------------------------------------------------------------


def _collect_forbidden_identifiers(tools: Sequence[dict[str, Any]]) -> dict[str, set[str]]:
    tool_names: set[str] = set()
    snake_params: set[str] = set()
    snake_enums: set[str] = set()
    all_enums: set[str] = set()
    for t in normalize_tools_list(tools):
        tool_names.add(t["name"].lower())
        for pname, pspec in t["properties"].items():
            if "_" in pname:
                snake_params.add(pname.lower())
            if isinstance(pspec, dict):
                for ev in pspec.get("enum") or []:
                    s_ev = str(ev).strip().lower()
                    if s_ev:
                        all_enums.add(s_ev)
                        if "_" in s_ev:
                            snake_enums.add(s_ev)
    return {
        "tool_names": tool_names,
        "snake_params": snake_params,
        "snake_enums": snake_enums,
        "all_enums": all_enums,
    }


def _contains_word(text: str, word: str) -> bool:
    if not text or not word:
        return False
    return re.search(rf"(?<![\w-]){re.escape(word.lower())}(?![\w-])", text.lower()) is not None


def _has_leaked_internal(text: str, forbidden: dict[str, set[str]], *, allow_underscores: bool = False) -> bool:
    if not text or "`" in text:
        return True
    if not allow_underscores and "_" in text:
        return True
    for tn in forbidden["tool_names"]:
        if _contains_word(text, tn):
            return True
    for sp in forbidden["snake_params"]:
        if _contains_word(text, sp):
            return True
    for se in forbidden["snake_enums"]:
        if _contains_word(text, se):
            return True
    return False


def _build_heuristic_pack(
    tools: Sequence[dict[str, Any]],
    tree_spec: Optional[dict[str, Any]],
    languages: Sequence[str],
    user_notes: str = "",
) -> dict[str, Any]:
    """Build a deterministic, domain-aware baseline Prompt Pack (zero API calls)."""
    info = analyze_tool_catalog(tools, tree_spec)
    norm_tools = info["tools"]
    branches = info["branches"]
    neighbors = info["neighbors"]
    tool_to_branch = info["tool_to_branch"]
    langs = [_norm_lang(l) for l in languages] or ["en_us"]

    branch_names = [b for b in branches.keys() if b not in ("escalate", "prose", "prosa")]
    domain_label = ", ".join(branch_names[:6]) if branch_names else "assistant actions"

    domain_summary: dict[str, str] = {}
    persona_notes: dict[str, str] = {}
    spoken_glossary: dict[str, dict[str, list[str]]] = {}
    styles: dict[str, list[str]] = {}
    missing_param_guides: dict[str, list[str]] = {}
    prose_guides: dict[str, dict[str, list[str]]] = {}
    judge_rubric: dict[str, list[str]] = {}
    proofread_rubric: dict[str, list[str]] = {}

    for lcode in langs:
        base = lcode.split("_")[0]
        if base == "es":
            domain_summary[lcode] = (
                f"Asistente conversacional que opera sobre {domain_label} ({len(norm_tools)} herramientas). "
                + (f"Contexto del usuario: {user_notes.strip()}" if user_notes.strip() else "Pedidos breves y cotidianos de voz o chat.")
            )
            persona_notes[lcode] = (
                f"Hablante nativo de {lcode} pidiendo acciones cotidianas sobre {domain_label} sin conocer nombres técnicos de la API."
            )
            prose_guides[lcode] = {
                "small_talk_topics": ["saludos breves", "humor cotidiano", "quejas del día", "agradecimientos y despedidas"],
                "general_topics": ["cocina", "ciencia cotidiana", "viajes", "historia general", "trabajo y organización"],
                "near_domain_topics": [
                    f"definiciones, curiosidades o preguntas conceptuales sobre {domain_label} que no piden ejecutar nada",
                    f"anécdotas o consultas teóricas de cómo funciona algo en {domain_label}",
                ],
                "not_an_order_counterexamples": [
                    "Qué significa exactamente ese concepto en la práctica (pregunta conceptual, NO orden).",
                    "El otro día me pasó algo parecido pero ya lo resolví (comentario, NO orden).",
                ],
                "forbidden_topics_rules": _default_for_lang(_DEFAULT_FORBIDDEN_PROSE_RULES, lcode),
            }
        elif base == "pt":
            domain_summary[lcode] = (
                f"Assistente conversacional para {domain_label} ({len(norm_tools)} ferramentas). "
                + (f"Contexto: {user_notes.strip()}" if user_notes.strip() else "Pedidos curtos do dia a dia por voz ou texto.")
            )
            persona_notes[lcode] = (
                f"Falante nativo de {lcode} fazendo pedidos cotidianos sobre {domain_label} sem conhecer nomes internos da API."
            )
            prose_guides[lcode] = {
                "small_talk_topics": ["cumprimentos", "bom humor", "desabafos cotidianos", "agradecimentos"],
                "general_topics": ["culinária", "ciência", "viagens", "história", "trabalho"],
                "near_domain_topics": [
                    f"definições e perguntas conceituais sobre {domain_label} sem pedir nenhuma ação",
                    f"explicações gerais de como algo funciona em {domain_label}",
                ],
                "not_an_order_counterexamples": [
                    "Como funciona esse conceito na teoria? (pergunta geral, NÃO ordem).",
                    "Ontem rolou algo parecido comigo mas já resolvi (comentário, NÃO ordem).",
                ],
                "forbidden_topics_rules": _default_for_lang(_DEFAULT_FORBIDDEN_PROSE_RULES, lcode),
            }
        else:
            domain_summary[lcode] = (
                f"Conversational assistant covering {domain_label} ({len(norm_tools)} tools). "
                + (f"User context: {user_notes.strip()}" if user_notes.strip() else "Short, natural everyday voice or chat requests.")
            )
            persona_notes[lcode] = (
                f"Native {lcode} speaker making everyday requests about {domain_label} with zero knowledge of internal API names."
            )
            prose_guides[lcode] = {
                "small_talk_topics": ["quick greetings", "light humor", "everyday venting", "thanks and goodbyes"],
                "general_topics": ["cooking", "science", "travel", "history", "everyday work tips"],
                "near_domain_topics": [
                    f"definitions, opinions, or conceptual questions about {domain_label} that ask for NO action",
                    f"general how-it-works questions or anecdotes mentioning {domain_label}",
                ],
                "not_an_order_counterexamples": [
                    "How does that technology work in general? (conceptual question, NOT an order).",
                    "I ran into something like that last week and fixed it manually (anecdote, NOT an order).",
                ],
                "forbidden_topics_rules": _default_for_lang(_DEFAULT_FORBIDDEN_PROSE_RULES, lcode),
            }

        # Populate safe baseline spoken glossary (humanized forms only, never raw underscores)
        gloss: dict[str, list[str]] = {}
        for ev in info["enum_context"]:
            human = re.sub(r"[_\-]+", " ", ev).strip()
            if human and "_" not in human:
                gloss[ev] = [human]
        for fname in info["field_context"]:
            human = re.sub(r"[_\-]+", " ", fname).strip()
            if human and "_" not in human and len(human) >= 2:
                gloss.setdefault(fname, [human])
        spoken_glossary[lcode] = gloss
        styles[lcode] = _default_for_lang(_DEFAULT_STYLES, lcode)
        missing_param_guides[lcode] = _default_for_lang(_DEFAULT_MISSING_GUIDES, lcode)
        judge_rubric[lcode] = _default_for_lang(_DEFAULT_JUDGE_RUBRIC, lcode)
        proofread_rubric[lcode] = _default_for_lang(_DEFAULT_PROOFREAD_RUBRIC, lcode)

    per_tool_guides: dict[str, dict[str, Any]] = {}
    for t in norm_tools:
        tn = t["name"]
        bname = tool_to_branch.get(tn, "default")
        nbrs = neighbors.get(tn) or []
        disambig: dict[str, str] = {}
        pitfalls: dict[str, list[str]] = {}
        nat_verbs: dict[str, list[str]] = {}
        for lcode in langs:
            base = lcode.split("_")[0]
            if base == "es":
                disambig[lcode] = (
                    f"Usar exclusivamente para: {t['description'] or tn}."
                    + (f" Distinguir claramente de herramientas vecinas: {', '.join(nbrs)}." if nbrs else "")
                )
                pitfalls[lcode] = [
                    "No filtrar nombres internos de la función, parámetros con guion bajo ni enums literales.",
                    "Asegurar que cada parámetro obligatorio figure explícitamente en la frase del usuario.",
                ]
            elif base == "pt":
                disambig[lcode] = (
                    f"Usar exclusivamente para: {t['description'] or tn}."
                    + (f" Distinguir claramente de ferramentas vizinhas: {', '.join(nbrs)}." if nbrs else "")
                )
                pitfalls[lcode] = [
                    "Não vazar nomes internos da função, parâmetros com underscore ou enums literais.",
                    "Garantir que cada parâmetro obrigatório apareça claramente na frase do usuário.",
                ]
            else:
                disambig[lcode] = (
                    f"Use strictly for: {t['description'] or tn}."
                    + (f" Clearly distinguish from neighboring tools: {', '.join(nbrs)}." if nbrs else "")
                )
                pitfalls[lcode] = [
                    "Never leak internal tool names, snake_case parameter names, or raw snake_case enums.",
                    "Ensure every required parameter value is recoverable verbatim or unambiguously from the utterance.",
                ]
            nat_verbs[lcode] = []
        per_tool_guides[tn] = {
            "branch": bname,
            "neighbors": nbrs,
            "natural_verbs": nat_verbs,
            "disambiguation": disambig,
            "realistic_values": {},
            "pitfalls": pitfalls,
        }

    return {
        "version": PROMPT_PACK_VERSION,
        "generated_at": datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "source": "heuristic",
        "languages": langs,
        "domain_summary": domain_summary,
        "persona_notes": persona_notes,
        "spoken_glossary": spoken_glossary,
        "styles": styles,
        "per_tool_guides": per_tool_guides,
        "missing_param_guides": missing_param_guides,
        "prose_guides": prose_guides,
        "judge_rubric": judge_rubric,
        "proofread_rubric": proofread_rubric,
        "anti_patterns": list(_DEFAULT_ANTI_PATTERNS),
        "user_notes": user_notes.strip(),
        "feedback_history": [],
    }


def validate_and_sanitize_prompt_pack(
    pack: dict[str, Any],
    *,
    tools: Optional[Sequence[dict[str, Any]]] = None,
    tree_spec: Optional[dict[str, Any]] = None,
    languages: Optional[Sequence[str]] = None,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Validate structure, backfill missing sections, and sanitize leaked internal identifiers.

    Returns `(clean_pack, report)` where `report` contains `valid`, `warnings`,
    `sanitized_removals`, and `summary`.
    """
    if not isinstance(pack, dict):
        raise ValueError("Prompt pack must be a JSON object.")

    norm_tools = normalize_tools_list(tools) if tools else []
    info = analyze_tool_catalog(norm_tools, tree_spec) if norm_tools else {
        "tools": [],
        "branches": {},
        "tool_to_branch": {},
        "neighbors": {},
        "enum_context": {},
        "field_context": {},
    }
    forbidden = _collect_forbidden_identifiers(norm_tools)

    raw_langs = languages or pack.get("languages")
    if isinstance(raw_langs, str):
        langs = _parse_languages(raw_langs)
    elif isinstance(raw_langs, Sequence) and raw_langs:
        langs = _dedup_str_list([_norm_lang(str(x)) for x in raw_langs])
    else:
        # Infer from dict keys if present
        inferred: list[str] = []
        for field in ("domain_summary", "persona_notes", "spoken_glossary", "styles", "prose_guides"):
            if isinstance(pack.get(field), dict):
                for k in pack[field].keys():
                    nl = _norm_lang(str(k))
                    if nl not in inferred:
                        inferred.append(nl)
        langs = inferred or ["en_us"]

    baseline = _build_heuristic_pack(norm_tools, tree_spec, langs, user_notes=str(pack.get("user_notes") or ""))
    warnings: list[str] = []
    sanitized_removals: list[str] = []

    clean: dict[str, Any] = {
        "version": int(pack.get("version") or PROMPT_PACK_VERSION),
        "generated_at": str(pack.get("generated_at") or baseline["generated_at"]),
        "source": str(pack.get("source") or "manual").strip() or "manual",
        "languages": langs,
        "domain_summary": _as_lang_str_map(
            pack.get("domain_summary"), langs, fallback_fn=lambda l: baseline["domain_summary"].get(l, "")
        ),
        "persona_notes": _as_lang_str_map(
            pack.get("persona_notes"), langs, fallback_fn=lambda l: baseline["persona_notes"].get(l, "")
        ),
        "spoken_glossary": {},
        "styles": _as_lang_list_map(
            pack.get("styles"), langs, fallback_fn=lambda l: baseline["styles"].get(l, [])
        ),
        "per_tool_guides": {},
        "missing_param_guides": _as_lang_list_map(
            pack.get("missing_param_guides"), langs, fallback_fn=lambda l: baseline["missing_param_guides"].get(l, [])
        ),
        "prose_guides": {},
        "judge_rubric": _as_lang_list_map(
            pack.get("judge_rubric"), langs, fallback_fn=lambda l: baseline["judge_rubric"].get(l, [])
        ),
        "proofread_rubric": _as_lang_list_map(
            pack.get("proofread_rubric"), langs, fallback_fn=lambda l: baseline["proofread_rubric"].get(l, [])
        ),
        "anti_patterns": _dedup_str_list(
            list(pack.get("anti_patterns") if isinstance(pack.get("anti_patterns"), list) else [])
            + _DEFAULT_ANTI_PATTERNS
        ),
        "user_notes": str(pack.get("user_notes") or "").strip(),
        "feedback_history": [
            x for x in (pack.get("feedback_history") or []) if isinstance(x, (dict, str))
        ][-25:],
    }

    # 1. Sanitize spoken_glossary (per language -> {internal_key: [spoken_forms]})
    raw_sg = pack.get("spoken_glossary")
    sg_by_lang: dict[str, dict[str, Any]] = {}
    if isinstance(raw_sg, dict):
        # Accept both {lang: {k: [...]}} and flat {k: [...]}
        if raw_sg and all(isinstance(v, list) for v in raw_sg.values()):
            for lcode in langs:
                sg_by_lang[lcode] = dict(raw_sg)
        else:
            for k, v in raw_sg.items():
                if isinstance(v, dict):
                    sg_by_lang[_norm_lang(str(k))] = v

    for lcode in langs:
        entries = sg_by_lang.get(lcode) or {}
        clean_gloss: dict[str, list[str]] = {}
        for raw_key, forms in entries.items():
            key_s = str(raw_key or "").strip()
            if not key_s:
                continue
            raw_list = forms if isinstance(forms, list) else ([forms] if isinstance(forms, str) else [])
            safe_forms: list[str] = []
            for f in _dedup_str_list(raw_list):
                if _has_leaked_internal(f, forbidden, allow_underscores=False):
                    sanitized_removals.append(f"spoken_glossary[{lcode}][{key_s}]: removed leaked '{f}'")
                    continue
                safe_forms.append(f)
            if safe_forms:
                clean_gloss[key_s] = safe_forms[:5]
            elif raw_list:
                # Try humanizing underscores only if safe
                fallback_human = re.sub(r"[_\-]+", " ", key_s).strip()
                if fallback_human and not _has_leaked_internal(fallback_human, forbidden, allow_underscores=False):
                    clean_gloss[key_s] = [fallback_human]
                    warnings.append(f"spoken_glossary[{lcode}][{key_s}] had only leaked forms; fell back to '{fallback_human}'.")
        clean["spoken_glossary"][lcode] = clean_gloss

    # 2. Sanitize styles & missing_param_guides (remove backticks or leaked tool names)
    for field in ("styles", "missing_param_guides"):
        for lcode in list(clean[field].keys()):
            safe_items: list[str] = []
            for item in clean[field][lcode]:
                if "`" in item:
                    item_clean = item.replace("`", "")
                    sanitized_removals.append(f"{field}[{lcode}]: stripped backticks")
                    item = item_clean
                if item.strip():
                    safe_items.append(item.strip())
            clean[field][lcode] = _dedup_str_list(safe_items) or list(baseline[field].get(lcode, []))

    # 3. Sanitize prose_guides (ensure anti-politics & anti-sensory rules are ALWAYS present)
    raw_pg = pack.get("prose_guides") if isinstance(pack.get("prose_guides"), dict) else {}
    pg_by_lang: dict[str, dict[str, Any]] = {}
    if raw_pg and any(k in raw_pg for k in ("small_talk_topics", "general_topics", "near_domain_topics", "not_an_order_counterexamples")):
        for lcode in langs:
            pg_by_lang[lcode] = raw_pg
    else:
        for k, v in raw_pg.items():
            if isinstance(v, dict):
                pg_by_lang[_norm_lang(str(k))] = v

    for lcode in langs:
        src_pg = pg_by_lang.get(lcode) or {}
        base_pg = baseline["prose_guides"].get(lcode) or {}
        cleaned_pg: dict[str, list[str]] = {}
        for subk in ("small_talk_topics", "general_topics", "near_domain_topics", "not_an_order_counterexamples"):
            vals = _dedup_str_list(src_pg.get(subk) if isinstance(src_pg.get(subk), list) else [])
            allow_us_pg = subk != "not_an_order_counterexamples"
            safe_vals: list[str] = []
            for v in vals:
                if _has_leaked_internal(v, forbidden, allow_underscores=allow_us_pg):
                    sanitized_removals.append(f"prose_guides[{lcode}].{subk}: removed leaked '{v[:40]}'")
                    continue
                safe_vals.append(v)
            cleaned_pg[subk] = safe_vals or list(base_pg.get(subk, []))
        # Always retain mandatory anti-politics & anti-sensory rules
        user_rules = _dedup_str_list(
            src_pg.get("forbidden_topics_rules") if isinstance(src_pg.get("forbidden_topics_rules"), list) else []
        )
        mandatory = _default_for_lang(_DEFAULT_FORBIDDEN_PROSE_RULES, lcode)
        cleaned_pg["forbidden_topics_rules"] = _dedup_str_list(user_rules + mandatory)
        clean["prose_guides"][lcode] = cleaned_pg

    # 4. Sanitize per_tool_guides
    raw_ptg = pack.get("per_tool_guides") if isinstance(pack.get("per_tool_guides"), dict) else {}
    target_tool_names = [t["name"] for t in norm_tools] if norm_tools else list(raw_ptg.keys())
    tool_map = {t["name"]: t for t in norm_tools}

    for tn in target_tool_names:
        src = raw_ptg.get(tn) if isinstance(raw_ptg.get(tn), dict) else {}
        base_t = baseline["per_tool_guides"].get(tn) or {
            "branch": info["tool_to_branch"].get(tn, "default"),
            "neighbors": info["neighbors"].get(tn, []),
            "natural_verbs": {l: [] for l in langs},
            "disambiguation": {l: "" for l in langs},
            "realistic_values": {},
            "pitfalls": {l: [] for l in langs},
        }
        t_obj = tool_map.get(tn)
        t_props = (t_obj or {}).get("properties") or {}

        # natural_verbs: MUST NOT contain internal names, underscores, or backticks
        raw_nv = _as_lang_list_map(src.get("natural_verbs"), langs)
        clean_nv: dict[str, list[str]] = {}
        for lcode in langs:
            safe_v: list[str] = []
            for verb in raw_nv.get(lcode, []):
                if _has_leaked_internal(verb, forbidden, allow_underscores=False):
                    sanitized_removals.append(f"per_tool_guides[{tn}].natural_verbs[{lcode}]: removed '{verb}'")
                    continue
                safe_v.append(verb)
            clean_nv[lcode] = _dedup_str_list(safe_v, max_items=8)

        # disambiguation (meta-instruction to teacher; strip backticks only)
        raw_dis = _as_lang_str_map(
            src.get("disambiguation"),
            langs,
            fallback_fn=lambda l: base_t["disambiguation"].get(l, ""),
        )
        clean_dis = {l: txt.replace("`", "").strip() for l, txt in raw_dis.items()}

        # realistic_values: per param -> list[str]
        raw_rv = src.get("realistic_values") if isinstance(src.get("realistic_values"), dict) else {}
        clean_rv: dict[str, list[str]] = {}
        for pname, vals in raw_rv.items():
            ps = str(pname or "").strip()
            if not ps:
                continue
            if t_props and ps not in t_props:
                warnings.append(f"per_tool_guides[{tn}].realistic_values: unknown param '{ps}' dropped.")
                continue
            pspec = t_props.get(ps) or {}
            is_enum = isinstance(pspec.get("enum"), list) and bool(pspec.get("enum"))
            allow_us = bool(_LITERAL_PARAM_RE.search(ps)) and not is_enum
            val_list = vals if isinstance(vals, list) else ([vals] if vals is not None else [])
            safe_vals: list[str] = []
            for v in _dedup_str_list(val_list):
                if _has_leaked_internal(v, forbidden, allow_underscores=allow_us):
                    sanitized_removals.append(f"per_tool_guides[{tn}].realistic_values[{ps}]: removed '{v}'")
                    continue
                safe_vals.append(v)
            if safe_vals:
                clean_rv[ps] = safe_vals[:6]

        # pitfalls (meta-instruction to teacher)
        clean_pit = _as_lang_list_map(
            src.get("pitfalls"),
            langs,
            fallback_fn=lambda l: base_t["pitfalls"].get(l, []),
        )

        clean["per_tool_guides"][tn] = {
            "branch": str(src.get("branch") or base_t.get("branch") or "default").strip(),
            "neighbors": _dedup_str_list(src.get("neighbors") or base_t.get("neighbors") or []),
            "natural_verbs": clean_nv,
            "disambiguation": clean_dis,
            "realistic_values": clean_rv,
            "pitfalls": clean_pit,
        }

    # Check if pack had tools not in current schema
    if norm_tools:
        known_names = set(target_tool_names)
        for extra_tn in raw_ptg.keys():
            if extra_tn not in known_names:
                warnings.append(f"per_tool_guides: dropped stale tool '{extra_tn}' not in tools_schema.json.")

    summary = summarize_prompt_pack(clean, tools=norm_tools)
    report = {
        "valid": True,
        "warnings": warnings,
        "sanitized_count": len(sanitized_removals),
        "sanitized_removals": sanitized_removals[:50],
        "summary": summary,
    }
    return clean, report


def summarize_prompt_pack(
    pack: Optional[dict[str, Any]],
    *,
    tools: Optional[Sequence[dict[str, Any]]] = None,
) -> dict[str, Any]:
    if not isinstance(pack, dict):
        return {
            "languages": [],
            "tool_guides_count": 0,
            "total_schema_tools": len(tools or []),
            "glossary_entries": 0,
            "styles_count": 0,
            "anti_patterns_count": 0,
            "feedback_count": 0,
            "source": "",
            "generated_at": "",
        }
    langs = list(pack.get("languages") or [])
    sg = pack.get("spoken_glossary") if isinstance(pack.get("spoken_glossary"), dict) else {}
    gloss_entries = sum(len(v) for v in sg.values() if isinstance(v, dict))
    styles = pack.get("styles") if isinstance(pack.get("styles"), dict) else {}
    styles_cnt = sum(len(v) for v in styles.values() if isinstance(v, list))
    ptg = pack.get("per_tool_guides") if isinstance(pack.get("per_tool_guides"), dict) else {}
    return {
        "version": int(pack.get("version") or PROMPT_PACK_VERSION),
        "source": str(pack.get("source") or ""),
        "generated_at": str(pack.get("generated_at") or ""),
        "languages": langs,
        "tool_guides_count": len(ptg),
        "total_schema_tools": len(tools) if tools is not None else len(ptg),
        "glossary_entries": gloss_entries,
        "styles_count": styles_cnt,
        "anti_patterns_count": len(pack.get("anti_patterns") or []),
        "feedback_count": len(pack.get("feedback_history") or []),
    }


def load_prompt_pack(
    path: str | Path,
    *,
    tools: Optional[Sequence[dict[str, Any]]] = None,
    tree_spec: Optional[dict[str, Any]] = None,
    validate: bool = True,
) -> dict[str, Any]:
    p = Path(path).expanduser()
    if not p.is_file():
        raise FileNotFoundError(f"Prompt pack file not found: {p}")
    raw = json.loads(p.read_text(encoding="utf-8"))
    if validate:
        clean, _ = validate_and_sanitize_prompt_pack(raw, tools=tools, tree_spec=tree_spec)
        return clean
    return raw


def save_prompt_pack(pack: dict[str, Any], path: str | Path) -> Path:
    p = Path(path).expanduser()
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(pack, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return p


# ---------------------------------------------------------------------------
# OpenAI-compatible JSON call with resilient parsing & /completions fallback
# ---------------------------------------------------------------------------


def _extract_json_object(text: str) -> dict[str, Any]:
    cleaned = re.sub(r"<think>[\s\S]*?</think>", "", text or "").strip()
    # Strip markdown code fences if present
    fence = re.search(r"```(?:json)?\s*([\s\S]*?)```", cleaned, re.I)
    if fence:
        cleaned = fence.group(1).strip()
    # Direct parse first
    if cleaned.startswith("{"):
        try:
            obj = json.loads(cleaned)
            if isinstance(obj, dict):
                return obj
        except json.JSONDecodeError:
            pass
    # Find largest valid JSON object via JSONDecoder
    dec = json.JSONDecoder()
    best: Optional[dict[str, Any]] = None
    best_len = -1
    pos = cleaned.find("{")
    while pos != -1 and pos < len(cleaned):
        try:
            obj, end = dec.raw_decode(cleaned, pos)
            if isinstance(obj, dict) and (end - pos) > best_len:
                best = obj
                best_len = end - pos
            pos = cleaned.find("{", end)
        except json.JSONDecodeError:
            pos = cleaned.find("{", pos + 1)
    if best is not None:
        return best
    raise ValueError("LLM response did not contain a valid JSON object.")


def _call_architect_json(
    *,
    api_base: str,
    api_key: str,
    model: str,
    system_prompt: str,
    user_prompt: str,
    temperature: float = 0.25,
    max_tokens: int = 3072,
    timeout: float = 120.0,
    retries: int = 2,
    extra_body: Optional[dict[str, Any]] = None,
) -> dict[str, Any]:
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
    headers = {"Content-Type": "application/json", "Accept": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"

    last_err = ""
    for _ in range(max(1, int(retries) + 1)):
        req = urllib.request.Request(url, data=data, headers=headers, method="POST")
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                body = json.loads(resp.read().decode("utf-8", errors="replace"))
                txt = str(((body.get("choices") or [{}])[0].get("message") or {}).get("content") or "")
                return _extract_json_object(txt)
        except urllib.error.HTTPError as exc:
            detail = ""
            try:
                detail = exc.read().decode("utf-8", errors="replace").strip()[:400]
            except Exception:
                pass
            if exc.code == 400 and any(k in detail.lower() for k in ("tokenizer_mode", "chat_template", "native chat encoding")):
                cmpl_url = api_base.rstrip("/") + "/completions"
                cmpl_prompt = (
                    f"{CHATML_IM_START}system\n{system_prompt}{CHATML_IM_END}\n"
                    f"{CHATML_IM_START}user\n{user_prompt}{CHATML_IM_END}\n"
                    f"{CHATML_IM_START}assistant\n<think>\n</think>\n{{"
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
                        cbody = json.loads(cresp.read().decode("utf-8", errors="replace"))
                        txt = "{" + str(((cbody.get("choices") or [{}])[0]).get("text") or "")
                        return _extract_json_object(txt)
                except Exception as cexc:
                    last_err = f"HTTP 400 chat ({detail}); /completions fallback failed: {cexc}"
                    continue
            last_err = f"HTTP {exc.code} {exc.reason}" + (f" — {detail}" if detail else "")
        except (urllib.error.URLError, TimeoutError, ValueError, KeyError, json.JSONDecodeError) as exc:
            last_err = str(exc)
    raise RuntimeError(f"Corpus Prompt Architect LLM request failed ({url}, model='{model}'): {last_err}")


# ---------------------------------------------------------------------------
# Multi-step AI Prompt Pack Generation & Refinement
# ---------------------------------------------------------------------------

_ARCHITECT_SYSTEM = (
    "You are a Principal Data & Prompt Architect for synthetic tool-calling corpora (codi-engine Tool Trees). "
    "Your job is to craft ultra-sharp, domain-specific generation & evaluation guidelines so a downstream teacher LLM "
    "produces realistic, unambiguous, regionally authentic user messages.\n"
    "NON-NEGOTIABLE DESIGN PRINCIPLES:\n"
    "1. ZERO INTERNAL LEAKS: Real users NEVER know function names, snake_case parameter names, or raw snake_case enum values "
    "(e.g. never 'night_mode', 'gain_db', 'audio_set_eq'). Every spoken expression in spoken_glossary, natural_verbs, and spoken "
    "examples must be natural everyday words with ZERO underscores and ZERO backticks.\n"
    "2. SHARP DISAMBIGUATION: Highlight exact semantic boundaries between sibling/neighbor tools so prompts never collide.\n"
    "3. SAFE & CLEAN PROSE: near_domain prose must use domain vocabulary strictly in definitions, opinions, general how-to, or "
    "past anecdotes that NOBODY could mistake for a command or live-state query. Ban politics, current news, real public figures, "
    "and assistant sensory/lived-experience claims ('I saw/heard/lived').\n"
    "4. REGIONAL AUTHENTICITY: Respect exact regional grammar & vocabulary (e.g. es_ar voseo vs es tuteo vs en_us vs en_gb vs pt_br). "
    "Natural everyday speech, never translated-sounding or caricatured.\n"
    "5. Return ONLY one valid JSON object matching the requested schema. No markdown fences or commentary."
)


def _step_a_strategy_prompt(
    *,
    lang: str,
    info: dict[str, Any],
    user_notes: str,
) -> str:
    tools_brief = [
        {
            "name": t["name"],
            "branch": info["tool_to_branch"].get(t["name"], "default"),
            "description": t["description"],
            "params": list(t["properties"].keys()),
            "required": t["required"],
        }
        for t in info["tools"]
    ]
    glossary_targets = {
        "enum_values": info["enum_context"],
        "field_names": info["field_context"],
    }
    return (
        f"Target language & regional variety: {_language_instruction(lang)}\n"
        + (f"User domain notes & preferences: {user_notes.strip()}\n" if user_notes.strip() else "")
        + f"\nBranches topology:\n{json.dumps(info['branches'], ensure_ascii=False)}\n"
        + f"\nTools catalog:\n{json.dumps(tools_brief, ensure_ascii=False)}\n"
        + f"\nInternal enum values and parameter names needing natural spoken forms:\n{json.dumps(glossary_targets, ensure_ascii=False)}\n\n"
        "Design the Corpus Prompt Strategy for this EXACT domain and language variety. Return ONLY valid JSON with these exact keys:\n"
        "{\n"
        '  "domain_summary": "2-3 sentences summarizing the real-world domain and user workflows",\n'
        '  "persona_notes": "How real users of this domain talk/type in this exact regional variety (register, natural verbs, what NOT to sound like)",\n'
        '  "spoken_glossary": {"<internal_enum_or_field>": ["natural spoken form 1", "natural spoken form 2"]},\n'
        '  "styles": ["6 to 8 distinct, realistic domain-adapted user registers with target word-count ranges"],\n'
        '  "missing_param_guides": ["3 to 5 rules for natural omissions without cut-off sentences"],\n'
        '  "prose_guides": {\n'
        '    "small_talk_topics": ["4-6 natural small-talk angles for this persona"],\n'
        '    "general_topics": ["4-6 non-political, timeless general-knowledge topics"],\n'
        '    "near_domain_topics": ["4-6 conceptual/definition/anecdote topics sharing domain vocabulary WITHOUT asking for any tool action"],\n'
        '    "not_an_order_counterexamples": ["3-5 concrete example utterances in the target language that mention domain concepts yet are unmistakably NOT orders"],\n'
        '    "forbidden_topics_rules": ["explicit bans on politics, current events, real public figures, and assistant claiming to have seen/heard/lived something"]\n'
        '  },\n'
        '  "judge_rubric": ["4-6 strict domain-specific rejection rules for blind annotation"],\n'
        '  "proofread_rubric": ["3-5 regional variety & fluency checks for proofreading"],\n'
        '  "anti_patterns": ["5-8 concrete domain-specific mistakes the teacher must NEVER make"]\n'
        "}\n"
        "CRITICAL: Every spoken form in spoken_glossary and not_an_order_counterexamples MUST have ZERO underscores, ZERO backticks, and ZERO internal tool/parameter names."
    )


def _step_b_tools_prompt(
    *,
    tool_chunk: Sequence[dict[str, Any]],
    langs: Sequence[str],
    info: dict[str, Any],
    spoken_glossary: dict[str, dict[str, list[str]]],
    user_notes: str,
) -> str:
    chunk_details = []
    for t in tool_chunk:
        tn = t["name"]
        nbrs = info["neighbors"].get(tn) or []
        nbr_descs = {
            on: next((o["description"] for o in info["tools"] if o["name"] == on), "")
            for on in nbrs
        }
        chunk_details.append({
            "name": tn,
            "branch": info["tool_to_branch"].get(tn, "default"),
            "description": t["description"],
            "properties": t["properties"],
            "required": t["required"],
            "confusable_neighbors": nbr_descs,
        })
    lang_profiles = {l: _language_instruction(l) for l in langs}
    return (
        f"Target languages: {json.dumps(lang_profiles, ensure_ascii=False)}\n"
        + (f"User domain notes: {user_notes.strip()}\n" if user_notes.strip() else "")
        + f"Approved spoken glossary (use consistently): {json.dumps(spoken_glossary, ensure_ascii=False)}\n\n"
        + f"Design per-tool generation guides for these tools:\n{json.dumps(chunk_details, ensure_ascii=False)}\n\n"
        "Return ONLY valid JSON with exact shape:\n"
        "{\n"
        '  "per_tool_guides": {\n'
        '    "<tool_name>": {\n'
        '      "natural_verbs": {"<lang>": ["4-6 everyday spoken verbs/phrases people actually say for this action, NO underscores or API names"]},\n'
        '      "disambiguation": {"<lang>": "Crisp rule explaining what makes this tool unmistakable vs its confusable_neighbors"},\n'
        '      "realistic_values": {"<param_name>": ["3-5 realistic domain values/names/IDs/phrases (never generic placeholders like item_1) -- for enum params use natural spoken forms"]},\n'
        '      "pitfalls": {"<lang>": ["2-3 specific traps or common teacher mistakes to avoid for this tool"]}\n'
        '    }\n'
        "  }\n"
        "}\n"
        "CRITICAL: In natural_verbs and realistic_values for enum/spoken parameters, NEVER put raw snake_case enum values, tool names, or backticks."
    )


def generate_prompt_pack(
    *,
    tools_schema: Sequence[dict[str, Any]] | dict[str, Any],
    tree_spec: Optional[dict[str, Any]] = None,
    languages: str | Sequence[str] = "es_ar",
    user_notes: str = "",
    api_base: str = "",
    model: str = "",
    api_key: str = "",
    temperature: float = 0.25,
    max_tokens: int = 3072,
    timeout: float = 120.0,
    retries: int = 2,
    extra_body: Optional[dict[str, Any]] = None,
) -> dict[str, Any]:
    """Generate a domain-tailored Corpus Prompt Pack via multi-step LLM meta-prompts (or heuristic fallback)."""
    norm_tools = normalize_tools_list(tools_schema)
    if not norm_tools:
        raise ValueError("tools_schema is empty; define at least one tool first.")
    langs = _parse_languages(languages) if isinstance(languages, str) else _dedup_str_list([_norm_lang(x) for x in languages]) or ["en_us"]
    info = analyze_tool_catalog(norm_tools, tree_spec)
    pack = _build_heuristic_pack(norm_tools, tree_spec, langs, user_notes=user_notes)

    key = api_key or os.environ.get("CODI_TEACHER_API_KEY") or os.environ.get("OPENAI_API_KEY") or ""
    base_url = (api_base or "").strip().rstrip("/")
    req_model = (model or "").strip()

    teacher_note = ""
    warnings: list[str] = []
    llm_succeeded = False

    if base_url and req_model:
        try:
            eff_model = _resolve_teacher_model(base_url, key, req_model, timeout=min(timeout, 15.0))
        except Exception:
            eff_model = req_model

        # Step A: Domain strategy, spoken glossary, styles, prose guides & rubrics per language
        step_a_ok = 0
        for lcode in langs:
            try:
                strat = _call_architect_json(
                    api_base=base_url,
                    api_key=key,
                    model=eff_model,
                    system_prompt=_ARCHITECT_SYSTEM,
                    user_prompt=_step_a_strategy_prompt(lang=lcode, info=info, user_notes=user_notes),
                    temperature=temperature,
                    max_tokens=max_tokens,
                    timeout=timeout,
                    retries=retries,
                    extra_body=extra_body,
                )
                step_a_ok += 1
                if isinstance(strat.get("domain_summary"), str) and strat["domain_summary"].strip():
                    pack["domain_summary"][lcode] = strat["domain_summary"].strip()
                if isinstance(strat.get("persona_notes"), str) and strat["persona_notes"].strip():
                    pack["persona_notes"][lcode] = strat["persona_notes"].strip()
                if isinstance(strat.get("spoken_glossary"), dict) and strat["spoken_glossary"]:
                    # Overlay LLM glossary onto baseline (sanitization happens after)
                    merged_g = dict(pack["spoken_glossary"].get(lcode) or {})
                    for k, v in strat["spoken_glossary"].items():
                        if isinstance(v, list) and v:
                            merged_g[str(k)] = [str(x) for x in v if str(x).strip()]
                        elif isinstance(v, str) and v.strip():
                            merged_g[str(k)] = [v.strip()]
                    pack["spoken_glossary"][lcode] = merged_g
                if isinstance(strat.get("styles"), list) and strat["styles"]:
                    pack["styles"][lcode] = [str(x) for x in strat["styles"] if str(x).strip()]
                if isinstance(strat.get("missing_param_guides"), list) and strat["missing_param_guides"]:
                    pack["missing_param_guides"][lcode] = [str(x) for x in strat["missing_param_guides"] if str(x).strip()]
                if isinstance(strat.get("prose_guides"), dict) and strat["prose_guides"]:
                    pg = dict(pack["prose_guides"].get(lcode) or {})
                    for pk in ("small_talk_topics", "general_topics", "near_domain_topics", "not_an_order_counterexamples", "forbidden_topics_rules"):
                        if isinstance(strat["prose_guides"].get(pk), list) and strat["prose_guides"][pk]:
                            pg[pk] = [str(x) for x in strat["prose_guides"][pk] if str(x).strip()]
                    pack["prose_guides"][lcode] = pg
                if isinstance(strat.get("judge_rubric"), list) and strat["judge_rubric"]:
                    pack["judge_rubric"][lcode] = [str(x) for x in strat["judge_rubric"] if str(x).strip()]
                if isinstance(strat.get("proofread_rubric"), list) and strat["proofread_rubric"]:
                    pack["proofread_rubric"][lcode] = [str(x) for x in strat["proofread_rubric"] if str(x).strip()]
                if isinstance(strat.get("anti_patterns"), list) and strat["anti_patterns"]:
                    pack["anti_patterns"] = _dedup_str_list(
                        [str(x) for x in strat["anti_patterns"]] + list(pack["anti_patterns"])
                    )
            except Exception as exc:
                warnings.append(f"Step A ({lcode}) failed: {exc}")

        # Step B: Per-tool guides in branch-grouped chunks (max 5 tools per call)
        chunks: list[list[dict[str, Any]]] = []
        seen_tools: set[str] = set()
        tool_by_name = {t["name"]: t for t in norm_tools}
        for bmeta in info["branches"].values():
            b_objs = [tool_by_name[tn] for tn in (bmeta.get("tools") or []) if tn in tool_by_name and tn not in seen_tools]
            for tn_obj in b_objs:
                seen_tools.add(tn_obj["name"])
            for i in range(0, len(b_objs), 5):
                chunks.append(b_objs[i:i + 5])
        leftovers = [t for t in norm_tools if t["name"] not in seen_tools]
        for i in range(0, len(leftovers), 5):
            chunks.append(leftovers[i:i + 5])

        step_b_ok = 0
        for c_idx, chunk in enumerate(chunks, 1):
            try:
                res_b = _call_architect_json(
                    api_base=base_url,
                    api_key=key,
                    model=eff_model,
                    system_prompt=_ARCHITECT_SYSTEM,
                    user_prompt=_step_b_tools_prompt(
                        tool_chunk=chunk,
                        langs=langs,
                        info=info,
                        spoken_glossary=pack["spoken_glossary"],
                        user_notes=user_notes,
                    ),
                    temperature=temperature,
                    max_tokens=max_tokens,
                    timeout=timeout,
                    retries=retries,
                    extra_body=extra_body,
                )
                ptg_in = res_b.get("per_tool_guides") if isinstance(res_b.get("per_tool_guides"), dict) else res_b
                if isinstance(ptg_in, dict):
                    step_b_ok += 1
                    for t in chunk:
                        tn = t["name"]
                        g_in = ptg_in.get(tn)
                        if not isinstance(g_in, dict):
                            continue
                        dest = pack["per_tool_guides"][tn]
                        if g_in.get("natural_verbs"):
                            dest["natural_verbs"] = g_in["natural_verbs"]
                        if g_in.get("disambiguation"):
                            dest["disambiguation"] = g_in["disambiguation"]
                        if isinstance(g_in.get("realistic_values"), dict):
                            dest["realistic_values"] = g_in["realistic_values"]
                        if g_in.get("pitfalls"):
                            dest["pitfalls"] = g_in["pitfalls"]
            except Exception as exc:
                warnings.append(f"Step B chunk {c_idx}/{len(chunks)} failed: {exc}")

        if step_a_ok > 0 or step_b_ok > 0:
            llm_succeeded = True
            pack["source"] = f"teacher:{eff_model}"
        else:
            teacher_note = "; ".join(warnings[:2]) or "Teacher endpoint unreachable"
            pack["source"] = "heuristic"

    clean_pack, validation = validate_and_sanitize_prompt_pack(
        pack, tools=norm_tools, tree_spec=tree_spec, languages=langs
    )
    if warnings:
        validation["warnings"] = warnings + validation["warnings"]

    return {
        "ok": True,
        "mode": "generate",
        "source": clean_pack["source"],
        "teacher_note": (
            f"Teacher no disponible ({teacher_note}); Prompt Pack base generado localmente."
            if (base_url and req_model and not llm_succeeded)
            else ""
        ),
        "changes_summary": (
            f"Prompt Pack generado para {len(norm_tools)} herramientas en {', '.join(langs)} ({clean_pack['source']})."
        ),
        "prompt_pack": clean_pack,
        "validation": validation,
        "summary": validation["summary"],
    }


def _merge_refinement_patch(
    base_pack: dict[str, Any],
    patch: dict[str, Any],
    langs: Sequence[str],
) -> dict[str, Any]:
    """Non-destructively merge an LLM refinement patch onto an existing Prompt Pack."""
    merged = copy.deepcopy(base_pack)

    for str_map_key in ("domain_summary", "persona_notes"):
        if isinstance(patch.get(str_map_key), dict):
            dest = merged.setdefault(str_map_key, {})
            for k, v in patch[str_map_key].items():
                if str(v or "").strip():
                    dest[_norm_lang(str(k))] = str(v).strip()

    if isinstance(patch.get("spoken_glossary"), dict):
        sg_dest = merged.setdefault("spoken_glossary", {})
        for lk, entries in patch["spoken_glossary"].items():
            nl = _norm_lang(str(lk))
            if isinstance(entries, dict):
                lang_dest = sg_dest.setdefault(nl, {})
                for ek, forms in entries.items():
                    if isinstance(forms, list) and forms:
                        lang_dest[str(ek)] = _dedup_str_list(forms)
                    elif isinstance(forms, str) and forms.strip():
                        lang_dest[str(ek)] = [forms.strip()]

    for list_map_key in ("styles", "missing_param_guides", "judge_rubric", "proofread_rubric"):
        if isinstance(patch.get(list_map_key), dict):
            dest = merged.setdefault(list_map_key, {})
            for lk, items in patch[list_map_key].items():
                nl = _norm_lang(str(lk))
                if isinstance(items, list) and items:
                    if list_map_key == "styles":
                        dest[nl] = _dedup_str_list(items)
                    else:
                        dest[nl] = _dedup_str_list(list(dest.get(nl) or []) + items)

    if isinstance(patch.get("prose_guides"), dict):
        pg_dest = merged.setdefault("prose_guides", {})
        for lk, pdata in patch["prose_guides"].items():
            nl = _norm_lang(str(lk))
            if not isinstance(pdata, dict):
                continue
            cur = pg_dest.setdefault(nl, {})
            for subk in ("small_talk_topics", "general_topics", "near_domain_topics", "not_an_order_counterexamples", "forbidden_topics_rules"):
                if isinstance(pdata.get(subk), list) and pdata[subk]:
                    cur[subk] = _dedup_str_list(list(cur.get(subk) or []) + pdata[subk])

    if isinstance(patch.get("per_tool_guides"), dict):
        ptg_dest = merged.setdefault("per_tool_guides", {})
        for tn, tpatch in patch["per_tool_guides"].items():
            if not isinstance(tpatch, dict):
                continue
            cur = ptg_dest.setdefault(tn, {})
            if isinstance(tpatch.get("natural_verbs"), dict):
                nv = cur.setdefault("natural_verbs", {})
                for lk, vals in tpatch["natural_verbs"].items():
                    if isinstance(vals, list) and vals:
                        nl = _norm_lang(str(lk))
                        nv[nl] = _dedup_str_list(list(nv.get(nl) or []) + vals)
            if isinstance(tpatch.get("disambiguation"), dict):
                dis = cur.setdefault("disambiguation", {})
                for lk, val in tpatch["disambiguation"].items():
                    if str(val or "").strip():
                        dis[_norm_lang(str(lk))] = str(val).strip()
            if isinstance(tpatch.get("realistic_values"), dict):
                rv = cur.setdefault("realistic_values", {})
                for pk, vals in tpatch["realistic_values"].items():
                    if isinstance(vals, list) and vals:
                        rv[str(pk)] = _dedup_str_list(list(rv.get(str(pk)) or []) + vals)
            if isinstance(tpatch.get("pitfalls"), dict):
                pit = cur.setdefault("pitfalls", {})
                for lk, vals in tpatch["pitfalls"].items():
                    if isinstance(vals, list) and vals:
                        nl = _norm_lang(str(lk))
                        pit[nl] = _dedup_str_list(list(pit.get(nl) or []) + vals)

    if isinstance(patch.get("anti_patterns"), list) and patch["anti_patterns"]:
        merged["anti_patterns"] = _dedup_str_list(
            list(patch["anti_patterns"]) + list(merged.get("anti_patterns") or [])
        )

    return merged


def refine_prompt_pack(
    *,
    prompt_pack: dict[str, Any],
    tools_schema: Sequence[dict[str, Any]] | dict[str, Any],
    tree_spec: Optional[dict[str, Any]] = None,
    languages: Optional[str | Sequence[str]] = None,
    feedback: str = "",
    bad_examples: Optional[Sequence[Any]] = None,
    user_notes: str = "",
    api_base: str = "",
    model: str = "",
    api_key: str = "",
    temperature: float = 0.2,
    max_tokens: int = 3072,
    timeout: float = 120.0,
    retries: int = 2,
    extra_body: Optional[dict[str, Any]] = None,
) -> dict[str, Any]:
    """Refine an existing Corpus Prompt Pack using user feedback and/or rejected bad examples."""
    norm_tools = normalize_tools_list(tools_schema)
    if languages is None:
        langs = list(prompt_pack.get("languages") or ["es_ar"])
    elif isinstance(languages, str):
        langs = _parse_languages(languages)
    else:
        langs = _dedup_str_list([_norm_lang(str(x)) for x in languages]) or ["es_ar"]

    current_clean, _ = validate_and_sanitize_prompt_pack(
        prompt_pack, tools=norm_tools, tree_spec=tree_spec, languages=langs
    )
    fb_text = str(feedback or "").strip()
    bad_list: list[str] = []
    for ex in bad_examples or []:
        if isinstance(ex, dict):
            bad_list.append(json.dumps(ex, ensure_ascii=False))
        else:
            s = str(ex or "").strip()
            if s:
                bad_list.append(s)

    if user_notes.strip():
        current_clean["user_notes"] = user_notes.strip()

    key = api_key or os.environ.get("CODI_TEACHER_API_KEY") or os.environ.get("OPENAI_API_KEY") or ""
    base_url = (api_base or "").strip().rstrip("/")
    req_model = (model or "").strip()

    teacher_note = ""
    diagnosis = ""
    changes_summary = ""
    llm_ok = False

    if base_url and req_model:
        try:
            eff_model = _resolve_teacher_model(base_url, key, req_model, timeout=min(timeout, 15.0))
        except Exception:
            eff_model = req_model

        info = analyze_tool_catalog(norm_tools, tree_spec)
        compact_tools = [
            {
                "name": t["name"],
                "branch": info["tool_to_branch"].get(t["name"], "default"),
                "description": t["description"],
                "required": t["required"],
                "neighbors": info["neighbors"].get(t["name"], []),
            }
            for t in norm_tools
        ]
        refine_prompt = (
            f"Target languages: {json.dumps({l: _language_instruction(l) for l in langs}, ensure_ascii=False)}\n\n"
            f"Tools overview:\n{json.dumps(compact_tools, ensure_ascii=False)}\n\n"
            f"Current Prompt Pack:\n{json.dumps(current_clean, ensure_ascii=False)}\n\n"
            + (f"User feedback / requested improvements:\n{fb_text}\n\n" if fb_text else "")
            + (f"Bad examples produced by the teacher that MUST be prevented:\n{json.dumps(bad_list, ensure_ascii=False)}\n\n" if bad_list else "")
            + "Diagnose WHY those issues occurred (e.g. leaked internal identifier, tool confusion, near_domain sounding like an order, "
              "regional variety mismatch, repetitive structure, political/sensory prose) and return ONLY a valid JSON object with:\n"
              "{\n"
              '  "diagnosis": "Concise diagnosis of the root causes",\n'
              '  "changes_summary": "Short bullet-like summary of what was strengthened",\n'
              '  "patch": {\n'
              '    "persona_notes": {"<lang>": "..."},\n'
              '    "spoken_glossary": {"<lang>": {"<internal_key>": ["natural form 1", "natural form 2"]}},\n'
              '    "styles": {"<lang>": ["..."]},\n'
              '    "per_tool_guides": {"<tool_name>": {"natural_verbs": {"<lang>": [...]}, "disambiguation": {"<lang>": "..."}, "realistic_values": {"<param>": [...]}, "pitfalls": {"<lang>": [...]}}},\n'
              '    "missing_param_guides": {"<lang>": ["..."]},\n'
              '    "prose_guides": {"<lang>": {"near_domain_topics": [...], "not_an_order_counterexamples": [...], "forbidden_topics_rules": [...]}},\n'
              '    "judge_rubric": {"<lang>": ["..."]},\n'
              '    "proofread_rubric": {"<lang>": ["..."]},\n'
              '    "anti_patterns": ["concrete new anti-patterns to ban"]\n'
              "  }\n"
              "}\n"
              "Include ONLY the sections inside 'patch' that need updates; untouched sections will be preserved automatically. "
              "NEVER put internal tool names, snake_case params, raw snake_case enums, or backticks inside spoken_glossary, natural_verbs, or counterexamples."
        )
        try:
            resp = _call_architect_json(
                api_base=base_url,
                api_key=key,
                model=eff_model,
                system_prompt=_ARCHITECT_SYSTEM,
                user_prompt=refine_prompt,
                temperature=temperature,
                max_tokens=max_tokens,
                timeout=timeout,
                retries=retries,
                extra_body=extra_body,
            )
            patch = resp.get("patch") if isinstance(resp.get("patch"), dict) else resp
            current_clean = _merge_refinement_patch(current_clean, patch, langs)
            current_clean["source"] = f"teacher:{eff_model}"
            diagnosis = str(resp.get("diagnosis") or "").strip()
            changes_summary = str(resp.get("changes_summary") or diagnosis or f"Prompt Pack refinado con {eff_model}.").strip()
            llm_ok = True
        except Exception as exc:
            teacher_note = str(exc)

    if not llm_ok:
        # Deterministic heuristic refinement: turn feedback + leaked tokens in bad_examples into concrete rules
        new_anti: list[str] = []
        if fb_text:
            new_anti.append(f"User feedback rule: {fb_text}")
            for lcode in langs:
                current_clean["judge_rubric"].setdefault(lcode, []).append(f"Enforce user constraint: {fb_text}")
        forbidden = _collect_forbidden_identifiers(norm_tools)
        leaked_found: list[str] = []
        for ex in bad_list:
            for token in (forbidden["tool_names"] | forbidden["snake_params"] | forbidden["snake_enums"]):
                if _contains_word(ex, token) and token not in leaked_found:
                    leaked_found.append(token)
            if ex:
                new_anti.append(f"Avoid phrasing like rejected example: \"{ex[:120]}\"")
        if leaked_found:
            new_anti.insert(0, f"Strictly forbid leaking internal identifiers spotted in bad examples: {', '.join(leaked_found[:10])}.")
        current_clean["anti_patterns"] = _dedup_str_list(new_anti + list(current_clean.get("anti_patterns") or []))
        if not current_clean.get("source"):
            current_clean["source"] = "heuristic"
        changes_summary = (
            f"Refinamiento local aplicado: +{len(new_anti)} reglas en anti_patterns"
            + (f" (detectados leaks: {', '.join(leaked_found[:5])})" if leaked_found else "")
            + "."
        )

    current_clean["generated_at"] = datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    history = list(current_clean.get("feedback_history") or [])
    history.append({
        "at": current_clean["generated_at"],
        "feedback": fb_text[:500],
        "bad_examples_count": len(bad_list),
        "summary": changes_summary[:300],
    })
    current_clean["feedback_history"] = history[-25:]

    final_pack, validation = validate_and_sanitize_prompt_pack(
        current_clean, tools=norm_tools, tree_spec=tree_spec, languages=langs
    )
    return {
        "ok": True,
        "mode": "refine",
        "source": final_pack["source"] if llm_ok else "heuristic",
        "teacher_note": (
            f"Teacher no disponible ({teacher_note}); refinamiento aplicado localmente."
            if (base_url and req_model and not llm_ok)
            else ""
        ),
        "diagnosis": diagnosis,
        "changes_summary": changes_summary,
        "prompt_pack": final_pack,
        "validation": validation,
        "summary": validation["summary"],
    }


# ---------------------------------------------------------------------------
# Prompt Injection Helpers (consumed by tools/train/gen_corpus.py)
# ---------------------------------------------------------------------------


def _pick_lang_value(mapping: Any, lang: str) -> Any:
    if not isinstance(mapping, dict) or not mapping:
        return None
    nl = _norm_lang(lang)
    if nl in mapping:
        return mapping[nl]
    base = nl.split("_")[0]
    for k, v in mapping.items():
        if k == base or k.startswith(base + "_"):
            return v
    return next(iter(mapping.values()))


def get_pack_spoken_glossary(pack: Optional[dict[str, Any]], lang: str) -> dict[str, list[str]]:
    if not isinstance(pack, dict):
        return {}
    entry = _pick_lang_value(pack.get("spoken_glossary"), lang)
    if not isinstance(entry, dict):
        return {}
    out: dict[str, list[str]] = {}
    for k, vals in entry.items():
        if isinstance(vals, list):
            cleaned = [str(x).strip() for x in vals if str(x).strip() and "_" not in str(x)]
            if cleaned:
                out[str(k)] = cleaned
    return out


def get_pack_styles(pack: Optional[dict[str, Any]], lang: str) -> list[str]:
    if not isinstance(pack, dict):
        return []
    entry = _pick_lang_value(pack.get("styles"), lang)
    if isinstance(entry, list):
        return [str(x).strip() for x in entry if str(x).strip()]
    return []


def format_pack_persona_block(pack: Optional[dict[str, Any]], lang: str) -> str:
    if not isinstance(pack, dict):
        return ""
    lines: list[str] = []
    ds = _pick_lang_value(pack.get("domain_summary"), lang)
    pn = _pick_lang_value(pack.get("persona_notes"), lang)
    if isinstance(ds, str) and ds.strip():
        lines.append(f"Domain context: {ds.strip()}")
    if isinstance(pn, str) and pn.strip():
        lines.append(f"Persona & register notes: {pn.strip()}")
    return ("\n".join(lines) + "\n") if lines else ""


def format_pack_tool_block(pack: Optional[dict[str, Any]], tool_name: str, lang: str) -> str:
    if not isinstance(pack, dict):
        return ""
    lines: list[str] = []
    ptg = pack.get("per_tool_guides") if isinstance(pack.get("per_tool_guides"), dict) else {}
    guide = ptg.get(tool_name) if isinstance(ptg.get(tool_name), dict) else {}
    if guide:
        verbs = _pick_lang_value(guide.get("natural_verbs"), lang)
        if isinstance(verbs, list) and verbs:
            lines.append(f"Natural spoken verbs/phrases to vary: {json.dumps(verbs, ensure_ascii=False)}")
        dis = _pick_lang_value(guide.get("disambiguation"), lang)
        if isinstance(dis, str) and dis.strip():
            lines.append(f"Disambiguation vs neighboring tools: {dis.strip()}")
        rvals = guide.get("realistic_values")
        if isinstance(rvals, dict) and rvals:
            lines.append(f"Realistic domain example values (invent more in this style): {json.dumps(rvals, ensure_ascii=False)}")
        pit = _pick_lang_value(guide.get("pitfalls"), lang)
        if isinstance(pit, list) and pit:
            lines.append("Tool-specific pitfalls to avoid: " + "; ".join(str(x) for x in pit if str(x).strip()))
    anti = pack.get("anti_patterns") if isinstance(pack.get("anti_patterns"), list) else []
    if anti:
        lines.append("Domain anti-patterns (STRICTLY FORBIDDEN): " + " | ".join(str(x) for x in anti[:8] if str(x).strip()))
    return ("\n".join(lines) + "\n") if lines else ""


def format_pack_missing_block(pack: Optional[dict[str, Any]], tool_name: str, lang: str) -> str:
    if not isinstance(pack, dict):
        return ""
    lines: list[str] = []
    mguides = _pick_lang_value(pack.get("missing_param_guides"), lang)
    if isinstance(mguides, list) and mguides:
        lines.append("Natural omission guidelines: " + " ".join(str(x) for x in mguides[:5] if str(x).strip()))
    ptg = pack.get("per_tool_guides") if isinstance(pack.get("per_tool_guides"), dict) else {}
    guide = ptg.get(tool_name) if isinstance(ptg.get(tool_name), dict) else {}
    verbs = _pick_lang_value(guide.get("natural_verbs"), lang) if guide else None
    if isinstance(verbs, list) and verbs:
        lines.append(f"Natural spoken verbs for this action: {json.dumps(verbs, ensure_ascii=False)}")
    anti = pack.get("anti_patterns") if isinstance(pack.get("anti_patterns"), list) else []
    if anti:
        lines.append("Domain anti-patterns: " + " | ".join(str(x) for x in anti[:6] if str(x).strip()))
    return ("\n".join(lines) + "\n") if lines else ""


def format_pack_prose_block(pack: Optional[dict[str, Any]], topic: str, lang: str) -> str:
    if not isinstance(pack, dict):
        return ""
    pg = _pick_lang_value(pack.get("prose_guides"), lang)
    if not isinstance(pg, dict):
        return ""
    lines: list[str] = []
    topic_key = {
        "small_talk": "small_talk_topics",
        "general": "general_topics",
        "near_domain": "near_domain_topics",
    }.get(topic)
    if topic_key and isinstance(pg.get(topic_key), list) and pg[topic_key]:
        lines.append(f"Domain-tailored ideas for {topic}: {json.dumps(pg[topic_key], ensure_ascii=False)}")
    if topic == "near_domain" and isinstance(pg.get("not_an_order_counterexamples"), list) and pg["not_an_order_counterexamples"]:
        lines.append(
            "Counterexamples of safe near_domain prose (clearly NOT orders): "
            + json.dumps(pg["not_an_order_counterexamples"], ensure_ascii=False)
        )
    if isinstance(pg.get("forbidden_topics_rules"), list) and pg["forbidden_topics_rules"]:
        lines.append("Strict safety/content boundaries: " + " ".join(str(x) for x in pg["forbidden_topics_rules"] if str(x).strip()))
    return ("\n".join(lines) + "\n") if lines else ""


def format_pack_judge_block(pack: Optional[dict[str, Any]], lang: str) -> str:
    if not isinstance(pack, dict):
        return ""
    lines: list[str] = []
    rubric = _pick_lang_value(pack.get("judge_rubric"), lang)
    if isinstance(rubric, list) and rubric:
        lines.append("Domain-specific rejection criteria: " + " ".join(str(x) for x in rubric[:8] if str(x).strip()))
    anti = pack.get("anti_patterns") if isinstance(pack.get("anti_patterns"), list) else []
    if anti:
        lines.append("Also reject (natural=false or clear=false) any message exhibiting: " + " | ".join(str(x) for x in anti[:6] if str(x).strip()))
    return ("\n".join(lines) + "\n") if lines else ""


def format_pack_proofread_block(pack: Optional[dict[str, Any]], lang: str) -> str:
    if not isinstance(pack, dict):
        return ""
    rubric = _pick_lang_value(pack.get("proofread_rubric"), lang)
    if isinstance(rubric, list) and rubric:
        return "Extra proofreading criteria: " + " ".join(str(x) for x in rubric[:6] if str(x).strip()) + "\n"
    return ""


# ---------------------------------------------------------------------------
# Direct CLI: generate / refine / validate
# ---------------------------------------------------------------------------


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        prog="corpus_prompt_pack.py",
        description="Corpus Prompt Architect: generate, refine, and validate domain-tailored specs/corpus_prompts.json packs.",
    )
    sub = ap.add_subparsers(dest="command", required=True)

    def _add_llm_args(p: argparse.ArgumentParser) -> None:
        p.add_argument("--api-base", default=os.environ.get("OPENAI_BASE_URL", ""), help="OpenAI-compatible API base URL.")
        p.add_argument("--api-key", default=os.environ.get("OPENAI_API_KEY", ""), help="API key for teacher/assistant endpoint.")
        p.add_argument("--model", default="", help="Assistant/Teacher model ID.")
        p.add_argument("--temperature", type=float, default=0.25, help="Sampling temperature (default: 0.25).")
        p.add_argument("--max-tokens", type=int, default=3072, help="Max tokens per LLM step (default: 3072).")
        p.add_argument("--timeout", type=float, default=120.0, help="HTTP timeout in seconds (default: 120).")
        p.add_argument("--teacher-extra-body", type=json.loads, default=None, help="Extra JSON body merged into LLM requests.")
        p.add_argument("--offline", action="store_true", help="Skip LLM calls and build/refine using local heuristic rules.")
        p.add_argument("--json", dest="as_json", action="store_true", help="Print full result JSON.")

    p_gen = sub.add_parser("generate", help="Generate a new Corpus Prompt Pack from tools_schema.json.")
    p_gen.add_argument("--tools-schema", required=True, help="Path to tools_schema.json.")
    p_gen.add_argument("--tree-spec", default=None, help="Optional path to tree_spec.json.")
    p_gen.add_argument("--output", required=True, help="Output JSON path (e.g. specs/corpus_prompts.json).")
    p_gen.add_argument("--language", default="es_ar", help="Comma-separated language(s): es_ar,es,en_us,en_gb,pt_br.")
    p_gen.add_argument("--notes", default="", help="Optional user domain notes / instructions.")
    _add_llm_args(p_gen)

    p_ref = sub.add_parser("refine", help="Refine an existing Corpus Prompt Pack with feedback and/or bad examples.")
    p_ref.add_argument("--prompt-pack", required=True, help="Path to existing corpus_prompts.json.")
    p_ref.add_argument("--tools-schema", required=True, help="Path to tools_schema.json.")
    p_ref.add_argument("--tree-spec", default=None, help="Optional path to tree_spec.json.")
    p_ref.add_argument("--output", default=None, help="Output path (defaults to overwriting --prompt-pack).")
    p_ref.add_argument("--language", default=None, help="Optional comma-separated languages override.")
    p_ref.add_argument("--feedback", default="", help="User feedback / refinement instructions.")
    p_ref.add_argument("--bad-example", action="append", default=[], help="Bad example generated by teacher (repeatable).")
    p_ref.add_argument("--bad-examples-file", default=None, help="Optional text/JSON file with bad examples (one per line).")
    p_ref.add_argument("--notes", default="", help="Optional updated domain notes.")
    _add_llm_args(p_ref)

    p_val = sub.add_parser("validate", help="Validate and optionally sanitize/fix an existing Prompt Pack JSON.")
    p_val.add_argument("--prompt-pack", required=True, help="Path to corpus_prompts.json.")
    p_val.add_argument("--tools-schema", default=None, help="Optional tools_schema.json for schema & leak checks.")
    p_val.add_argument("--tree-spec", default=None, help="Optional tree_spec.json.")
    p_val.add_argument("--fix", action="store_true", help="Write sanitized Prompt Pack back to disk.")
    p_val.add_argument("--json", dest="as_json", action="store_true", help="Print validation report as JSON.")
    return ap


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = build_parser().parse_args(argv)

    def _load_tree(path: Optional[str]) -> Optional[dict[str, Any]]:
        if not path:
            return None
        p = Path(path).expanduser()
        return json.loads(p.read_text(encoding="utf-8")) if p.is_file() else None

    if args.command == "generate":
        tools = load_tools_schema(args.tools_schema)
        tree = _load_tree(args.tree_spec)
        res = generate_prompt_pack(
            tools_schema=tools,
            tree_spec=tree,
            languages=args.language,
            user_notes=args.notes,
            api_base="" if args.offline else args.api_base,
            model="" if args.offline else args.model,
            api_key="" if args.offline else args.api_key,
            temperature=args.temperature,
            max_tokens=args.max_tokens,
            timeout=args.timeout,
            extra_body=args.teacher_extra_body,
        )
        out_p = save_prompt_pack(res["prompt_pack"], args.output)
        res["path"] = str(out_p)
        if args.as_json:
            print(json.dumps(res, ensure_ascii=False, indent=2), flush=True)
        else:
            s = res["summary"]
            print(
                f"[corpus_prompt_pack] saved {out_p} | source={res['source']} | "
                f"langs={','.join(s['languages'])} | tools={s['tool_guides_count']} | "
                f"glossary={s['glossary_entries']} | sanitized={res['validation']['sanitized_count']}",
                flush=True,
            )
        return 0

    if args.command == "refine":
        tools = load_tools_schema(args.tools_schema)
        tree = _load_tree(args.tree_spec)
        existing = load_prompt_pack(args.prompt_pack, tools=tools, tree_spec=tree, validate=False)
        bad_examples = list(args.bad_example or [])
        if args.bad_examples_file:
            bf = Path(args.bad_examples_file).expanduser()
            raw_bf = bf.read_text(encoding="utf-8").strip()
            if raw_bf.startswith("["):
                bad_examples.extend(json.loads(raw_bf))
            else:
                bad_examples.extend(ln.strip() for ln in raw_bf.splitlines() if ln.strip())
        res = refine_prompt_pack(
            prompt_pack=existing,
            tools_schema=tools,
            tree_spec=tree,
            languages=args.language,
            feedback=args.feedback,
            bad_examples=bad_examples,
            user_notes=args.notes,
            api_base="" if args.offline else args.api_base,
            model="" if args.offline else args.model,
            api_key="" if args.offline else args.api_key,
            temperature=args.temperature,
            max_tokens=args.max_tokens,
            timeout=args.timeout,
            extra_body=args.teacher_extra_body,
        )
        out_p = save_prompt_pack(res["prompt_pack"], args.output or args.prompt_pack)
        res["path"] = str(out_p)
        if args.as_json:
            print(json.dumps(res, ensure_ascii=False, indent=2), flush=True)
        else:
            print(f"[corpus_prompt_pack] refined {out_p} | {res['changes_summary']}", flush=True)
        return 0

    if args.command == "validate":
        tools = load_tools_schema(args.tools_schema) if args.tools_schema else None
        tree = _load_tree(args.tree_spec)
        raw = json.loads(Path(args.prompt_pack).expanduser().read_text(encoding="utf-8"))
        clean, report = validate_and_sanitize_prompt_pack(raw, tools=tools, tree_spec=tree)
        if args.fix:
            save_prompt_pack(clean, args.prompt_pack)
            report["fixed"] = True
        if args.as_json:
            print(json.dumps(report, ensure_ascii=False, indent=2), flush=True)
        else:
            s = report["summary"]
            print(
                f"[corpus_prompt_pack] valid={report['valid']} | langs={','.join(s['languages'])} | "
                f"tools={s['tool_guides_count']} | glossary={s['glossary_entries']} | "
                f"sanitized={report['sanitized_count']} | warnings={len(report['warnings'])}",
                flush=True,
            )
        return 0

    return 1


if __name__ == "__main__":
    raise SystemExit(main())
