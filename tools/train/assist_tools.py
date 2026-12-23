"""AI & heuristic assistant utilities for Tool Tree design, CDNV auto-fix, and Eval diagnosis.

Shared by both `tools/train/codi_train.py` CLI subcommands (`design-tree`,
`cdnv-fix`, `diagnose-eval`) and `codi-studio`.
"""
from __future__ import annotations

import json
import os
import re
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any


def _resolve_served_model(api_base: str, requested_model: str, api_key: str = "") -> str:
    req_m = (requested_model or "").strip()
    hdrs = {"Accept": "application/json"}
    if api_key:
        hdrs["Authorization"] = f"Bearer {api_key}"
    try:
        req = urllib.request.Request(f"{api_base.rstrip('/')}/models", headers=hdrs, method="GET")
        with urllib.request.urlopen(req, timeout=5) as r:
            body = json.loads(r.read().decode("utf-8", errors="replace"))
        served = [str(m.get("id") or "").strip() for m in (body.get("data") or []) if isinstance(m, dict) and str(m.get("id") or "").strip()]
        if served and req_m not in served:
            return served[0]
    except Exception:
        pass
    return req_m


def _call_teacher_json(
    api_base: str,
    model: str,
    messages: list[dict[str, str]],
    *,
    api_key: str = "",
    temperature: float = 0.15,
    max_tokens: int = 1400,
    timeout: int = 45,
) -> dict[str, Any]:
    effective_model = _resolve_served_model(api_base, model, api_key=api_key)
    payload = json.dumps(
        {
            "model": effective_model,
            "messages": messages,
            "temperature": temperature,
            "max_tokens": max_tokens,
        }
    ).encode("utf-8")
    hdrs = {"Content-Type": "application/json"}
    if api_key:
        hdrs["Authorization"] = f"Bearer {api_key}"
    req = urllib.request.Request(f"{api_base.rstrip('/')}/chat/completions", data=payload, headers=hdrs, method="POST")
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            raw = json.loads(r.read().decode("utf-8", errors="replace"))
        txt = (((raw.get("choices") or [{}])[0].get("message") or {}).get("content") or "").strip()
    except urllib.error.HTTPError as exc:
        detail = ""
        try:
            detail = exc.read().decode("utf-8", errors="replace").strip()[:400]
        except Exception:
            pass
        if exc.code == 400 and any(k in detail.lower() for k in ("tokenizer_mode", "chat_template", "native chat encoding")):
            cmpl_prompt = "".join(f"<|im_start|>{m['role']}\n{m['content']}<|im_end|>\n" for m in messages) + "<|im_start|>assistant\n<think>\n</think>\n{"
            cmpl_payload = json.dumps({
                "model": effective_model,
                "prompt": cmpl_prompt,
                "temperature": temperature,
                "max_tokens": max_tokens,
                "stop": ["<|im_end|>"],
            }).encode("utf-8")
            creq = urllib.request.Request(f"{api_base.rstrip('/')}/completions", data=cmpl_payload, headers=hdrs, method="POST")
            with urllib.request.urlopen(creq, timeout=timeout) as cr:
                craw = json.loads(cr.read().decode("utf-8", errors="replace"))
            txt = "{" + (((craw.get("choices") or [{}])[0]).get("text") or "").strip()
        else:
            raise
    txt = re.sub(r"<think>[\s\S]*?</think>", "", txt).strip()
    m = re.search(r"\{[\s\S]*\}", txt)
    if not m:
        raise ValueError("Teacher response did not contain a valid JSON object.")
    return json.loads(m.group(0))


def design_tree_from_prompt(
    user_prompt: str,
    *,
    language: str = "es",
    api_base: str = "",
    model: str = "",
    api_key: str = "",
) -> dict[str, Any]:
    """Generate a hierarchical N-level tree_spec + tools_schema from a domain description."""
    prompt = user_prompt.strip()
    if not prompt:
        raise ValueError("Escribí una descripción de tu dominio o herramientas.")

    key = api_key or os.environ.get("CODI_TEACHER_API_KEY") or ""
    result_spec: dict[str, Any] | None = None
    source = "heuristic"
    teacher_err = ""

    if api_base and model:
        try:
            sys_p = (
                "You are a CODI Tool Tree architect. Design a clean hierarchical N-level tool tree "
                "for the user's domain. Rules:\n"
                "- Each leaf branch has 2 to 5 focused, non-overlapping tools (snake_case).\n"
                "- If there are >= 4 leaf branches, group closely related branches under a shared 'parent' sub-router (snake_case, e.g. 'media', 'ops', 'home').\n"
                "- Always include an 'escalate' leaf branch with 1 tool 'escalate' (param: reason: string).\n"
                "- Write sharp, domain-distinct descriptions in " + ("Spanish" if language == "es" else "English") + " so CDNV stays low.\n"
                "- Return ONLY valid JSON with exact keys: "
                '{"tree_spec":{"branches":{"branch_name":{"parent":"","description":"...","tools":["tool_a"]}}},'
                '"tools_schema":[{"type":"function","function":{"name":"tool_a","description":"...","parameters":{"type":"object","properties":{"arg":{"type":"string","description":"..."}},"required":["arg"]}}}]}.'
            )
            parsed_obj = _call_teacher_json(
                api_base,
                model,
                [{"role": "system", "content": sys_p}, {"role": "user", "content": prompt}],
                api_key=key,
                temperature=0.2,
                max_tokens=2000,
                timeout=45,
            )
            if isinstance(parsed_obj.get("tree_spec"), dict) and isinstance(parsed_obj.get("tools_schema"), list):
                if parsed_obj["tree_spec"].get("branches"):
                    result_spec = parsed_obj
                    source = f"teacher:{model}"
        except Exception as exc:
            teacher_err = str(exc)

    if result_spec is None:
        chunks = [c.strip() for c in re.split(r"[,;\n]+|\s+y\s+|\s+and\s+", prompt) if c.strip()]
        raw_names: list[str] = []
        for ch in chunks:
            tok = re.sub(r"[^a-z0-9_]+", "_", ch.lower().split(":")[0].strip())
            tok = "_".join(w for w in tok.split("_") if len(w) > 2)[:18].strip("_")
            if tok and tok not in raw_names and tok != "escalate":
                raw_names.append(tok)
        if not raw_names:
            raw_names = ["general", "consultas", "acciones"]
        raw_names = raw_names[:6]
        branches_out: dict[str, Any] = {}
        schema_out: list[dict[str, Any]] = []
        use_parent = len(raw_names) >= 4
        for idx, bn in enumerate(raw_names):
            parent = "operaciones" if (use_parent and idx >= 2) else ""
            t_get = f"{bn}_consultar" if language == "es" else f"{bn}_get"
            t_set = f"{bn}_actualizar" if language == "es" else f"{bn}_set"
            branches_out[bn] = {
                "parent": parent,
                "description": f"Herramientas exclusivas del dominio {bn}.",
                "tools": [t_get, t_set],
            }
            schema_out.append(
                {
                    "type": "function",
                    "function": {
                        "name": t_get,
                        "description": f"[{bn}] Consultar estado o información actual de {bn}.",
                        "parameters": {
                            "type": "object",
                            "properties": {"objetivo": {"type": "string", "description": f"Elemento de {bn} a consultar."}},
                            "required": ["objetivo"],
                        },
                    },
                }
            )
            schema_out.append(
                {
                    "type": "function",
                    "function": {
                        "name": t_set,
                        "description": f"[{bn}] Modificar o ejecutar una acción en {bn}.",
                        "parameters": {
                            "type": "object",
                            "properties": {
                                "objetivo": {"type": "string", "description": f"Elemento de {bn}."},
                                "valor": {"type": "string", "description": "Nuevo valor o acción."},
                            },
                            "required": ["objetivo", "valor"],
                        },
                    },
                }
            )
        branches_out["escalate"] = {"parent": "", "description": "Escalar a un humano o modelo mayor.", "tools": ["escalate"]}
        schema_out.append(
            {
                "type": "function",
                "function": {
                    "name": "escalate",
                    "description": "Escalar el pedido cuando excede las herramientas disponibles.",
                    "parameters": {
                        "type": "object",
                        "properties": {"reason": {"type": "string", "description": "Motivo del escalado."}},
                        "required": ["reason"],
                    },
                },
            }
        )
        result_spec = {"tree_spec": {"branches": branches_out}, "tools_schema": schema_out}

    return {
        "ok": True,
        "source": source,
        "teacher_note": f"Teacher no disponible ({teacher_err}); árbol base generado localmente." if teacher_err else "",
        "tree_spec": result_spec["tree_spec"],
        "tools_schema": result_spec["tools_schema"],
    }


def suggest_cdnv_fix(
    branch_a: str,
    branch_b: str,
    cdnv_val: float,
    tree_spec: dict[str, Any],
    tools_schema: list[dict[str, Any]],
    *,
    force_action: str = "",
    pair_metrics: dict[str, Any] | None = None,
    cdnv_summary: dict[str, Any] | None = None,
    api_base: str = "",
    model: str = "",
    api_key: str = "",
) -> dict[str, Any]:
    """Suggest a fix (merge | group_parent | rewrite_descriptions | no_action) for a colliding CDNV pair."""
    ba = branch_a.strip()
    bb = branch_b.strip()
    pm = pair_metrics or {}
    csum = cdnv_summary or {}
    diag_kind = str(pm.get("diagnosis") or "").strip()
    pair_loo = pm.get("pair_loo_accuracy")
    cdnv_mm = pm.get("cdnv_multimodal")
    rho_codi = pm.get("codi_contraction_rho")
    key = api_key or os.environ.get("CODI_TEACHER_API_KEY") or ""
    branches = (tree_spec or {}).get("branches") or {}
    tools_a = (branches.get(ba) or {}).get("tools") or []
    tools_b = (branches.get(bb) or {}).get("tools") or []
    desc_map: dict[str, str] = {}
    for item in tools_schema or []:
        fn = item.get("function") or item
        n = str(fn.get("name") or "")
        if n in tools_a or n in tools_b:
            desc_map[n] = str(fn.get("description") or "")

    total_t = len(tools_a) + len(tools_b)
    if force_action == "rewrite_descriptions":
        rew_heur: dict[str, str] = {}
        for n in tools_a:
            old = desc_map.get(n, "").strip().rstrip(".")
            rew_heur[n] = f"[{ba}] {old} (exclusivo de {ba}; NO usar para {bb})." if old else f"Acción exclusiva de {ba}: {n}."
        for n in tools_b:
            old = desc_map.get(n, "").strip().rstrip(".")
            rew_heur[n] = f"[{bb}] {old} (exclusivo de {bb}; NO usar para {ba})." if old else f"Acción exclusiva de {bb}: {n}."
        heur = {
            "action": "rewrite_descriptions",
            "reason": f"Descripciones diferenciadas explícitamente entre '{ba}' y '{bb}' para reducir CDNV ({cdnv_val:.3f}).",
            "parent_name": "",
            "rewritten_descriptions": rew_heur,
            "source": "heuristic",
        }
    elif diag_kind == "multimodal_ok":
        loo_str = f"{float(pair_loo) * 100:.1f}%" if pair_loo is not None else ">=98.5%"
        mm_str = f"{float(cdnv_mm):.4f}" if cdnv_mm is not None else "<high"
        heur = {
            "action": "no_action",
            "reason": (
                f"'{ba}' y '{bb}' son multimodales pero cleanly separables por CODIRT03 "
                f"(LOO={loo_str}, CDNV_mm={mm_str}). No hace falta fusionarlas ni agruparlas."
            ),
            "parent_name": "",
            "rewritten_descriptions": {},
            "source": "heuristic",
        }
    elif ba in ("prosa", "prose", "escalate") or bb in ("prosa", "prose", "escalate"):
        other = bb if ba in ("prosa", "prose", "escalate") else ba
        special = ba if ba in ("prosa", "prose", "escalate") else bb
        heur = {
            "action": "rewrite_descriptions",
            "reason": (
                f"'{other}' tiene solape moderado con '{special}' (CDNV={cdnv_val:.3f}). "
                f"Nunca conviene fusionar ni agrupar '{special}' dentro de una rama de dominio; "
                f"si CDNV < 0.15 suele ser aceptable, o reescribí las descripciones de '{other}' para diferenciarla mejor."
            ),
            "parent_name": "",
            "rewritten_descriptions": {},
            "source": "heuristic",
        }
    elif total_t <= 6 and ba and bb and ba in branches and bb in branches:
        heur = {
            "action": "merge",
            "reason": f"'{ba}' ({len(tools_a)} tools) y '{bb}' ({len(tools_b)} tools) suman {total_t} tools (<=6). Fusionarlas en una sola rama elimina la colisión CDNV ({cdnv_val:.3f}).",
            "parent_name": "",
            "rewritten_descriptions": {},
            "source": "heuristic",
        }
    else:
        heur = {
            "action": "group_parent",
            "reason": f"'{ba}' y '{bb}' se solapan (CDNV={cdnv_val:.3f}) y suman {total_t} tools. Agruparlas bajo una rama padre común crea un sub-router dedicado.",
            "parent_name": f"{ba}_{bb}"[:24],
            "rewritten_descriptions": {},
            "source": "heuristic",
        }

    if api_base and model:
        try:
            tree_overview = {
                k: {
                    "parent": str((v or {}).get("parent") or ""),
                    "n_tools": len((v or {}).get("tools") or []),
                    "tools": (v or {}).get("tools") or [],
                }
                for k, v in branches.items()
            }
            sys_cdnv = (
                "You are a principal architect of codi-engine Tool Trees (frozen W4 .bacodi base + "
                "class-0 'prose' without LoRA + N-level W4 MlpRouterTree + modular per-branch LoRA .toolpacks).\n"
                "You are diagnosing a directional CDNV (Class-Distance Normalized Variance) collision between two branches.\n"
                "STRICT ARCHITECTURAL RULES (NEVER VIOLATE):\n"
                "1. 'prose' / 'prosa' (class 0) and 'escalate' are global cross-domain branches. NEVER merge or group_parent "
                "them with a domain branch. If CDNV < 0.15 against 'escalate', explain clearly that mild overlap with "
                "escalate is normal (complex out-of-scope requests share technical vocabulary) and only suggest "
                "'rewrite_descriptions' to sharpen domain tool descriptions if needed.\n"
                "2. NEVER invent facts about the tree (rely ONLY on the provided tree_overview JSON). NEVER create a "
                "parent sub-router that would end up with only 1 child branch.\n"
                "3. Choose 'merge' ONLY when BOTH are domain leaf branches (neither is escalate/prose), their combined "
                "tool count is <= 6, and their tools truly belong to the same domain.\n"
                "4. Choose 'group_parent' ONLY when BOTH are domain leaf branches, they sum > 6 tools (or must remain "
                "independent Hot-Plug .toolpacks), and they do not already share a parent sub-router. Note that "
                "group_parent creates a dedicated child sub-router in Step 5.\n"
                "5. Choose 'rewrite_descriptions' when branches must stay separate but generic/overlapping wording "
                "causes synthetic corpus prompts to collide. Provide sharp, mutually exclusive Spanish descriptions "
                "for every tool in the colliding domain branch(es) (never rewrite 'escalate').\n"
                "6. If CDNV v2 reports diagnosis='multimodal_ok' (high pair_loo_accuracy >= 98.5% with CODIRT03 M=6 and low cdnv_multimodal), "
                "DO NOT suggest 'merge' or 'group_parent' — return action='no_action' explaining that CODIRT03 already separates the multimodal lobes cleanly.\n"
                "Return ONLY a valid JSON object with exact keys: "
                '"action" ("merge" | "group_parent" | "rewrite_descriptions" | "no_action"), '
                '"reason" (concise Spanish explanation grounded in the real tree), '
                '"parent_name" (short snake_case if group_parent else ""), '
                '"rewritten_descriptions" ({tool_name: "sharper description", ...} if rewrite_descriptions else {}).'
            )
            pair_ctx: dict[str, Any] = {
                "branch_a": ba,
                "branch_b": bb,
                "cdnv_dir": round(cdnv_val, 4),
                "severity": "high" if cdnv_val >= 0.15 else "warn",
            }
            if diag_kind:
                pair_ctx["diagnosis"] = diag_kind
            if cdnv_mm is not None:
                pair_ctx["cdnv_multimodal"] = round(float(cdnv_mm), 4)
            if pair_loo is not None:
                pair_ctx["pair_loo_accuracy"] = round(float(pair_loo), 4)
            if rho_codi is not None:
                pair_ctx["codi_contraction_rho"] = round(float(rho_codi), 4)
            cdnv_v2_ctx = {
                k: csum[k]
                for k in (
                    "loo_codirt03_accuracy",
                    "effective_dim",
                    "capacity_ratio",
                    "capacity_status",
                    "mean_codi_contraction_rho",
                )
                if k in csum and csum[k] is not None
            }
            if force_action == "rewrite_descriptions":
                user_msg = json.dumps(
                    {
                        "task": "FORCE action='rewrite_descriptions'. Rewrite EVERY domain tool description in Branch A and/or Branch B (excluding 'escalate') so vocabulary and domain cues are maximally distinct.",
                        "pair": pair_ctx,
                        "cdnv_v2_summary": cdnv_v2_ctx,
                        "current_descriptions": desc_map,
                        "tree_overview": tree_overview,
                    },
                    ensure_ascii=False,
                )
            else:
                user_msg = json.dumps(
                    {
                        "pair": pair_ctx,
                        "cdnv_v2_summary": cdnv_v2_ctx,
                        "branch_a_tools": tools_a,
                        "branch_b_tools": tools_b,
                        "current_descriptions": desc_map,
                        "tree_overview": tree_overview,
                    },
                    ensure_ascii=False,
                )
            parsed_fix = _call_teacher_json(
                api_base,
                model,
                [{"role": "system", "content": sys_cdnv}, {"role": "user", "content": user_msg}],
                api_key=key,
                temperature=0.1,
                max_tokens=700,
                timeout=35,
            )
            # Hard guard even if Teacher ignores prompt rule
            if diag_kind == "multimodal_ok" and force_action != "rewrite_descriptions" and parsed_fix.get("action") in ("merge", "group_parent"):
                parsed_fix["action"] = "no_action"
                parsed_fix["parent_name"] = ""
            if (ba in ("escalate", "prose", "prosa") or bb in ("escalate", "prose", "prosa")) and parsed_fix.get("action") in ("merge", "group_parent"):
                parsed_fix["action"] = "rewrite_descriptions"
                parsed_fix["parent_name"] = ""
            parsed_fix["source"] = f"teacher:{model}"
            return parsed_fix
        except Exception as exc:
            heur["teacher_note"] = f"Teacher no disponible ({exc}); sugerencia heurística:"
    return heur


def resplit_project_if_raw_exists(project_dir: Path) -> dict[str, Any] | None:
    """Re-run zero-leakage split-tree (< 1s) when raw/train.jsonl already exists."""
    pdir = Path(project_dir)
    raw_train = pdir / "raw" / "train.jsonl"
    tree_spec_path = pdir / "specs" / "tree_spec.json"
    split_dir = pdir / "split"
    if not raw_train.is_file() or not tree_spec_path.is_file():
        return None
    raw_eval = pdir / "raw" / "eval.jsonl"
    try:
        from tools.train.corpus_tools import split_corpus_for_tree

        # Remove stale per-branch split files that are no longer in tree_spec
        ts = json.loads(tree_spec_path.read_text(encoding="utf-8"))
        valid_names = set((ts.get("branches") or {}).keys()) | {"prosa_neg", "router_cal", "eval_holdout"}
        if split_dir.is_dir():
            for old_f in split_dir.glob("*.jsonl"):
                if old_f.stem not in valid_names:
                    try:
                        old_f.unlink()
                    except OSError:
                        pass

        summary = split_corpus_for_tree(
            train_jsonl=raw_train,
            eval_jsonl=raw_eval if raw_eval.is_file() else None,
            tree_spec_json=tree_spec_path,
            output_dir=split_dir,
        )
        return summary
    except Exception:
        return None


def apply_cdnv_fix(
    action: str,
    branch_a: str,
    branch_b: str,
    tree_spec_path: Path,
    tools_schema_path: Path,
    *,
    parent_name: str = "",
    rewritten_descriptions: dict[str, str] | None = None,
) -> dict[str, Any]:
    """Apply a CDNV fix directly to tree_spec.json and tools_schema.json."""
    ts_path = Path(tree_spec_path)
    sc_path = Path(tools_schema_path)
    ts = json.loads(ts_path.read_text(encoding="utf-8")) if ts_path.is_file() else {"branches": {}}
    tools_schema = json.loads(sc_path.read_text(encoding="utf-8")) if sc_path.is_file() else []
    branches = ts.setdefault("branches", {})
    ba = branch_a.strip()
    bb = branch_b.strip()

    if action == "group_parent":
        if ba in ("escalate", "prose", "prosa") or bb in ("escalate", "prose", "prosa"):
            raise ValueError("No se puede agrupar 'escalate' ni 'prose' bajo un sub-router de dominio; usá rewrite_descriptions.")
        if ba not in branches or bb not in branches:
            raise ValueError(f"Ambas ramas ('{ba}' y '{bb}') deben existir en tree_spec.json para agruparlas.")
        pname = re.sub(r"[^a-zA-Z0-9_-]", "_", (parent_name or f"{ba}_{bb}").strip()) or "group"
        branches[ba]["parent"] = pname
        branches[bb]["parent"] = pname
        msg = f"Agrupadas '{ba}' y '{bb}' bajo rama padre '{pname}'."
    elif action == "merge":
        if ba in ("escalate", "prose", "prosa") or bb in ("escalate", "prose", "prosa"):
            raise ValueError("No se puede fusionar 'escalate' ni 'prose' con una rama de dominio; usá rewrite_descriptions.")
        if ba not in branches or bb not in branches:
            raise ValueError(f"Ramas '{ba}' / '{bb}' no encontradas en tree_spec.json")
        merged = list(dict.fromkeys((branches[ba].get("tools") or []) + (branches[bb].get("tools") or [])))
        branches[ba]["tools"] = merged
        del branches[bb]
        msg = f"Fusionadas '{bb}' dentro de '{ba}' ({len(merged)} tools)."
    elif action == "rewrite_descriptions":
        rew = rewritten_descriptions or {}
        cnt = 0
        for item in tools_schema:
            fn = item.get("function") or item
            n = str(fn.get("name") or "")
            if n in rew and str(rew[n]).strip():
                fn["description"] = str(rew[n]).strip()
                cnt += 1
        msg = f"Actualizadas {cnt} descripciones de tools. Regenerá el corpus en Paso 3."
    else:
        raise ValueError(f"Acción no soportada: {action}")

    ts_path.parent.mkdir(parents=True, exist_ok=True)
    ts_path.write_text(json.dumps(ts, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    sc_path.write_text(json.dumps(tools_schema, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    resplit_ok = False
    if action in ("merge", "group_parent"):
        project_dir = ts_path.parent.parent if ts_path.parent.name == "specs" else ts_path.parent
        if resplit_project_if_raw_exists(project_dir) is not None:
            resplit_ok = True
            msg += " Corpus re-particionado automáticamente (split-tree)."
    return {"ok": True, "message": msg, "resplit": resplit_ok}


def diagnose_eval_report(
    eval_report: dict[str, Any],
    *,
    cdnv_report: dict[str, Any] | None = None,
    split_summary: dict[str, Any] | None = None,
    tree_spec: dict[str, Any] | None = None,
    base_model: str = "Qwen/Qwen3.5-4B",
    current_params: dict[str, Any] | None = None,
    language: str = "es",
    api_base: str = "",
    model: str = "",
    api_key: str = "",
) -> dict[str, Any]:
    """Analyze hold-out eval metrics and recommend concrete per-branch CODI parameter tweaks."""
    ev = eval_report or {}
    cdnv = cdnv_report or {}
    split = split_summary or {}
    ts = tree_spec or {}
    cur_params = current_params or {}
    key = api_key or os.environ.get("CODI_TEACHER_API_KEY") or ""

    def _parse_ratio(val: Any) -> float | None:
        m = re.match(r"^\s*(\d+)\s*/\s*(\d+)", str(val or ""))
        if not m or int(m.group(2)) == 0:
            return None
        return int(m.group(1)) / int(m.group(2))

    branches_ev = ev.get("branches") or {}
    branch_advice: list[dict[str, Any]] = []
    quick_apply: dict[str, Any] = {}
    cur_per_tool = int(cur_params.get("per_tool") or 30)
    cur_prose = int(cur_params.get("prose_count") or 120)
    cur_epochs = float(cur_params.get("epochs") or 4)
    cur_rank = int(cur_params.get("lora_r") or 16)
    cur_lr = str(cur_params.get("lr") or "3e-4")

    worst_cdnv = (cdnv.get("worst_pairs") or [])[:5]
    intra_collisions = [
        r for r in (cdnv.get("intra_branch_collisions") or []) if r.get("severity") in ("warn", "high")
    ][:10]
    intra_by_branch: dict[str, list[dict[str, Any]]] = {}
    for ic in intra_collisions:
        intra_by_branch.setdefault(str(ic.get("branch") or ""), []).append(ic)
    for b_name, bm in branches_ev.items():
        r_acc = _parse_ratio(bm.get("route"))
        f_acc = _parse_ratio(bm.get("fn_name"))
        e_acc = _parse_ratio(bm.get("fn_exact"))
        n_tools = len((((ts.get("branches") or {}).get(b_name) or {}).get("tools")) or [])
        recs: list[dict[str, Any]] = []
        if b_name in ("prose", "prosa"):
            if r_acc is not None and r_acc < 0.90:
                new_p = max(cur_prose + 80, 160)
                quick_apply["prose_count"] = new_p
                recs.append({"step": 3, "param": "prose_count", "from": str(cur_prose), "to": str(new_p), "why": "Más ejemplos negativos de prosa reducen falsos disparos de tools."})
                branch_advice.append({"branch": b_name, "bottleneck": "prose", "diagnosis": f"Prosa ruteada a {r_acc*100:.0f}% (falsos positivos hacia tools).", "recommended_changes": recs})
            else:
                branch_advice.append({"branch": b_name, "bottleneck": "ok", "diagnosis": f"Prosa saludable ({bm.get('route')}).", "recommended_changes": []})
            continue

        if r_acc is not None and r_acc < 0.88:
            bn_type = "routing"
            diag = f"Routing bajo ({bm.get('route')} = {r_acc*100:.0f}%): el router confunde esta rama con otra."
            recs.append({"step": 4, "param": "CDNV Rewrite", "from": "actual", "to": "Reescribir descripciones", "why": "Usá 'codi_train.py cdnv-fix --apply' o el botón de Paso 4 / agrupá ramas colisionantes bajo un sub-router."})
            recs.append({"step": 3, "param": "per_tool", "from": str(cur_per_tool), "to": str(max(cur_per_tool + 15, 40)), "why": "Más diversidad de prompts mejora la calibración del MlpRouterTree."})
            quick_apply["per_tool"] = max(int(quick_apply.get("per_tool") or cur_per_tool), cur_per_tool + 15, 40)
        elif f_acc is not None and f_acc < 0.80:
            bn_type = "fn_name"
            b_intra = intra_by_branch.get(b_name) or []
            intra_note = ""
            if b_intra:
                top_ic = b_intra[0]
                intra_note = (
                    f" Colisión intra-rama detectada por CDNV v2: "
                    f"{top_ic.get('tool_a')} ↔ {top_ic.get('tool_b')} (CDNV={float(top_ic.get('cdnv_dir') or 0):.3f})."
                )
            diag = f"Rutea bien ({bm.get('route')}) pero falla eligiendo la tool ({bm.get('fn_name')} = {f_acc*100:.0f}%): el LoRA de esta rama está sub-entrenado o tiene demasiadas tools parecidas.{intra_note}"
            new_ep = max(int(cur_epochs) + 2, 5)
            new_pt = max(cur_per_tool + 20, 45)
            quick_apply["epochs"] = max(int(quick_apply.get("epochs") or 0), new_ep)
            quick_apply["per_tool"] = max(int(quick_apply.get("per_tool") or 0), new_pt)
            recs.append({"step": 5, "param": "epochs", "from": str(cur_epochs), "to": str(new_ep), "why": "Más épocas permiten al adaptador LoRA memorizar los límites entre tools de la rama."})
            recs.append({"step": 3, "param": "per_tool", "from": str(cur_per_tool), "to": str(new_pt), "why": "Generar más ejemplos por tool (ideal con Teacher LLM en vez de plantilla offline)."})
            if cur_rank < 32:
                quick_apply["lora_r"] = 32
                recs.append({"step": 5, "param": "lora_r", "from": str(cur_rank), "to": "32", "why": "Subir rank LoRA da más capacidad a esta rama."})
            if n_tools > 5:
                recs.append({"step": 2, "param": "split_branch", "from": f"{n_tools} tools", "to": "2 ramas (<=5 tools)", "why": "Ramas con >5 tools degradan FnName; dividila bajo un sub-router."})
        elif e_acc is not None and f_acc is not None and e_acc < f_acc - 0.10:
            bn_type = "parameters"
            diag = f"Elige bien la función ({bm.get('fn_name')}) pero falla en los parámetros ({bm.get('fn_exact')})."
            quick_apply["lr"] = "2e-4"
            quick_apply["per_tool"] = max(int(quick_apply.get("per_tool") or 0), cur_per_tool + 15, 40)
            recs.append({"step": 2, "param": "param_descriptions/enum", "from": "libres", "to": "más específicos + enum", "why": "Aclarar tipos, enums y formatos esperados en el Paso 2 mejora extracción exacta."})
            recs.append({"step": 5, "param": "lr", "from": cur_lr, "to": "2e-4", "why": "Learning rate más suave reduce ruido en valores de argumentos."})
        else:
            bn_type = "ok"
            diag = f"Rama sólida (Route {bm.get('route')}, FnName {bm.get('fn_name')}, FnExact {bm.get('fn_exact')})."
        branch_advice.append({"branch": b_name, "bottleneck": bn_type, "diagnosis": diag, "recommended_changes": recs})

    overall = (
        f"Modelo base: {base_model}. Totales: Route={ev.get('totals', {}).get('route', '—')}, "
        f"FnName={ev.get('totals', {}).get('fn_name', '—')}, FnExact={ev.get('totals', {}).get('fn_exact', '—')}."
    )
    if "0.8B" in base_model:
        overall += " Nota: Qwen3.5-0.8B es ultra rápido pero tiene techo bajo en argumentos complejos; para producción considerá Qwen3.5-4B."

    heur_out: dict[str, Any] = {
        "source": "heuristic",
        "overall_diagnosis": overall,
        "branch_advice": branch_advice,
        "quick_apply": quick_apply,
    }

    if api_base and model:
        try:
            sys_prompt = (
                "You are a principal ML engineer specialized in codi-engine (modular Tool Trees: frozen W4 .bacodi base + "
                "class-0 prose without LoRA + N-level W4 MlpRouterTree + per-branch LoRA .toolpacks trained with CODI latents).\n"
                "Analyze the user's hold-out evaluation metrics, CDNV report, split counts, and current hyperparameters. "
                "Map each metric failure to the EXACT codi-engine lever:\n"
                "- Low Route (<90%): CDNV overlap -> rewrite descriptions in Step 4, group colliding branches under a 'parent' sub-router in Step 2, or increase per_tool / router_cal_per_branch in Step 3.\n"
                "- Good Route (>=90%) but low FnName (<80%): LoRA underfitting or crowded branch -> increase epochs (4-6), lora_r (16->32), per_tool (40-60 with Teacher LLM instead of offline templates), or split branches with >5 tools.\n"
                "- Good FnName but low FnExact: argument extraction errors -> sharpen parameter descriptions/enums in Step 2, lower lr (3e-4->2e-4), increase per_tool & missing_per_tool.\n"
                "- Low Prose accuracy: false tool triggers -> increase prose_count (120-250) in Step 3, or use --no-prose if tool-only.\n"
                "- Base model 0.8B with low FnExact despite good routing -> recommend upgrading to Qwen/Qwen3.5-4B in Step 1.\n"
                "Respond in " + ("Spanish" if language == "es" else "English") + " as ONLY valid JSON with exact keys:\n"
                '{"overall_diagnosis":"...",'
                '"branch_advice":[{"branch":"...","bottleneck":"routing|fn_name|parameters|prose|ok","diagnosis":"...","recommended_changes":[{"step":3,"param":"per_tool","from":"15","to":"45","why":"..."}]}],'
                '"quick_apply":{"per_tool":45,"prose_count":150,"epochs":4,"lora_r":16,"lr":"2e-4"}}'
            )
            user_ctx = json.dumps(
                {
                    "base_model": base_model,
                    "current_params": cur_params,
                    "eval_totals": ev.get("totals"),
                    "eval_branches": branches_ev,
                    "cdnv_summary": cdnv.get("summary"),
                    "cdnv_worst_pairs": worst_cdnv,
                    "cdnv_intra_branch_collisions": intra_collisions,
                    "split_counts": split.get("counts"),
                    "tree_branches": {
                        k: {"parent": v.get("parent", ""), "n_tools": len(v.get("tools") or [])}
                        for k, v in (ts.get("branches") or {}).items()
                    },
                },
                ensure_ascii=False,
            )
            parsed_ev = _call_teacher_json(
                api_base,
                model,
                [{"role": "system", "content": sys_prompt}, {"role": "user", "content": user_ctx}],
                api_key=key,
                temperature=0.15,
                max_tokens=1400,
                timeout=45,
            )
            if parsed_ev.get("overall_diagnosis"):
                parsed_ev["source"] = f"teacher:{model}"
                return parsed_ev
        except Exception as exc:
            heur_out["teacher_note"] = f"Teacher no disponible ({exc}); diagnóstico experto local:"

    return heur_out
