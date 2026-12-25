"""Constrained Schema Decoding sobre el Trie JSON embebido de cada .toolpack.

Solo intercepta tokens cuando la generación está dentro de `<function=...>` o `<parameter=...>`,
garantizando 100 % nombres de funciones y parámetros válidos sin tocar los valores libres ni
agregar overhead en el 85-90 % restante de los tokens.
"""
from __future__ import annotations

import re
from typing import Any, Sequence

import numpy as np

_FN_DONE_RE = re.compile(r"<function=([^>\s]+)>")
_PARAM_DONE_RE = re.compile(r"<parameter=([^>\s]+)>")


def is_structural_intervention(stage: str, orig_text: str, fixed_text: str) -> bool:
    """Return True if a schema override prevented a real structural/loop deviation.

    During the `"close"` stage, a token that is purely whitespace or already begins
    closing `</function>` / `</tool_call>` (a benign BPE boundary split) is classified
    as non-structural (`False`). All function/parameter overrides or non-closing
    attempts during `"close"` are structural (`True`).
    """
    st = str(stage or "").strip().lower()
    if st != "close":
        return True
    ot = str(orig_text or "")
    ot_low = ot.lower()
    if "<parameter" in ot_low or "<function" in ot_low:
        return True
    stripped = ot.lstrip()
    if not stripped:
        return False
    if stripped.startswith(("</function", "</tool_call", "</")):
        return False
    return True


class ToolSchemaConstrainer:
    """Restringe `<function=...>` y `<parameter=...>` al esquema exacto del/los pack(s) activos."""

    def __init__(
        self,
        tokenizer: Any,
        act_to_orig: np.ndarray,
        pack_schemas: Sequence[dict[str, Any]],
    ) -> None:
        self.tokenizer = tokenizer
        self.act_to_orig = np.asarray(act_to_orig, dtype=np.int32)
        self.orig_to_act: dict[int, int] = {
            int(orig): int(act) for act, orig in enumerate(self.act_to_orig.tolist())
        }

        # Reunir funciones y sus parámetros válidos desde todos los packs activos
        self.fn_params: dict[str, set[str]] = {}
        for sch in pack_schemas:
            if not sch:
                continue
            for t in sch.get("tools", []):
                name = str(t.get("name", "")).strip()
                if not name:
                    continue
                raw_params = t.get("parameters") if "parameters" in t else t.get("params", [])
                params = {str(p).strip() for p in (raw_params or []) if str(p).strip()}
                self.fn_params.setdefault(name, set()).update(params)

        # Construir targets completos (incluyendo el prefijo del tag y `=`) para soportar
        # tokens BPE fusionados como `=f`, `=s`, `=id` que cruzan el límite `=` + nombre.
        fns_sorted = sorted(self.fn_params)
        self._tc_fn_targets: list[str] = (
            [f"\n<function={fn}>" for fn in fns_sorted]
            + [f"<function={fn}>" for fn in fns_sorted]
        )
        self._bare_fn_targets: list[str] = [f"<function={fn}>" for fn in fns_sorted]
        self._param_targets: dict[str, list[str]] = {
            fn: [f"<parameter={p}>" for p in sorted(params)]
            for fn, params in self.fn_params.items()
        }
        self._close_fn_targets: list[str] = [
            "\n</function>\n</tool_call>",
            "</function>\n</tool_call>",
        ]

        # Mapas precomputados prefix -> set[orig_token_id] a partir de la tokenización BPE
        # canónica en contexto completo (O(1) en decode y exacto ante merges BPE).
        self._tc_fn_map: dict[str, set[int]] = {}
        for tgt in self._tc_fn_targets:
            self._index_canonical_target(self._tc_fn_map, tgt, context_prefix="<tool_call>")
            self._index_canonical_target(self._tc_fn_map, tgt, context_prefix="")

        self._bare_fn_map: dict[str, set[int]] = {}
        for tgt in self._bare_fn_targets:
            self._index_canonical_target(self._bare_fn_map, tgt, context_prefix="\n")
            self._index_canonical_target(self._bare_fn_map, tgt, context_prefix="")

        self._param_map: dict[str, dict[str, set[int]]] = {}
        self._per_param_map: dict[str, dict[str, dict[str, set[int]]]] = {}
        for fn, params in self.fn_params.items():
            pmap: dict[str, set[int]] = {}
            per_p: dict[str, dict[str, set[int]]] = {}
            for p in sorted(params):
                tgt = f"<parameter={p}>"
                sub: dict[str, set[int]] = {}
                self._index_canonical_target(sub, tgt, context_prefix="\n")
                self._index_canonical_target(sub, tgt, context_prefix="")
                per_p[p] = sub
                for k_pfx, v_ids in sub.items():
                    pmap.setdefault(k_pfx, set()).update(v_ids)
            self._param_map[fn] = pmap
            self._per_param_map[fn] = per_p

        self._close_fn_map: dict[str, set[int]] = {}
        for tgt in self._close_fn_targets:
            self._index_canonical_target(self._close_fn_map, tgt, context_prefix="</parameter>")
            self._index_canonical_target(self._close_fn_map, tgt, context_prefix=">")
            self._index_canonical_target(self._close_fn_map, tgt, context_prefix="")

    def _index_canonical_target(
        self,
        prefix_map: dict[str, set[int]],
        target: str,
        context_prefix: str = "",
    ) -> None:
        """Indexa cada transición (prefijo_relativo -> orig_token_id) de la tokenización canónica."""
        full = context_prefix + target
        ids = self.tokenizer.encode(full, add_special_tokens=False)
        if not ids:
            return
        ctx_len = len(context_prefix)
        accum = ""
        for tok_id in ids:
            tid = int(tok_id)
            piece = self.tokenizer.decode([tid], skip_special_tokens=False)
            if len(accum) >= ctx_len and accum.startswith(context_prefix):
                rel_prefix = accum[ctx_len:]
                if target.startswith(rel_prefix) and len(rel_prefix) < len(target):
                    rem = target[len(rel_prefix):]
                    if piece and rem.startswith(piece):
                        prefix_map.setdefault(rel_prefix, set()).add(tid)
            accum += piece

    def _allowed_next_orig_tokens(self, prefix: str, targets: list[str]) -> set[int]:
        """Devuelve orig_token_ids válidos que continúan `prefix` hacia algún target."""
        matching = [t[len(prefix):] for t in targets if t.startswith(prefix) and len(t) > len(prefix)]
        if not matching:
            return set()
        allowed: set[int] = set()
        for rem in matching:
            ids = self.tokenizer.encode(rem, add_special_tokens=False)
            if ids:
                dec0 = self.tokenizer.decode([int(ids[0])], skip_special_tokens=False)
                if dec0 and rem.startswith(dec0):
                    allowed.add(int(ids[0]))
            # También permitir tokenizaciones alternativas que arrancan con un prefijo más corto
            if len(rem) > 1:
                for cut in range(1, min(len(rem), 12)):
                    sub_ids = self.tokenizer.encode(rem[:cut], add_special_tokens=False)
                    if sub_ids:
                        dec = self.tokenizer.decode([int(sub_ids[0])], skip_special_tokens=False)
                        if dec and rem.startswith(dec):
                            allowed.add(int(sub_ids[0]))
        return allowed

    def _allowed_for_prefix(
        self,
        prefix: str,
        canonical_map: dict[str, set[int]],
        targets: list[str],
    ) -> set[int] | None:
        allowed: set[int] = set()
        canon = canonical_map.get(prefix)
        if canon:
            allowed.update(canon)
        allowed.update(self._allowed_next_orig_tokens(prefix, targets))
        if not allowed:
            return None
        reachable = {tid for tid in allowed if tid in self.orig_to_act}
        return reachable if reachable else None

    def get_allowed_with_stage(self, generated_text: str) -> tuple[set[int] | None, str]:
        """Si estamos dentro de `<tool_call>...<function=...>` o `<parameter=...>`, o tras cerrar
        todos los parámetros válidos de la función actual, retorna `(orig_ids_permitidos, stage)`
        donde `stage` ∈ `{"function", "parameter", "close", ""}`; si no, retorna `(None, "")`."""
        if not self.fn_params:
            return None, ""
        if "<tool_call>" not in generated_text and "<function" not in generated_text:
            return None, ""

        # 1) Desde `<tool_call>` hasta el cierre `>` de `<function=...>`, usando targets completos
        #    (`"\n<function=<fn>>"` y `"<function=<fn>>"`) para permitir tokens BPE fusionados (`=f`, `=s`, ...).
        idx_tc = generated_text.rfind("<tool_call>")
        if idx_tc >= 0:
            after_tc = generated_text[idx_tc + len("<tool_call>"):]
            if "</tool_call>" not in after_tc and ">" not in after_tc:
                allowed = self._allowed_for_prefix(after_tc, self._tc_fn_map, self._tc_fn_targets)
                if allowed:
                    return allowed, "function"

        # 2) Fallback: tag abierto `<function...` sin `>` (p.ej. sin `<tool_call>` previo o con whitespace extra)
        idx_fn = generated_text.rfind("<function")
        if idx_fn >= 0 and ">" not in generated_text[idx_fn:]:
            after_fn = generated_text[idx_fn:]
            allowed = self._allowed_for_prefix(after_fn, self._bare_fn_map, self._bare_fn_targets)
            if allowed:
                return allowed, "function"

        # 3) Tag abierto `<parameter...` sin `>`: excluir parámetros ya emitidos en la llamada actual
        idx_pr = generated_text.rfind("<parameter")
        if idx_pr >= 0 and ">" not in generated_text[idx_pr:]:
            fn_matches = list(_FN_DONE_RE.finditer(generated_text[:idx_pr]))
            if not fn_matches:
                return None, ""
            m_fn = fn_matches[-1]
            cur_fn = m_fn.group(1).strip()
            fn_body = generated_text[m_fn.end():idx_pr]
            if "</function>" in fn_body:
                return None, ""
            all_params = self.fn_params.get(cur_fn)
            if not all_params:
                return None, ""
            used_params = {p.strip() for p in _PARAM_DONE_RE.findall(fn_body)}
            remaining = sorted(all_params - used_params)
            if not remaining:
                return None, ""
            after_pr = generated_text[idx_pr:]
            per_p = self._per_param_map.get(cur_fn, {})
            canon_for_prefix: set[int] = set()
            for p in remaining:
                canon_ids = per_p.get(p, {}).get(after_pr)
                if canon_ids:
                    canon_for_prefix.update(canon_ids)
            targets = [f"<parameter={p}>" for p in remaining]
            allowed = self._allowed_for_prefix(
                after_pr,
                {after_pr: canon_for_prefix} if canon_for_prefix else {},
                targets,
            )
            return (allowed, "parameter") if allowed else (None, "")

        # 4) Cierre obligatorio de función cuando TODOS los parámetros válidos ya fueron emitidos
        #    y cerrados (evita bucles infinitos repitiendo parámetros como service/environment).
        fn_matches = list(_FN_DONE_RE.finditer(generated_text))
        if fn_matches:
            m_fn = fn_matches[-1]
            fn_body = generated_text[m_fn.end():]
            if "</tool_call>" not in fn_body:
                cur_fn = m_fn.group(1).strip()
                all_params = self.fn_params.get(cur_fn)
                if all_params is not None:
                    used_params = {p.strip() for p in _PARAM_DONE_RE.findall(fn_body)}
                    if not (all_params - used_params):
                        tail: str | None = None
                        if not all_params:
                            tail = fn_body
                        else:
                            idx_close_p = fn_body.rfind("</parameter>")
                            idx_open_p = fn_body.rfind("<parameter=")
                            if idx_close_p > idx_open_p:
                                tail = fn_body[idx_close_p + len("</parameter>"):]
                        if tail is not None and any(
                            t.startswith(tail) and len(t) > len(tail)
                            for t in self._close_fn_targets
                        ):
                            allowed = self._allowed_for_prefix(
                                tail,
                                self._close_fn_map,
                                self._close_fn_targets,
                            )
                            return (allowed, "close") if allowed else (None, "")

        return None, ""

    def get_allowed_orig_tokens(self, generated_text: str) -> set[int] | None:
        """Compatibilidad: retorna solo `allowed_orig` (o None) sin el nombre de etapa."""
        return self.get_allowed_with_stage(generated_text)[0]

    def pick_constrained_token(self, logits_act: np.ndarray, allowed_orig: set[int]) -> int | None:
        """Elige el orig_token_id de mayor logit dentro de `allowed_orig`."""
        best_orig: int | None = None
        best_val = -1e30
        for orig_id in allowed_orig:
            act_id = self.orig_to_act.get(orig_id)
            if act_id is None or act_id >= len(logits_act):
                continue
            val = float(logits_act[act_id])
            if val > best_val:
                best_val = val
                best_orig = orig_id
        return best_orig
