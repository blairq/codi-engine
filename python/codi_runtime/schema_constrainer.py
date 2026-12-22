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
        for fn, targets in self._param_targets.items():
            pmap: dict[str, set[int]] = {}
            for tgt in targets:
                self._index_canonical_target(pmap, tgt, context_prefix="\n")
                self._index_canonical_target(pmap, tgt, context_prefix="")
            self._param_map[fn] = pmap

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

    def get_allowed_orig_tokens(self, generated_text: str) -> set[int] | None:
        """Si estamos dentro de `<tool_call>...<function=...>` o `<parameter=...>`, retorna el set
        de orig_ids permitidos; si no, retorna None (0 overhead, usar argmax libre en GPU)."""
        if not self.fn_params:
            return None

        # 1) Desde `<tool_call>` hasta el cierre `>` de `<function=...>`, usando targets completos
        #    (`"\n<function=<fn>>"` y `"<function=<fn>>"`) para permitir tokens BPE fusionados (`=f`, `=s`, ...).
        idx_tc = generated_text.rfind("<tool_call>")
        if idx_tc >= 0:
            after_tc = generated_text[idx_tc + len("<tool_call>"):]
            if "</tool_call>" not in after_tc and ">" not in after_tc:
                allowed = self._allowed_for_prefix(after_tc, self._tc_fn_map, self._tc_fn_targets)
                if allowed:
                    return allowed

        # 2) Fallback: tag abierto `<function...` sin `>` (p.ej. sin `<tool_call>` previo o con whitespace extra)
        idx_fn = generated_text.rfind("<function")
        if idx_fn >= 0 and ">" not in generated_text[idx_fn:]:
            after_fn = generated_text[idx_fn:]
            allowed = self._allowed_for_prefix(after_fn, self._bare_fn_map, self._bare_fn_targets)
            if allowed:
                return allowed

        # 3) Tag abierto `<parameter...` sin `>` (permite también merges `=param` sobre `<parameter`)
        idx_pr = generated_text.rfind("<parameter")
        if idx_pr >= 0 and ">" not in generated_text[idx_pr:]:
            fns = _FN_DONE_RE.findall(generated_text[:idx_pr])
            if not fns:
                return None
            cur_fn = fns[-1].strip()
            targets = self._param_targets.get(cur_fn)
            if not targets:
                return None
            after_pr = generated_text[idx_pr:]
            return self._allowed_for_prefix(
                after_pr,
                self._param_map.get(cur_fn, {}),
                targets,
            )

        return None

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
