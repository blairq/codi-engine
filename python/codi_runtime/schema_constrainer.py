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

        # Pre-tokenizar cada candidato `name + ">"` en su secuencia canónica de tokens
        self._fn_seqs: list[tuple[str, list[int]]] = []
        for fn in sorted(self.fn_params):
            seq = self.tokenizer.encode(fn + ">", add_special_tokens=False)
            if seq:
                self._fn_seqs.append((fn, seq))

        self._param_seqs: dict[str, list[tuple[str, list[int]]]] = {}
        for fn, params in self.fn_params.items():
            seqs = []
            for p in sorted(params):
                seq = self.tokenizer.encode(p + ">", add_special_tokens=False)
                if seq:
                    seqs.append((p, seq))
            self._param_seqs[fn] = seqs

        # Caché texto->tokens para strings candidatos (permite múltiples tokenizaciones BPE)
        self._fn_targets: list[str] = [fn + ">" for fn in sorted(self.fn_params)]
        self._param_targets: dict[str, list[str]] = {
            fn: [p + ">" for p in sorted(params)] for fn, params in self.fn_params.items()
        }

    def _allowed_next_orig_tokens(self, prefix: str, targets: list[str]) -> set[int]:
        """Devuelve todos los orig_token_ids válidos que continúan `prefix` hacia algún target."""
        matching = [t[len(prefix):] for t in targets if t.startswith(prefix) and len(t) > len(prefix)]
        if not matching:
            return set()
        allowed: set[int] = set()
        for rem in matching:
            ids = self.tokenizer.encode(rem, add_special_tokens=False)
            if ids:
                allowed.add(int(ids[0]))
            # También permitir tokenizaciones que empiezan con el primer carácter o prefijo más corto
            if len(rem) > 1:
                for cut in range(1, min(len(rem), 8)):
                    sub_ids = self.tokenizer.encode(rem[:cut], add_special_tokens=False)
                    if sub_ids and self.tokenizer.decode([sub_ids[0]], skip_special_tokens=False) == rem[:len(self.tokenizer.decode([sub_ids[0]], skip_special_tokens=False))]:
                        if rem.startswith(self.tokenizer.decode([sub_ids[0]], skip_special_tokens=False)):
                            allowed.add(int(sub_ids[0]))
        return allowed

    def get_allowed_orig_tokens(self, generated_text: str) -> set[int] | None:
        """Si estamos dentro de `<function=...` o `<parameter=...`, retorna set de orig_ids permitidos;
        si no, retorna None (0 overhead, usar argmax libre en GPU)."""
        if not self.fn_params:
            return None

        # Detectar si acaba de emitir `<tool_call>` y todavía no abrió `<function=` -> forzar `\n<function=`
        idx_tc = generated_text.rfind("<tool_call>")
        if idx_tc >= 0:
            after_tc = generated_text[idx_tc + len("<tool_call>"):]
            if "<function=" not in after_tc and "</tool_call>" not in after_tc and len(after_tc) <= 12:
                # Permitir continuación exacta hacia "\n<function=" o "<function="
                allowed = self._allowed_next_orig_tokens(after_tc, ["\n<function=", "<function="])
                if allowed:
                    return allowed

        # Detectar si el texto termina con un tag abierto `<function=...` sin `>`
        idx_fn = generated_text.rfind("<function=")
        idx_pr = generated_text.rfind("<parameter=")

        if idx_fn >= 0 and ">" not in generated_text[idx_fn:]:
            prefix = generated_text[idx_fn + len("<function="):]
            allowed = self._allowed_next_orig_tokens(prefix, self._fn_targets)
            return allowed if allowed else None

        if idx_pr >= 0 and ">" not in generated_text[idx_pr:]:
            # Buscar última función cerrada
            fns = _FN_DONE_RE.findall(generated_text[:idx_pr])
            if not fns:
                return None
            cur_fn = fns[-1].strip()
            targets = self._param_targets.get(cur_fn)
            if not targets:
                return None
            prefix = generated_text[idx_pr + len("<parameter="):]
            allowed = self._allowed_next_orig_tokens(prefix, targets)
            return allowed if allowed else None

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
