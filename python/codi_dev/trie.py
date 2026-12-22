"""Propositor determinista por Trie de herramientas/gramática XML para especulación 100% lossless.

Construye un árbol de sufijos/prefijos de tokens a partir del prefijo del sistema
(nombres de herramientas y parámetros) y la sintaxis `<tool_call>...</tool_call>`.
Dado el historial reciente de tokens generados, propone hasta `max_draft` tokens
deterministas (cadenas sin ramificación o continuación única más probable) para que
`codi_engine_verify_tokens()` los verifique en un solo forward batcheado.
"""
from __future__ import annotations

import re
from collections import Counter, defaultdict


class ToolSpecTrie:
    """Trie ligero basado en n-gramas de tokens de la gramática de tool-calling."""

    def __init__(self, max_ctx: int = 8):
        self.max_ctx = max_ctx
        # contexto (tupla de 1..max_ctx tokens) -> Counter de siguiente token
        self.next_counts: dict[tuple[int, ...], Counter[int]] = defaultdict(Counter)

    def add_sequence(self, token_ids: list[int], weight: int = 1) -> None:
        n = len(token_ids)
        for i in range(n - 1):
            nxt = token_ids[i + 1]
            max_l = min(self.max_ctx, i + 1)
            for l in range(1, max_l + 1):
                ctx = tuple(token_ids[i + 1 - l : i + 1])
                self.next_counts[ctx][nxt] += weight

    @classmethod
    def from_prefix_and_tools(cls, tok, prefix_text: str, eos_id: int | None = None) -> "ToolSpecTrie":
        """Extrae automáticamente los nombres de herramientas y parámetros del prefijo del sistema
        y siembra las secuencias XML de `<tool_call>`."""
        trie = cls(max_ctx=8)
        im_end = tok.convert_tokens_to_ids("<|im_end|>")
        end_tok = [im_end] if (im_end is not None and im_end >= 0) else ([eos_id] if eos_id is not None else [])

        # 1) Patrones estructurales universales de tool-calling (peso alto)
        base_patterns = [
            "<tool_call>\n<function=",
            ">\n</function>\n</tool_call>",
            "\n</function>\n</tool_call>",
            "</parameter>\n</function>\n</tool_call>",
            "</parameter>\n<parameter=",
            ">\n<parameter=",
        ]
        for pat in base_patterns:
            ids = tok.encode(pat, add_special_tokens=False)
            if pat.endswith("</tool_call>"):
                ids = ids + end_tok
            trie.add_sequence(ids, weight=50)

        # 2) Extraer nombres de funciones y parámetros declarados en el prefijo del sistema
        fn_names = set(re.findall(r'"name"\s*:\s*"([a-zA-Z0-9_.-]+)"', prefix_text))
        fn_names.update(re.findall(r"<function=([a-zA-Z0-9_.-]+)>", prefix_text))
        param_names = set(re.findall(r'"([a-zA-Z0-9_]+)"\s*:\s*\{\s*"type"', prefix_text))
        param_names.update(re.findall(r"<parameter=([a-zA-Z0-9_]+)>", prefix_text))

        for fn in sorted(fn_names):
            # Sin parámetros
            seq0 = tok.encode(f"<tool_call>\n<function={fn}>\n</function>\n</tool_call>", add_special_tokens=False) + end_tok
            trie.add_sequence(seq0, weight=5)
            # Con parámetro
            seq1 = tok.encode(f"<tool_call>\n<function={fn}>\n<parameter=", add_special_tokens=False)
            trie.add_sequence(seq1, weight=5)

        for prm in sorted(param_names):
            seqp = tok.encode(f"<parameter={prm}>\n", add_special_tokens=False)
            trie.add_sequence(seqp, weight=5)
            seqp2 = tok.encode(f"\n</parameter>\n</function>\n</tool_call>", add_special_tokens=False) + end_tok
            trie.add_sequence(seqp2, weight=10)

        return trie

    def propose(self, history: list[int], max_draft: int = 6, min_conf: float = 0.65) -> list[int]:
        """Propone hasta `max_draft` tokens futuros dado `history` (terminando en el token actual).
        Solo extiende cuando el contexto más largo que matchea tiene confianza >= `min_conf`."""
        if not history or max_draft <= 0:
            return []
        sim = list(history)
        draft: list[int] = []
        for _ in range(max_draft):
            picked = None
            max_l = min(self.max_ctx, len(sim))
            # Buscar el sufijo más largo presente en el trie
            for l in range(max_l, 0, -1):
                ctx = tuple(sim[-l:])
                cnt = self.next_counts.get(ctx)
                if not cnt:
                    continue
                top_tok, top_w = cnt.most_common(1)[0]
                tot_w = sum(cnt.values())
                # En contextos de longitud >= 2 o confianza alta, proponer
                if (l >= 2 and top_w / tot_w >= min_conf) or (l == 1 and top_w / tot_w >= 0.85):
                    picked = top_tok
                    break
            if picked is None:
                break
            draft.append(picked)
            sim.append(picked)
        return draft
