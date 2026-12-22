"""Unit tests for ToolSchemaConstrainer (codi_tool_trie_v1 + BPE boundary merges)."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "python"))

from codi_runtime.schema_constrainer import ToolSchemaConstrainer


class _MockMergedBPETokenizer:
    """Deterministic greedy-longest-match tokenizer simulating BPE merges across `=`."""

    def __init__(self, extra_tokens: list[str] | None = None) -> None:
        base_tokens = [
            "<tool_call>",
            "</tool_call>",
            "<function",
            "</function>",
            "<parameter",
            "</parameter>",
            "\n",
            "<",
            ">",
            "=",
            "=f",
            "=s",
            "=c",
            "=z",
            "=id",
            "=q",
            "=bad",
            "etch",
            "_item",
            "earch",
            "_records",
            "larify",
            "open",
            "_doc",
            "query",
            "limit",
            "question",
            "path",
            "id",
            "f",
            "s",
            "c",
            "z",
            "_",
        ]
        # Include all ASCII printable chars so any substring can encode cleanly
        ascii_chars = [chr(c) for c in range(32, 127)]
        seen: set[str] = set()
        vocab: list[str] = []
        for tok in base_tokens + (extra_tokens or []) + ascii_chars:
            if tok not in seen:
                seen.add(tok)
                vocab.append(tok)
        self.id_to_tok: list[str] = vocab
        self.tok_to_id: dict[str, int] = {t: i for i, t in enumerate(vocab)}
        # Longest-first greedy match simulates BPE merges such as `=f`, `=s`, `=id`
        self._sorted_vocab = sorted(vocab, key=len, reverse=True)

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        ids: list[int] = []
        pos = 0
        n = len(text)
        while pos < n:
            matched = False
            for piece in self._sorted_vocab:
                if text.startswith(piece, pos):
                    ids.append(self.tok_to_id[piece])
                    pos += len(piece)
                    matched = True
                    break
            if not matched:
                raise ValueError(f"Unencodable char at {pos}: {text[pos:]!r}")
        return ids

    def decode(self, ids: list[int], skip_special_tokens: bool = False) -> str:
        return "".join(self.id_to_tok[i] for i in ids)


def _make_constrainer(schemas: list[dict], drop_tokens: set[str] | None = None):
    tok = _MockMergedBPETokenizer()
    drop_ids = {tok.tok_to_id[t] for t in (drop_tokens or set())}
    act_to_orig = np.array(
        [i for i in range(len(tok.id_to_tok)) if i not in drop_ids],
        dtype=np.int32,
    )
    return tok, act_to_orig, ToolSchemaConstrainer(tok, act_to_orig, schemas)


def test_codi_tool_trie_v1_parameters_key_and_legacy_params() -> None:
    pack_v1 = {
        "schema_version": "codi_tool_trie_v1",
        "tools": [
            {"name": "fetch_item", "parameters": ["id", "path"]},
            {"name": "open_doc", "params": ["path"]},
        ],
    }
    _, _, constr = _make_constrainer([pack_v1])
    assert constr.fn_params == {
        "fetch_item": {"id", "path"},
        "open_doc": {"path"},
    }


def test_merged_bpe_equals_tokens_allowed_for_function_and_clarification() -> None:
    """Regression test: after `<tool_call>\\n<function`, merged BPE tokens like `=f`, `=s`, `=c`
    must be allowed (never forced to standalone `=`), while invalid `=z` must be rejected.
    """
    pack = {
        "schema_version": "codi_tool_trie_v1",
        "tools": [
            {"name": "fetch_item", "parameters": ["id"]},
            {"name": "search_records", "parameters": ["query", "limit"]},
            {"name": "open_doc", "parameters": ["path"]},
            {"name": "clarify", "parameters": ["question"]},
        ],
    }
    tok, _, constr = _make_constrainer([pack])

    prefix = "<tool_call>\n<function"
    allowed = constr.get_allowed_orig_tokens(prefix)
    assert allowed is not None
    allowed_strs = {tok.id_to_tok[i] for i in allowed}

    # Canonical merged tokens for `fetch_item`, `search_records`, `clarify`
    assert "=f" in allowed_strs
    assert "=s" in allowed_strs
    assert "=c" in allowed_strs
    # Standalone `=` for `open_doc` (and non-canonical splits)
    assert "=" in allowed_strs
    # Invalid merged token `=z` (no tool starts with `z`) must be rejected
    assert "=z" not in allowed_strs


def test_full_canonical_walk_zero_false_rejections_and_zero_overhead_on_values() -> None:
    pack = {
        "schema_version": "codi_tool_trie_v1",
        "tools": [
            {"name": "fetch_item", "parameters": ["id"]},
            {"name": "search_records", "parameters": ["query", "limit"]},
            {"name": "clarify", "parameters": ["question"]},
        ],
    }
    tok, _, constr = _make_constrainer([pack])

    calls = [
        "<tool_call>\n<function=fetch_item>\n<parameter=id>\n42\n</parameter>\n</function>\n</tool_call>",
        "<tool_call>\n<function=search_records>\n<parameter=query>\nhello world\n</parameter>\n<parameter=limit>\n10\n</parameter>\n</function>\n</tool_call>",
        "<tool_call>\n<function=clarify>\n<parameter=question>\nWhich item?\n</parameter>\n</function>\n</tool_call>",
    ]

    for call in calls:
        ids = tok.encode(call, add_special_tokens=False)
        for i in range(1, len(ids)):
            prev_text = tok.decode(ids[:i], skip_special_tokens=False)
            next_id = ids[i]
            allowed = constr.get_allowed_orig_tokens(prev_text)
            if allowed is not None:
                assert next_id in allowed, (
                    f"False rejection at step {i}: prev={prev_text!r}, "
                    f"gt={tok.id_to_tok[next_id]!r}, allowed={[tok.id_to_tok[x] for x in allowed]}"
                )

    # Inside parameter value or after closing tag -> returns None (0 overhead)
    assert constr.get_allowed_orig_tokens("<tool_call>\n<function=clarify>\n<parameter=question>\nWhich") is None
    assert constr.get_allowed_orig_tokens("<tool_call>\n<function=clarify>\n</function>\n</tool_call>") is None
    assert constr.get_allowed_orig_tokens("Plain prose answer with no tool call.") is None


def test_parameter_merged_equals_token_allowed_and_invalid_blocked() -> None:
    pack = {
        "schema_version": "codi_tool_trie_v1",
        "tools": [
            {"name": "fetch_item", "parameters": ["id"]},
            {"name": "clarify", "parameters": ["question"]},
        ],
    }
    tok, _, constr = _make_constrainer([pack])

    # Before `=` on `<parameter` for `fetch_item`: `=id` and `=` allowed, `=q` and `=bad` blocked
    allowed = constr.get_allowed_orig_tokens("<tool_call>\n<function=fetch_item>\n<parameter")
    assert allowed is not None
    allowed_strs = {tok.id_to_tok[i] for i in allowed}
    assert "=id" in allowed_strs
    assert "=" in allowed_strs
    assert "=q" not in allowed_strs
    assert "=bad" not in allowed_strs

    # After `<parameter=id`, only `>` is allowed
    allowed_close = constr.get_allowed_orig_tokens("<tool_call>\n<function=fetch_item>\n<parameter=id")
    assert allowed_close == {tok.tok_to_id[">"]}


def test_multipack_union_and_pick_constrained_token() -> None:
    pack_a = {
        "schema_version": "codi_tool_trie_v1",
        "tools": [
            {"name": "fetch_item", "parameters": ["id"]},
            {"name": "clarify", "parameters": ["question"]},
        ],
    }
    pack_b = {
        "schema_version": "codi_tool_trie_v1",
        "tools": [
            {"name": "fetch_item", "parameters": ["path"]},
            {"name": "search_records", "parameters": ["query"]},
        ],
    }
    tok, act_to_orig, constr = _make_constrainer([pack_a, pack_b], drop_tokens={"=z"})

    # Union of tools and union of parameters for shared tool name
    assert constr.fn_params["fetch_item"] == {"id", "path"}
    assert set(constr.fn_params) == {"fetch_item", "clarify", "search_records"}

    allowed = constr.get_allowed_orig_tokens("<tool_call>\n<function")
    assert allowed is not None

    logits = np.full(len(act_to_orig), -10.0, dtype=np.float32)
    # Give highest logit to `=s` among allowed tokens, and even higher to disallowed `open`
    logits[constr.orig_to_act[tok.tok_to_id["open"]]] = 50.0
    logits[constr.orig_to_act[tok.tok_to_id["=s"]]] = 7.5
    logits[constr.orig_to_act[tok.tok_to_id["=f"]]] = 3.0

    picked = constr.pick_constrained_token(logits, allowed)
    assert picked == tok.tok_to_id["=s"]


def test_fallback_bare_function_without_tool_call_tag() -> None:
    pack = {
        "schema_version": "codi_tool_trie_v1",
        "tools": [{"name": "clarify", "parameters": ["question"]}],
    }
    tok, _, constr = _make_constrainer([pack])

    allowed = constr.get_allowed_orig_tokens("\n<function")
    assert allowed is not None
    assert tok.tok_to_id["=c"] in allowed

    allowed_after_eq = constr.get_allowed_orig_tokens("\n<function=c")
    assert allowed_after_eq is not None
    assert tok.tok_to_id["larify"] in allowed_after_eq
