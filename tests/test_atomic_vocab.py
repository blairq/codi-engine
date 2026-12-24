#!/usr/bin/env python3
"""Verification tests for Bloque 4B: atomic_vocab.py + prepare_base.py opt-in."""
from __future__ import annotations

import os
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
os.environ.setdefault("PYTHONWARNINGS", "ignore")

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import torch
import torch.nn as nn
import torch.nn.functional as F

from tools.train.atomic_vocab import (
    ATOMIC_JSON_TOKENS,
    ATOMIC_XML_TOKENS,
    add_atomic_tool_tokens,
    attach_low_layer_state_reader_lora,
    get_low_layer_state_reader_targets,
    measure_token_savings,
)
from tools.train.prepare_base import PrepareBaseConfig

QWEN_TOKENIZER_DIR = Path("/home/usuario/entrenamientos/tooltree-es/v5_codi_k4/base_merged")

DIVERSE_TOOL_NAMES: tuple[str, ...] = (
    "ask_clarification",
    "move_device",
    "get_status",
    "set_value",
    "find_item",
    "f_tool",
    "a_tool",
    "z_tool",
    "create_record",
    "delete_entry",
)


def _tp(msg: str) -> None:
    print(f"@@TP {msg}", flush=True)


class _MockTokenizer:
    """Minimal deterministic tokenizer for unit-testing FVT without external files."""

    def __init__(self) -> None:
        self._vocab: dict[str, int] = {f"tok_{i}": i for i in range(64)}
        self._id_to_tok: dict[int, str] = {i: f"tok_{i}" for i in range(64)}
        self._multi: dict[str, list[int]] = {
            "<tool_call>": [1],
            "<function=": [2, 3, 4],
            "<parameter=": [2, 5, 4],
            "</parameter>": [6, 5, 7],
            "</function>": [6, 3, 7],
            "</tool_call>": [8],
            '{"': [9],
            '":"': [10],
            '","': [11],
            '":[': [12],
            '"}]': [13, 14],
            '":true': [15, 16],
            '":false': [15, 17],
            "State: ": [18, 19, 20],
            "Estado: ": [21, 19, 20],
        }
        self._added: dict[str, int] = {}

    def __len__(self) -> int:
        return len(self._vocab)

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        if text in self._added:
            return [self._added[text]]
        if text in self._multi:
            return list(self._multi[text])
        return [0]

    def decode(self, ids: list[int]) -> str:
        return "".join(self._id_to_tok.get(i, "") for i in ids)

    def add_tokens(self, tokens: list[Any]) -> int:
        added = 0
        for tok in tokens:
            s = str(tok)
            if s not in self._added:
                nid = len(self._vocab)
                self._vocab[s] = nid
                self._id_to_tok[nid] = s
                self._added[s] = nid
                added += 1
        return added


class _MockConfig(dict):
    """Dict-like config with attribute access matching HF PretrainedConfig."""

    def __getattr__(self, key: str) -> Any:
        try:
            return self[key]
        except KeyError as exc:
            raise AttributeError(key) from exc

    def __setattr__(self, key: str, value: Any) -> None:
        self[key] = value


class _MockUntiedLM(nn.Module):
    """Minimal mock CausalLM with nn.Embedding + untied nn.Linear lm_head."""

    def __init__(self, vocab_size: int = 64, hidden_size: int = 32, num_layers: int = 6) -> None:
        super().__init__()
        self.config = _MockConfig(
            vocab_size=vocab_size,
            hidden_size=hidden_size,
            num_hidden_layers=num_layers,
            model_type="mock_lm",
            tie_word_embeddings=False,
        )
        self.model = nn.Module()
        self.model.embed_tokens = nn.Embedding(vocab_size, hidden_size)
        layers = nn.ModuleList()
        for _ in range(num_layers):
            layer = nn.Module()
            layer.self_attn = nn.Module()
            layer.self_attn.q_proj = nn.Linear(hidden_size, hidden_size, bias=False)
            layer.self_attn.o_proj = nn.Linear(hidden_size, hidden_size, bias=False)
            layer.mlp = nn.Module()
            layer.mlp.gate_proj = nn.Linear(hidden_size, hidden_size, bias=False)
            layer.mlp.down_proj = nn.Linear(hidden_size, hidden_size, bias=False)
            layers.append(layer)
        self.model.layers = layers
        self.lm_head = nn.Linear(hidden_size, vocab_size, bias=False)

        with torch.no_grad():
            g = torch.Generator().manual_seed(42)
            # Initialize rows with distinct controlled norms (~2.5 for embed, ~1.8 for lm_head)
            w_in = torch.randn(vocab_size, hidden_size, generator=g)
            w_in = F.normalize(w_in, dim=-1) * 2.5
            self.model.embed_tokens.weight.copy_(w_in)

            w_out = torch.randn(vocab_size, hidden_size, generator=g)
            w_out = F.normalize(w_out, dim=-1) * 1.8
            self.lm_head.weight.copy_(w_out)

    def get_input_embeddings(self) -> nn.Embedding:
        return self.model.embed_tokens

    def get_output_embeddings(self) -> nn.Linear:
        return self.lm_head

    def resize_token_embeddings(
        self, new_num_tokens: int, pad_to_multiple_of: int | None = None
    ) -> nn.Embedding:
        target = int(new_num_tokens)
        if pad_to_multiple_of and pad_to_multiple_of > 0:
            rem = target % pad_to_multiple_of
            if rem != 0:
                target += pad_to_multiple_of - rem

        old_in = self.model.embed_tokens
        old_n, dim = old_in.weight.shape
        new_in = nn.Embedding(target, dim, dtype=old_in.weight.dtype, device=old_in.weight.device)
        with torch.no_grad():
            new_in.weight.zero_()
            copy_n = min(old_n, target)
            new_in.weight[:copy_n].copy_(old_in.weight[:copy_n])
        self.model.embed_tokens = new_in

        old_out = self.lm_head
        new_out = nn.Linear(dim, target, bias=False, dtype=old_out.weight.dtype, device=old_out.weight.device)
        with torch.no_grad():
            new_out.weight.zero_()
            new_out.weight[:copy_n].copy_(old_out.weight[:copy_n])
        self.lm_head = new_out
        self.config.vocab_size = target
        return self.model.embed_tokens

    def forward(self, input_ids: torch.Tensor, **kwargs: Any) -> SimpleNamespace:
        x = self.model.embed_tokens(input_ids)
        for layer in self.model.layers:
            x = x + layer.self_attn.o_proj(layer.self_attn.q_proj(x))
            x = x + layer.mlp.down_proj(layer.mlp.gate_proj(x))
        logits = self.lm_head(x)
        return SimpleNamespace(logits=logits)

    def prepare_inputs_for_generation(self, input_ids: torch.Tensor, **kwargs: Any) -> dict[str, Any]:
        return {"input_ids": input_ids}


def test_real_qwen_tokenizer() -> dict[str, Any]:
    if not QWEN_TOKENIZER_DIR.is_dir():
        print(f"[SKIP] Real Qwen3.5 tokenizer not found at {QWEN_TOKENIZER_DIR}", flush=True)
        return {"skipped": True}

    from transformers import AutoTokenizer

    tok_before = AutoTokenizer.from_pretrained(str(QWEN_TOKENIZER_DIR))
    tok_after = AutoTokenizer.from_pretrained(str(QWEN_TOKENIZER_DIR))

    # Capture baseline per-digit tokenization BEFORE adding atomic tokens.
    digit_probes = [str(d) for d in range(10)] + ["-0.5", "16", "2048", "3.14159"]
    digits_before = {p: tok_before.encode(p, add_special_tokens=False) for p in digit_probes}

    audit = add_atomic_tool_tokens(tok_after, model=None, include_json=True)
    assert len(audit["added_tokens"]) > 0, f"Expected newly added tokens, got {audit}"
    assert audit["new_vocab_size"] == audit["old_vocab_size"] + len(audit["added_tokens"])
    assert audit["fvt_initialized"] is False

    # Idempotency check
    audit2 = add_atomic_tool_tokens(tok_after, model=None, include_json=True)
    assert audit2["added_tokens"] == [], f"Second call should add 0 tokens, got {audit2}"
    assert audit2["new_vocab_size"] == audit["new_vocab_size"]

    # XML tool-call samples covering all 10 diverse tool names in standard multiline XML format
    xml_samples = [
        (
            f"<tool_call>\n<function={name}>\n"
            f"<parameter=target>node_1</parameter>\n"
            f"<parameter=mode>fast</parameter>\n"
            f"<parameter=priority>2</parameter>\n"
            f"</function>\n</tool_call>"
        )
        for name in DIVERSE_TOOL_NAMES
    ]
    json_samples = [
        'State: {"active":true,"locked":false,"items":[{"id":"a","ok":true},{"id":"b","ok":false}]}',
        'Estado: {"ready":true,"busy":false,"nodes":[{"name":"n1","on":true},{"name":"n2","on":false}]}',
        'State: {"online":true,"muted":false,"slots":[{"k":"x","v":true},{"k":"y","v":false}]}',
    ]

    savings = measure_token_savings(tok_before, tok_after, xml_samples, json_samples=json_samples)
    print(
        f"[Qwen3.5] added={len(audit['added_tokens'])} ({audit['added_tokens']}) "
        f"xml={int(savings['xml_tokens_before'])}->{int(savings['xml_tokens_after'])} "
        f"({savings['xml_reduction_pct']:.2f}%) "
        f"json={int(savings['json_tokens_before'])}->{int(savings['json_tokens_after'])} "
        f"({savings['json_reduction_pct']:.2f}%) "
        f"bpe_sym={savings['bpe_symmetry_pct']:.1f}%",
        flush=True,
    )

    assert savings["xml_reduction_pct"] >= 30.0, (
        f"Expected XML token reduction >= 30%, got {savings['xml_reduction_pct']:.2f}%"
    )
    assert savings["json_reduction_pct"] >= 15.0, (
        f"Expected JSON state token reduction >= 15%, got {savings['json_reduction_pct']:.2f}%"
    )
    assert savings["bpe_symmetry_pct"] == 100.0, f"BPE symmetry failed: {savings}"
    assert int(savings["bpe_symmetry_checked"]) == len(DIVERSE_TOOL_NAMES)

    # Explicit 100% BPE symmetry assertion across all 10 diverse tool names
    fn_prefix_ids = tok_after.encode("<function=", add_special_tokens=False)
    assert len(fn_prefix_ids) == 1, f"<function= must be 1 token, got {fn_prefix_ids}"
    fn_id = fn_prefix_ids[0]
    for name in DIVERSE_TOOL_NAMES:
        span = f"<function={name}>"
        ids = tok_after.encode(span, add_special_tokens=False)
        assert ids[0] == fn_id, f"First token mismatch for {span}: {ids}"
        rest_decoded = tok_after.decode(ids[1:])
        assert rest_decoded == f"{name}>", (
            f"BPE merge leak for {span}: ids={ids}, rest_decoded={rest_decoded!r}"
        )

    # Verify per-digit tokenization is 100% untouched
    for p in digit_probes:
        after_ids = tok_after.encode(p, add_special_tokens=False)
        assert after_ids == digits_before[p], (
            f"Digit tokenization changed for {p!r}: {digits_before[p]} -> {after_ids}"
        )
    # Specifically verify 16 is still 2 single-digit tokens in Qwen3.5
    assert len(tok_after.encode("16", add_special_tokens=False)) == 2, (
        "Expected '16' to remain per-digit (2 tokens)"
    )

    return {"skipped": False, "audit": audit, "savings": savings}


def test_fvt_initialization() -> None:
    tok = _MockTokenizer()
    model = _MockUntiedLM(vocab_size=64, hidden_size=32, num_layers=6)

    # Record original sub-token embeddings before mutation
    in_w_orig = model.get_input_embeddings().weight.detach().clone().float()
    out_w_orig = model.get_output_embeddings().weight.detach().clone().float()
    target_in_norm = torch.linalg.vector_norm(in_w_orig, dim=-1).mean().item()
    target_out_norm = torch.linalg.vector_norm(out_w_orig, dim=-1).mean().item()

    orig_subs = {
        t: tok.encode(t, add_special_tokens=False)
        for t in ATOMIC_XML_TOKENS + ATOMIC_JSON_TOKENS
    }

    audit = add_atomic_tool_tokens(tok, model, include_json=True, pad_to_multiple_of=64)
    assert audit["fvt_initialized"] is True
    assert len(audit["added_tokens"]) == 9  # 4 XML + 5 JSON multi-token entries in _MockTokenizer
    assert model.get_input_embeddings().weight.shape[0] == 128  # padded to multiple of 64
    assert model.get_output_embeddings().weight.shape[0] == 128

    in_w_new = model.get_input_embeddings().weight.detach().float()
    out_w_new = model.get_output_embeddings().weight.detach().float()

    assert torch.isfinite(in_w_new).all(), "Non-finite values in embed_tokens"
    assert torch.isfinite(out_w_new).all(), "Non-finite values in lm_head"

    for t in audit["added_tokens"]:
        nid = audit["token_id_map"][t]
        subs = orig_subs[t]

        # Check embed_tokens FVT norm & cosine similarity
        vec_in = in_w_new[nid]
        norm_in = torch.linalg.vector_norm(vec_in).item()
        rel_err_in = abs(norm_in - target_in_norm) / target_in_norm
        assert rel_err_in < 0.01, f"embed_tokens norm mismatch for {t}: {norm_in} vs {target_in_norm}"
        mean_sub_in = in_w_orig[subs].mean(dim=0)
        cos_in = F.cosine_similarity(vec_in.unsqueeze(0), mean_sub_in.unsqueeze(0)).item()
        assert cos_in > 0.99, f"embed_tokens cosine similarity too low for {t}: {cos_in}"

        # Check untied lm_head FVT norm & cosine similarity
        vec_out = out_w_new[nid]
        norm_out = torch.linalg.vector_norm(vec_out).item()
        rel_err_out = abs(norm_out - target_out_norm) / target_out_norm
        assert rel_err_out < 0.01, f"lm_head norm mismatch for {t}: {norm_out} vs {target_out_norm}"
        mean_sub_out = out_w_orig[subs].mean(dim=0)
        cos_out = F.cosine_similarity(vec_out.unsqueeze(0), mean_sub_out.unsqueeze(0)).item()
        assert cos_out > 0.99, f"lm_head cosine similarity too low for {t}: {cos_out}"

    print(
        f"[FVT] Verified {len(audit['added_tokens'])} added tokens on untied mock LM "
        f"(norm_err < 1%, cos > 0.99, padded_V=128)",
        flush=True,
    )


def test_low_layer_state_reader_lora() -> None:
    targets = get_low_layer_state_reader_targets(num_layers=6, layer_end=3)
    assert any("layers.0." in t for t in targets)
    assert any("layers.3." in t for t in targets)
    assert not any("layers.4." in t for t in targets)
    assert not any("layers.5." in t for t in targets)

    tok = _MockTokenizer()
    model = _MockUntiedLM(vocab_size=64, hidden_size=32, num_layers=6)
    audit = add_atomic_tool_tokens(tok, model, include_json=True, pad_to_multiple_of=64)
    new_ids = [audit["token_id_map"][t] for t in audit["added_tokens"]]

    peft_model = attach_low_layer_state_reader_lora(
        model,
        layer_end=3,
        r=4,
        alpha=8,
        train_new_token_ids=new_ids,
    )

    # Verify LoRA only touches layers 0..3 and leaves layers 4..5 frozen
    trainable_names = [n for n, p in peft_model.named_parameters() if p.requires_grad]
    assert any("layers.0." in n and "lora_" in n for n in trainable_names)
    assert any("layers.3." in n and "lora_" in n for n in trainable_names)
    assert not any("layers.4." in n for n in trainable_names)
    assert not any("layers.5." in n for n in trainable_names)

    # Forward + backward pass to verify gradient masking on embed_tokens and lm_head
    sample_ids = torch.tensor([[1, 2, new_ids[0], new_ids[1], 5]], dtype=torch.long)
    out = peft_model(input_ids=sample_ids)
    loss = out.logits.square().mean()
    loss.backward()

    in_grad = peft_model.get_input_embeddings().weight.grad
    out_grad = peft_model.get_output_embeddings().weight.grad
    assert in_grad is not None and out_grad is not None

    new_id_set = set(new_ids)
    old_rows = [i for i in range(in_grad.shape[0]) if i not in new_id_set]
    assert in_grad[old_rows].abs().max().item() == 0.0, "Existing embed_tokens rows must have 0 grad"
    assert out_grad[old_rows].abs().max().item() == 0.0, "Existing lm_head rows must have 0 grad"
    assert in_grad[new_ids[:2]].abs().sum().item() > 0.0, "New embed_tokens rows must receive grad"
    assert out_grad[new_ids].abs().sum().item() > 0.0, "New lm_head rows must receive grad"

    # Remove hooks and merge cleanly
    for h in getattr(peft_model, "_atomic_vocab_grad_hooks", []):
        h.remove()
    merged = peft_model.merge_and_unload()
    assert merged is not None
    print("[L0..L3] Verified low-layer LoRA, exact gradient masking, and clean merge_and_unload()", flush=True)


def test_prepare_base_config_backward_compat() -> None:
    cfg = PrepareBaseConfig()
    assert cfg.atomic_tool_tokens is False, "atomic_tool_tokens must default to False"
    assert cfg.atomic_json_tokens is True, "atomic_json_tokens must default to True"
    print("[PrepareBaseConfig] Verified backward-compatible defaults", flush=True)


def main() -> int:
    tests = [
        ("qwen35_tokenizer_savings_and_bpe_symmetry", test_real_qwen_tokenizer),
        ("fvt_embedding_and_lm_head_init", test_fvt_initialization),
        ("low_layer_state_reader_lora_and_grad_mask", test_low_layer_state_reader_lora),
        ("prepare_base_config_defaults", test_prepare_base_config_backward_compat),
    ]
    total = len(tests)
    _tp("pasos=test_atomic_vocab")
    _tp(f'fase=test_atomic_vocab tope=120 detalle="Running {total} atomic vocab verification tests"')
    _tp(f'hecho=0 total={total} unidad=casos detalle="Starting"')

    for idx, (name, fn) in enumerate(tests, start=1):
        fn()
        _tp(f'hecho={idx} total={total} unidad=casos detalle="PASS {name}"')

    _tp(f'resultado="ok {total}/{total} atomic vocab tests passed"')
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
