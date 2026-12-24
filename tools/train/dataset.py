#!/usr/bin/env python3
"""Universal JSONL dataset loader, normalizer, and common-prefix detector.

Supports two input schemas transparently (and mixes of both in the same file):
  - Format A (prompt/completion):
      {"prompt": "...", "completion": "...", "kind": "tool|prose|other"}
      Also accepts legacy key "tipo" with values "herramienta|charla|derivar",
      and optional "think" (reasoning trace for CODI distillation).
  - Format B (OpenAI chat messages):
      {"messages": [{"role": "system|user|assistant", "content": "..."}]}
      Converted to ChatML (<|im_start|>role\\ncontent<|im_end|>\\n) or via
      tokenizer.apply_chat_template when requested.
"""
from __future__ import annotations

import json
import os
import re
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Iterable, Optional, Sequence

CHATML_IM_START = "<|im_start|>"
CHATML_IM_END = "<|im_end|>"
DEFAULT_BOUNDARY_MARKERS = (
    "<|im_start|>user\n",
    "<|im_end|>\n<|im_start|>user\n",
)

_KIND_MAP = {
    "tool": "tool",
    "tools": "tool",
    "function": "tool",
    "herramienta": "tool",
    "prose": "prose",
    "chat": "prose",
    "text": "prose",
    "charla": "prose",
    "knowledge": "knowledge",
    "skill": "knowledge",
    "domain": "knowledge",
    "qa": "knowledge",
    "other": "other",
    "delegate": "other",
    "derivar": "other",
}

_THINK_RE = re.compile(r"<think>\s*(.*?)\s*</think>\s*", re.DOTALL)


@dataclass
class CorpusExample:
    prompt: str
    completion: str
    kind: str = "other"  # "tool" | "prose" | "other"
    think: str = ""
    user_text: str = ""
    meta: dict[str, Any] = field(default_factory=dict)


@dataclass
class CorpusStats:
    source_files: list[str]
    total_examples: int
    train_examples: int
    val_examples: int
    kinds: dict[str, int]
    with_think: int
    common_prefix_chars: int
    common_prefix_tokens: Optional[int]
    common_prefix_preview: str
    avg_suffix_chars: float
    avg_completion_chars: float
    avg_suffix_tokens: Optional[float] = None
    avg_completion_tokens: Optional[float] = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def format_report(self) -> str:
        lines = [
            f"Corpus files       : {', '.join(self.source_files)}",
            f"Examples           : {self.total_examples} (train={self.train_examples}, val={self.val_examples})",
            f"Kinds              : tool={self.kinds.get('tool', 0)}, prose={self.kinds.get('prose', 0)}, other={self.kinds.get('other', 0)}",
            f"With <think> trace : {self.with_think}",
            f"Common prefix      : {self.common_prefix_chars} chars"
            + (f" ({self.common_prefix_tokens} tokens)" if self.common_prefix_tokens is not None else ""),
            f"Avg suffix len     : {self.avg_suffix_chars:.1f} chars"
            + (f" ({self.avg_suffix_tokens:.1f} tokens)" if self.avg_suffix_tokens is not None else ""),
            f"Avg completion len : {self.avg_completion_chars:.1f} chars"
            + (f" ({self.avg_completion_tokens:.1f} tokens)" if self.avg_completion_tokens is not None else ""),
        ]
        if self.common_prefix_preview:
            lines.append(f"Prefix preview     : {self.common_prefix_preview!r}")
        return "\n".join(lines)


def normalize_kind(raw: Optional[str], completion: str = "") -> str:
    """Normalize kind/tipo labels into 'tool', 'prose', or 'other'."""
    if raw:
        key = str(raw).strip().lower()
        if key in _KIND_MAP:
            return _KIND_MAP[key]
    if "<tool_call>" in completion or "<function=" in completion:
        return "tool"
    if completion.strip():
        return "prose"
    return "other"


DEFAULT_SHORT_SYSTEM = ""


def strip_tools_from_prompt(prompt: str, short_system: str = DEFAULT_SHORT_SYSTEM) -> str:
    """Elimina el bloque system gigante (con <tools>...</tools>) para hornear las herramientas
    directamente en los pesos del LoRA (bake-tools). Si short_system está vacío (default),
    no inyecta ningún system prompt por defecto."""
    sys_start = f"{CHATML_IM_START}system\n"
    if prompt.startswith(sys_start):
        end = prompt.find(CHATML_IM_END)
        if end >= 0:
            rest = prompt[end + len(CHATML_IM_END) :]
            if rest.startswith("\n"):
                rest = rest[1:]
            ss = short_system.strip()
            if ss:
                return f"{sys_start}{ss}{CHATML_IM_END}\n{rest}"
            return rest
    # Fallback si no tiene bloque system ChatML pero sí <tools>...</tools>
    i0 = prompt.find("<tools>")
    i1 = prompt.find("</tools>")
    if i0 >= 0 and i1 > i0:
        return prompt[:i0] + prompt[i1 + len("</tools>") :]
    return prompt


def extract_user_text(prompt: str) -> str:
    """Best-effort extraction of the last user turn from a ChatML prompt."""
    marker = f"{CHATML_IM_START}user\n"
    idx = prompt.rfind(marker)
    if idx < 0:
        return ""
    sub = prompt[idx + len(marker) :]
    end = sub.find(CHATML_IM_END)
    return (sub[:end] if end >= 0 else sub).strip()


def format_messages_chatml(
    messages: Sequence[dict[str, Any]],
    tokenizer: Any = None,
    use_chat_template: bool = False,
    add_empty_think: bool = False,
) -> tuple[str, str, str, str]:
    """Convert OpenAI-style chat messages into (prompt, completion, think, user_text).

    The last message with role == 'assistant' is treated as the completion; all
    preceding messages form the prompt.
    """
    if not messages:
        raise ValueError("messages list is empty")

    asst_idx = -1
    for i in range(len(messages) - 1, -1, -1):
        if messages[i].get("role") == "assistant":
            asst_idx = i
            break
    if asst_idx < 0:
        raise ValueError("messages must contain at least one 'assistant' turn")

    prompt_msgs = list(messages[:asst_idx])
    asst_msg = messages[asst_idx]

    user_text = ""
    for m in reversed(prompt_msgs):
        if m.get("role") == "user":
            user_text = str(m.get("content") or "").strip()
            break

    raw_comp = str(asst_msg.get("content") or "")
    think = str(asst_msg.get("reasoning_content") or asst_msg.get("think") or "").strip()
    if not think:
        m_th = _THINK_RE.match(raw_comp)
        if m_th:
            think = m_th.group(1).strip()
            raw_comp = raw_comp[m_th.end() :]

    if use_chat_template and tokenizer is not None and hasattr(tokenizer, "apply_chat_template"):
        prompt = tokenizer.apply_chat_template(
            prompt_msgs,
            tokenize=False,
            add_generation_prompt=True,
        )
        completion = raw_comp
        if not completion.endswith(CHATML_IM_END) and getattr(tokenizer, "eos_token", None):
            eos = tokenizer.eos_token
            if eos and not completion.endswith(eos):
                completion = completion + eos
        return prompt, completion, think, user_text

    parts: list[str] = []
    for m in prompt_msgs:
        role = str(m.get("role") or "user")
        content = str(m.get("content") or "")
        parts.append(f"{CHATML_IM_START}{role}\n{content}{CHATML_IM_END}\n")
    if add_empty_think:
        parts.append(f"{CHATML_IM_START}assistant\n<think>\n\n</think>\n\n")
    else:
        parts.append(f"{CHATML_IM_START}assistant\n")
    prompt = "".join(parts)
    completion = raw_comp if raw_comp.endswith(CHATML_IM_END) else f"{raw_comp}{CHATML_IM_END}"
    return prompt, completion, think, user_text


def parse_row(
    row: dict[str, Any],
    tokenizer: Any = None,
    use_chat_template: bool = False,
    bake_tools: bool = False,
    short_system: str = DEFAULT_SHORT_SYSTEM,
) -> CorpusExample:
    """Parse one JSON object in Format A or Format B into a CorpusExample."""
    if "messages" in row and isinstance(row["messages"], list):
        prompt, completion, think, user_text = format_messages_chatml(
            row["messages"],
            tokenizer=tokenizer,
            use_chat_template=use_chat_template,
        )
        if row.get("think"):
            think = str(row["think"]).strip()
    elif "prompt" in row and "completion" in row:
        prompt = str(row["prompt"])
        completion = str(row["completion"])
        think = str(row.get("think") or "").strip()
        user_text = str(row.get("user_text") or row.get("frase") or "").strip() or extract_user_text(prompt)
    else:
        raise ValueError(
            "Unsupported JSONL row format: expected ('prompt' and 'completion') or 'messages'"
        )

    if bake_tools:
        prompt = strip_tools_from_prompt(prompt, short_system=short_system)

    raw_kind = row.get("kind") or row.get("tipo")
    kind = normalize_kind(raw_kind, completion)
    return CorpusExample(
        prompt=prompt,
        completion=completion,
        kind=kind,
        think=think,
        user_text=user_text,
    )


def load_corpus_file(
    path: str | Path,
    tokenizer: Any = None,
    use_chat_template: bool = False,
    bake_tools: bool = False,
    short_system: str = DEFAULT_SHORT_SYSTEM,
) -> list[CorpusExample]:
    """Load and normalize all JSONL rows from a single file."""
    p = Path(path).expanduser()
    examples: list[CorpusExample] = []
    with p.open("r", encoding="utf-8") as fh:
        for lineno, line in enumerate(fh, start=1):
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"{p}:{lineno}: invalid JSON: {exc}") from exc
            examples.append(
                parse_row(
                    obj,
                    tokenizer=tokenizer,
                    use_chat_template=use_chat_template,
                    bake_tools=bake_tools,
                    short_system=short_system,
                )
            )
    return examples


def resolve_split_files(
    data_path: str | Path,
    prefer_codi: bool = False,
    train_file: Optional[str | Path] = None,
    val_file: Optional[str | Path] = None,
) -> tuple[Path, Optional[Path]]:
    """Resolve train and optional validation JSONL files from a path or directory."""
    if train_file is not None:
        tr = Path(train_file).expanduser()
        va = Path(val_file).expanduser() if val_file is not None else None
        return tr, va

    p = Path(data_path).expanduser()
    if p.is_file():
        return p, None
    if not p.is_dir():
        raise FileNotFoundError(f"Corpus path not found: {p}")

    train_candidates = (
        ["train_codi.jsonl", "entrenar_codi.jsonl", "train.jsonl", "entrenar.jsonl"]
        if prefer_codi
        else ["train.jsonl", "entrenar.jsonl", "train_codi.jsonl", "entrenar_codi.jsonl"]
    )
    val_candidates = (
        ["val_codi.jsonl", "validar_codi.jsonl", "val.jsonl", "validar.jsonl", "valid.jsonl"]
        if prefer_codi
        else ["val.jsonl", "validar.jsonl", "valid.jsonl", "val_codi.jsonl", "validar_codi.jsonl"]
    )

    tr_path: Optional[Path] = None
    for name in train_candidates:
        cand = p / name
        if cand.is_file():
            tr_path = cand
            break
    if tr_path is None:
        jsonl_files = sorted(p.glob("*.jsonl"))
        if not jsonl_files:
            raise FileNotFoundError(f"No .jsonl files found in {p}")
        tr_path = jsonl_files[0]

    va_path: Optional[Path] = None
    for name in val_candidates:
        cand = p / name
        if cand.is_file() and cand != tr_path:
            va_path = cand
            break

    return tr_path, va_path


def load_splits(
    data_path: str | Path,
    prefer_codi: bool = False,
    train_file: Optional[str | Path] = None,
    val_file: Optional[str | Path] = None,
    tokenizer: Any = None,
    use_chat_template: bool = False,
    val_ratio: float = 0.05,
    bake_tools: bool = False,
    short_system: str = DEFAULT_SHORT_SYSTEM,
) -> tuple[list[CorpusExample], list[CorpusExample], Path, Optional[Path]]:
    """Load train and validation splits. If no val file exists, carves a tail slice."""
    tr_path, va_path = resolve_split_files(
        data_path, prefer_codi=prefer_codi, train_file=train_file, val_file=val_file
    )
    train_ex = load_corpus_file(
        tr_path, tokenizer=tokenizer, use_chat_template=use_chat_template,
        bake_tools=bake_tools, short_system=short_system,
    )
    if va_path is not None and va_path.is_file():
        val_ex = load_corpus_file(
            va_path, tokenizer=tokenizer, use_chat_template=use_chat_template,
            bake_tools=bake_tools, short_system=short_system,
        )
    else:
        n_val = max(1, int(len(train_ex) * val_ratio)) if len(train_ex) > 1 else 0
        if n_val > 0:
            val_ex = train_ex[-n_val:]
            train_ex = train_ex[:-n_val]
        else:
            val_ex = list(train_ex)
    return train_ex, val_ex, tr_path, va_path


def detect_common_prefix(
    prompts: Sequence[str],
    boundary_markers: Sequence[str] = DEFAULT_BOUNDARY_MARKERS,
) -> str:
    """Detect the longest common prefix across all prompts, snapped to a clean turn boundary.

    If one of `boundary_markers` (e.g. `<|im_start|>user\\n`) appears inside the raw
    character-level LCP, the prefix is trimmed right after the last occurrence of that
    marker so the prefix never cuts into the user's message.
    """
    if not prompts:
        return ""
    if len(prompts) == 1:
        lcp = prompts[0]
    else:
        lcp = os.path.commonprefix(list(prompts))

    if not lcp:
        return ""

    best_end = -1
    for marker in boundary_markers:
        idx = lcp.rfind(marker)
        if idx >= 0:
            end = idx + len(marker)
            if end > best_end:
                best_end = end

    if best_end > 0:
        return lcp[:best_end]
    return lcp


def inspect_corpus(
    data_path: str | Path,
    tokenizer: Any = None,
    prefer_codi: bool = False,
    use_chat_template: bool = False,
    bake_tools: bool = False,
    short_system: str = DEFAULT_SHORT_SYSTEM,
) -> CorpusStats:
    """Analyze a corpus file or directory and compute prefix and length statistics."""
    tr_path, va_path = resolve_split_files(data_path, prefer_codi=prefer_codi)
    train_ex = load_corpus_file(
        tr_path, tokenizer=tokenizer, use_chat_template=use_chat_template,
        bake_tools=bake_tools, short_system=short_system,
    )
    val_ex = (
        load_corpus_file(
            va_path, tokenizer=tokenizer, use_chat_template=use_chat_template,
            bake_tools=bake_tools, short_system=short_system,
        )
        if va_path is not None and va_path.is_file()
        else []
    )
    all_ex = train_ex + val_ex
    source_files = [str(tr_path)] + ([str(va_path)] if va_path is not None else [])

    kinds = {"tool": 0, "prose": 0, "knowledge": 0, "other": 0}
    with_think = 0
    for ex in all_ex:
        kinds[ex.kind] = kinds.get(ex.kind, 0) + 1
        if ex.think:
            with_think += 1

    prefix = detect_common_prefix([ex.prompt for ex in all_ex])
    lp = len(prefix)
    suffix_lens = [len(ex.prompt) - lp for ex in all_ex]
    comp_lens = [len(ex.completion) for ex in all_ex]

    avg_suf_c = sum(suffix_lens) / max(1, len(all_ex))
    avg_cmp_c = sum(comp_lens) / max(1, len(all_ex))

    prefix_toks: Optional[int] = None
    avg_suf_t: Optional[float] = None
    avg_cmp_t: Optional[float] = None
    if tokenizer is not None:
        prefix_toks = len(tokenizer.encode(prefix, add_special_tokens=False)) if prefix else 0
        if all_ex:
            suf_t = [len(tokenizer.encode(ex.prompt[lp:], add_special_tokens=False)) for ex in all_ex]
            cmp_t = [len(tokenizer.encode(ex.completion, add_special_tokens=False)) for ex in all_ex]
            avg_suf_t = sum(suf_t) / len(all_ex)
            avg_cmp_t = sum(cmp_t) / len(all_ex)

    preview = prefix[:120] + ("..." if len(prefix) > 120 else "")
    return CorpusStats(
        source_files=source_files,
        total_examples=len(all_ex),
        train_examples=len(train_ex),
        val_examples=len(val_ex),
        kinds=kinds,
        with_think=with_think,
        common_prefix_chars=lp,
        common_prefix_tokens=prefix_toks,
        common_prefix_preview=preview,
        avg_suffix_chars=avg_suf_c,
        avg_completion_chars=avg_cmp_c,
        avg_suffix_tokens=avg_suf_t,
        avg_completion_tokens=avg_cmp_t,
    )
