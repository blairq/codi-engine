"""Generic, domain-agnostic training and .bacodi export suite for codi-engine."""
from __future__ import annotations

from .dataset import (
    CorpusExample,
    CorpusStats,
    detect_common_prefix,
    format_messages_chatml,
    inspect_corpus,
    load_corpus_file,
    load_splits,
    normalize_kind,
)

__all__ = [
    "CorpusExample",
    "CorpusStats",
    "detect_common_prefix",
    "format_messages_chatml",
    "inspect_corpus",
    "load_corpus_file",
    "load_splits",
    "normalize_kind",
]
