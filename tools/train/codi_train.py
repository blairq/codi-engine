#!/usr/bin/env python3
"""Unified CLI orchestrator for codi-engine training, .bacodi export & Tool Tree packs.

Subcommands:
  hardware      Detect GPUs/CPU/RAM/compiled backends and recommended model/profile.
  import-csv    Convert a Tool Tree CSV into specs/tools_schema.json + specs/tree_spec.json.
  export-csv    Export specs/tools_schema.json + specs/tree_spec.json to CSV.
  design-tree   Generate an N-level Tool Tree from a natural-language prompt (Teacher or offline).
  inspect       Analyze a JSONL corpus file or directory (counts, kinds, common prefix).
  split-tree    Partition train/eval JSONL corpora by tree_spec.json (0 data leakage).
  cdnv          Audit branch/tool latent collisions via directional CDNV before training.
  cdnv-fix      Suggest and optionally apply fixes (merge / group_parent / rewrite_descriptions) for CDNV collisions.
  mini-encoder  Distill a compact Model-Coupled Mini-Encoder from a .bacodi base model and target latents.
  train         Train a LoRA adapter (standard SFT or real CODI with --codi-steps K).
  export        Export one or more .bacodi profiles (default: w4_lm8_g32,e8_mlp_w3_gdn).
  mtp           Train an experimental recursive MTP prose head (opt-in).
  prepare-base  Prepare & export a clean frozen base .bacodi ready for hot-plug .toolpacks.
  tree-status   Inspect per-branch SHA-256 sync status (up_to_date / modified / untrained).
  train-tree    Incrementally train only modified/untrained .toolpacks + calibrate routers.
  toolpack      Train & export a modular .toolpack (CODITP01) LoRA branch + Trie + router.
  router        Calibrate the joint Tool Tree router across installed .toolpacks (~10s).
  diagnose-eval Analyze eval_report.json (+ CDNV/split) and recommend concrete per-branch improvements.
  manifest      Generate/merge codi-manifest.json + HF Model Card README.md for a single HF repo.
  publish-hf    Generate/update manifest + Model Card and publish/tag to Hugging Face Hub.
  all           Run inspect -> train -> export (and -> mtp only with --with-mtp).

All subcommands accept `--config path/to/config.json`; explicit CLI flags always
override values from the JSON config file.
"""
from __future__ import annotations

import argparse
import concurrent.futures
import json
import queue
import time
import shutil
import subprocess
import sys
import threading
from pathlib import Path
from typing import Any, Optional, Sequence

ROOT = Path(__file__).resolve().parents[2]
for _p in (str(ROOT), str(ROOT / "python")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from codi_runtime.hub import (
    MANIFEST_FILENAME,
    CodiHubClient,
    build_codi_manifest,
    build_hf_model_card,
)
from tools.train.corpus_tools import (
    format_cdnv_report,
    run_cdnv_diagnostic,
    split_corpus_for_tree,
)
from tools.train.dataset import inspect_corpus
from tools.train.exporter_bacodi import ExportConfig, export_bacodi_profiles
from tools.train.prepare_base import PrepareBaseConfig, prepare_base_model
from tools.train.train_toolpack import (
    TOOLPACK_PROFILES,
    RouterTrainConfig,
    ToolpackTrainConfig,
    train_router,
    train_toolpack,
)
from tools.train.trainer_codi import TrainConfig, train_lora
from tools.train.trainer_mtp import MtpConfig, train_mtp_head
from tools.train.assist_tools import (
    apply_cdnv_fix,
    design_tree_from_prompt,
    diagnose_eval_report,
    suggest_cdnv_fix,
)
from tools.train.spec_tools import (
    detect_hardware,
    export_specs_to_csv,
    parse_csv_to_specs,
    resolve_next_version,
)
from tools.train.tree_sync import (
    compute_branch_fingerprint,
    compute_tree_depth,
    format_tree_sync_table,
    inspect_tree_sync,
    save_branch_fingerprint,
)


def load_json_config(path: Optional[str]) -> dict[str, Any]:
    if not path:
        return {}
    p = Path(path).expanduser()
    if not p.is_file():
        raise SystemExit(f"Config file not found: {p}")
    return json.loads(p.read_text(encoding="utf-8"))


def merge_config_and_cli(
    cfg_dict: dict[str, Any],
    section: Optional[str],
    cli_overrides: dict[str, Any],
    defaults: dict[str, Any],
) -> dict[str, Any]:
    """Merge defaults <- top-level JSON <- section JSON <- explicit CLI flags."""
    merged = dict(defaults)
    for k, v in cfg_dict.items():
        if k in merged and not isinstance(v, dict) and v is not None:
            merged[k] = v
    if section and isinstance(cfg_dict.get(section), dict):
        for k, v in cfg_dict[section].items():
            if k in merged and v is not None:
                merged[k] = v
    for k, v in cli_overrides.items():
        if v is not None:
            merged[k] = v
    return merged


def _parse_profiles(val: Any) -> list[str]:
    if isinstance(val, list):
        return [str(x).strip() for x in val if str(x).strip()]
    return [x.strip() for x in str(val).split(",") if x.strip()]


def _add_common_args(p: argparse.ArgumentParser) -> None:
    p.add_argument("--config", default=None, help="Path to JSON config file (CLI flags override JSON).")
    p.add_argument("--data", dest="data_path", default=None, help="Corpus directory or JSONL file.")
    p.add_argument("--base", dest="base_model", default=None, help="Base HF model ID or local path.")
    p.add_argument("--output", dest="output_dir", default=None, help="Output directory for adapter/artifacts.")
    p.add_argument("--language", default=None, help="Language code metadata (e.g. es, en, pt).")
    p.add_argument(
        "--bake-tools", "--sin-tools-prompt", dest="bake_tools",
        action=argparse.BooleanOptionalAction, default=None,
        help="Strip <tools> definitions from system prompt so tools are baked into LoRA weights (~35 tok prefix instead of 11.7k).",
    )


def _add_train_args(p: argparse.ArgumentParser) -> None:
    p.add_argument("--codi-steps", type=int, default=None, help="Real CODI latent BPTT steps K (0 = standard SFT).")
    p.add_argument("--codi-distill-weight", type=float, default=None, help="Smooth-L1 distillation weight.")
    p.add_argument("--codi-teacher-weight", type=float, default=None, help="Teacher SFT loss weight.")
    p.add_argument("--function-weight", type=float, default=None, help="Weight multiplier for tool/function tokens.")
    p.add_argument("--per-example-norm", dest="per_example_norm", action=argparse.BooleanOptionalAction, default=None,
                   help="Normalize token weights per example so every example has weight 1.")
    p.add_argument("--epochs", type=float, default=None, help="Number of training epochs.")
    p.add_argument("--lr", type=float, default=None, help="Peak learning rate (warmup + cosine).")
    p.add_argument("--lora-r", type=int, default=None, help="LoRA rank r.")
    p.add_argument("--lora-alpha", type=int, default=None, help="LoRA alpha (default: lora_r).")
    p.add_argument("--lora-dropout", type=float, default=None, help="LoRA dropout.")
    p.add_argument("--grad-clip", type=float, default=None, help="Max L2 gradient norm (0 = disabled).")
    p.add_argument("--batch-size", type=int, default=None, help="Global effective batch size.")
    p.add_argument("--micro-batch", type=int, default=None, help="Micro-batch size per GPU.")
    p.add_argument("--eval-every", type=int, default=None, help="Evaluate validation split every N steps.")
    p.add_argument("--seed", type=int, default=None, help="Random seed.")
    p.add_argument("--max-steps", type=int, default=None, help="Stop after N steps (0 = full epochs).")
    p.add_argument("--initial-adapter", default=None, help="Initial LoRA adapter directory to continue from.")
    p.add_argument("--resume", action=argparse.BooleanOptionalAction, default=None, help="Resume from saved state.")
    p.add_argument("--keep-checkpoints", action=argparse.BooleanOptionalAction, default=None,
                   help="Keep all intermediate checkpoints.")
    p.add_argument("--save-every-min", type=float, default=None, help="Resumable state save interval in minutes.")
    p.add_argument("--fsdp", action=argparse.BooleanOptionalAction, default=None, help="Enable multi-GPU FSDP2 supervisor.")
    p.add_argument("--weights-mode", choices=["auto", "full", "sharded"], default=None,
                   help="FSDP weight mode: auto, full, or sharded.")
    p.add_argument("--four-bit", action=argparse.BooleanOptionalAction, default=None, help="Load base model in 4-bit NF4.")
    p.add_argument("--grad-checkpoint", action=argparse.BooleanOptionalAction, default=None,
                   help="Enable layer-by-layer gradient checkpointing.")
    p.add_argument("--fused-ce", action=argparse.BooleanOptionalAction, default=None,
                   help="Enable chunked fused cross-entropy.")
    p.add_argument("--offload-ram", "--a-ram", dest="offload_ram", action=argparse.BooleanOptionalAction, default=None,
                   help="Offload prefix layer inputs to pinned CPU RAM during backward.")
    p.add_argument("--use-chat-template", action=argparse.BooleanOptionalAction, default=None,
                   help="Use tokenizer.apply_chat_template for OpenAI messages format.")


def _add_export_args(p: argparse.ArgumentParser) -> None:
    p.add_argument("--adapter", dest="adapter_dir", default=None, help="LoRA adapter directory to merge and export.")
    p.add_argument("--profiles", default=None, help="Comma-separated .bacodi profiles (default: w4_lm8_g32,e8_mlp_w3_gdn).")
    p.add_argument("--model-prefix", default=None, help="Filename prefix for exported .bacodi files.")
    p.add_argument("--vocab-max", type=int, default=None, help="Max pruned active vocabulary size (default: 32768).")
    p.add_argument("--n-calib", type=int, default=None, help="Number of calibration cases for rotated Hessians.")
    p.add_argument("--codi-k", type=int, default=None, help="Override codi_k written to .bacodi (auto from codi.json).")
    p.add_argument("--verify-live", action=argparse.BooleanOptionalAction, default=None,
                   help="Run live CUDA verification if build/libcodi.so exists.")
    p.add_argument("--n-verify-cases", type=int, default=None, help="Number of live verification cases.")
    p.add_argument("--device", default=None, help="CUDA device (e.g. cuda:0).")


def _add_mtp_args(p: argparse.ArgumentParser) -> None:
    p.add_argument("--mtp-out", dest="mtp_output", default=None, help="Output path for .bacodi.mtp binary.")
    p.add_argument("--mtp-epochs", type=int, default=None, help="Epochs for experimental MTP prose head.")
    p.add_argument("--mtp-batch-size", type=int, default=None, help="Batch size for MTP training.")
    p.add_argument("--mtp-lr", type=float, default=None, help="Learning rate for MTP training.")
    p.add_argument("--mtp-max-train", type=int, default=None, help="Max prose examples for MTP (0 = all).")
    p.add_argument("--mtp-system-prompt", default=None, help="Generic system prompt used for prose extraction.")


def _add_hub_manifest_args(p: argparse.ArgumentParser) -> None:
    p.add_argument("--config", default=None, help="Path to JSON config file.")
    p.add_argument(
        "--bacodi",
        dest="bacodi_paths",
        action="append",
        default=None,
        help="Path to .bacodi file or directory (repeatable or comma-separated).",
    )
    p.add_argument(
        "--toolpacks",
        dest="toolpacks_paths",
        action="append",
        default=None,
        help="Directory or .toolpack file(s) (repeatable or comma-separated).",
    )
    p.add_argument(
        "--routers",
        dest="routers_paths",
        action="append",
        default=None,
        help="Optional directory or .codirouter file(s) (repeatable or comma-separated).",
    )
    p.add_argument(
        "--output-dir",
        "--output",
        dest="output_dir",
        default=None,
        help="Target directory where codi-manifest.json and README.md are written.",
    )
    p.add_argument("--version", dest="release_version", default=None, help="Release version tag (default: v1.0.0).")
    p.add_argument("--revision", default=None, help="Git revision recorded in manifest (default: main for manifest, --version for publish-hf).")
    p.add_argument("--repo-id", dest="repo_id", default=None, help="Hugging Face repo ID (e.g. org/my-codi-model).")
    p.add_argument("--base", "--base-model", dest="base_model", default=None, help="Upstream base model ID (default: Qwen/Qwen3.5-4B).")
    p.add_argument("--language", default=None, help="Language code(s) for manifest & Model Card (default: en).")
    p.add_argument("--license", dest="license_id", default=None, help="SPDX license identifier for HF Model Card (default: apache-2.0).")
    p.add_argument("--description", default=None, help="Short human-readable description for HF Model Card.")
    p.add_argument("--notes", default=None, help="Release notes stored in codi-manifest.json.")
    p.add_argument("--base-profile", dest="base_profile", default=None, help="Default base profile for this release (auto if omitted).")
    p.add_argument(
        "--existing-manifest",
        dest="existing_manifest",
        default=None,
        help="Existing codi-manifest.json to merge with (defaults to <output-dir>/codi-manifest.json if present).",
    )
    p.add_argument(
        "--stage-files",
        action="store_true",
        help="Copy artifacts outside --output-dir into <output-dir>/{base,toolpacks,routers} before generating manifest.",
    )
    p.add_argument("--skip-readme", action="store_true", help="Do not generate/overwrite README.md Model Card.")


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        prog="codi_train.py",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        description=(
            "Generic, domain-agnostic training and .bacodi export suite for codi-engine.\n"
            "Supports Format A ({prompt, completion, kind}) and Format B ({messages: [...]}) JSONL corpora."
        ),
    )
    ap.add_argument("--config", dest="root_config", default=None, help="Path to JSON config file (may also be passed after subcommand).")
    sub = ap.add_subparsers(dest="command", required=True)

    # hardware
    p_hw = sub.add_parser("hardware", help="Detect GPUs, CPU, RAM, disk, compiled backends, and recommended model/profile.")
    p_hw.add_argument("--workdir", default=".", help="Directory used to check free disk space.")
    p_hw.add_argument("--json", dest="as_json", action="store_true", help="Emit JSON output.")

    # import-csv
    p_ic = sub.add_parser("import-csv", help="Convert a Tool Tree CSV into tools_schema.json and tree_spec.json.")
    p_ic.add_argument("--csv", required=True, help="Path to input CSV file.")
    p_ic.add_argument("--output-dir", "--output", dest="output_dir", default="specs", help="Output directory for tools_schema.json and tree_spec.json.")
    p_ic.add_argument("--json", dest="as_json", action="store_true", help="Emit summary JSON.")

    # export-csv
    p_ec = sub.add_parser("export-csv", help="Export tools_schema.json + tree_spec.json to a CSV file.")
    p_ec.add_argument("--tools-schema", dest="tools_schema_json", default="specs/tools_schema.json", help="Path to tools_schema.json.")
    p_ec.add_argument("--tree-spec", dest="tree_spec_json", default="specs/tree_spec.json", help="Path to tree_spec.json.")
    p_ec.add_argument("--output", dest="output_csv", default="", help="Output CSV file path (prints to stdout if omitted).")

    # design-tree
    p_dt = sub.add_parser("design-tree", help="Design an N-level Tool Tree from a natural-language prompt (Teacher LLM or offline).")
    p_dt.add_argument("--prompt", required=True, help="Natural-language domain/tools description.")
    p_dt.add_argument("--output-dir", "--output", dest="output_dir", default="specs", help="Output directory for tools_schema.json and tree_spec.json.")
    p_dt.add_argument("--language", default="es", help="Language for descriptions (es | en).")
    p_dt.add_argument("--api-base", default="", help="Optional Teacher OpenAI-compatible API base URL.")
    p_dt.add_argument("--model", default="", help="Optional Teacher model ID.")
    p_dt.add_argument("--api-key", default="", help="Optional Teacher API key.")
    p_dt.add_argument("--json", dest="as_json", action="store_true", help="Emit full JSON result.")

    # cdnv-fix
    p_cf = sub.add_parser("cdnv-fix", help="Suggest (and optionally apply) fixes for colliding CDNV branch pairs.")
    p_cf.add_argument("--cdnv-report", dest="cdnv_report", default="cdnv_report.json", help="Path to cdnv_report.json.")
    p_cf.add_argument("--tree-spec", dest="tree_spec_json", default="specs/tree_spec.json", help="Path to tree_spec.json.")
    p_cf.add_argument("--tools-schema", dest="tools_schema_json", default="specs/tools_schema.json", help="Path to tools_schema.json.")
    p_cf.add_argument("--branch-a", default="", help="Branch A (auto-picks worst pair from cdnv_report.json if omitted).")
    p_cf.add_argument("--branch-b", default="", help="Branch B (auto-picks worst pair from cdnv_report.json if omitted).")
    p_cf.add_argument("--cdnv", type=float, default=None, help="Override CDNV score for the pair.")
    p_cf.add_argument("--force-action", choices=["", "merge", "group_parent", "rewrite_descriptions"], default="", help="Force a specific fix strategy.")
    p_cf.add_argument("--apply", action="store_true", help="Apply the suggested fix directly to tree_spec.json and tools_schema.json.")
    p_cf.add_argument("--api-base", default="", help="Optional Teacher OpenAI-compatible API base URL.")
    p_cf.add_argument("--model", default="", help="Optional Teacher model ID.")
    p_cf.add_argument("--api-key", default="", help="Optional Teacher API key.")
    p_cf.add_argument("--json", dest="as_json", action="store_true", help="Emit JSON output.")

    # diagnose-eval
    p_de = sub.add_parser("diagnose-eval", help="Analyze eval_report.json (+ CDNV/split) and recommend concrete CODI parameter tweaks.")
    p_de.add_argument("--eval-report", dest="eval_report", default="eval_report.json", help="Path to eval_report.json.")
    p_de.add_argument("--cdnv-report", dest="cdnv_report", default="cdnv_report.json", help="Optional path to cdnv_report.json.")
    p_de.add_argument("--split-summary", dest="split_summary", default="split/split_summary.json", help="Optional path to split_summary.json.")
    p_de.add_argument("--tree-spec", dest="tree_spec_json", default="specs/tree_spec.json", help="Optional path to tree_spec.json.")
    p_de.add_argument("--base", dest="base_model", default="Qwen/Qwen3.5-4B", help="Base model ID.")
    p_de.add_argument("--language", default="es", help="Output language (es | en).")
    p_de.add_argument("--api-base", default="", help="Optional Teacher OpenAI-compatible API base URL.")
    p_de.add_argument("--model", default="", help="Optional Teacher model ID.")
    p_de.add_argument("--api-key", default="", help="Optional Teacher API key.")
    p_de.add_argument("--json", dest="as_json", action="store_true", help="Emit JSON output.")

    # inspect
    p_ins = sub.add_parser("inspect", help="Inspect a JSONL corpus file or directory and detect common prefix.")
    p_ins.add_argument("target", nargs="?", default=None, help="Corpus directory or JSONL file (or use --data / --config).")
    p_ins.add_argument("--config", default=None, help="Path to JSON config file.")
    p_ins.add_argument("--data", dest="data_path", default=None, help="Corpus directory or JSONL file.")
    p_ins.add_argument("--tokenizer", default=None, help="Optional HF tokenizer name/path for exact token counts.")
    p_ins.add_argument("--prefer-codi", action="store_true", help="Prefer *_codi.jsonl splits when present.")
    p_ins.add_argument(
        "--bake-tools", "--sin-tools-prompt", dest="bake_tools",
        action=argparse.BooleanOptionalAction, default=None,
        help="Strip <tools> definitions from system prompt before inspecting.",
    )
    p_ins.add_argument("--json", dest="as_json", action="store_true", help="Emit JSON instead of human-readable report.")

    # split-tree
    p_st = sub.add_parser(
        "split-tree",
        help="Partition train/eval JSONL corpora by tree_spec.json into per-branch, prose, router_cal, and eval_holdout files (0 leakage).",
    )
    p_st.add_argument("--config", default=None, help="Path to JSON config file.")
    p_st.add_argument("--train", dest="train_jsonl", default=None, help="Training JSONL file path.")
    p_st.add_argument("--eval", dest="eval_jsonl", default=None, help="Optional hold-out evaluation JSONL file path.")
    p_st.add_argument("--tree-spec", dest="tree_spec_json", default=None, help="Path to tree_spec.json defining branches and tools.")
    p_st.add_argument("--output", "--output-dir", dest="output_dir", default=None, help="Output directory for partitioned JSONL files.")
    p_st.add_argument("--prose-neg-max", type=int, default=None, help="Max prose negatives written to prosa_neg.jsonl (default: 400).")
    p_st.add_argument("--router-cal-per-branch", type=int, default=None, help="Max train examples per branch for router_cal.jsonl (default: 100).")
    p_st.add_argument("--missing-param-fn", default=None, help="Missing-parameter clarification function name (default: falta_dato).")
    p_st.add_argument("--missing-param-max-ratio", type=float, default=None, help="Max fraction of missing-param examples per leaf branch (default: 0.15).")
    p_st.add_argument("--seed", type=int, default=None, help="Random seed (default: 42).")
    p_st.add_argument("--json", dest="as_json", action="store_true", help="Print split summary as JSON.")

    # cdnv
    p_cd = sub.add_parser(
        "cdnv",
        help="Run directional CDNV (Class-Distance Normalized Variance) to detect branch/tool collisions before GPU training.",
    )
    p_cd.add_argument("--config", default=None, help="Path to JSON config file.")
    p_cd.add_argument("--latents", dest="latents_npz", default=None, help="Pre-extracted .npz file containing arrays 'X' and 'y' (CPU, < 1s).")
    p_cd.add_argument("--base", dest="base_model", default=None, help="Base HF model ID or local path (when extracting live z_{K-1}).")
    p_cd.add_argument("--bacodi", dest="bacodi_path", default=None, help="Frozen base .bacodi file (when extracting live z_{K-1}).")
    p_cd.add_argument("--mini-encoder", dest="mini_encoder_path", default=None, help="Optional Mini-Encoder .pt checkpoint for fast latent extraction (requires --data, no --bacodi needed).")
    p_cd.add_argument("--data", dest="data_path", default=None, help="Labeled JSONL corpus (when extracting live z_{K-1}).")
    p_cd.add_argument("--label-field", default=None, help="JSONL field used as class label: 'branch' or 'tool' (default: branch).")
    p_cd.add_argument("--codi-k", dest="codi_k_override", type=int, default=None, help="Override codi_k from .bacodi manifest.")
    p_cd.add_argument("--use-chat-template", action=argparse.BooleanOptionalAction, default=None, help="Use tokenizer.apply_chat_template for OpenAI messages format.")
    p_cd.add_argument("--device", default=None, help="CUDA device for live latent extraction (default: cuda:0).")
    p_cd.add_argument(
        "--engine-backend",
        choices=["auto", "cuda", "cpu", "vulkan", "metal", "pytorch"],
        default=None,
        help="Backend for live z_{K-1} extraction: 'auto'|'cuda'|'cpu'|'vulkan'|'metal' uses codi-engine directly on the quantized .bacodi (zero PyTorch weights!); 'pytorch' uses HF BF16 (default: auto).",
    )
    p_cd.add_argument("--cdnv-warn", type=float, default=None, help="Moderate overlap threshold (default: 0.03).")
    p_cd.add_argument("--cdnv-high", type=float, default=None, help="High collision / merge suggestion threshold (default: 0.15).")
    p_cd.add_argument("--out-json", dest="out_json", default=None, help="Optional path to write full JSON CDNV report.")
    p_cd.add_argument("--save-latents", dest="save_latents", default=None, help="Optional .npz output path to cache extracted z_{K-1} latents.")
    p_cd.add_argument("--only-branches", dest="only_branches", default=None, help="Optional comma-separated branch list to incrementally re-extract (reuses cached latents from --save-latents for untouched branches).")
    p_cd.add_argument("--top-k", type=int, default=None, help="Max worst pairs printed in console report (default: 15).")
    p_cd.add_argument("--json", dest="as_json", action="store_true", help="Print full JSON report to stdout.")

    # mini-encoder
    p_me = sub.add_parser(
        "mini-encoder",
        help="Distill a compact Model-Coupled Mini-Encoder from a .bacodi base model and target latents.",
    )
    p_me.add_argument("--bacodi", dest="bacodi_path", required=True, help="Path to frozen base .bacodi file.")
    p_me.add_argument("--base", "--tokenizer", dest="base_model", default="Qwen/Qwen3.5-4B", help="Base HF tokenizer/model ID or local path (default: Qwen/Qwen3.5-4B).")
    p_me.add_argument("--latents", dest="latents_npz", required=True, help="Path to target latents (.npz with X/Z_tr + texts, or .npy with --data).")
    p_me.add_argument("--data", dest="data_path", default=None, help="Optional JSONL corpus if --latents lacks 'texts'/'prompts'.")
    p_me.add_argument("--output", dest="output_path", required=True, help="Output Mini-Encoder checkpoint path (.pt).")
    p_me.add_argument("--d-mini", type=int, default=256, help="Mini-Encoder hidden dimension (default: 256).")
    p_me.add_argument("--n-layers", type=int, default=2, help="Number of bidirectional Transformer layers (default: 2).")
    p_me.add_argument("--epochs", type=int, default=8, help="Distillation epochs (default: 8).")
    p_me.add_argument("--batch-size", type=int, default=64, help="Training batch size (default: 64).")
    p_me.add_argument("--lr", type=float, default=1e-3, help="Peak learning rate (default: 1e-3).")
    p_me.add_argument("--device", default="cuda:0", help="Compute device (default: cuda:0).")

    # train
    p_tr = sub.add_parser("train", help="Train a LoRA adapter (standard SFT or real CODI with --codi-steps K).")
    _add_common_args(p_tr)
    _add_train_args(p_tr)

    # export
    p_ex = sub.add_parser("export", help="Export one or more .bacodi profiles (Hadamard + GPTQ + prefix snapshot).")
    _add_common_args(p_ex)
    _add_export_args(p_ex)

    # mtp
    p_mtp = sub.add_parser("mtp", help="Train experimental recursive MTP prose head (opt-in).")
    _add_common_args(p_mtp)
    p_mtp.add_argument("--adapter", dest="adapter_dir", default=None, help="LoRA adapter directory.")
    p_mtp.add_argument("--device", default=None, help="CUDA device (e.g. cuda:0).")
    _add_mtp_args(p_mtp)

    # prepare-base
    p_pb = sub.add_parser(
        "prepare-base",
        help="Prepare & export a clean frozen base .bacodi (0 <tools>, 0 default system prompt) for .toolpack branches.",
    )
    p_pb.add_argument("--config", default=None, help="Path to JSON config file.")
    p_pb.add_argument("--base", dest="base_model", default=None, help="Base HF model ID or local path (default: Qwen/Qwen3.5-4B).")
    p_pb.add_argument("--output", dest="output_dir", default=None, help="Output directory for base .bacodi and base_meta.json.")
    p_pb.add_argument("--model-prefix", default=None, help="Filename prefix for base .bacodi files (default: base).")
    p_pb.add_argument("--profiles", default=None, help="Comma-separated .bacodi profiles (default: w4_lm8_g32,e8_mlp_w3_gdn).")
    p_pb.add_argument("--vocab-max", type=int, default=None, help="Broad Latin+Code active vocabulary size (default: 147456; 0 = unpruned).")
    p_pb.add_argument("--codi-steps", type=int, default=None, help="CODI latent steps K (default: 4).")
    p_pb.add_argument("--data", dest="data_path", default=None, help="Optional neutral CODI pre-tuning corpus.")
    p_pb.add_argument("--vocab-corpus", dest="vocab_corpus", default=None, help="Optional corpus JSONL/dir used only to protect active vocabulary tokens (no pre-tuning).")
    p_pb.add_argument(
        "--no-prefix-snapshot",
        dest="no_prefix_snapshot",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Export without system prefix snapshot (default: True).",
    )
    p_pb.add_argument("--rotate-hadamard", action=argparse.BooleanOptionalAction, default=None, help="Apply FP64 Hadamard rotation (default: True).")
    p_pb.add_argument("--sign-seed", type=int, default=None, help="Deterministic Hadamard sign seed (default: 20260924).")
    p_pb.add_argument("--had-down-block", type=int, default=None, help="Hadamard block size for MLP down_proj (default: 512).")
    p_pb.add_argument("--had-o-block", type=int, default=None, help="Hadamard block size for attention o_proj (default: 256).")
    p_pb.add_argument("--had-out-block", type=int, default=None, help="Hadamard block size for GDN out_proj (default: 128).")
    p_pb.add_argument("--n-calib", type=int, default=None, help="Number of calibration texts for rotated Hessians (default: 12).")
    p_pb.add_argument("--pretune-epochs", type=float, default=None, help="Epochs for optional neutral CODI pre-tuning (default: 1.0).")
    p_pb.add_argument("--pretune-lr", type=float, default=None, help="Peak LR for optional neutral CODI pre-tuning (default: 1e-4).")
    p_pb.add_argument("--pretune-lora-r", type=int, default=None, help="LoRA rank for optional neutral CODI pre-tuning (default: 16).")
    p_pb.add_argument("--pretune-batch-size", type=int, default=None, help="Effective batch size for optional pre-tuning (default: 8).")
    p_pb.add_argument("--pretune-micro-batch", type=int, default=None, help="Micro-batch size for optional pre-tuning (default: 2).")
    p_pb.add_argument("--atomic-tool-tokens", action=argparse.BooleanOptionalAction, default=None, help="Add universal atomic XML tool-call syntax tokens with FVT initialization (default: False).")
    p_pb.add_argument("--atomic-json-tokens", action=argparse.BooleanOptionalAction, default=None, help="Include atomic JSON state punctuation tokens when --atomic-tool-tokens is enabled (default: True).")
    p_pb.add_argument("--train-state-reader-steps", type=int, default=None, help="Opt-in micro-steps to warm up atomic tokens + L0..L{end} state reader with prose KL anchor before merging into base weights (default: 0).")
    p_pb.add_argument("--state-reader-layer-end", type=int, default=None, help="Last low-layer index (inclusive) for L0..L{end} state-reader warm-up (default: 3).")
    p_pb.add_argument("--use-chat-template", action=argparse.BooleanOptionalAction, default=None, help="Use tokenizer.apply_chat_template for OpenAI messages format.")
    p_pb.add_argument("--seed", type=int, default=None, help="Random seed (default: 7).")
    p_pb.add_argument("--device", default=None, help="CUDA device (e.g. cuda:0).")

    # tree-status
    p_ts = sub.add_parser(
        "tree-status",
        help="Inspect per-branch SHA-256 sync status (up_to_date / modified / untrained) for incremental retraining.",
    )
    p_ts.add_argument("--config", default=None, help="Path to JSON config file.")
    p_ts.add_argument("--tree-spec", dest="tree_spec_json", required=False, default=None, help="Path to specs/tree_spec.json.")
    p_ts.add_argument("--tools-schema", dest="tools_schema_json", default=None, help="Path to specs/tools_schema.json.")
    p_ts.add_argument("--split-dir", dest="split_dir", default=None, help="Directory with per-branch <branch>.jsonl splits.")
    p_ts.add_argument("--toolpacks-dir", dest="toolpacks_dir", default=None, help="Directory containing .toolpack files & .fingerprints.json.")
    p_ts.add_argument("--bacodi", dest="bacodi_path", default="", help="Optional frozen base .bacodi path included in fingerprint.")
    p_ts.add_argument("--json", dest="as_json", action="store_true", help="Emit JSON sync status map.")

    # train-tree (incremental per-branch training + joint router calibration)
    p_tt = sub.add_parser(
        "train-tree",
        help="Incrementally train only modified/untrained .toolpack branches and recalibrate routers.",
    )
    p_tt.add_argument("--config", default=None, help="Path to JSON config file.")
    p_tt.add_argument("--base", dest="base_model", default=None, help="Frozen base HF model ID or local path (default: Qwen/Qwen3.5-4B).")
    p_tt.add_argument("--bacodi", dest="bacodi_path", default=None, help="Path to frozen base .bacodi file.")
    p_tt.add_argument("--tree-spec", dest="tree_spec_json", default=None, help="Path to specs/tree_spec.json.")
    p_tt.add_argument("--tools-schema", dest="tools_schema_json", default=None, help="Path to specs/tools_schema.json.")
    p_tt.add_argument("--split-dir", dest="split_dir", default=None, help="Directory with per-branch <branch>.jsonl, prosa_neg.jsonl, router_cal.jsonl.")
    p_tt.add_argument("--toolpacks-dir", dest="toolpacks_dir", default=None, help="Output directory for .toolpack files & .fingerprints.json.")
    p_tt.add_argument("--routers-dir", dest="routers_dir", default=None, help="Output directory for hierarchical .codirouter files.")
    p_tt.add_argument("--branches", default=None, help="Optional comma-separated branch list (overrides auto-dirty selection; pass '' for router-only).")
    p_tt.add_argument("--force", action="store_true", help="Retrain all branches even if marked up_to_date.")
    p_tt.add_argument("--skip-router", action="store_true", help="Skip joint router + MlpRouterTree calibration after branch training.")
    p_tt.add_argument("--profile", choices=sorted(TOOLPACK_PROFILES), default=None, help="Toolpack LoRA profile (default: toolpack_std).")
    p_tt.add_argument("--lora-r", type=int, default=None, help="LoRA rank r (default: 16).")
    p_tt.add_argument("--lora-alpha", type=float, default=None, help="LoRA alpha (default: lora_r).")
    p_tt.add_argument("--epochs", type=float, default=None, help="Training epochs per branch (default: 4.0).")
    p_tt.add_argument("--lr", type=float, default=None, help="Peak learning rate (default: 3e-4).")
    p_tt.add_argument("--boost-hard-examples", action=argparse.BooleanOptionalAction, default=True, help="2-round hard-example boosting (3x weight on top-30%% hardest examples in 2nd half; default: True).")
    p_tt.add_argument("--hard-boost-weight", type=float, default=3.0, help="Multiplier for hard examples during round 2 (default: 3.0).")
    p_tt.add_argument("--cdnv-loss-weight", type=float, default=0.0, help="Auxiliary differentiable CDNV loss weight lambda (default: 0.0; try 0.05).")
    p_tt.add_argument("--lora-plus-ratio", type=float, default=4.0, help="LoRA+ LR multiplier for lora_B vs lora_A (Hayou et al., 2024; default: 4.0).")
    p_tt.add_argument("--exact-w4-quant", action=argparse.BooleanOptionalAction, default=True, help="Exact-.bacodi QLoRA: unpack & unrotate exact quantized .bacodi tensors during LoRA training to cancel quantization drift (default: True).")
    p_tt.add_argument("--asvd-energy", type=float, default=0.0, help="Exact r x r ASVD compression energy threshold (0.0 = off, recommended: 0.98; default: 0.0).")
    p_tt.add_argument("--codi-distill-weight", type=float, default=0.0, help="Intra-branch Logit-KL CODI distillation weight against symbolic plan (0.0 = off, e.g. 0.15; default: 0.0).")
    p_tt.add_argument("--codi-distill-min-weight", type=float, default=-1.0, help="Optional final cosine-annealed weight for Logit-KL CODI distillation (<0 = constant; default: -1.0).")
    p_tt.add_argument("--permute-state-lists", action=argparse.BooleanOptionalAction, default=False, help="100%% domain-agnostic State-Set Permutation Equivariance: shuffles unordered entity lists in JSON state during training (default: False).")
    p_tt.add_argument("--entropy-value-focus", action=argparse.BooleanOptionalAction, default=False, help="100%% domain-agnostic Goldilocks 10:1 Entropy-Classified Value-Focus loss (default: False).")
    p_tt.add_argument("--minority-floor", type=float, default=1.0, help="Minimum per-function weight floor for minority_balance (default: 1.0).")
    p_tt.add_argument("--readout-adapter", action=argparse.BooleanOptionalAction, default=False, help="Enable modular rank-r readout residual adapter right before lm_head inside .toolpack (default: False).")
    p_tt.add_argument("--readout-rank", type=int, default=32, help="Rank for the modular readout residual adapter (default: 32).")
    p_tt.add_argument("--router-type", choices=["mproto", "gbdt", "mlp"], default="mproto", help="Router architecture: 'mproto' (CODIRT03 Multi-Proto K-Means INT8, recommended best), 'gbdt' (CODIRT02 ResLin+GBDT INT8), or 'mlp' (CODIRT01; default: mproto).")
    p_tt.add_argument("--dual-anytime", action=argparse.BooleanOptionalAction, default=True, help="Train companion k=0 CODIRT03 router for zero-loss dual anytime halting when --router-type mproto (default: True).")
    p_tt.add_argument("--route-layer", type=int, default=31, help="Residual layer index for routing: 31 (post-CODI full) or 15 (mid-network layer 15/16, -50%% commit; default: 31).")
    p_tt.add_argument("--fisher-lda", action=argparse.BooleanOptionalAction, default=True, help="Absorb Fisher-LDA whitening into MLP W1 offline (default: True).")
    p_tt.add_argument("--clean-intent", action=argparse.BooleanOptionalAction, default=False, help="Strip leading Estado/State JSON block when training the router (Upgrade #6).")
    p_tt.add_argument("--device", default=None, help="CUDA device (default: cuda:0).")
    p_tt.add_argument("--devices", default=None, help="Comma-separated CUDA devices for parallel multi-GPU branch training (e.g. '0,1' or 'cuda:0,cuda:1'; default: single --device).")

    # toolpack
    _tp_profile_choices = sorted(TOOLPACK_PROFILES)
    p_tp = sub.add_parser(
        "toolpack",
        help="Train & export a single modular .toolpack (CODITP01) LoRA branch + Trie + router.",
    )
    p_tp.add_argument("--config", default=None, help="Path to JSON config file.")
    p_tp.add_argument("--base", dest="base_model", default=None, help="Frozen base HF model ID or base_merged/ path (default: Qwen/Qwen3.5-4B).")
    p_tp.add_argument("--bacodi", dest="bacodi_path", default=None, help="Path to frozen base .bacodi file.")
    p_tp.add_argument("--branch", dest="branch_name", default=None, help="Unique branch name (e.g. calendar, devops/git).")
    p_tp.add_argument("--parent", dest="parent_branch", default=None, help="Optional parent branch name for hierarchical levels 2..4 (default: '').")
    p_tp.add_argument("--description", default=None, help="Short branch description stored in metadata JSON.")
    p_tp.add_argument("--data", dest="data_path", default=None, help="Branch JSONL corpus file or directory.")
    p_tp.add_argument("--negatives", dest="negatives_path", default=None, help="Optional prose/negative JSONL corpus.")
    p_tp.add_argument("--output", dest="output_path", default=None, help="Output .toolpack file path.")
    p_tp.add_argument(
        "--pack-mode",
        dest="pack_mode",
        choices=["tool", "knowledge"],
        default=None,
        help="Toolpack mode: 'tool' (XML tool-call weighting + Trie) or 'knowledge' (unconstrained prose adapter, no XML Trie; default: tool).",
    )
    p_tp.add_argument(
        "--profile",
        choices=_tp_profile_choices,
        default=None,
        help=f"Layer/projection profile (default: toolpack_std; choices: {', '.join(_tp_profile_choices)}).",
    )
    p_tp.add_argument("--lora-r", type=int, default=None, help="LoRA rank r (default: 16).")
    p_tp.add_argument("--lora-alpha", type=float, default=None, help="LoRA alpha (default: 16.0).")
    p_tp.add_argument("--lora-dropout", type=float, default=None, help="LoRA dropout (default: 0.05).")
    p_tp.add_argument("--epochs", type=float, default=None, help="Training epochs (default: 4.0).")
    p_tp.add_argument("--lr", type=float, default=None, help="Peak learning rate (default: 3e-4).")
    p_tp.add_argument("--batch-size", type=int, default=None, help="Effective batch size (default: 8).")
    p_tp.add_argument("--micro-batch", type=int, default=None, help="Micro-batch size (default: 1).")
    p_tp.add_argument("--grad-clip", type=float, default=None, help="Max L2 gradient norm (default: 1.0).")
    p_tp.add_argument("--commit-steps", type=int, default=None, help="Post-routing CODI commit steps with LoRA enabled (default: 1).")
    p_tp.add_argument("--codi-k", dest="codi_k_override", type=int, default=None, help="Override codi_k from .bacodi manifest.")
    p_tp.add_argument("--function-weight", type=float, default=None, help="Loss multiplier for <function=...> tokens (default: 4.0).")
    p_tp.add_argument("--param-weight", type=float, default=None, help="Loss multiplier for <parameter=...> tokens (default: 2.5).")
    p_tp.add_argument("--fact-token-weight", type=float, default=None, help="Loss multiplier for factual/high-information tokens in knowledge packs (default: 1.0).")
    p_tp.add_argument("--per-example-norm", action=argparse.BooleanOptionalAction, default=None, help="Normalize token weights per example (default: True).")
    p_tp.add_argument("--neg-mix-ratio", type=float, default=None, help="Fraction of negative/prose examples mixed into training (default: 0.12).")
    p_tp.add_argument("--boost-hard-examples", action=argparse.BooleanOptionalAction, default=None, help="Enable 2-round hard-example boosting (default: False).")
    p_tp.add_argument("--hard-boost-weight", type=float, default=None, help="Hard-example multiplier in round 2 (default: 3.0).")
    p_tp.add_argument("--cdnv-loss-weight", type=float, default=None, help="Auxiliary differentiable CDNV loss weight lambda (default: 0.0).")
    p_tp.add_argument("--lora-plus-ratio", type=float, default=None, help="LoRA+ LR multiplier for lora_B vs lora_A (Hayou et al., 2024; default: 4.0).")
    p_tp.add_argument("--exact-w4-quant", action=argparse.BooleanOptionalAction, default=None, help="Exact-.bacodi QLoRA: unpack & unrotate exact quantized .bacodi tensors during LoRA training (default: False).")
    p_tp.add_argument("--minority-balance", action=argparse.BooleanOptionalAction, default=None, help="Round-1 inverse-frequency minority tool balancing count^(-0.35) (default: True).")
    p_tp.add_argument("--ema-decay", type=float, default=None, help="Trajectory-EMA decay over final 35%% of LoRA steps (0.0 = off, e.g. 0.90; default: 0.0).")
    p_tp.add_argument("--use-rslora", action=argparse.BooleanOptionalAction, default=None, help="Rank-Stabilized LoRA scaling alpha/sqrt(r) (default: False).")
    p_tp.add_argument("--skip-router-latents", action=argparse.BooleanOptionalAction, default=None, help="Skip legacy binary router latent extraction when using external .codirouter files (default: False).")
    p_tp.add_argument("--asvd-energy", type=float, default=None, help="Exact r x r Activation-Weighted SVD compression energy threshold (0.0 = off, recommended: 0.98; default: 0.0).")
    p_tp.add_argument("--asvd-dual-output", default=None, help="Optional secondary .toolpack output path for dual raw + ASVD export from the same training run.")
    p_tp.add_argument("--entropy-value-focus", action=argparse.BooleanOptionalAction, default=None, help="100%% domain-agnostic Goldilocks 10:1 Entropy-Classified Value-Focus (auto-detects grounded vs open-prose slots from corpus; default: False).")
    p_tp.add_argument("--minority-floor", type=float, default=None, help="Minimum per-function weight floor for minority_balance (1.0 never penalizes multi-mode tools; default: 1.0).")
    p_tp.add_argument("--permute-state-lists", action=argparse.BooleanOptionalAction, default=None, help="100%% domain-agnostic State-Set Permutation Equivariance: shuffles unordered entity lists in JSON state during training (default: False).")
    p_tp.add_argument("--codi-distill-weight", type=float, default=None, help="Intra-branch Logit-KL CODI distillation weight against symbolic plan (0.0 = off, e.g. 0.15; default: 0.0).")
    p_tp.add_argument("--codi-distill-min-weight", type=float, default=None, help="Optional final cosine-annealed weight for Logit-KL CODI distillation (<0 = constant; default: -1.0).")
    p_tp.add_argument("--readout-adapter", action=argparse.BooleanOptionalAction, default=None, help="Enable modular rank-r readout residual adapter right before lm_head inside .toolpack (default: False).")
    p_tp.add_argument("--readout-rank", type=int, default=None, help="Rank for the modular readout residual adapter (default: 32).")
    p_tp.add_argument("--max-steps", type=int, default=None, help="Stop after N steps (0 = full epochs).")
    p_tp.add_argument("--tree-depth", type=int, default=None, help="Hierarchical Tool Tree depth 1..4 (default: 1).")
    p_tp.add_argument("--priority", type=int, default=None, help="Deterministic tie-break priority (default: 0).")
    p_tp.add_argument("--use-chat-template", action=argparse.BooleanOptionalAction, default=None, help="Use tokenizer.apply_chat_template for OpenAI messages format.")
    p_tp.add_argument("--seed", type=int, default=None, help="Random seed (default: 7).")
    p_tp.add_argument("--device", default=None, help="CUDA device (e.g. cuda:0).")

    # router
    p_rt = sub.add_parser(
        "router",
        help="Calibrate the joint Tool Tree router across installed .toolpacks (~10s, no LoRA retraining).",
    )
    p_rt.add_argument("--config", default=None, help="Path to JSON config file.")
    p_rt.add_argument("--base", dest="base_model", default=None, help="Frozen base HF model ID or base_merged/ path (default: Qwen/Qwen3.5-4B).")
    p_rt.add_argument("--bacodi", dest="bacodi_path", default=None, help="Path to frozen base .bacodi file.")
    p_rt.add_argument("--toolpacks", default=None, help="Directory or comma-separated list of .toolpack files.")
    p_rt.add_argument("--data", dest="data_path", default=None, help="Multi-branch labeled JSONL file (`branch`: prose | <name> | <a+b>).")
    p_rt.add_argument("--l2-reg", type=float, default=None, help="L2 regularization strength (default: 0.01).")
    p_rt.add_argument("--max-iter", type=int, default=None, help="Maximum L-BFGS iterations for calibration (default: 200).")
    p_rt.add_argument("--prose-threshold", type=float, default=None, help="Prose cutoff threshold (default: 0.50).")
    p_rt.add_argument("--multi-branch-tau", type=float, default=None, help="Minimum score for 2nd branch in top-2 (default: 0.45).")
    p_rt.add_argument("--multi-branch-ratio", type=float, default=None, help="Minimum q2/q1 ratio for top-2 (default: 0.65).")
    p_rt.add_argument("--codi-k", dest="codi_k_override", type=int, default=None, help="Override codi_k from .bacodi manifest.")
    p_rt.add_argument("--use-chat-template", action=argparse.BooleanOptionalAction, default=None, help="Use tokenizer.apply_chat_template for OpenAI messages format.")
    p_rt.add_argument("--device", default=None, help="CUDA device (e.g. cuda:0).")

    # pretune-k4
    p_pk4 = sub.add_parser(
        "pretune-k4",
        help="Train multi-step CODI base (K=4..6) with LoRA+, rsLoRA, Kurtosis reg, KL anchor, and Symmetric CE, then export .bacodi.",
    )
    p_pk4.add_argument("--base", default="Qwen/Qwen3.5-4B")
    p_pk4.add_argument("--data", required=True, help="Labeled calibration JSONL (e.g. split/router_cal.jsonl)")
    p_pk4.add_argument("--eval-data", default="", help="Optional held-out eval JSONL")
    p_pk4.add_argument("--out-dir", required=True, help="Output directory for base_merged/ and base/*.bacodi")
    p_pk4.add_argument("--codi-k", type=int, default=4)
    p_pk4.add_argument("--route-layer", type=int, default=-1, help="Target capture layer (-1=final, 15=mid-network L15/16)")
    p_pk4.add_argument("--layer-start", type=int, default=8)
    p_pk4.add_argument("--layer-end", type=int, default=32)
    p_pk4.add_argument("--lora-r", type=int, default=16)
    p_pk4.add_argument("--lora-plus-ratio", type=float, default=3.0)
    p_pk4.add_argument("--use-rslora", action=argparse.BooleanOptionalAction, default=True)
    p_pk4.add_argument("--epochs", type=float, default=2.0)
    p_pk4.add_argument("--micro-batch", type=int, default=4)
    p_pk4.add_argument("--grad-accum", type=int, default=4)
    p_pk4.add_argument("--lr", type=float, default=1.5e-4)
    p_pk4.add_argument("--cdnv-weight", type=float, default=0.12)
    p_pk4.add_argument("--kurtosis-weight", type=float, default=0.005)
    p_pk4.add_argument("--kl-anchor-weight", type=float, default=0.15)
    p_pk4.add_argument("--rce-weight", type=float, default=0.10)
    p_pk4.add_argument("--clean-intent", action=argparse.BooleanOptionalAction, default=True)
    p_pk4.add_argument("--export-bacodi", action=argparse.BooleanOptionalAction, default=True)
    p_pk4.add_argument("--model-prefix", default="base-k4")
    p_pk4.add_argument("--profiles", default="w4_lm8_g32")
    p_pk4.add_argument("--device", default="cuda:0")
    p_pk4.add_argument("--seed", type=int, default=42)

    # manifest
    p_man = sub.add_parser(
        "manifest",
        help="Generate or incrementally merge codi-manifest.json + HF Model Card README.md for a single HF repo.",
    )
    _add_hub_manifest_args(p_man)

    # publish-hf
    p_pub = sub.add_parser(
        "publish-hf",
        help="Generate/update codi-manifest.json + README.md and publish + tag to Hugging Face Hub.",
    )
    _add_hub_manifest_args(p_pub)
    p_pub.add_argument("--local-dir", dest="local_dir", default=None, help="Alias for --output-dir (staged repo directory to upload).")
    p_pub.add_argument("--token", default=None, help="Hugging Face API token (defaults to HF_TOKEN / cached login).")
    p_pub.add_argument("--private", action=argparse.BooleanOptionalAction, default=True, help="Create repo as private if it does not exist (default: True).")
    p_pub.add_argument("--create-repo", action=argparse.BooleanOptionalAction, default=True, help="Create HF repo if missing (default: True).")
    p_pub.add_argument("--tag-toolpacks", action=argparse.BooleanOptionalAction, default=True, help="Create native per-toolpack Git tags tp/<branch>-<ver> (default: True).")
    p_pub.add_argument("--commit-message", default=None, help="Custom HF commit message.")
    p_pub.add_argument("--dry-run", action="store_true", help="Generate manifest/README and print planned upload + tags without contacting HF Hub.")

    # all
    p_all = sub.add_parser("all", help="Run full pipeline: inspect -> train -> export (and -> mtp with --with-mtp).")
    _add_common_args(p_all)
    _add_train_args(p_all)
    _add_export_args(p_all)
    _add_mtp_args(p_all)
    p_all.add_argument("--with-mtp", action="store_true", help="Opt-in: also train experimental MTP prose head.")

    return ap


def _cmd_inspect(args: argparse.Namespace, cfg_dict: dict[str, Any]) -> int:
    data_path = args.target or args.data_path or cfg_dict.get("data_path")
    if not data_path:
        raise SystemExit("inspect: specify a corpus path (positional, --data, or in --config)")
    tok = None
    if args.tokenizer:
        from transformers import AutoTokenizer

        tok = AutoTokenizer.from_pretrained(args.tokenizer)
    bake_tools = getattr(args, "bake_tools", None)
    if bake_tools is None:
        bake_tools = bool(cfg_dict.get("bake_tools", False))
    stats = inspect_corpus(data_path, tokenizer=tok, prefer_codi=args.prefer_codi, bake_tools=bake_tools)
    if args.as_json:
        print(json.dumps(stats.to_dict(), ensure_ascii=False, indent=2))
    else:
        print(stats.format_report())
    return 0


def _cmd_split_tree(args: argparse.Namespace, cfg_dict: dict[str, Any]) -> int:
    defaults: dict[str, Any] = {
        "train_jsonl": "",
        "eval_jsonl": None,
        "tree_spec_json": "",
        "output_dir": "",
        "prose_neg_max": 400,
        "router_cal_per_branch": 100,
        "missing_param_fn": "falta_dato",
        "missing_param_max_ratio": 0.15,
        "seed": 42,
    }
    cli_overrides = {k: getattr(args, k, None) for k in defaults}
    merged = merge_config_and_cli(cfg_dict, "split_tree", cli_overrides, defaults)
    for req_key, flag in (
        ("train_jsonl", "--train"),
        ("tree_spec_json", "--tree-spec"),
        ("output_dir", "--output"),
    ):
        if not merged[req_key]:
            raise SystemExit(f"split-tree: missing {flag} (or {req_key} in --config)")
    summary = split_corpus_for_tree(
        train_jsonl=merged["train_jsonl"],
        eval_jsonl=merged["eval_jsonl"],
        tree_spec_json=merged["tree_spec_json"],
        output_dir=merged["output_dir"],
        prose_neg_max=int(merged["prose_neg_max"]),
        router_cal_per_branch=int(merged["router_cal_per_branch"]),
        missing_param_fn=str(merged["missing_param_fn"]),
        missing_param_max_ratio=float(merged["missing_param_max_ratio"]),
        seed=int(merged["seed"]),
    )
    if args.as_json:
        print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)
    else:
        c = summary["counts"]
        print(
            f"[split-tree] Wrote {len(summary['branches'])} branch files + prosa_neg ({c['prosa_neg']}) + "
            f"router_cal ({c['router_cal']}) + eval_holdout ({c['eval_holdout']}, "
            f"leakage_filtered={c['leakage_filtered']}) -> {summary['output_dir']}",
            flush=True,
        )
    return 0


def _cmd_cdnv(args: argparse.Namespace, cfg_dict: dict[str, Any]) -> int:
    defaults: dict[str, Any] = {
        "latents_npz": None,
        "base_model": "Qwen/Qwen3.5-4B",
        "bacodi_path": None,
        "mini_encoder_path": None,
        "data_path": None,
        "label_field": "branch",
        "codi_k_override": None,
        "use_chat_template": False,
        "device": "cuda:0",
        "engine_backend": "auto",
        "cdnv_warn": 0.03,
        "cdnv_high": 0.15,
        "out_json": None,
        "save_latents": None,
        "only_branches": None,
        "top_k": 15,
    }
    cli_overrides = {k: getattr(args, k, None) for k in defaults}
    merged = merge_config_and_cli(cfg_dict, "cdnv", cli_overrides, defaults)
    has_latents = bool(merged["latents_npz"])
    has_live_bacodi = bool(merged["bacodi_path"] and merged["data_path"])
    has_mini_encoder = bool(merged["mini_encoder_path"] and merged["data_path"])
    if not has_latents and not has_live_bacodi and not has_mini_encoder:
        raise SystemExit(
            "cdnv: specify either --latents <file.npz> (CPU, <1s), "
            "OR (--mini-encoder <enc.pt> --data <corpus.jsonl>), "
            "OR (--bacodi <base.bacodi> --data <corpus.jsonl>)"
        )
    only_b = [b.strip() for b in str(merged["only_branches"] or "").split(",") if b.strip()] or None
    report = run_cdnv_diagnostic(
        latents_npz=merged["latents_npz"],
        base_model=merged["base_model"],
        bacodi_path=merged["bacodi_path"],
        mini_encoder_path=merged.get("mini_encoder_path"),
        data_path=merged["data_path"],
        label_field=str(merged["label_field"]),
        codi_k_override=merged["codi_k_override"],
        use_chat_template=bool(merged["use_chat_template"]),
        device=str(merged["device"]),
        engine_backend=str(merged["engine_backend"]),
        cdnv_warn=float(merged["cdnv_warn"]),
        cdnv_high=float(merged["cdnv_high"]),
        out_json=merged["out_json"],
        save_latents=merged["save_latents"],
        only_branches=only_b,
    )
    if args.as_json:
        print(json.dumps(report, ensure_ascii=False, indent=2), flush=True)
    else:
        print(format_cdnv_report(report, top_k=int(merged["top_k"])), flush=True)
    return 0


def _cmd_mini_encoder(args: argparse.Namespace) -> int:
    import numpy as np
    from tools.train.mini_encoder import _load_prompts_file, train_mini_encoder

    lat_path = Path(args.latents_npz).expanduser()
    if not lat_path.is_file():
        raise SystemExit(f"mini-encoder: latents file not found: {lat_path}")

    prompts: Optional[list[str]] = None
    if lat_path.suffix.lower() == ".npz":
        npz = np.load(lat_path, allow_pickle=True)
        if "X" in npz:
            target_latents = np.asarray(npz["X"], dtype=np.float32)
        elif "Z_tr" in npz:
            target_latents = np.asarray(npz["Z_tr"], dtype=np.float32)
        else:
            raise SystemExit(
                f"mini-encoder: .npz file must contain 'X' or 'Z_tr'; found {list(npz.keys())}"
            )
        for tk in ("texts", "prompts"):
            if tk in npz:
                prompts = [str(v) for v in npz[tk].tolist()]
                break
    else:
        target_latents = np.asarray(np.load(lat_path), dtype=np.float32)

    if prompts is None:
        if not args.data_path:
            raise SystemExit(
                "mini-encoder: latents file lacks 'texts'/'prompts'; specify --data <corpus.jsonl>"
            )
        prompts = _load_prompts_file(Path(args.data_path).expanduser())

    if len(prompts) != int(target_latents.shape[0]):
        raise SystemExit(
            f"mini-encoder: prompt count ({len(prompts)}) != latent rows ({target_latents.shape[0]})"
        )

    _, metrics = train_mini_encoder(
        prompts,
        target_latents,
        bacodi_path=args.bacodi_path,
        tokenizer_id=str(args.base_model),
        output_path=args.output_path,
        d_mini=int(args.d_mini),
        n_layers=int(args.n_layers),
        epochs=int(args.epochs),
        batch_size=int(args.batch_size),
        lr=float(args.lr),
        device=str(args.device),
        emit_tp=True,
    )
    summary = {k: v for k, v in metrics.items() if k != "history"}
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)
    return 0


def _build_train_config(args: argparse.Namespace, cfg_dict: dict[str, Any]) -> TrainConfig:
    defaults = {f.name: getattr(TrainConfig(), f.name) for f in TrainConfig.__dataclass_fields__.values()}
    cli_overrides = {k: getattr(args, k, None) for k in defaults}
    merged = merge_config_and_cli(cfg_dict, "train", cli_overrides, defaults)
    if not merged["data_path"]:
        raise SystemExit("train: missing --data (or data_path in --config)")
    if not merged["output_dir"]:
        raise SystemExit("train: missing --output (or output_dir in --config)")
    return TrainConfig(**merged)


def _build_export_config(args: argparse.Namespace, cfg_dict: dict[str, Any], adapter_override: Optional[str] = None) -> ExportConfig:
    defaults = {f.name: getattr(ExportConfig(), f.name) for f in ExportConfig.__dataclass_fields__.values()}
    cli_overrides = {k: getattr(args, k, None) for k in defaults}
    if adapter_override:
        cli_overrides["adapter_dir"] = adapter_override
    merged = merge_config_and_cli(cfg_dict, "export", cli_overrides, defaults)
    if not merged["adapter_dir"]:
        merged["adapter_dir"] = cfg_dict.get("output_dir") or getattr(args, "output_dir", None) or ""
    if not merged["adapter_dir"]:
        raise SystemExit("export: missing --adapter (or output_dir in --config)")
    if not merged["data_path"]:
        raise SystemExit("export: missing --data (or data_path in --config)")
    merged["profiles"] = _parse_profiles(merged["profiles"])
    # If output_dir equals adapter_dir and ends in 'adapter'/'adaptador', write .bacodi to parent
    if merged["output_dir"] and Path(merged["output_dir"]).name in ("adapter", "adaptador"):
        merged["output_dir"] = str(Path(merged["output_dir"]).parent)
    return ExportConfig(**merged)


def _build_mtp_config(
    args: argparse.Namespace,
    cfg_dict: dict[str, Any],
    adapter_override: Optional[str] = None,
    exported_bacodi: Optional[list[Path]] = None,
) -> MtpConfig:
    defaults = {
        "base_model": "Qwen/Qwen3.5-4B",
        "adapter_dir": "",
        "data_path": "",
        "output_path": "",
        "epochs": 6,
        "batch_size": 512,
        "lr": 1.5e-3,
        "device": "cuda:0",
        "max_train": 0,
        "system_prompt": "You are a helpful assistant. Answer clearly and directly.",
    }
    cli_overrides = {
        "base_model": getattr(args, "base_model", None),
        "adapter_dir": adapter_override or getattr(args, "adapter_dir", None),
        "data_path": getattr(args, "data_path", None),
        "output_path": getattr(args, "mtp_output", None),
        "epochs": getattr(args, "mtp_epochs", None),
        "batch_size": getattr(args, "mtp_batch_size", None),
        "lr": getattr(args, "mtp_lr", None),
        "device": getattr(args, "device", None),
        "max_train": getattr(args, "mtp_max_train", None),
        "system_prompt": getattr(args, "mtp_system_prompt", None),
    }
    merged = merge_config_and_cli(cfg_dict, "mtp", cli_overrides, defaults)
    if not merged["adapter_dir"]:
        merged["adapter_dir"] = cfg_dict.get("output_dir") or getattr(args, "output_dir", None) or ""
    if not merged["output_path"]:
        if exported_bacodi:
            merged["output_path"] = f"{exported_bacodi[0]}.mtp"
        elif merged["adapter_dir"]:
            merged["output_path"] = str(Path(merged["adapter_dir"]).parent / "model.bacodi.mtp")
        else:
            raise SystemExit("mtp: missing --mtp-out (or --adapter)")
    if not merged["data_path"]:
        raise SystemExit("mtp: missing --data (or data_path in --config)")
    return MtpConfig(
        link_to_bacodi=[str(p) for p in (exported_bacodi or [])],
        **merged,
    )


def _build_prepare_base_config(args: argparse.Namespace, cfg_dict: dict[str, Any]) -> PrepareBaseConfig:
    defaults = {f.name: getattr(PrepareBaseConfig(), f.name) for f in PrepareBaseConfig.__dataclass_fields__.values()}
    cli_overrides = {k: getattr(args, k, None) for k in defaults}
    merged = merge_config_and_cli(cfg_dict, "prepare_base", cli_overrides, defaults)
    if not merged["output_dir"]:
        raise SystemExit("prepare-base: missing --output (or output_dir in --config)")
    merged["profiles"] = _parse_profiles(merged["profiles"])
    return PrepareBaseConfig(**merged)


def _build_toolpack_config(args: argparse.Namespace, cfg_dict: dict[str, Any]) -> ToolpackTrainConfig:
    defaults = {f.name: getattr(ToolpackTrainConfig(), f.name) for f in ToolpackTrainConfig.__dataclass_fields__.values()}
    cli_overrides = {k: getattr(args, k, None) for k in defaults}
    merged = merge_config_and_cli(cfg_dict, "toolpack", cli_overrides, defaults)
    for req_key, flag in (
        ("bacodi_path", "--bacodi"),
        ("branch_name", "--branch"),
        ("data_path", "--data"),
        ("output_path", "--output"),
    ):
        if not merged[req_key]:
            raise SystemExit(f"toolpack: missing {flag} (or {req_key} in --config)")
    return ToolpackTrainConfig(**merged)


def _build_router_config(args: argparse.Namespace, cfg_dict: dict[str, Any]) -> RouterTrainConfig:
    defaults = {f.name: getattr(RouterTrainConfig(), f.name) for f in RouterTrainConfig.__dataclass_fields__.values()}
    cli_overrides = {k: getattr(args, k, None) for k in defaults}
    merged = merge_config_and_cli(cfg_dict, "router", cli_overrides, defaults)
    merged["toolpacks"] = _parse_profiles(merged["toolpacks"])
    for req_key, flag in (
        ("bacodi_path", "--bacodi"),
        ("toolpacks", "--toolpacks"),
        ("data_path", "--data"),
    ):
        if not merged[req_key]:
            raise SystemExit(f"router: missing {flag} (or {req_key} in --config)")
    return RouterTrainConfig(**merged)


def _flatten_path_list(val: Any) -> list[str]:
    if not val:
        return []
    raw_items = [val] if isinstance(val, (str, Path)) else list(val)
    out: list[str] = []
    for item in raw_items:
        for part in str(item).split(","):
            part = part.strip()
            if part:
                out.append(part)
    return out


def _stage_artifact_paths(paths: list[str], dest_subdir: Path, suffix: str) -> list[Path]:
    dest_subdir.mkdir(parents=True, exist_ok=True)
    staged: list[Path] = []
    for raw in paths:
        p = Path(raw).expanduser()
        files = sorted(p.rglob(f"*{suffix}")) if p.is_dir() else [p]
        for f in files:
            if not f.is_file():
                continue
            target = dest_subdir / f.name
            if f.resolve() != target.resolve():
                shutil.copy2(f, target)
            staged.append(target)
    return staged


def _run_manifest_build(
    args: argparse.Namespace,
    cfg_dict: dict[str, Any],
    *,
    default_revision: str,
) -> tuple[Path, dict[str, Any], str]:
    defaults: dict[str, Any] = {
        "bacodi_paths": [],
        "toolpacks_paths": [],
        "routers_paths": [],
        "output_dir": "",
        "release_version": "v1.0.0",
        "revision": "",
        "repo_id": "",
        "base_model": "Qwen/Qwen3.5-4B",
        "language": "en",
        "license_id": "apache-2.0",
        "description": "",
        "notes": "",
        "base_profile": None,
        "existing_manifest": None,
    }
    cli_overrides = {k: getattr(args, k, None) for k in defaults}
    if not cli_overrides.get("output_dir") and getattr(args, "local_dir", None):
        cli_overrides["output_dir"] = args.local_dir
    merged = merge_config_and_cli(cfg_dict, "hub", cli_overrides, defaults)

    out_dir_str = merged["output_dir"]
    if not out_dir_str:
        raise SystemExit(f"{args.command}: missing --output-dir (or output_dir in --config)")
    out_dir = Path(out_dir_str).expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    bacodi_list = _flatten_path_list(merged["bacodi_paths"])
    tp_list = _flatten_path_list(merged["toolpacks_paths"])
    rt_list = _flatten_path_list(merged["routers_paths"])
    repo_id = str(merged["repo_id"] or out_dir.name)
    req_ver = str(merged["release_version"] or "v1.0.0").strip()
    if req_ver.lower() == "auto":
        release_version = resolve_next_version("auto", out_dir, repo_id=repo_id, token=str(getattr(args, "token", "") or ""))
    else:
        release_version = req_ver
    revision = str(merged["revision"] or default_revision or "main")
    if revision.lower() == "auto":
        revision = release_version

    existing_path: Optional[Path] = None
    if merged["existing_manifest"]:
        existing_path = Path(merged["existing_manifest"]).expanduser()
    elif (out_dir / MANIFEST_FILENAME).is_file():
        existing_path = out_dir / MANIFEST_FILENAME

    # If publishing an already-staged directory without re-passing --bacodi/--toolpacks, reuse manifest
    if not bacodi_list and not tp_list and not rt_list:
        if existing_path and existing_path.is_file():
            manifest = json.loads(existing_path.read_text(encoding="utf-8"))
            return out_dir, manifest, repo_id
        raise SystemExit(
            f"{args.command}: specify at least --bacodi or --toolpacks (or point --output-dir to a directory with {MANIFEST_FILENAME})"
        )

    if getattr(args, "stage_files", False):
        if bacodi_list:
            bacodi_list = [str(p) for p in _stage_artifact_paths(bacodi_list, out_dir / "base", ".bacodi")]
        if tp_list:
            tp_list = [str(p) for p in _stage_artifact_paths(tp_list, out_dir / "toolpacks", ".toolpack")]
        if rt_list:
            rt_list = [str(p) for p in _stage_artifact_paths(rt_list, out_dir / "routers", ".codirouter")]

    manifest = build_codi_manifest(
        base_bacodi=bacodi_list or None,
        toolpacks_dir=tp_list or None,
        routers_dir=rt_list or None,
        release_version=release_version,
        revision=revision,
        base_model=str(merged["base_model"]),
        language=str(merged["language"]),
        existing_manifest=existing_path,
        notes=str(merged["notes"] or ""),
        base_profile=merged["base_profile"],
        repo_root=out_dir,
        license_id=str(merged["license_id"] or "apache-2.0"),
    )

    manifest_out = out_dir / MANIFEST_FILENAME
    manifest_out.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"[manifest] Wrote {manifest_out} (release={release_version}, revision={revision})", flush=True)

    if not getattr(args, "skip_readme", False):
        card = build_hf_model_card(
            manifest,
            repo_id=repo_id,
            description=str(merged["description"] or ""),
        )
        readme_out = out_dir / "README.md"
        readme_out.write_text(card, encoding="utf-8")
        print(f"[manifest] Wrote {readme_out} (HF Model Card for {repo_id})", flush=True)

    return out_dir, manifest, repo_id


def _cmd_tree_status(args: argparse.Namespace, cfg_dict: dict[str, Any]) -> int:
    defaults: dict[str, Any] = {
        "tree_spec_json": "specs/tree_spec.json",
        "tools_schema_json": "specs/tools_schema.json",
        "split_dir": "split",
        "toolpacks_dir": "toolpacks",
        "bacodi_path": "",
    }
    cli_overrides = {k: getattr(args, k, None) for k in defaults}
    merged = merge_config_and_cli(cfg_dict, "train_tree", cli_overrides, defaults)
    sync_map = inspect_tree_sync(
        tree_spec_path=Path(merged["tree_spec_json"]),
        tools_schema_path=Path(merged["tools_schema_json"]),
        split_dir=Path(merged["split_dir"]),
        toolpacks_dir=Path(merged["toolpacks_dir"]),
        bacodi_path=str(merged["bacodi_path"] or ""),
    )
    if args.as_json:
        print(json.dumps(sync_map, ensure_ascii=False, indent=2), flush=True)
    else:
        print(format_tree_sync_table(sync_map), flush=True)
    return 0


def _parse_devices(devices_arg: Optional[str], fallback_device: str) -> list[str]:
    """Parse `--devices` (e.g. '0,1' or 'cuda:0,cuda:1') into normalized device strings."""
    if not devices_arg or not str(devices_arg).strip():
        return [fallback_device]
    seen: set[str] = set()
    out: list[str] = []
    for raw in str(devices_arg).split(","):
        tok = raw.strip()
        if not tok:
            continue
        dev = f"cuda:{tok}" if tok.isdigit() else tok
        if dev not in seen:
            seen.add(dev)
            out.append(dev)
    return out or [fallback_device]


def _branch_recipe(
    branch_meta: dict[str, Any], profile: str, epochs: float, asvd_energy: float, entropy_focus: bool
) -> dict[str, Any]:
    """Per-branch training settings: knowledge branches memorise facts, so the tool-call recipe does not fit them."""
    recipe: dict[str, Any] = {
        "pack_mode": "tool", "profile": profile, "epochs": epochs, "asvd_energy": asvd_energy,
        "entropy_value_focus": entropy_focus, "fact_token_weight": 1.0,
        "description": str(branch_meta.get("description") or ""),
    }
    if str(branch_meta.get("mode") or "tool").strip().lower() == "knowledge":
        recipe.update(
            pack_mode="knowledge",
            profile="toolpack_knowledge" if profile == "toolpack_std" else profile,
            epochs=max(4.0, epochs),
            asvd_energy=max(0.995, asvd_energy) if asvd_energy > 0.0 else 0.0,
            entropy_value_focus=False,
            fact_token_weight=2.5,
        )
    return recipe


def _cmd_train_tree(args: argparse.Namespace, cfg_dict: dict[str, Any]) -> int:
    defaults: dict[str, Any] = {
        "base_model": "Qwen/Qwen3.5-4B",
        "bacodi_path": "",
        "tree_spec_json": "specs/tree_spec.json",
        "tools_schema_json": "specs/tools_schema.json",
        "split_dir": "split",
        "toolpacks_dir": "toolpacks",
        "routers_dir": "routers",
        "profile": "toolpack_std",
        "lora_r": 16,
        "lora_alpha": None,
        "epochs": 4.0,
        "lr": 3e-4,
        "device": "cuda:0",
        "devices": None,
    }
    cli_overrides = {k: getattr(args, k, None) for k in defaults}
    merged = merge_config_and_cli(cfg_dict, "train_tree", cli_overrides, defaults)

    bacodi = str(merged["bacodi_path"] or "").strip()
    if not bacodi or not Path(bacodi).is_file():
        raise SystemExit(f"train-tree: missing or invalid --bacodi ({bacodi})")

    tree_spec_path = Path(merged["tree_spec_json"])
    tools_schema_path = Path(merged["tools_schema_json"])
    split_dir = Path(merged["split_dir"])
    toolpacks_dir = Path(merged["toolpacks_dir"])
    routers_dir = Path(merged["routers_dir"])
    toolpacks_dir.mkdir(parents=True, exist_ok=True)
    routers_dir.mkdir(parents=True, exist_ok=True)

    if not tree_spec_path.is_file():
        raise SystemExit(f"train-tree: missing --tree-spec ({tree_spec_path})")

    tree_spec = json.loads(tree_spec_path.read_text(encoding="utf-8"))
    tools_schema = json.loads(tools_schema_path.read_text(encoding="utf-8")) if tools_schema_path.is_file() else []
    branches_meta = tree_spec.get("branches") if isinstance(tree_spec.get("branches"), dict) else {}

    sync_map = inspect_tree_sync(tree_spec_path, tools_schema_path, split_dir, toolpacks_dir, bacodi)
    if args.branches is not None:
        raw_b = str(args.branches).strip()
        target_branches = [b.strip() for b in raw_b.split(",") if b.strip()] if raw_b else []
    elif args.force:
        target_branches = list(branches_meta.keys())
    else:
        target_branches = [b for b, info in sync_map.items() if info.get("status") != "up_to_date"]
        skipped = [b for b, info in sync_map.items() if info.get("status") == "up_to_date"]
        if skipped:
            print(f"[train-tree] Skipping {len(skipped)} up-to-date branch(es): {', '.join(skipped)}", flush=True)

    runnable_branches: list[str] = []
    for branch in target_branches:
        data_file = split_dir / f"{branch}.jsonl"
        if not data_file.is_file():
            print(f"[train-tree] Skipping branch '{branch}': missing {data_file}", flush=True)
            continue
        runnable_branches.append(branch)

    train_router_flag = not bool(args.skip_router)
    total_stages = len(runnable_branches) + (1 if train_router_flag else 0)
    if total_stages == 0:
        print("[train-tree] All branches are up-to-date and router calibration is skipped. Nothing to do.", flush=True)
        return 0

    devices = _parse_devices(merged.get("devices"), str(merged["device"]))
    primary_device = devices[0]
    use_multi_gpu = len(devices) >= 2 and len(runnable_branches) >= 2

    lora_r = int(merged["lora_r"])
    lora_alpha = float(merged["lora_alpha"]) if merged["lora_alpha"] is not None else float(lora_r)
    negatives_path = split_dir / "prosa_neg.jsonl"

    boost_hard = bool(getattr(args, "boost_hard_examples", True))
    hard_boost_w = float(getattr(args, "hard_boost_weight", 3.0) or 3.0)
    cdnv_w = float(getattr(args, "cdnv_loss_weight", 0.0) or 0.0)
    lp_ratio = float(getattr(args, "lora_plus_ratio", 4.0) or 4.0)
    exact_w4 = bool(getattr(args, "exact_w4_quant", True))
    asvd_energy = float(getattr(args, "asvd_energy", 0.0) or 0.0)
    codi_distill_w = float(getattr(args, "codi_distill_weight", 0.0) or 0.0)
    codi_distill_min_w = float(getattr(args, "codi_distill_min_weight", -1.0))
    permute_state = bool(getattr(args, "permute_state_lists", False))
    entropy_focus = bool(getattr(args, "entropy_value_focus", False))
    min_floor = float(getattr(args, "minority_floor", 1.0) or 1.0)
    use_readout_adapter = bool(getattr(args, "readout_adapter", False))
    readout_r = int(getattr(args, "readout_rank", 32) or 32)

    if use_multi_gpu:
        stage_names = ["entrenar_ramas"] + (["router"] if train_router_flag else [])
        print(f"@@TP pasos={','.join(stage_names)}", flush=True)
        print(
            f"@@TP fase=entrenar_ramas detalle=\"Parallel training {len(runnable_branches)} branch(es) across {len(devices)} GPUs ({','.join(devices)})\"",
            flush=True,
        )
        print(
            f"@@TP hecho=0 total={len(runnable_branches)} unidad=ramas detalle=\"Launching {len(runnable_branches)} branches on {len(devices)} GPUs\"",
            flush=True,
        )
        print(
            f"[train-tree] Multi-GPU mode: {len(runnable_branches)} branch(es) across {len(devices)} GPUs ({', '.join(devices)})",
            flush=True,
        )

        dev_queue: queue.Queue[str] = queue.Queue()
        for d in devices:
            dev_queue.put(d)
        state_lock = threading.Lock()
        completed_branches = 0
        failures: list[tuple[str, str, int, str]] = []
        cli_script = str(Path(__file__).resolve())

        def _run_branch_worker(branch: str) -> None:
            nonlocal completed_branches
            dev = dev_queue.get()
            try:
                data_file = split_dir / f"{branch}.jsonl"
                parent_branch, tree_depth = compute_tree_depth(branch, branches_meta)
                recipe = _branch_recipe(
                    branches_meta.get(branch) or {}, str(merged["profile"]), float(merged["epochs"]), asvd_energy, entropy_focus
                )
                out_tp = toolpacks_dir / f"{branch}.toolpack"
                cmd_tp = [
                    sys.executable,
                    "-u",
                    cli_script,
                    "toolpack",
                    "--base",
                    str(merged["base_model"]),
                    "--bacodi",
                    bacodi,
                    "--branch",
                    branch,
                    "--parent",
                    parent_branch,
                    "--tree-depth",
                    str(tree_depth),
                    "--data",
                    str(data_file),
                    "--output",
                    str(out_tp),
                    "--pack-mode",
                    recipe["pack_mode"],
                    "--description",
                    recipe["description"],
                    "--fact-token-weight",
                    str(recipe["fact_token_weight"]),
                    "--profile",
                    recipe["profile"],
                    "--lora-r",
                    str(lora_r),
                    "--lora-alpha",
                    str(lora_alpha),
                    "--epochs",
                    str(recipe["epochs"]),
                    "--lr",
                    str(float(merged["lr"])),
                    "--boost-hard-examples" if boost_hard else "--no-boost-hard-examples",
                    "--hard-boost-weight",
                    str(hard_boost_w),
                    "--cdnv-loss-weight",
                    str(cdnv_w),
                    "--lora-plus-ratio",
                    str(lp_ratio),
                    "--exact-w4-quant" if exact_w4 else "--no-exact-w4-quant",
                    "--asvd-energy",
                    str(recipe["asvd_energy"]),
                    "--codi-distill-weight",
                    str(codi_distill_w),
                    "--codi-distill-min-weight",
                    str(codi_distill_min_w),
                    "--permute-state-lists" if permute_state else "--no-permute-state-lists",
                    "--entropy-value-focus" if recipe["entropy_value_focus"] else "--no-entropy-value-focus",
                    "--minority-floor",
                    str(min_floor),
                    "--readout-adapter" if use_readout_adapter else "--no-readout-adapter",
                    "--readout-rank",
                    str(readout_r),
                    "--device",
                    dev,
                ]
                if negatives_path.is_file():
                    cmd_tp.extend(["--negatives", str(negatives_path)])

                print(f"[train-tree] [{dev}] Starting branch '{branch}' -> {out_tp.name}", flush=True)
                proc = subprocess.Popen(
                    cmd_tp,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.STDOUT,
                    text=True,
                    bufsize=1,
                )
                out_lines: list[str] = []
                last_ping = 0.0
                assert proc.stdout is not None
                for raw_l in proc.stdout:
                    ln = raw_l.rstrip("\r\n")
                    out_lines.append(ln)
                    now_t = time.monotonic()
                    if ln.startswith("@@TP fase=") or ln.startswith("@@TP resultado=") or (
                        ln.startswith("@@TP hecho=") and (now_t - last_ping >= 15.0)
                    ):
                        last_ping = now_t
                        with state_lock:
                            print(f"[train-tree] [{dev}] {branch} | {ln.replace('@@TP ', '')}", flush=True)
                rc_child = proc.wait()
                out_text = "\n".join(out_lines)
                with state_lock:
                    if rc_child != 0:
                        tail = "\n".join(out_lines[-40:])
                        failures.append((branch, dev, rc_child, tail))
                        print(f"[train-tree] [{dev}] FAILED branch '{branch}' (rc={rc_child}):\n{tail}", flush=True)
                    else:
                        fp = compute_branch_fingerprint(branch, tree_spec, tools_schema, split_dir, bacodi)
                        save_branch_fingerprint(toolpacks_dir, branch, fp)
                        completed_branches += 1
                        print(f"[train-tree] [{dev}] Completed '{branch}' (fp={fp})", flush=True)
                        print(
                            f"@@TP hecho={completed_branches} total={len(runnable_branches)} unidad=ramas detalle=\"Completed {branch}.toolpack ({dev})\"",
                            flush=True,
                        )
            finally:
                dev_queue.put(dev)

        with concurrent.futures.ThreadPoolExecutor(max_workers=len(devices)) as ex:
            futs = [ex.submit(_run_branch_worker, b) for b in runnable_branches]
            for fut in concurrent.futures.as_completed(futs):
                fut.result()

        if failures:
            failed_list = ", ".join(f"{b}@{d}(rc={rc})" for b, d, rc, _ in failures)
            print(f"[train-tree] Aborting before router calibration; {len(failures)} branch(es) failed: {failed_list}", flush=True)
            print(f"@@TP resultado=\"MAL train-tree: failed branches {failed_list}\"", flush=True)
            return failures[0][2] or 1
    else:
        stage_names = [f"train:{b}" for b in runnable_branches] + (["router"] if train_router_flag else [])
        print(f"@@TP pasos={','.join(stage_names)}", flush=True)

        for idx, branch in enumerate(runnable_branches):
            data_file = split_dir / f"{branch}.jsonl"
            parent_branch, tree_depth = compute_tree_depth(branch, branches_meta)
            recipe = _branch_recipe(
                branches_meta.get(branch) or {}, str(merged["profile"]), float(merged["epochs"]), asvd_energy, entropy_focus
            )
            out_tp = toolpacks_dir / f"{branch}.toolpack"
            print(f"@@TP fase=train:{branch} detalle=\"Training {branch}.toolpack\"", flush=True)
            print(f"@@TP hecho={idx} total={total_stages} unidad=ramas detalle=\"Training {branch}.toolpack\"", flush=True)

            tpcfg = ToolpackTrainConfig(
                base_model=str(merged["base_model"]),
                bacodi_path=bacodi,
                branch_name=branch,
                parent_branch=parent_branch,
                tree_depth=tree_depth,
                data_path=str(data_file),
                negatives_path=str(negatives_path) if negatives_path.is_file() else "",
                output_path=str(out_tp),
                pack_mode=recipe["pack_mode"],
                description=recipe["description"],
                fact_token_weight=recipe["fact_token_weight"],
                profile=recipe["profile"],
                lora_r=lora_r,
                lora_alpha=lora_alpha,
                epochs=recipe["epochs"],
                lr=float(merged["lr"]),
                boost_hard_examples=boost_hard,
                hard_boost_weight=hard_boost_w,
                cdnv_loss_weight=cdnv_w,
                lora_plus_ratio=lp_ratio,
                exact_w4_quant=exact_w4,
                asvd_energy=recipe["asvd_energy"],
                codi_distill_weight=codi_distill_w,
                codi_distill_min_weight=codi_distill_min_w,
                permute_state_lists=permute_state,
                entropy_value_focus=recipe["entropy_value_focus"],
                minority_floor=min_floor,
                readout_adapter=use_readout_adapter,
                readout_rank=readout_r,
                device=primary_device,
            )
            train_toolpack(tpcfg)
            fp = compute_branch_fingerprint(branch, tree_spec, tools_schema, split_dir, bacodi)
            save_branch_fingerprint(toolpacks_dir, branch, fp)
            print(f"[train-tree] Saved fingerprint for '{branch}': {fp}", flush=True)

    if train_router_flag:
        router_cal = split_dir / "router_cal.jsonl"
        if router_cal.is_file():
            print(f"@@TP fase=router detalle=\"Calibrating joint router & MlpRouterTree\"", flush=True)
            print(f"@@TP hecho={len(runnable_branches)} total={total_stages} unidad=ramas detalle=\"Calibrating routers\"", flush=True)
            train_router(
                RouterTrainConfig(
                    base_model=str(merged["base_model"]),
                    bacodi_path=bacodi,
                    toolpacks=[str(toolpacks_dir)],
                    data_path=str(router_cal),
                    device=primary_device,
                )
            )
            router_tree_script = Path(__file__).resolve().parent / "train_mlp_router_tree.py"
            if router_tree_script.is_file():
                rt_type = str(getattr(args, "router_type", "mproto") or "mproto")
                cmd_rt = [
                    sys.executable,
                    "-u",
                    str(router_tree_script),
                    "--bacodi",
                    bacodi,
                    "--tree-spec",
                    str(tree_spec_path),
                    "--data",
                    str(router_cal),
                    "--out-dir",
                    str(routers_dir),
                    "--tokenizer",
                    str(merged["base_model"]),
                    "--router-type",
                    rt_type,
                    "--route-layer",
                    str(int(getattr(args, "route_layer", 31) or 31)),
                    "--fisher-lda" if bool(getattr(args, "fisher_lda", True)) else "--no-fisher-lda",
                    "--clean-intent" if bool(getattr(args, "clean_intent", False)) else "--no-clean-intent",
                    "--device",
                    primary_device,
                ]
                if rt_type == "mproto":
                    cmd_rt.append("--dual-anytime" if bool(getattr(args, "dual_anytime", True)) else "--no-dual-anytime")
                proc = subprocess.run(cmd_rt, check=False)
                if proc.returncode != 0:
                    return proc.returncode

    print(f"@@TP hecho={total_stages} total={total_stages} unidad=ramas detalle=\"Training complete\"", flush=True)
    print(f"@@TP resultado=\"ok train-tree: {len(runnable_branches)} branch(es) trained\"", flush=True)
    return 0


def _cmd_hardware(args: argparse.Namespace) -> int:
    hw = detect_hardware(Path(args.workdir), repo_root=ROOT)
    if args.as_json:
        print(json.dumps(hw, ensure_ascii=False, indent=2), flush=True)
    else:
        gpus = hw["gpus"]
        gpu_s = ", ".join(f"{g['name']} ({g['vram_total_gb']} GB)" for g in gpus) if gpus else ("MPS" if hw["mps"] else "CPU-only")
        avail = [k for k, v in hw["backends"].items() if v["available"]]
        rec = hw["recommended"]
        print(f"GPU:      {gpu_s}")
        print(f"CPU/RAM:  {hw['cpu']['cores']} cores | {hw['ram']['total_gb']} GB RAM ({hw['ram']['available_gb']} GB avail)")
        print(f"Disk:     {hw['disk']['free_gb']} GB free / {hw['disk']['total_gb']} GB")
        print(f"Backends: {', '.join(avail) if avail else 'none compiled'}")
        print(f"Rec:      {rec['base_model']} | profile={rec['profile']} r={rec['lora_r']} device={rec['device']} ({rec['eta_hint']})")
    return 0


def _cmd_import_csv(args: argparse.Namespace) -> int:
    csv_path = Path(args.csv).expanduser()
    if not csv_path.is_file():
        raise SystemExit(f"import-csv: file not found: {csv_path}")
    tools_schema, tree_spec = parse_csv_to_specs(csv_path.read_text(encoding="utf-8"))
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "tools_schema.json").write_text(json.dumps(tools_schema, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    (out_dir / "tree_spec.json").write_text(json.dumps(tree_spec, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    summary = {"ok": True, "output_dir": str(out_dir), "branch_count": len(tree_spec.get("branches") or {}), "tool_count": len(tools_schema)}
    if args.as_json:
        print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)
    else:
        print(f"[import-csv] Wrote {summary['branch_count']} branches, {summary['tool_count']} tools -> {out_dir}", flush=True)
    return 0


def _cmd_export_csv(args: argparse.Namespace) -> int:
    sc_path = Path(args.tools_schema_json)
    ts_path = Path(args.tree_spec_json)
    tools_schema = json.loads(sc_path.read_text(encoding="utf-8")) if sc_path.is_file() else []
    tree_spec = json.loads(ts_path.read_text(encoding="utf-8")) if ts_path.is_file() else {"branches": {}}
    csv_text = export_specs_to_csv(tools_schema, tree_spec)
    if args.output_csv:
        out = Path(args.output_csv)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(csv_text, encoding="utf-8")
        print(f"[export-csv] Wrote {out}", flush=True)
    else:
        sys.stdout.write(csv_text)
    return 0


def _cmd_design_tree(args: argparse.Namespace) -> int:
    res = design_tree_from_prompt(
        args.prompt,
        language=args.language,
        api_base=args.api_base,
        model=args.model,
        api_key=args.api_key,
    )
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "tree_spec.json").write_text(json.dumps(res["tree_spec"], indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    (out_dir / "tools_schema.json").write_text(json.dumps(res["tools_schema"], indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    if args.as_json:
        print(json.dumps(res, ensure_ascii=False, indent=2), flush=True)
    else:
        n_b = len((res["tree_spec"].get("branches") or {}))
        n_t = len(res["tools_schema"])
        print(f"[design-tree] source={res['source']} | {n_b} branches, {n_t} tools -> {out_dir}", flush=True)
        if res.get("teacher_note"):
            print(f"[design-tree] {res['teacher_note']}", flush=True)
    return 0


def _cmd_cdnv_fix(args: argparse.Namespace) -> int:
    ts_path = Path(args.tree_spec_json)
    sc_path = Path(args.tools_schema_json)
    tree_spec = json.loads(ts_path.read_text(encoding="utf-8")) if ts_path.is_file() else {"branches": {}}
    tools_schema = json.loads(sc_path.read_text(encoding="utf-8")) if sc_path.is_file() else []
    ba = str(args.branch_a or "").strip()
    bb = str(args.branch_b or "").strip()
    cdnv_val = args.cdnv
    if (not ba or not bb) and Path(args.cdnv_report).is_file():
        rep = json.loads(Path(args.cdnv_report).read_text(encoding="utf-8"))
        worst = (rep.get("worst_pairs") or [])
        if worst:
            top = worst[0]
            ba = ba or str(top.get("a") or top.get("class_a") or "")
            bb = bb or str(top.get("b") or top.get("class_b") or "")
            if cdnv_val is None:
                cdnv_val = float(top.get("cdnv_dir") or top.get("cdnv") or 0.0)
    if not ba or not bb:
        raise SystemExit("cdnv-fix: specify --branch-a and --branch-b (or provide a --cdnv-report with worst_pairs)")
    suggestion = suggest_cdnv_fix(
        ba,
        bb,
        float(cdnv_val or 0.0),
        tree_spec,
        tools_schema,
        force_action=args.force_action,
        api_base=args.api_base,
        model=args.model,
        api_key=args.api_key,
    )
    out: dict[str, Any] = {"pair": [ba, bb], "suggestion": suggestion}
    if args.apply:
        applied = apply_cdnv_fix(
            str(suggestion.get("action") or ""),
            ba,
            bb,
            ts_path,
            sc_path,
            parent_name=str(suggestion.get("parent_name") or ""),
            rewritten_descriptions=suggestion.get("rewritten_descriptions") or {},
        )
        out["applied"] = applied
    if args.as_json:
        print(json.dumps(out, ensure_ascii=False, indent=2), flush=True)
    else:
        print(f"[cdnv-fix] pair=({ba}, {bb}) action={suggestion.get('action')} source={suggestion.get('source')}")
        print(f"  reason: {suggestion.get('reason')}")
        if out.get("applied"):
            print(f"  applied: {out['applied']['message']}")
    return 0


def _cmd_diagnose_eval(args: argparse.Namespace) -> int:
    ev_path = Path(args.eval_report)
    if not ev_path.is_file():
        raise SystemExit(f"diagnose-eval: file not found: {ev_path}")
    ev = json.loads(ev_path.read_text(encoding="utf-8"))
    cdnv = json.loads(Path(args.cdnv_report).read_text(encoding="utf-8")) if Path(args.cdnv_report).is_file() else {}
    split = json.loads(Path(args.split_summary).read_text(encoding="utf-8")) if Path(args.split_summary).is_file() else {}
    ts = json.loads(Path(args.tree_spec_json).read_text(encoding="utf-8")) if Path(args.tree_spec_json).is_file() else {}
    res = diagnose_eval_report(
        ev,
        cdnv_report=cdnv,
        split_summary=split,
        tree_spec=ts,
        base_model=args.base_model,
        language=args.language,
        api_base=args.api_base,
        model=args.model,
        api_key=args.api_key,
    )
    if args.as_json:
        print(json.dumps(res, ensure_ascii=False, indent=2), flush=True)
    else:
        print(f"[diagnose-eval] source={res.get('source')}")
        print(f"Overall: {res.get('overall_diagnosis')}")
        for b in res.get("branch_advice") or []:
            print(f"  - {b['branch']} [{b['bottleneck']}]: {b['diagnosis']}")
            for rc in b.get("recommended_changes") or []:
                print(f"      * Step {rc['step']} {rc['param']}: {rc['from']} -> {rc['to']} ({rc['why']})")
        if res.get("quick_apply"):
            print(f"Quick apply: {json.dumps(res['quick_apply'], ensure_ascii=False)}")
    return 0


def _cmd_manifest(args: argparse.Namespace, cfg_dict: dict[str, Any]) -> int:
    _run_manifest_build(args, cfg_dict, default_revision="main")
    return 0


def _cmd_publish_hf(args: argparse.Namespace, cfg_dict: dict[str, Any]) -> int:
    release_version = str(getattr(args, "release_version", None) or (cfg_dict.get("hub") or {}).get("release_version") or "v1.0.0")
    out_dir, manifest, repo_id = _run_manifest_build(args, cfg_dict, default_revision=release_version)
    if not (getattr(args, "repo_id", None) or (cfg_dict.get("hub") or {}).get("repo_id")):
        raise SystemExit("publish-hf: missing --repo-id (e.g. user/my-codi-model)")

    rel_entry = (manifest.get("releases") or {}).get(release_version) or (manifest.get("releases") or {}).get("latest") or {}
    tp_tags: dict[str, str] | list[str] = (
        dict(rel_entry.get("toolpacks") or {}) if getattr(args, "tag_toolpacks", True) else []
    )
    planned_tags = ([release_version] if release_version != "main" else []) + [
        f"tp/{b}-{v}" for b, v in sorted((tp_tags if isinstance(tp_tags, dict) else {}).items())
    ]

    if getattr(args, "dry_run", False):
        print(
            json.dumps(
                {
                    "dry_run": True,
                    "repo_id": repo_id,
                    "local_dir": str(out_dir),
                    "release_version": release_version,
                    "private": bool(args.private),
                    "create_repo": bool(args.create_repo),
                    "planned_tags": planned_tags,
                },
                ensure_ascii=False,
                indent=2,
            ),
            flush=True,
        )
        return 0

    client = CodiHubClient(token=getattr(args, "token", None))
    res = client.publish_to_hf(
        repo_id=repo_id,
        local_dir=out_dir,
        release_version=release_version,
        toolpack_tags=tp_tags,
        create_repo=bool(args.create_repo),
        private=bool(args.private),
        token=getattr(args, "token", None),
        commit_message=getattr(args, "commit_message", None),
    )
    print(json.dumps(res, ensure_ascii=False, indent=2), flush=True)
    return 0


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    cfg_path = getattr(args, "config", None) or getattr(args, "root_config", None)
    cfg_dict = load_json_config(cfg_path)

    if args.command == "hardware":
        return _cmd_hardware(args)

    if args.command == "import-csv":
        return _cmd_import_csv(args)

    if args.command == "export-csv":
        return _cmd_export_csv(args)

    if args.command == "design-tree":
        return _cmd_design_tree(args)

    if args.command == "cdnv-fix":
        return _cmd_cdnv_fix(args)

    if args.command == "diagnose-eval":
        return _cmd_diagnose_eval(args)

    if args.command == "inspect":
        return _cmd_inspect(args, cfg_dict)

    if args.command == "split-tree":
        return _cmd_split_tree(args, cfg_dict)

    if args.command == "cdnv":
        return _cmd_cdnv(args, cfg_dict)

    if args.command == "mini-encoder":
        return _cmd_mini_encoder(args)

    if args.command == "train":
        tcfg = _build_train_config(args, cfg_dict)
        train_lora(tcfg)
        return 0

    if args.command == "export":
        ecfg = _build_export_config(args, cfg_dict)
        export_bacodi_profiles(ecfg)
        return 0

    if args.command == "mtp":
        mcfg = _build_mtp_config(args, cfg_dict)
        train_mtp_head(mcfg)
        return 0

    if args.command == "prepare-base":
        pbcfg = _build_prepare_base_config(args, cfg_dict)
        prepare_base_model(pbcfg)
        return 0

    if args.command == "pretune-k4":
        from tools.train.train_codi_base_router import train_codi_k_base
        train_codi_k_base(
            base_model=args.base,
            train_data=args.data,
            eval_data=args.eval_data or None,
            out_dir=args.out_dir,
            codi_k=args.codi_k,
            route_layer=args.route_layer,
            layer_start=args.layer_start,
            layer_end=args.layer_end,
            lora_r=args.lora_r,
            lora_plus_ratio=args.lora_plus_ratio,
            use_rslora=args.use_rslora,
            epochs=args.epochs,
            micro_batch=args.micro_batch,
            grad_accum=args.grad_accum,
            lr=args.lr,
            cdnv_weight=args.cdnv_weight,
            kurtosis_weight=args.kurtosis_weight,
            kl_anchor_weight=args.kl_anchor_weight,
            rce_weight=args.rce_weight,
            clean_intent=args.clean_intent,
            export_bacodi=args.export_bacodi,
            model_prefix=args.model_prefix,
            profiles=args.profiles,
            device=args.device,
            seed=args.seed,
        )
        return 0

    if args.command == "tree-status":
        return _cmd_tree_status(args, cfg_dict)

    if args.command == "train-tree":
        return _cmd_train_tree(args, cfg_dict)

    if args.command == "toolpack":
        tpcfg = _build_toolpack_config(args, cfg_dict)
        train_toolpack(tpcfg)
        return 0

    if args.command == "router":
        rcfg = _build_router_config(args, cfg_dict)
        train_router(rcfg)
        return 0

    if args.command == "manifest":
        return _cmd_manifest(args, cfg_dict)

    if args.command == "publish-hf":
        return _cmd_publish_hf(args, cfg_dict)

    if args.command == "all":
        tcfg = _build_train_config(args, cfg_dict)
        print("=== [1/3] INSPECT ===", flush=True)
        stats = inspect_corpus(tcfg.data_path, prefer_codi=(tcfg.codi_steps > 0), bake_tools=tcfg.bake_tools)
        print(stats.format_report(), flush=True)

        print("\n=== [2/3] TRAIN ===", flush=True)
        adapter_out = train_lora(tcfg)

        print("\n=== [3/3] EXPORT ===", flush=True)
        ecfg = _build_export_config(args, cfg_dict, adapter_override=str(adapter_out))
        exported = export_bacodi_profiles(ecfg)

        with_mtp = bool(args.with_mtp or (isinstance(cfg_dict.get("mtp"), dict) and cfg_dict["mtp"].get("enabled")))
        if with_mtp:
            print("\n=== [4/4] MTP (experimental) ===", flush=True)
            mcfg = _build_mtp_config(args, cfg_dict, adapter_override=str(adapter_out), exported_bacodi=exported)
            train_mtp_head(mcfg)
        return 0

    raise SystemExit(f"Unknown command: {args.command}")


if __name__ == "__main__":
    raise SystemExit(main())
