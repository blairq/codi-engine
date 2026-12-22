#!/usr/bin/env python3
"""Unified CLI orchestrator for codi-engine training & .bacodi export.

Subcommands:
  inspect  Analyze a JSONL corpus file or directory (counts, kinds, common prefix).
  train    Train a LoRA adapter (standard SFT or real CODI with --codi-steps K).
  export   Export one or more .bacodi profiles (default: w4_lm8_g32,e8_mlp_w3_gdn).
  mtp      Train an experimental recursive MTP prose head (opt-in).
  all      Run inspect -> train -> export (and -> mtp only with --with-mtp).

All subcommands accept `--config path/to/config.json`; explicit CLI flags always
override values from the JSON config file.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Optional, Sequence

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tools.train.dataset import inspect_corpus
from tools.train.exporter_bacodi import ExportConfig, export_bacodi_profiles
from tools.train.trainer_codi import TrainConfig, train_lora
from tools.train.trainer_mtp import MtpConfig, train_mtp_head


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


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    cfg_path = getattr(args, "config", None) or getattr(args, "root_config", None)
    cfg_dict = load_json_config(cfg_path)

    if args.command == "inspect":
        return _cmd_inspect(args, cfg_dict)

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
