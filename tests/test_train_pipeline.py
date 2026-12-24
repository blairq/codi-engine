#!/usr/bin/env python3
"""Smoke & contract tests for the generic codi-engine training/export suite.

Phases (with linear @@TP progress):
  1. py_compile      Compile-check every module in tools/train/.
  2. cli_help        Verify codi_train.py --help and every subcommand --help.
  3. inspect_corpus  Test mixed Format A + Format B JSONL corpus, inspect CLI,
                     common prefix detection, example_config.json merging, and
                     domain-agnosticism (zero forbidden domain strings).
"""
from __future__ import annotations

import json
import py_compile
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TRAIN_DIR = ROOT / "tools" / "train"
CLI = TRAIN_DIR / "codi_train.py"

if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def tp(msg: str) -> None:
    print(f"@@TP {msg}", flush=True)


def step_py_compile() -> None:
    tp('fase=py_compile tope=30 detalle="Compiling all modules in tools/train/"')
    py_files = sorted(TRAIN_DIR.glob("*.py"))
    assert len(py_files) >= 6, f"Expected >= 6 python files in {TRAIN_DIR}, found {len(py_files)}"
    for idx, f in enumerate(py_files, start=1):
        py_compile.compile(str(f), doraise=True)
        tp(f'hecho={idx} total={len(py_files)} unidad=archivos detalle="{f.name}"')
    tp(f'resultado="ok py_compile: {len(py_files)} files"')


def step_cli_help() -> None:
    tp('fase=cli_help tope=30 detalle="Checking CLI --help for codi_train.py and all subcommands"')
    cmds = [
        [sys.executable, str(CLI), "--help"],
        [sys.executable, str(CLI), "inspect", "--help"],
        [sys.executable, str(CLI), "train", "--help"],
        [sys.executable, str(CLI), "export", "--help"],
        [sys.executable, str(CLI), "mtp", "--help"],
        [sys.executable, str(CLI), "all", "--help"],
    ]
    for idx, cmd in enumerate(cmds, start=1):
        res = subprocess.run(cmd, capture_output=True, text=True, check=False)
        assert res.returncode == 0, f"Command failed ({res.returncode}): {cmd}\nstderr={res.stderr}"
        assert "usage:" in res.stdout.lower(), f"Missing usage header in {cmd}"
        label = cmd[2] if len(cmd) > 3 else "--help"
        tp(f'hecho={idx} total={len(cmds)} unidad=casos detalle="help {label}"')
    tp(f'resultado="ok cli_help: {len(cmds)} commands"')


def step_inspect_corpus() -> None:
    tp('fase=inspect_corpus tope=30 detalle="Testing synthetic Format A+B corpus, prefix detection, and config"')
    from tools.train.codi_train import load_json_config, merge_config_and_cli
    from tools.train.dataset import detect_common_prefix, inspect_corpus

    sys_prefix = (
        "<|im_start|>system\n"
        "You are a generic assistant with tools: ping, status, help.<|im_end|>\n"
        "<|im_start|>user\n"
    )

    train_rows = [
        # Format A (standard kind=tool + think)
        {
            "prompt": f"{sys_prefix}check server status<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n",
            "completion": "<tool_call>\n<function=status>\n</function>\n</tool_call><|im_end|>",
            "kind": "tool",
            "think": "User asks for status -> call status()",
        },
        # Format A (legacy tipo=charla compatibility)
        {
            "prompt": f"{sys_prefix}hello there<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n",
            "completion": "Hello! How can I help you today?<|im_end|>",
            "tipo": "charla",
        },
        # Format B (OpenAI messages -> prose)
        {
            "messages": [
                {"role": "system", "content": "You are a generic assistant with tools: ping, status, help."},
                {"role": "user", "content": "explain how ping works"},
                {"role": "assistant", "content": "Ping sends an ICMP echo request to verify host reachability."},
            ],
            "kind": "prose",
        },
        # Format A (legacy tipo=derivar -> other)
        {
            "prompt": f"{sys_prefix}transfer to billing<|im_end|>\n<|im_start|>assistant\n",
            "completion": "Delegating to another specialist.<|im_end|>",
            "tipo": "derivar",
        },
    ]

    val_rows = [
        # Format B (OpenAI messages -> tool inferred from <tool_call>)
        {
            "messages": [
                {"role": "system", "content": "You are a generic assistant with tools: ping, status, help."},
                {"role": "user", "content": "ping host alpha"},
                {
                    "role": "assistant",
                    "content": "<think>Call ping</think><tool_call>\n<function=ping><parameter=host>alpha</parameter></function>\n</tool_call>",
                },
            ]
        }
    ]

    total_checks = 4
    with tempfile.TemporaryDirectory(prefix="codi_train_test_") as tmp:
        tmp_dir = Path(tmp)
        (tmp_dir / "train.jsonl").write_text(
            "\n".join(json.dumps(r, ensure_ascii=False) for r in train_rows) + "\n", encoding="utf-8"
        )
        (tmp_dir / "val.jsonl").write_text(
            "\n".join(json.dumps(r, ensure_ascii=False) for r in val_rows) + "\n", encoding="utf-8"
        )

        # Check 1: Python API inspect_corpus + detect_common_prefix
        stats = inspect_corpus(tmp_dir)
        assert stats.total_examples == 5, f"Expected 5 examples, got {stats.total_examples}"
        assert stats.train_examples == 4 and stats.val_examples == 1
        assert stats.kinds == {"tool": 2, "prose": 2, "knowledge": 0, "other": 1}, f"Unexpected kinds: {stats.kinds}"
        assert stats.with_think == 2, f"Expected 2 examples with think, got {stats.with_think}"
        assert stats.common_prefix_chars == len(sys_prefix), (
            f"Prefix mismatch: {stats.common_prefix_chars} != {len(sys_prefix)}"
        )
        assert detect_common_prefix([r["prompt"] for r in train_rows if "prompt" in r]) == sys_prefix
        tp(f'hecho=1 total={total_checks} unidad=casos detalle="Python API inspect_corpus OK"')

        # Check 2: CLI codi_train.py inspect --json
        res = subprocess.run(
            [sys.executable, str(CLI), "inspect", str(tmp_dir), "--json"],
            capture_output=True,
            text=True,
            check=False,
        )
        assert res.returncode == 0, f"inspect CLI failed: {res.stderr}"
        parsed = json.loads(res.stdout)
        assert parsed["total_examples"] == 5
        assert parsed["common_prefix_chars"] == len(sys_prefix)
        assert parsed["kinds"]["tool"] == 2 and parsed["kinds"]["prose"] == 2
        tp(f'hecho=2 total={total_checks} unidad=casos detalle="CLI inspect --json OK"')

    # Check 3: example_config.json loading + CLI override precedence
    cfg_path = TRAIN_DIR / "example_config.json"
    cfg_dict = load_json_config(str(cfg_path))
    assert cfg_dict["base_model"] == "Qwen/Qwen3.5-4B"
    assert cfg_dict["train"]["codi_steps"] == 4
    merged = merge_config_and_cli(
        cfg_dict,
        "train",
        cli_overrides={"codi_steps": 6, "lr": None},
        defaults={"codi_steps": 0, "lr": 1e-4, "batch_size": 8},
    )
    assert merged["codi_steps"] == 6, "CLI flag must override JSON"
    assert merged["lr"] == 0.0002, "JSON value must override default"
    assert merged["batch_size"] == 16, "JSON batch_size must override default"
    tp(f'hecho=3 total={total_checks} unidad=casos detalle="example_config.json merge OK"')

    # Check 4: Domain-agnosticism check (zero forbidden domain strings in tools/train/)
    forbidden = ("broadcast-appliance", "BA_PERFIL", "vivo6", "huella.json")
    for f in list(TRAIN_DIR.glob("*.py")) + [cfg_path]:
        txt = f.read_text(encoding="utf-8")
        for bad in forbidden:
            assert bad not in txt, f"Forbidden domain reference {bad!r} found in {f}"
    tp(f'hecho=4 total={total_checks} unidad=casos detalle="Domain-agnosticism verified"')
    tp('resultado="ok inspect_corpus: all 4 checks passed"')


def main() -> int:
    tp("pasos=py_compile,cli_help,inspect_corpus")
    step_py_compile()
    step_cli_help()
    step_inspect_corpus()
    print("[test_train_pipeline] ALL PASSED", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
