#!/usr/bin/env python3
"""CPU-only verification suite for Tool Tree corpus generation, deduplication,
zero-leakage split-tree partitioning, directional CDNV diagnostics, and minimal example.

Phases (with linear @@TP progress):
  1. gen_offline   Verify gen_corpus.py --offline-template (EN & ES) on examples/train_minimal.
  2. dedup_jaccard Verify exact & near-duplicate n-gram Jaccard deduplication.
  3. split_tree    Verify codi_train.py split-tree (0 leakage, <tools> strip, missing-param cap,
                   hierarchical branches, router_cal strictly from train).
  4. cdnv_audit    Verify compute_directional_cdnv (<0.03 separated vs >0.15 colliding) +
                   codi_train.py cdnv CLI on CPU .npz latents.
  5. minimal_e2e   Run examples/train_minimal/run_minimal.sh end-to-end + agnosticism/KaTeX check.
"""
from __future__ import annotations

import json
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
TRAIN_DIR = ROOT / "tools" / "train"
CLI = TRAIN_DIR / "codi_train.py"
GEN_CLI = TRAIN_DIR / "gen_corpus.py"
MINIMAL_DIR = ROOT / "examples" / "train_minimal"

if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tools.train.corpus_tools import (
    branch_to_filename,
    compute_directional_cdnv,
    deduplicate_by_jaccard,
    extract_called_functions,
    normalize_text_for_dedup,
    split_corpus_for_tree,
)
from tools.train.dataset import extract_user_text


def tp(msg: str) -> None:
    print(f"@@TP {msg}", flush=True)


def _read_jsonl(path: Path) -> list[dict]:
    rows = []
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def step_gen_offline() -> None:
    tp('fase=gen_offline tope=30 detalle="Testing gen_corpus.py --offline-template on train_minimal"')
    total = 3
    with tempfile.TemporaryDirectory(prefix="codi_gen_test_") as tmp:
        tmp_p = Path(tmp)

        # 1. English offline generation with disjoint eval split
        en_train = tmp_p / "en_train.jsonl"
        en_eval = tmp_p / "en_eval.jsonl"
        res_en = subprocess.run(
            [
                sys.executable,
                str(GEN_CLI),
                "--tools-schema",
                str(MINIMAL_DIR / "tools_schema.json"),
                "--output",
                str(en_train),
                "--eval-out",
                str(en_eval),
                "--eval-ratio",
                "0.2",
                "--language",
                "en",
                "--offline-template",
                "--per-tool",
                "12",
                "--missing-per-tool",
                "4",
                "--escalate-count",
                "10",
                "--prose-count",
                "16",
                "--missing-param-fn",
                "ask_clarification",
                "--escalate-fn",
                "escalate",
                "--seed",
                "42",
                "--json",
            ],
            capture_output=True,
            text=True,
            check=False,
        )
        assert res_en.returncode == 0, f"gen_corpus.py (en) failed:\n{res_en.stderr}\n{res_en.stdout}"
        assert "@@TP fase=generar_tools" in res_en.stdout
        assert "@@TP hecho=" in res_en.stdout

        tr_rows = _read_jsonl(en_train)
        ev_rows = _read_jsonl(en_eval)
        assert len(tr_rows) > 40 and len(ev_rows) >= 8

        all_en = tr_rows + ev_rows
        cats = {r["category"] for r in all_en}
        assert {"tool", "missing_param", "escalate", "prose"}.issubset(cats), f"Missing core categories: {cats}"
        assert cats.issubset({"tool", "missing_param", "missing_state_entity", "escalate", "prose"}), (
            f"Unexpected categories: {cats}"
        )
        # Verify v2 capacity audit scales with latent dimension D
        from tools.train.gen_corpus import audit_group_capacity

        fake_16 = [{"name": f"t_{i}", "parameters": {"type": "object", "properties": {"a": {"type": "string"}}}} for i in range(16)]
        assert audit_group_capacity(fake_16, model_hidden_size=2048)["overall_severity"] == "high"
        assert audit_group_capacity(fake_16, model_hidden_size=2560)["overall_severity"] == "warn"
        assert audit_group_capacity(fake_16, model_hidden_size=4096)["overall_severity"] == "ok"
        tool_rows = [r for r in all_en if r["category"] == "tool"]
        assert any("State: {" in r["prompt"] for r in tool_rows), "Missing dynamic State: {...} in English prompts"
        assert all("<tool_call>\n<function=" in r["completion"] for r in tool_rows)
        assert all("<tools>" not in r["prompt"] for r in all_en)

        miss_rows = [r for r in all_en if r["category"] == "missing_param"]
        assert len(miss_rows) >= 4
        assert all("<function=ask_clarification>" in r["completion"] for r in miss_rows)
        assert all(r["tool"] in {"audio_set", "audio_mute", "calendar_add", "calendar_list"} for r in miss_rows)

        esc_rows = [r for r in all_en if r["category"] == "escalate"]
        assert len(esc_rows) >= 5
        assert all("<function=escalate>" in r["completion"] for r in esc_rows)

        prose_rows = [r for r in all_en if r["category"] == "prose"]
        assert len(prose_rows) >= 10
        assert all(r["kind"] == "prose" and r["branch"] == "prose" for r in prose_rows)
        tp(f'hecho=1 total={total} unidad=casos detalle="English offline generation OK ({len(all_en)} rows)"')

        # 2. Spanish offline generation verifying Estado: {...} and falta_dato / derivar
        es_out = tmp_p / "es_train.jsonl"
        res_es = subprocess.run(
            [
                sys.executable,
                str(GEN_CLI),
                "--tools-schema",
                str(MINIMAL_DIR / "tools_schema.json"),
                "--output",
                str(es_out),
                "--language",
                "es",
                "--offline-template",
                "--per-tool",
                "6",
                "--missing-per-tool",
                "2",
                "--escalate-count",
                "6",
                "--prose-count",
                "8",
                "--missing-param-fn",
                "falta_dato",
                "--escalate-fn",
                "derivar",
                "--seed",
                "7",
            ],
            capture_output=True,
            text=True,
            check=False,
        )
        assert res_es.returncode == 0, f"gen_corpus.py (es) failed:\n{res_es.stderr}"
        es_rows = _read_jsonl(es_out)
        assert any("Estado: {" in r["prompt"] for r in es_rows if r["category"] == "tool")
        assert any("<function=falta_dato>" in r["completion"] for r in es_rows)
        assert any("<function=derivar>" in r["completion"] for r in es_rows)
        tp(f'hecho=2 total={total} unidad=casos detalle="Spanish offline generation OK ({len(es_rows)} rows)"')

        # 3. CLI --help check
        res_help = subprocess.run([sys.executable, str(GEN_CLI), "--help"], capture_output=True, text=True, check=False)
        assert res_help.returncode == 0 and "--offline-template" in res_help.stdout
        tp(f'hecho=3 total={total} unidad=casos detalle="gen_corpus.py --help OK"')

    tp('resultado="ok gen_offline: EN + ES + CLI verified"')


def step_dedup_jaccard() -> None:
    tp('fase=dedup_jaccard tope=20 detalle="Testing exact & near-duplicate n-gram Jaccard filtering"')
    items = [
        {"prompt": "<|im_start|>user\nSchedule a design review tomorrow at 10:00<|im_end|>\n<|im_start|>assistant\n"},
        # Exact duplicate (case + punctuation variant)
        {"prompt": "<|im_start|>user\nschedule a design review tomorrow at 10:00!<|im_end|>\n<|im_start|>assistant\n"},
        # Near-duplicate (differs by 1 digit / tiny suffix -> high char-3 Jaccard >= 0.85)
        {"prompt": "<|im_start|>user\nSchedule a design review tomorrow at 10:05<|im_end|>\n<|im_start|>assistant\n"},
        # Distinct prompt in same domain
        {"prompt": "<|im_start|>user\nList all calendar meetings for next Friday<|im_end|>\n<|im_start|>assistant\n"},
        # Distinct prompt in another domain
        {"prompt": "<|im_start|>user\nMute the alerts audio channel immediately<|im_end|>\n<|im_start|>assistant\n"},
    ]
    kept, stats = deduplicate_by_jaccard(items, threshold=0.85, ngram_size=3, mode="char")
    assert stats["input"] == 5
    assert stats["removed_exact"] == 1, f"Expected 1 exact dup removed, got {stats}"
    assert stats["removed_near"] == 1, f"Expected 1 near dup removed, got {stats}"
    assert len(kept) == 3, f"Expected 3 distinct items kept, got {len(kept)}"
    tp('hecho=1 total=2 unidad=casos detalle="Char 3-gram dedup OK"')

    # Word n-gram mode check
    kept_word, stats_word = deduplicate_by_jaccard(items, threshold=0.70, ngram_size=2, mode="word")
    assert stats_word["removed_exact"] == 1
    assert stats_word["removed_near"] == 1
    assert len(kept_word) == 3
    tp('hecho=2 total=2 unidad=casos detalle="Word 2-gram dedup OK"')
    tp('resultado="ok dedup_jaccard: char & word modes verified"')


def step_split_tree() -> None:
    tp('fase=split_tree tope=30 detalle="Testing split-tree: 0 leakage, <tools> strip, missing-param cap, hierarchy"')
    total = 4
    with tempfile.TemporaryDirectory(prefix="codi_split_test_") as tmp:
        tmp_p = Path(tmp)

        # Build synthetic train & eval corpora with:
        #   - giant <tools>...</tools> system block to verify automatic stripping
        #   - heavy missing_param_fn (50% raw ratio in audio -> must be capped <= 0.15)
        #   - hierarchical branch devops/git (parent="devops")
        #   - intentional leaked prompt copied from train into eval (must be filtered!)
        #   - intentional duplicate inside eval (must be deduplicated!)
        tree_spec = {
            "branches": {
                "audio": {"parent": "", "tools": ["audio_set", "audio_mute"]},
                "calendar": {"parent": "", "tools": ["calendar_add", "calendar_list"]},
                "devops/git": {"parent": "devops", "tools": ["git_create_branch"]},
                "escalate": {"parent": "", "tools": ["escalate"]},
            }
        }
        spec_path = tmp_p / "tree_spec.json"
        spec_path.write_text(json.dumps(tree_spec), encoding="utf-8")

        def _make_prompt(user_msg: str, with_tools_blob: bool = True) -> str:
            if with_tools_blob:
                return (
                    "<|im_start|>system\nYou have tools:\n<tools>\n{\"name\": \"audio_set\"}\n</tools>"
                    "<|im_end|>\n"
                    f"<|im_start|>user\n{user_msg}<|im_end|>\n<|im_start|>assistant\n"
                )
            return f"<|im_start|>user\n{user_msg}<|im_end|>\n<|im_start|>assistant\n"

        train_rows: list[dict] = []
        # 20 normal audio rows + 20 falta_dato rows referencing audio_set (50% raw missing ratio!)
        for i in range(20):
            train_rows.append(
                {
                    "prompt": _make_prompt(f"Set music volume to {20 + i}"),
                    "completion": f"<tool_call>\n<function=audio_set>\n<parameter=channel>music</parameter>\n<parameter=level>{20 + i}</parameter>\n</function>\n</tool_call><|im_end|>",
                    "kind": "tool",
                    "tool": "audio_set",
                }
            )
            train_rows.append(
                {
                    "prompt": _make_prompt(f"Adjust audio volume please request {i}"),
                    "completion": "<tool_call>\n<function=falta_dato>\n<parameter=missing>level</parameter>\n<parameter=question>What level?</parameter>\n</function>\n</tool_call><|im_end|>",
                    "kind": "tool",
                    "herramienta": "audio_set",  # test legacy Spanish metadata key too!
                }
            )
        # 12 calendar rows
        for i in range(12):
            train_rows.append(
                {
                    "prompt": _make_prompt(f"Add meeting topic {i} on Friday at 10:00"),
                    "completion": f"<tool_call>\n<function=calendar_add>\n<parameter=title>topic {i}</parameter>\n</function>\n</tool_call><|im_end|>",
                    "kind": "tool",
                }
            )
        # 8 hierarchical devops/git rows (Format B OpenAI messages!)
        for i in range(8):
            train_rows.append(
                {
                    "messages": [
                        {"role": "system", "content": "Helper\n<tools>git_create_branch</tools>"},
                        {"role": "user", "content": f"Create git branch feat/item-{i}"},
                        {
                            "role": "assistant",
                            "content": f"<tool_call>\n<function=git_create_branch>\n<parameter=name>feat/item-{i}</parameter>\n</function>\n</tool_call>",
                        },
                    ],
                    "kind": "tool",
                }
            )
        # 6 escalate rows
        for i in range(6):
            train_rows.append(
                {
                    "prompt": _make_prompt(f"Draft multi-region failover plan scenario {i}"),
                    "completion": "<tool_call>\n<function=escalate>\n<parameter=reason>complex_planning</parameter>\n</function>\n</tool_call><|im_end|>",
                    "kind": "tool",
                }
            )
        # 30 prose rows
        for i in range(30):
            train_rows.append(
                {
                    "prompt": _make_prompt(f"Explain concept number {i} in computer science"),
                    "completion": f"Concept {i} is a foundational idea.<|im_end|>",
                    "kind": "prose",
                }
            )

        # Eval rows: unseen examples + 2 intentional leaks from train + 1 internal eval duplicate
        eval_rows = [
            # Unseen audio
            {
                "prompt": _make_prompt("Mute master channel completely right now"),
                "completion": "<tool_call>\n<function=audio_mute>\n<parameter=channel>master</parameter>\n<parameter=muted>true</parameter>\n</function>\n</tool_call><|im_end|>",
                "kind": "tool",
            },
            # Exact duplicate of unseen audio above (must be deduplicated)
            {
                "prompt": _make_prompt("Mute master channel completely right now"),
                "completion": "<tool_call>\n<function=audio_mute>\n<parameter=channel>master</parameter>\n<parameter=muted>true</parameter>\n</function>\n</tool_call><|im_end|>",
                "kind": "tool",
            },
            # Unseen calendar
            {
                "prompt": _make_prompt("List my calendar events for next Tuesday"),
                "completion": "<tool_call>\n<function=calendar_list>\n<parameter=date>next Tuesday</parameter>\n</function>\n</tool_call><|im_end|>",
                "kind": "tool",
            },
            # Unseen devops/git
            {
                "prompt": _make_prompt("Create git branch release/v99"),
                "completion": "<tool_call>\n<function=git_create_branch>\n<parameter=name>release/v99</parameter>\n</function>\n</tool_call><|im_end|>",
                "kind": "tool",
            },
            # Unseen prose
            {
                "prompt": _make_prompt("What is the boiling point of water?"),
                "completion": "Water boils at 100 degrees Celsius at sea level.<|im_end|>",
                "kind": "prose",
            },
            # Intentional LEAK from train audio
            train_rows[0],
            # Intentional LEAK from train prose
            train_rows[-1],
        ]

        tr_path = tmp_p / "train.jsonl"
        ev_path = tmp_p / "eval.jsonl"
        with tr_path.open("w", encoding="utf-8") as fh:
            for r in train_rows:
                fh.write(json.dumps(r) + "\n")
        with ev_path.open("w", encoding="utf-8") as fh:
            for r in eval_rows:
                fh.write(json.dumps(r) + "\n")

        out_dir = tmp_p / "split_out"

        # 1. Run via CLI `codi_train.py split-tree`
        res = subprocess.run(
            [
                sys.executable,
                str(CLI),
                "split-tree",
                "--train",
                str(tr_path),
                "--eval",
                str(ev_path),
                "--tree-spec",
                str(spec_path),
                "--output",
                str(out_dir),
                "--prose-neg-max",
                "15",
                "--router-cal-per-branch",
                "5",
                "--missing-param-fn",
                "falta_dato",
                "--missing-param-max-ratio",
                "0.15",
                "--seed",
                "42",
                "--json",
            ],
            capture_output=True,
            text=True,
            check=False,
        )
        assert res.returncode == 0, f"codi_train.py split-tree failed:\n{res.stderr}\n{res.stdout}"
        assert "@@TP fase=balancear_escribir" in res.stdout
        tp(f'hecho=1 total={total} unidad=casos detalle="CLI split-tree succeeded"')

        # 2. Verify files, <tools> stripping, and hierarchical branch metadata
        audio_rows = _read_jsonl(out_dir / "audio.jsonl")
        cal_rows = _read_jsonl(out_dir / "calendar.jsonl")
        git_rows = _read_jsonl(out_dir / branch_to_filename("devops/git"))
        prosa_neg = _read_jsonl(out_dir / "prosa_neg.jsonl")
        router_cal = _read_jsonl(out_dir / "router_cal.jsonl")
        eval_holdout = _read_jsonl(out_dir / "eval_holdout.jsonl")
        summary = json.loads((out_dir / "split_summary.json").read_text(encoding="utf-8"))

        assert len(cal_rows) == 12
        assert len(git_rows) == 8 and all(r.get("parent") == "devops" for r in git_rows)
        assert len(prosa_neg) == 15  # capped at --prose-neg-max 15
        for bucket in (audio_rows, cal_rows, git_rows, prosa_neg, router_cal, eval_holdout):
            for r in bucket:
                assert "<tools>" not in r["prompt"], f"<tools> was not stripped: {r['prompt']}"
                assert "<|im_start|>system" not in r["prompt"], f"system block was not stripped: {r['prompt']}"
        tp(f'hecho=2 total={total} unidad=casos detalle="<tools> strip & hierarchy OK"')

        # 3. Verify missing_param_fn balancing cap (<= 0.15)
        n_miss = sum(1 for r in audio_rows if extract_called_functions(r["completion"]) == ["falta_dato"])
        n_norm = len(audio_rows) - n_miss
        ratio = n_miss / float(len(audio_rows))
        assert n_norm == 20, f"Expected all 20 normal audio rows kept, got {n_norm}"
        assert n_miss > 0, "Expected some falta_dato rows kept in audio branch"
        assert ratio <= 0.15 + 1e-9, f"missing_param ratio {ratio:.4f} exceeded cap 0.15"
        assert summary["branches"]["audio"]["missing_param"]["missing_raw"] == 20
        assert summary["branches"]["audio"]["missing_param"]["missing_kept"] == n_miss
        tp(f'hecho=3 total={total} unidad=casos detalle="missing_param cap OK ({n_miss}/{len(audio_rows)}={ratio:.3f})"')

        # 4. Verify STRICT 0 data leakage between router_cal/train and eval_holdout
        router_keys = {normalize_text_for_dedup(extract_user_text(r["prompt"])) for r in router_cal}
        eval_keys = {normalize_text_for_dedup(extract_user_text(r["prompt"])) for r in eval_holdout}
        train_all_keys = {
            normalize_text_for_dedup(extract_user_text(r["prompt"]))
            for r in (audio_rows + cal_rows + git_rows + prosa_neg)
        }
        assert len(router_keys & eval_keys) == 0, f"DATA LEAKAGE router_cal <-> eval_holdout: {router_keys & eval_keys}"
        assert len(train_all_keys & eval_keys) == 0, "DATA LEAKAGE train <-> eval_holdout"
        assert summary["counts"]["leakage_filtered"] == 2, f"Expected 2 leaked rows filtered, got {summary['counts']}"
        assert summary["counts"]["eval_dedup_removed"] == 1, f"Expected 1 eval dup removed, got {summary['counts']}"
        assert len(eval_holdout) == 4, f"Expected 4 clean holdout rows, got {len(eval_holdout)}"
        # Verify router_cal respected per-branch cap (<= 5 per label)
        for lbl, cnt in summary["counts"]["router_cal_by_label"].items():
            assert cnt <= 5, f"router_cal exceeded cap for {lbl}: {cnt}"
        tp(f'hecho=4 total={total} unidad=casos detalle="0 data leakage & router_cal cap verified"')

    tp('resultado="ok split_tree: 0 leakage + missing-param cap + hierarchy"')


def step_cdnv_audit() -> None:
    tp('fase=cdnv_audit tope=30 detalle="Testing directional CDNV math and codi_train.py cdnv CLI"')
    total = 3
    rng = np.random.default_rng(1234)
    dim = 64
    n_per = 40

    # Construct 4 classes:
    #   - "audio" and "calendar": orthogonal, tight clusters -> CDNV_dir << 0.03
    #   - "devops_a" and "devops_b": close centroids with high directional variance -> CDNV_dir >> 0.15
    c_audio = np.zeros(dim, dtype=np.float64)
    c_audio[0] = 1.0
    c_cal = np.zeros(dim, dtype=np.float64)
    c_cal[1] = 1.0
    c_dev_a = np.zeros(dim, dtype=np.float64)
    c_dev_a[2] = 1.0
    c_dev_b = np.zeros(dim, dtype=np.float64)
    c_dev_b[2] = 0.96
    c_dev_b[3] = 0.28  # close angle to c_dev_a

    x_audio = c_audio + rng.normal(0.0, 0.04, size=(n_per, dim))
    x_cal = c_cal + rng.normal(0.0, 0.04, size=(n_per, dim))
    x_dev_a = c_dev_a + rng.normal(0.0, 0.25, size=(n_per, dim))
    x_dev_b = c_dev_b + rng.normal(0.0, 0.25, size=(n_per, dim))

    x_all = np.vstack([x_audio, x_cal, x_dev_a, x_dev_b]).astype(np.float32)
    y_all = (["audio"] * n_per) + (["calendar"] * n_per) + (["devops_a"] * n_per) + (["devops_b"] * n_per)

    rep = compute_directional_cdnv(x_all, y_all, cdnv_warn=0.03, cdnv_high=0.15)
    pair_map = {(p["class_a"], p["class_b"]): p for p in rep["worst_pairs"]}
    sep_pair = pair_map[("audio", "calendar")]
    ovl_pair = pair_map[("devops_a", "devops_b")]

    assert sep_pair["cdnv_dir"] < 0.03, f"Expected well-separated CDNV < 0.03, got {sep_pair}"
    assert sep_pair["severity"] == "ok"
    assert ovl_pair["cdnv_dir"] > 0.15, f"Expected colliding CDNV > 0.15, got {ovl_pair}"
    assert ovl_pair["severity"] == "high"
    assert rep["worst_pairs"][0]["class_a"] == "devops_a" and rep["worst_pairs"][0]["class_b"] == "devops_b"
    assert any(
        s["class_a"] == "devops_a" and s["class_b"] == "devops_b" for s in rep["suggested_merges"]
    ), f"Expected colliding pair in suggested_merges, got {rep['suggested_merges']}"
    assert len(rep["misplaced_examples"]) > 0, "Expected misplaced examples between overlapping clouds"
    assert rep["per_class"]["devops_a"]["worst_neighbor"] == "devops_b"
    tp(
        f'hecho=1 total={total} unidad=casos '
        f'detalle="CDNV math OK (sep={sep_pair["cdnv_dir"]:.4f}, ovl={ovl_pair["cdnv_dir"]:.4f})"'
    )

    # CLI --help checks for both split-tree and cdnv
    for sub in ("split-tree", "cdnv"):
        r = subprocess.run([sys.executable, str(CLI), sub, "--help"], capture_output=True, text=True, check=False)
        assert r.returncode == 0 and "usage:" in r.stdout.lower(), f"{sub} --help failed: {r.stderr}"
    tp(f'hecho=2 total={total} unidad=casos detalle="codi_train.py split-tree & cdnv --help OK"')

    # End-to-end CLI `codi_train.py cdnv --latents ... --out-json ...` on CPU (< 1 s)
    with tempfile.TemporaryDirectory(prefix="codi_cdnv_cli_") as tmp:
        npz_path = Path(tmp) / "latents.npz"
        out_json = Path(tmp) / "cdnv_report.json"
        np.savez_compressed(npz_path, X=x_all, y=np.array(y_all))
        r = subprocess.run(
            [
                sys.executable,
                str(CLI),
                "cdnv",
                "--latents",
                str(npz_path),
                "--cdnv-warn",
                "0.03",
                "--cdnv-high",
                "0.15",
                "--out-json",
                str(out_json),
            ],
            capture_output=True,
            text=True,
            check=False,
        )
        assert r.returncode == 0, f"codi_train.py cdnv failed:\n{r.stderr}\n{r.stdout}"
        assert out_json.is_file()
        loaded = json.loads(out_json.read_text(encoding="utf-8"))
        assert loaded["summary"]["num_high_pairs"] >= 1
        assert "@@TP fase=calcular_cdnv" in r.stdout
    tp(f'hecho=3 total={total} unidad=casos detalle="codi_train.py cdnv --latents CPU E2E OK"')
    tp('resultado="ok cdnv_audit: math + CLI verified"')


def step_minimal_e2e() -> None:
    tp('fase=minimal_e2e tope=30 detalle="Running examples/train_minimal/run_minimal.sh & auditing docs"')
    total = 2
    with tempfile.TemporaryDirectory(prefix="codi_min_e2e_") as tmp:
        res = subprocess.run(
            ["bash", str(MINIMAL_DIR / "run_minimal.sh"), tmp],
            cwd=str(ROOT),
            capture_output=True,
            text=True,
            check=False,
        )
        assert res.returncode == 0, f"run_minimal.sh failed:\n{res.stderr}\n{res.stdout}"
        split_dir = Path(tmp) / "split"
        for fname in (
            "audio.jsonl",
            "calendar.jsonl",
            "escalate.jsonl",
            "prosa_neg.jsonl",
            "router_cal.jsonl",
            "eval_holdout.jsonl",
            "split_summary.json",
        ):
            assert (split_dir / fname).is_file(), f"Missing output from run_minimal.sh: {fname}"
        assert "prepare-base" in res.stdout and "toolpack" in res.stdout and "manifest" in res.stdout
    tp(f'hecho=1 total={total} unidad=casos detalle="run_minimal.sh E2E OK"')

    # Audit docs for forbidden KaTeX \operatorname and domain-specific leaks
    doc_files = [
        ROOT / "docs" / "en" / "tools" / "corpus.md",
        ROOT / "docs" / "es" / "tools" / "corpus.md",
        ROOT / "docs" / "en" / "tools" / "train.md",
        ROOT / "docs" / "es" / "tools" / "train.md",
        ROOT / "README.md",
    ]
    code_files = [
        TRAIN_DIR / "corpus_tools.py",
        TRAIN_DIR / "gen_corpus.py",
        MINIMAL_DIR / "tools_schema.json",
        MINIMAL_DIR / "tree_spec.json",
        MINIMAL_DIR / "run_minimal.sh",
    ]
    forbidden_domain = ("broadcast-appliance", "television", "estudio")
    for f in doc_files:
        txt = f.read_text(encoding="utf-8")
        assert "\\operatorname" not in txt, f"Forbidden \\operatorname found in {f}"
        low = txt.lower()
        for bad in forbidden_domain:
            assert bad not in low, f"Forbidden domain string {bad!r} found in {f}"
    for f in code_files:
        low = f.read_text(encoding="utf-8").lower()
        for bad in forbidden_domain:
            assert bad not in low, f"Forbidden domain string {bad!r} found in {f}"
    tp(f'hecho=2 total={total} unidad=casos detalle="Docs KaTeX & domain-agnosticism OK"')
    tp('resultado="ok minimal_e2e: run_minimal.sh + docs audit"')


def main() -> int:
    tp("pasos=gen_offline,dedup_jaccard,split_tree,cdnv_audit,minimal_e2e")
    step_gen_offline()
    step_dedup_jaccard()
    step_split_tree()
    step_cdnv_audit()
    step_minimal_e2e()
    print("\nALL CORPUS TOOLS & CDNV TESTS PASSED.", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
