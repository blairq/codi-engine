#!/usr/bin/env python3
"""Evaluación en vivo de v10-codi-es-w4lm8g32.bacodi con libcodi.so (CUDA Graph) en RTX 3090."""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
os.environ.setdefault("PYTHONWARNINGS", "ignore")

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "python"))

from codi_dev.cuda_bridge import CudaCodiEngine


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="/home/usuario/entrenamientos/fabrica/v10-codi-es/v10-codi-es-w4lm8g32.bacodi")
    parser.add_argument("--tokenizer", default="/home/usuario/entrenamientos/fabrica/v10-codi-es/adaptador")
    parser.add_argument("--corpus", default="/home/usuario/entrenamientos/corpus/es/validar_codi.jsonl")
    parser.add_argument("--lib", default=str(ROOT / "build" / "libcodi.so"))
    parser.add_argument("--device", type=int, default=0)
    parser.add_argument("--n-cases", type=int, default=8)
    parser.add_argument("--max-tokens", type=int, default=96)
    args = parser.parse_args()

    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(args.tokenizer)
    im_end_id = tok.convert_tokens_to_ids("<|im_end|>")
    eos_ids = {im_end_id, tok.eos_token_id}

    prefix_text = Path(str(args.model) + ".prefix.txt").read_text(encoding="utf-8")

    # Elegir n_cases reales (6 herramientas + 2 charla)
    tools_rows, chat_rows = [], []
    with open(args.corpus, encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            if not r["prompt"].startswith(prefix_text):
                continue
            if r.get("tipo") == "herramienta" and len(tools_rows) < args.n_cases - 2:
                tools_rows.append(r)
            elif r.get("tipo") != "herramienta" and len(chat_rows) < 2:
                chat_rows.append(r)
            if len(tools_rows) >= args.n_cases - 2 and len(chat_rows) >= 2:
                break
    cases = tools_rows + chat_rows

    t_open0 = time.perf_counter()
    with CudaCodiEngine(args.lib, args.model, device_index=args.device) as eng:
        open_ms = (time.perf_counter() - t_open0) * 1000.0
        print(
            f"[live] Abierto {args.model} en {open_ms:.1f} ms | "
            f"VRAM pesos={eng.info.vram_weights_bytes/(1024**2):.1f} MB, "
            f"estado={eng.info.vram_state_bytes/(1024**2):.1f} MB, "
            f"prefijo={eng.info.prefix_num_tokens} tok, V_act={eng.info.active_vocab_size}",
            flush=True,
        )

        # Warmup CUDA Graph
        eng.reset_session(restore_prefix=True)
        eng.prefill([1, 2])
        tok0 = eng.run_codi_and_sample_graph(eng.info.codi_k)
        eng.decode_step_graph(tok0)

        ttft_list, tps_list = [], []
        tool_valid = 0
        tool_total = 0

        for idx, r in enumerate(cases, start=1):
            suffix = r["prompt"][len(prefix_text) :]
            suffix_ids = tok.encode(suffix, add_special_tokens=False)

            t0 = time.perf_counter()
            eng.reset_session(restore_prefix=True)
            eng.prefill(suffix_ids)
            first_tok = eng.run_codi_and_sample_graph(eng.info.codi_k)
            ttft_ms = (time.perf_counter() - t0) * 1000.0

            gen_ids = [first_tok]
            cur_tok = first_tok
            t_dec0 = time.perf_counter()
            while len(gen_ids) < args.max_tokens and cur_tok not in eos_ids:
                cur_tok = eng.decode_step_graph(cur_tok)
                if cur_tok in eos_ids:
                    break
                gen_ids.append(cur_tok)
            dec_s = time.perf_counter() - t_dec0
            n_dec = max(1, len(gen_ids) - 1)
            tok_s = n_dec / dec_s if dec_s > 0 else 0.0

            ttft_list.append(ttft_ms)
            tps_list.append(tok_s)

            gen_text = tok.decode(gen_ids, skip_special_tokens=False).strip()
            exp_text = r.get("completion", "").strip()
            is_tool = r.get("tipo") == "herramienta"
            if is_tool:
                tool_total += 1
                if "<tool_call>" in gen_text and "<function=" in gen_text:
                    tool_valid += 1

            print(f"\n--- Caso {idx}/{len(cases)} [{r.get('tipo')}] (sufijo={len(suffix_ids)} tok, TTFT={ttft_ms:.1f} ms, decode={tok_s:.1f} tok/s) ---", flush=True)
            print(f"  Frase : {r.get('frase', '')[:120]}", flush=True)
            print(f"  Salida: {gen_text[:240]}", flush=True)
            print(f"  Target: {exp_text[:240]}", flush=True)

        print(
            f"\n[live] RESUMEN: casos={len(cases)}, tool_call_validos={tool_valid}/{tool_total}, "
            f"TTFT_med={sum(ttft_list)/len(ttft_list):.1f} ms, decode_med={sum(tps_list)/len(tps_list):.1f} tok/s",
            flush=True,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
