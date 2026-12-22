#!/usr/bin/env python3
"""Test diferencial obligatorio: Trie Speculative Decoding ON vs OFF en CUDA (100% lossless greedy)."""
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
from codi_dev.trie import ToolSpecTrie


def tp(msg: str) -> None:
    print(f"@@TP {msg}", flush=True)


def run_decode_off(eng: CudaCodiEngine, suffix_ids: list[int], eos_ids: set[int], max_tokens: int) -> tuple[list[int], float]:
    eng.reset_session(restore_prefix=True)
    eng.prefill(suffix_ids)
    first_tok = eng.run_codi_and_sample_graph(eng.info.codi_k)
    gen_ids = [first_tok]
    t0 = time.perf_counter()
    cur = first_tok
    while len(gen_ids) < max_tokens and cur not in eos_ids:
        cur = eng.decode_step_graph(cur)
        gen_ids.append(cur)
        if cur in eos_ids:
            break
    dec_ms = (time.perf_counter() - t0) * 1000.0
    return gen_ids, dec_ms


def run_decode_on(
    eng: CudaCodiEngine,
    trie: ToolSpecTrie,
    suffix_ids: list[int],
    eos_ids: set[int],
    max_tokens: int,
    max_draft: int,
) -> tuple[list[int], float, dict[str, int]]:
    eng.reset_session(restore_prefix=True)
    eng.prefill(suffix_ids)
    first_tok = eng.run_codi_and_sample_graph(eng.info.codi_k)
    gen_ids = [first_tok]
    stats = {"verify_calls": 0, "draft_proposed": 0, "draft_accepted": 0, "steps_saved": 0}
    t0 = time.perf_counter()
    while len(gen_ids) < max_tokens and gen_ids[-1] not in eos_ids:
        draft = trie.propose(gen_ids, max_draft=max_draft)
        if draft:
            batch = [gen_ids[-1]] + draft
            stats["verify_calls"] += 1
            stats["draft_proposed"] += len(draft)
            new_toks = eng.verify_tokens(batch)
            # Los primeros (len(new_toks) - 1) son drafts aceptados; el último es bonus/corrección
            accepted_drafts = max(0, len(new_toks) - 1)
            stats["draft_accepted"] += accepted_drafts
            stats["steps_saved"] += accepted_drafts
            for tok in new_toks:
                gen_ids.append(tok)
                if tok in eos_ids or len(gen_ids) >= max_tokens:
                    break
        else:
            nxt = eng.decode_step_graph(gen_ids[-1])
            gen_ids.append(nxt)
            if nxt in eos_ids:
                break
    dec_ms = (time.perf_counter() - t0) * 1000.0
    return gen_ids, dec_ms, stats


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="/home/usuario/entrenamientos/fabrica/v10-codi-es/v10-codi-es-w4lm8g32.bacodi")
    parser.add_argument("--tokenizer", default="/home/usuario/entrenamientos/fabrica/v10-codi-es/adaptador")
    parser.add_argument("--corpus", default="/home/usuario/entrenamientos/corpus/es/validar_codi.jsonl")
    parser.add_argument("--lib", default=str(ROOT / "build" / "libcodi.so"))
    parser.add_argument("--device", type=int, default=0)
    parser.add_argument("--n-cases", type=int, default=10)
    parser.add_argument("--max-tokens", type=int, default=96)
    parser.add_argument("--max-draft", type=int, default=6)
    args = parser.parse_args()

    tp("pasos=cargar,diferencial")
    tp('fase=cargar tope=120 detalle="Cargando tokenizer, trie y modelo CUDA"')
    tp('hecho=0 total=2 unidad=pasos detalle="Cargando tokenizer y ToolSpecTrie"')

    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(args.tokenizer)
    im_end_id = tok.convert_tokens_to_ids("<|im_end|>")
    eos_ids = {im_end_id, tok.eos_token_id}

    prefix_text = Path(str(args.model) + ".prefix.txt").read_text(encoding="utf-8")
    trie = ToolSpecTrie.from_prefix_and_tools(tok, prefix_text, eos_id=tok.eos_token_id)

    cases = []
    with open(args.corpus, encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            if r.get("tipo") == "herramienta" and r["prompt"].startswith(prefix_text):
                cases.append(r)
                if len(cases) >= args.n_cases:
                    break
    assert len(cases) == args.n_cases, f"Solo se encontraron {len(cases)} casos de herramienta"

    tp('hecho=1 total=2 unidad=pasos detalle="Abriendo motor CUDA y warmup"')
    with CudaCodiEngine(args.lib, args.model, device_index=args.device) as eng:
        assert eng.has_verify_tokens(), "libcodi.so no exporta codi_engine_verify_tokens"

        # Warmup CUDA Graph + verify_tokens (M=2..max_draft+1)
        for m_w in range(2, args.max_draft + 2):
            eng.reset_session(restore_prefix=True)
            eng.prefill([1, 2])
            t0 = eng.run_codi_and_sample_graph(eng.info.codi_k)
            if m_w == 2:
                eng.decode_step_graph(t0)
            eng.verify_tokens([t0] + [1] * (m_w - 1))

        tp('hecho=2 total=2 unidad=pasos detalle="Listo"')
        tp('resultado="ok cargar: trie + libcodi.so listos"')
        tp(f'fase=diferencial tope=300 detalle="Test diferencial Trie ON vs OFF ({args.n_cases} casos reales)"')

        tot_off_ms = 0.0
        tot_on_ms = 0.0
        tot_dec_toks = 0
        tot_proposed = 0
        tot_accepted = 0
        tot_verify = 0
        mismatches = 0

        for idx, r in enumerate(cases, start=1):
            suffix = r["prompt"][len(prefix_text) :]
            suffix_ids = tok.encode(suffix, add_special_tokens=False)

            ids_off, ms_off = run_decode_off(eng, suffix_ids, eos_ids, args.max_tokens)
            ids_on, ms_on, st = run_decode_on(eng, trie, suffix_ids, eos_ids, args.max_tokens, args.max_draft)

            txt_off = tok.decode(ids_off, skip_special_tokens=False)
            txt_on = tok.decode(ids_on, skip_special_tokens=False)
            exact = (ids_off == ids_on) and (txt_off == txt_on)
            if not exact:
                mismatches += 1
                print(f"[MISMATCH] Caso {idx}:", flush=True)
                print(f"  OFF ({len(ids_off)}): {ids_off}", flush=True)
                print(f"  ON  ({len(ids_on)}): {ids_on}", flush=True)
                print(f"  TXT OFF: {txt_off!r}", flush=True)
                print(f"  TXT ON : {txt_on!r}", flush=True)

            n_dec = max(1, len(ids_off) - 1)
            tot_off_ms += ms_off
            tot_on_ms += ms_on
            tot_dec_toks += n_dec
            tot_proposed += st["draft_proposed"]
            tot_accepted += st["draft_accepted"]
            tot_verify += st["verify_calls"]

            acc_pct = (100.0 * st["draft_accepted"] / st["draft_proposed"]) if st["draft_proposed"] > 0 else 0.0
            tps_off = n_dec / (ms_off / 1000.0) if ms_off > 0 else 0.0
            tps_on = n_dec / (ms_on / 1000.0) if ms_on > 0 else 0.0
            speedup = ms_off / ms_on if ms_on > 0 else 0.0
            print(
                f"Caso {idx:2d}/{len(cases)} [{'OK' if exact else 'DIFF'}] "
                f"toks={n_dec:2d} | OFF={ms_off:6.1f} ms ({tps_off:5.1f} tok/s) | "
                f"ON={ms_on:6.1f} ms ({tps_on:5.1f} tok/s) | speedup={speedup:.2f}x | "
                f"trie={st['draft_accepted']}/{st['draft_proposed']} ({acc_pct:.1f}%)",
                flush=True,
            )
            tp(f'hecho={idx} total={len(cases)} unidad=casos detalle="Caso {idx}: {tps_off:.1f}->{tps_on:.1f} tok/s ({speedup:.2f}x)"')

        avg_off_ms = tot_off_ms / len(cases)
        avg_on_ms = tot_on_ms / len(cases)
        eff_tps_off = tot_dec_toks / (tot_off_ms / 1000.0)
        eff_tps_on = tot_dec_toks / (tot_on_ms / 1000.0)
        overall_speedup = tot_off_ms / tot_on_ms if tot_on_ms > 0 else 0.0
        overall_acc = (100.0 * tot_accepted / tot_proposed) if tot_proposed > 0 else 0.0

        print("\n=== RESUMEN DIFERENCIAL TRIE ON vs OFF (CUDA RTX 3090) ===", flush=True)
        print(f"  Casos evaluados   : {len(cases)} (100% idénticos: {len(cases) - mismatches}/{len(cases)})", flush=True)
        print(f"  ms/tool-call OFF  : {avg_off_ms:.2f} ms ({eff_tps_off:.1f} tok/s)", flush=True)
        print(f"  ms/tool-call ON   : {avg_on_ms:.2f} ms ({eff_tps_on:.1f} tok/s)", flush=True)
        print(f"  Speedup decode    : {overall_speedup:.2f}x", flush=True)
        print(f"  Aceptación trie   : {tot_accepted}/{tot_proposed} ({overall_acc:.1f}%) en {tot_verify} verify calls", flush=True)

        if mismatches > 0:
            tp(f'resultado="MAL diferencial: {mismatches} discrepancias entre Trie ON y OFF"')
            return 1
        tp(
            f'resultado="ok diferencial: {len(cases)}/{len(cases)} 100% idénticos, '
            f'{eff_tps_off:.1f}->{eff_tps_on:.1f} tok/s ({overall_speedup:.2f}x), acc={overall_acc:.1f}%"'
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
