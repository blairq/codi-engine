#!/usr/bin/env python3
"""Benchmark y verificación 100% lossless del MTP recursivo para prosa en español
sobre casos hold-out de charla-prueba.jsonl en CUDA (RTX 3090) y CPU (AVX-512 16T).

Verifica:
  1. Paridad 100% bit-exacta entre decode normal (MTP OFF) y MTP+verify_tokens (MTP ON).
  2. Activación selectiva: solo activa MTP cuando el primer token NO es <tool_call>.
  3. Speedup real en prosa (tok/s, acc, latencia total) para n_draft=3.
"""
from __future__ import annotations

import argparse
import json
import statistics
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "python"))

from codi_runtime import CodiRuntime


def load_holdout_charlas(path: Path, prefix_text: str, n: int = 12) -> list[tuple[str, bool]]:
    """Devuelve lista de (texto_sufijo, use_prefix_snapshot) para charlas hold-out."""
    out: list[tuple[str, bool]] = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            d = json.loads(line)
            p = d.get("prompt", "")
            if prefix_text and p.startswith(prefix_text):
                out.append((p[len(prefix_text):], True))
            else:
                frase = d.get("frase", "").strip()
                if frase:
                    out.append((frase, False))
            if len(out) >= n:
                break
    return out


def eval_backend(
    backend: str,
    model_path: Path,
    mtp_path: Path,
    tok_dir: Path,
    prompts: list[str],
    max_tokens: int = 48,
    n_draft: int = 3,
    cpu_threads: int = 16,
) -> dict:
    rt = CodiRuntime(
        model_path=str(model_path),
        tokenizer=str(tok_dir),
        backend=backend,
        device_index=0,
        threads=cpu_threads,
        max_slots=1,
        mtp_path=str(mtp_path),
    )
    try:
        assert rt.has_mtp, f"MTP no cargado en backend={backend}"
        eos_ids = set(rt.eos_ids)

        # Warmup
        rt.reset_slot(0, True)
        rt.prefill_slot(0, [1, 2, 3, 4])
        ft = rt.run_codi_batch([0], rt.info.codi_k)[0]
        rt.decode_batch([0], [ft])

        off_tps, on_tps, acc_l = [], [], []
        exact_ok = 0
        tot_toks_match = 0
        tot_toks_all = 0

        prosa_count = 0
        for idx, (item_txt, is_raw_suffix) in enumerate(prompts, start=1):
            if is_raw_suffix:
                suffix = rt.encode(item_txt)
                use_snap = True
            else:
                txt_prompt, use_snap = rt.format_chat_prompt([{"role": "user", "content": item_txt}])
                suffix = rt.encode(txt_prompt)

            # --- 1) Baseline MTP OFF ---
            rt.reset_slot(0, use_snap)
            rt.prefill_slot(0, suffix)
            first_off = rt.run_codi_batch([0], rt.info.codi_k)[0]
            t_first_off = time.perf_counter()
            gen_off = [first_off]
            cur = first_off
            while len(gen_off) < max_tokens and cur not in eos_ids:
                cur = rt.decode_batch([0], [cur])[0]
                if cur in eos_ids:
                    break
                gen_off.append(cur)
            t_end_off = time.perf_counter()
            tps_off = max(1, len(gen_off) - 1) / max(1e-6, t_end_off - t_first_off)
            off_tps.append(tps_off)

            # --- 2) MTP ON (activado automáticamente si no es <tool_call>) ---
            rt.reset_slot(0, use_snap)
            rt.prefill_slot(0, suffix)
            first_on = rt.run_codi_batch([0], rt.info.codi_k)[0]
            t_first_on = time.perf_counter()
            gen_on = [first_on]
            cur = first_on
            first_txt = rt.decode([first_on], skip_special_tokens=False)
            is_tool = "<tool_call>" in first_txt
            if not is_tool:
                prosa_count += 1
            steps = 0
            toks_acc = 0
            while len(gen_on) < max_tokens and cur not in eos_ids:
                if not is_tool:
                    draft = rt.mtp_draft(cur, n_draft=n_draft)
                    acc = rt.verify_tokens([cur] + draft)
                    steps += 1
                    toks_acc += len(acc)
                    for tk in acc:
                        if tk in eos_ids or len(gen_on) >= max_tokens:
                            cur = tk
                            break
                        gen_on.append(tk)
                        cur = tk
                else:
                    cur = rt.decode_batch([0], [cur])[0]
                    steps += 1
                    toks_acc += 1
                    if cur in eos_ids:
                        break
                    gen_on.append(cur)
            t_end_on = time.perf_counter()
            tps_on = max(1, len(gen_on) - 1) / max(1e-6, t_end_on - t_first_on)
            on_tps.append(tps_on)
            avg_acc = toks_acc / max(1, steps)
            acc_l.append(avg_acc)

            # Paridad bit-a-bit
            tot_toks_all += len(gen_off)
            if gen_on == gen_off:
                exact_ok += 1
                tot_toks_match += len(gen_off)
            else:
                m = sum(1 for a, b in zip(gen_on, gen_off) if a == b)
                tot_toks_match += m
                print(
                    f"  [MISMATCH caso {idx}] len off={len(gen_off)} on={len(gen_on)} match={m}\n"
                    f"    OFF: {gen_off[:12]}\n    ON : {gen_on[:12]}",
                    flush=True,
                )

            kind = "tool" if is_tool else "prosa"
            print(
                f'@@TP hecho={idx} total={len(prompts)} unidad=charlas detalle="{backend} [{kind}] ({idx}/{len(prompts)}) '
                f'OFF={tps_off:.1f} ON={tps_on:.1f} t/s (acc={avg_acc:.2f}, exact={gen_on==gen_off})"',
                flush=True,
            )

        mean_off = statistics.mean(off_tps)
        mean_on = statistics.mean(on_tps)
        return {
            "backend": backend,
            "n_cases": len(prompts),
            "prosa_cases": prosa_count,
            "exact_cases": exact_ok,
            "exact_tokens": f"{tot_toks_match}/{tot_toks_all}",
            "off_tps": round(mean_off, 1),
            "on_tps": round(mean_on, 1),
            "speedup": round(mean_on / max(1e-6, mean_off), 2),
            "avg_acc": round(statistics.mean(acc_l), 2),
        }
    finally:
        rt.close()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", type=Path, default=Path("/home/usuario/entrenamientos/fabrica/v10-codi-es/v10-codi-es-w4lm8g32.bacodi"))
    ap.add_argument("--mtp", type=Path, default=Path("/home/usuario/entrenamientos/fabrica/v10-codi-es/v10-codi-es-w4lm8g32.bacodi.mtp"))
    ap.add_argument("--tokenizer", type=Path, default=Path("/home/usuario/entrenamientos/fabrica/v10-codi-es/adaptador"))
    ap.add_argument("--charlas", type=Path, default=Path("/home/usuario/entrenamientos/corpus/es/charla-prueba.jsonl"))
    ap.add_argument("--n-cases", type=int, default=12)
    ap.add_argument("--n-draft", type=int, default=3)
    ap.add_argument("--backends", default="cuda,cpu")
    args = ap.parse_args()

    pfx_file = Path(str(args.model) + ".prefix.txt")
    prefix_text = pfx_file.read_text(encoding="utf-8") if pfx_file.exists() else ""
    prompts = load_holdout_charlas(args.charlas, prefix_text, n=args.n_cases)
    backends = [b.strip() for b in args.backends.split(",") if b.strip()]
    print("@@TP pasos=" + ",".join(backends), flush=True)

    results = []
    for b in backends:
        print(f'@@TP fase={b} detalle="Probando MTP Prosa en {b} ({len(prompts)} charlas hold-out)"', flush=True)
        r = eval_backend(b, args.model, args.mtp, args.tokenizer, prompts, n_draft=args.n_draft)
        results.append(r)
        ok_str = "ok" if r["exact_cases"] == r["n_cases"] else "MAL"
        print(
            f'@@TP resultado="{ok_str} {b}: OFF={r["off_tps"]} -> ON={r["on_tps"]} tok/s '
            f'({r["speedup"]}x, acc={r["avg_acc"]}, exact={r["exact_cases"]}/{r["n_cases"]})"',
            flush=True,
        )

    print("\n" + json.dumps(results, indent=2), flush=True)
    if any(r["exact_cases"] != r["n_cases"] for r in results):
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
