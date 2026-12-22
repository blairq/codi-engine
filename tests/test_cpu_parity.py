#!/usr/bin/env python3
"""Test de paridad CPU (AVX-512 / AVX2+F16C / Escalar) vs CodiOracle + benchmark real v10-codi-es (8 vs 16 hilos)."""
from __future__ import annotations

import argparse
import ctypes
import json
import os
import sys
import tempfile
import time
from pathlib import Path

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
os.environ.setdefault("PYTHONWARNINGS", "ignore")

import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "python"))
sys.path.insert(0, str(ROOT / "tests"))

from codi_dev.cuda_bridge import CudaCodiEngine
from codi_dev.exporter import export_model_to_bacodi
from codi_dev.format_io import BacodiFile, BacodiWriter, Dtype, Flags
from codi_dev.oracle import CodiOracle
from codi_dev.quant import pack_tensor
from codi_dev.trie import ToolSpecTrie
from test_hadamard_codi_oracle import MiniQwen35

DEFAULT_LIB = ROOT / "build-cpu" / "libcodi_cpu.so"
DEFAULT_REAL_W4 = Path("/home/usuario/entrenamientos/fabrica/v10-codi-es/v10-codi-es-w4lm8g32.bacodi")
DEFAULT_REAL_E8 = Path("/home/usuario/entrenamientos/fabrica/v10-codi-es/v10-codi-es-e8mlp.bacodi")
DEFAULT_TOKENIZER = Path("/home/usuario/entrenamientos/fabrica/v10-codi-es/adaptador")
DEFAULT_CORPUS = Path("/home/usuario/entrenamientos/corpus/es/validar_codi.jsonl")


def get_cpu_device_info(eng: CudaCodiEngine) -> tuple[str, int, str]:
    fn = eng._lib.codi_cpu_get_device_info
    fn.argtypes = [
        ctypes.c_void_p,
        ctypes.c_char_p,
        ctypes.c_size_t,
        ctypes.POINTER(ctypes.c_uint32),
        ctypes.c_char_p,
        ctypes.c_size_t,
    ]
    fn.restype = ctypes.c_int
    name_buf = ctypes.create_string_buffer(256)
    isa_buf = ctypes.create_string_buffer(64)
    threads = ctypes.c_uint32(0)
    rc = fn(eng._handle, name_buf, len(name_buf), ctypes.byref(threads), isa_buf, len(isa_buf))
    if rc != 0:
        raise RuntimeError("codi_cpu_get_device_info falló")
    return (
        name_buf.value.decode("utf-8", errors="replace"),
        int(threads.value),
        isa_buf.value.decode("utf-8", errors="replace"),
    )


def set_cpu_threads(eng: CudaCodiEngine, n_threads: int) -> int:
    fn = eng._lib.codi_cpu_set_threads
    fn.argtypes = [ctypes.c_void_p, ctypes.c_int32]
    fn.restype = ctypes.c_int
    rc = fn(eng._handle, ctypes.c_int32(n_threads))
    if rc <= 0:
        raise RuntimeError(f"codi_cpu_set_threads({n_threads}) falló (rc={rc})")
    return int(rc)


def cosine_sim(a: np.ndarray, b: np.ndarray) -> float:
    af = a.astype(np.float64)
    bf = b.astype(np.float64)
    denom = np.linalg.norm(af) * np.linalg.norm(bf)
    if denom == 0.0:
        return 0.0
    return float(np.dot(af, bf) / denom)


def kl_div(logits_ref: np.ndarray, logits_got: np.ndarray) -> float:
    p_t = torch.from_numpy(logits_ref.astype(np.float32))
    q_t = torch.from_numpy(logits_got.astype(np.float32))
    log_p = F.log_softmax(p_t, dim=-1)
    log_q = F.log_softmax(q_t, dim=-1)
    return float((log_p.exp() * (log_p - log_q)).sum().item())


def verify_case(
    lib_path: Path,
    bacodi_path: Path,
    prompt_ids: list[int],
    label: str,
    threads: int = 8,
    use_prefix_snapshot: bool = False,
    suffix_ids: list[int] | None = None,
    check_determinism: bool = True,
) -> dict:
    with CodiOracle(bacodi_path, mode="bit_exact", device="cpu") as oracle:
        if use_prefix_snapshot and suffix_ids is not None:
            st, _ = oracle.reset_to_prefix()
            h = oracle.prefill(suffix_ids, st)
            tok_ref, lg_ref_t = oracle.greedy_next_token(oracle.run_codi_loop(h[-1], st, k=oracle.codi_k))
            eval_ids = suffix_ids
        else:
            st = oracle.new_empty_state()
            h = oracle.prefill(prompt_ids, st)
            tok_ref, lg_ref_t = oracle.greedy_next_token(oracle.run_codi_loop(h[-1], st, k=oracle.codi_k))
            eval_ids = prompt_ids
        lg_ref = lg_ref_t.detach().cpu().numpy()

    with CudaCodiEngine(lib_path, bacodi_path, device_index=threads) as cpu_eng:
        cpu_name, n_thr, isa = get_cpu_device_info(cpu_eng)
        lg_cpu = cpu_eng.eval_logits(eval_ids, run_codi=True, use_prefix_snapshot=use_prefix_snapshot)

        cpu_eng.reset_session(restore_prefix=use_prefix_snapshot)
        cpu_eng.prefill(eval_ids)
        tok_cpu = cpu_eng.run_codi_and_sample_graph(cpu_eng.info.codi_k)

        det_ok = 0
        if check_determinism:
            first_seq = None
            for _ in range(10):
                cpu_eng.reset_session(restore_prefix=use_prefix_snapshot)
                cpu_eng.prefill(eval_ids)
                t0 = cpu_eng.run_codi_and_sample_graph(cpu_eng.info.codi_k)
                t1 = cpu_eng.decode_step_graph(t0)
                t2 = cpu_eng.decode_step_graph(t1)
                seq = (t0, t1, t2)
                if first_seq is None:
                    first_seq = seq
                if seq == first_seq:
                    det_ok += 1

        if label == "fp16_ref":
            cpu_eng.hibernate()
            assert cpu_eng.is_hibernated(), "Expected hibernated=True"
            cpu_eng.wake()
            assert not cpu_eng.is_hibernated(), "Expected hibernated=False after wake"
            lg_wake = cpu_eng.eval_logits(eval_ids, run_codi=True, use_prefix_snapshot=use_prefix_snapshot)
            assert np.allclose(lg_cpu, lg_wake, atol=1e-6), "Wake logits diverged!"

    cos = cosine_sim(lg_ref, lg_cpu)
    kl = kl_div(lg_ref, lg_cpu)
    max_err = float(np.max(np.abs(lg_ref - lg_cpu)))
    top1_ok = (int(np.argmax(lg_ref)) == int(np.argmax(lg_cpu))) and (tok_cpu == tok_ref)

    print(
        f"  [{label}] {isa} ({n_thr}T, {cpu_name}) | "
        f"cos={cos:.6f} KL={kl:.2e} max_err={max_err:.2e} top1={tok_cpu}=={tok_ref} ({'OK' if top1_ok else 'FAIL'}) "
        f"det={det_ok}/10",
        flush=True,
    )
    assert np.isfinite(lg_cpu).all(), f"{label}: NaN/Inf in CPU logits!"
    assert cos >= 0.9999, f"{label}: cos={cos:.6f} < 0.9999"
    assert kl < 1e-4, f"{label}: KL={kl:.2e} >= 1e-4"
    assert top1_ok, f"{label}: top1 mismatch tok_cpu={tok_cpu} != tok_ref={tok_ref}"
    if check_determinism:
        assert det_ok == 10, f"{label}: determinism {det_ok}/10 != 10/10"

    return {
        "label": label,
        "isa": isa,
        "threads": n_thr,
        "cos": cos,
        "kl": kl,
        "max_err": max_err,
        "top1_ok": top1_ok,
        "det": det_ok,
    }


def build_pruned_w8_embed_bacodi(src_path: Path, dst_path: Path) -> None:
    """Re-empaqueta un .bacodi reemplazando embed_tokens por [V_act, D] cuantizado en W8_SYM_PC."""
    with BacodiFile(src_path, verify_sha256=True) as bf:
        assert bf.vocab is not None
        act_to_orig = np.asarray(bf.vocab.act_to_orig, dtype=np.int64)
        e_emb = bf.get_entry("embed_tokens")
        raw_emb = bf.get_tensor_view("embed_tokens")
        if e_emb.dtype == Dtype.FP32:
            emb_np = np.frombuffer(raw_emb, dtype="<f4").reshape(e_emb.logical_shape()).copy()
        else:
            emb_np = np.frombuffer(raw_emb, dtype="<f2").astype(np.float32).reshape(e_emb.logical_shape()).copy()
        embed_pruned = torch.from_numpy(emb_np[act_to_orig])
        raw_w8, sc_w8, sc_shape, gs = pack_tensor(embed_pruned, Dtype.W8_SYM_PC)

        writer = BacodiWriter(manifest=bf.manifest)
        writer.flags = bf.header.flags
        if bf.hadamard is not None:
            writer.set_hadamard(bf.hadamard)
        writer.set_vocab(bf.vocab, pruned=bool(bf.header.flags & int(Flags.PRUNED_LM_HEAD)))

        skip_names = {"embed_tokens", "embed_tokens.scales"}
        for e in bf.entries:
            if e.name in skip_names or e.name.endswith(".scales"):
                continue
            raw = bytes(bf.get_tensor_view(e.name))
            sc_raw = None
            sc_sh = None
            if e.scale_tensor_idx != 0xFFFFFFFFFFFFFFFF:
                se = bf.entries[e.scale_tensor_idx]
                sc_raw = bytes(bf.get_tensor_view(se.name))
                sc_sh = se.logical_shape()
            writer.add_tensor(
                name=e.name,
                raw_bytes=raw,
                shape=e.logical_shape(),
                dtype=e.dtype,
                group_size=e.group_size,
                scale_bytes=sc_raw,
                scale_shape=sc_sh,
            )

        writer.add_tensor(
            name="embed_tokens",
            raw_bytes=raw_w8,
            shape=tuple(embed_pruned.shape),
            dtype=Dtype.W8_SYM_PC,
            group_size=gs,
            scale_bytes=sc_w8,
            scale_shape=sc_shape,
        )
        writer.write(dst_path)


def verify_pruned_w8_embed(lib_path: Path, w4_bacodi: Path, active_ids: list[int], threads: int = 8) -> dict:
    """Verifica embed_tokens podado [V_act, D] en W8_SYM_PC + orig_to_act + fallback seguro OOB."""
    with BacodiFile(w4_bacodi, verify_sha256=True) as bf:
        e_emb = bf.get_entry("embed_tokens")
        already_pruned_w8 = (e_emb.dtype == Dtype.W8_SYM_PC) and (e_emb.logical_shape()[0] == len(active_ids))

    prompt = active_ids[:6]
    oob_tok = next(i for i in range(256) if i not in set(active_ids))

    if already_pruned_w8:
        with CodiOracle(w4_bacodi, mode="bit_exact", device="cpu") as oracle:
            st = oracle.new_empty_state()
            h = oracle.prefill(prompt, st)
            _, lg_ref_t = oracle.greedy_next_token(oracle.run_codi_loop(h[-1], st, k=oracle.codi_k))
            lg_ref = lg_ref_t.detach().cpu().numpy()
        with CudaCodiEngine(lib_path, w4_bacodi, device_index=threads) as eng_w8:
            lg_w8 = eng_w8.eval_logits(prompt, run_codi=True, use_prefix_snapshot=False)
            lg_oob = eng_w8.eval_logits(prompt + [oob_tok], run_codi=True, use_prefix_snapshot=False)
            assert np.isfinite(lg_oob).all(), "OOB token produced NaN/Inf in pruned W8 embed_lookup!"
        cos = cosine_sim(lg_ref, lg_w8)
        kl = kl_div(lg_ref, lg_w8)
        print(
            f"  [embed_w8_pruned] native_exporter_w8=True shape=({len(active_ids)},320) "
            f"cos_vs_oracle={cos:.6f} KL={kl:.2e} oob_safe=OK",
            flush=True,
        )
        assert cos >= 0.9999, f"embed_w8_pruned cos={cos:.6f} < 0.9999"
        assert kl < 1e-4, f"embed_w8_pruned KL={kl:.2e} >= 1e-4"
        return {"label": "embed_w8_pruned", "cos": cos, "kl": kl}

    with tempfile.TemporaryDirectory() as tmp:
        w8_path = Path(tmp) / "mini_embed_w8_pruned.bacodi"
        build_pruned_w8_embed_bacodi(w4_bacodi, w8_path)
        with CudaCodiEngine(lib_path, w4_bacodi, device_index=threads) as eng_ref, \
             CudaCodiEngine(lib_path, w8_path, device_index=threads) as eng_w8:
            lg_ref = eng_ref.eval_logits(prompt, run_codi=True, use_prefix_snapshot=False)
            lg_w8 = eng_w8.eval_logits(prompt, run_codi=True, use_prefix_snapshot=False)
            lg_oob = eng_w8.eval_logits(prompt + [oob_tok], run_codi=True, use_prefix_snapshot=False)
            assert np.isfinite(lg_oob).all(), "OOB token produced NaN/Inf in pruned W8 embed_lookup!"
        cos = cosine_sim(lg_ref, lg_w8)
        kl = kl_div(lg_ref, lg_w8)
        print(f"  [embed_w8_pruned] cos_vs_ref={cos:.6f} KL={kl:.2e} oob_safe=OK", flush=True)
        assert cos >= 0.999, f"embed_w8_pruned cos={cos:.6f} < 0.999"
        return {"label": "embed_w8_pruned", "cos": cos, "kl": kl}


def verify_prefill_batch_vs_1by1(lib_path: Path, bacodi_path: Path, label: str, threads: int = 8) -> dict:
    """Verifica que prefill batcheado (M=24) coincide con prefill 1-por-1 (cos >= 0.999999, top1 idéntico)."""
    prompt24 = [1, 5, 9, 12, 20, 33, 44, 55, 2, 6, 10, 14, 18, 22, 26, 30, 34, 38, 42, 46, 50, 54, 58, 62]
    with CudaCodiEngine(lib_path, bacodi_path, device_index=threads) as eng:
        # 1-by-1 prefill
        eng.reset_session(restore_prefix=False)
        for tid in prompt24:
            eng.prefill([tid])
        tok_1by1 = eng.run_codi_and_sample_graph(eng.info.codi_k)
        lg_1by1 = eng.copy_last_logits()

        # Batched prefill (M=24 in single call)
        eng.reset_session(restore_prefix=False)
        eng.prefill(prompt24)
        tok_batch = eng.run_codi_and_sample_graph(eng.info.codi_k)
        lg_batch = eng.copy_last_logits()

    cos = cosine_sim(lg_1by1, lg_batch)
    max_err = float(np.max(np.abs(lg_1by1 - lg_batch)))
    assert np.isfinite(lg_batch).all(), f"{label}: NaN/Inf in batched prefill logits!"
    assert cos >= 0.999999, f"{label}: prefill_batch vs 1by1 cos={cos:.8f} < 0.999999"
    assert tok_batch == tok_1by1, f"{label}: prefill_batch tok={tok_batch} != 1by1 tok={tok_1by1}"
    print(
        f"  [prefill_batch_vs_1by1:{label}] M=24 | cos={cos:.8f} max_err={max_err:.2e} top1={tok_batch}=={tok_1by1} (OK)",
        flush=True,
    )
    return {"label": label, "cos": cos, "max_err": max_err, "tok": tok_batch}


def verify_trie_speculative_parity(lib_path: Path, bacodi_path: Path, label: str, threads: int = 8) -> dict:
    """Test diferencial 100% lossless de verify_tokens (trie ON vs trie OFF):
    ejercita rechazo inmediato (n_acc==1), rechazo parcial (1<n_acc<M) y aceptación total (n_acc==M)."""
    prompt = [1, 5, 9, 12, 20, 33, 44, 55]
    n_gen = 16
    with CudaCodiEngine(lib_path, bacodi_path, device_index=threads) as eng:
        assert eng.has_verify_tokens(), "codi_engine_verify_tokens no exportada en libcodi_cpu.so!"

        # 1. Referencia trie OFF (decode_step_graph 1-por-1)
        eng.reset_session(restore_prefix=False)
        eng.prefill(prompt)
        t0 = eng.run_codi_and_sample_graph(eng.info.codi_k)
        ref_seq = [t0]
        cur = t0
        for _ in range(n_gen - 1):
            cur = eng.decode_step_graph(cur)
            ref_seq.append(cur)

        # 2. Trie ON (ejercitando n_acc==M, 1<n_acc<M y n_acc==1 + rollback exacto GDN/QSA)
        eng.reset_session(restore_prefix=False)
        eng.prefill(prompt)
        cur = eng.run_codi_and_sample_graph(eng.info.codi_k)
        got_seq = [cur]
        saw_full = False
        saw_partial = False
        saw_reject1 = False
        step_kind = 0

        while len(got_seq) < n_gen:
            pos = len(got_seq)  # índice del próximo token esperado en ref_seq
            rem = n_gen - pos
            if step_kind == 0 and rem >= 4:
                # Aceptación total: draft exacto de 3 tokens (M=4 -> n_acc==4)
                draft = [cur] + ref_seq[pos : pos + 3]
                acc = eng.verify_tokens(draft)
                assert len(acc) == 4, f"{label}: expected full accept 4, got {len(acc)}"
                saw_full = True
            elif step_kind == 1 and rem >= 4:
                # Rechazo parcial: 2 buenos + 2 malos (M=5 -> n_acc==3)
                bad = (ref_seq[pos + 2] + 1) % 64
                draft = [cur, ref_seq[pos], ref_seq[pos + 1], bad, (bad + 1) % 64]
                acc = eng.verify_tokens(draft)
                assert len(acc) == 3, f"{label}: expected partial accept 3, got {len(acc)}"
                saw_partial = True
            elif step_kind == 2 and rem >= 3:
                # Rechazo inmediato: 1er borrador malo (M=4 -> n_acc==1)
                bad = (ref_seq[pos] + 1) % 64
                draft = [cur, bad, (bad + 1) % 64, (bad + 2) % 64]
                acc = eng.verify_tokens(draft)
                assert len(acc) == 1, f"{label}: expected reject-1 accept 1, got {len(acc)}"
                saw_reject1 = True
            else:
                # Resto con mezcla de trie (M=3 exacto o M=1)
                take = min(2, rem - 1)
                draft = [cur] + ref_seq[pos : pos + take]
                acc = eng.verify_tokens(draft)
            step_kind += 1
            for tok in acc:
                if len(got_seq) < n_gen:
                    got_seq.append(tok)
            cur = got_seq[-1]

    assert saw_full and saw_partial and saw_reject1, f"{label}: missing verify_tokens branch coverage"
    assert got_seq == ref_seq, f"{label}: trie ON vs OFF mismatch!\n  got={got_seq}\n  ref={ref_seq}"
    print(
        f"  [verify_tokens:{label}] lossless 100% ({n_gen} toks) | full_acc=OK partial_rollback=OK reject1_rollback=OK",
        flush=True,
    )
    return {"label": label, "tokens": n_gen}


def run_real_trie_benchmark(
    lib_path: Path,
    model_path: Path,
    threads: int = 16,
    n_cases: int = 15,
    max_tokens: int = 96,
    tag: str = "",
) -> dict:
    """Benchmark en vivo sobre n_cases reales de tool-calling (trie OFF vs trie ON a 16T)."""
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(str(DEFAULT_TOKENIZER))
    im_end_id = tok.convert_tokens_to_ids("<|im_end|>")
    eos_ids = {im_end_id, tok.eos_token_id}

    prefix_path = Path(str(model_path) + ".prefix.txt")
    prefix_text = prefix_path.read_text(encoding="utf-8")
    trie = ToolSpecTrie.from_prefix_and_tools(tok, prefix_text, eos_id=tok.eos_token_id)

    cases: list[list[int]] = []
    with open(DEFAULT_CORPUS, encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            if r.get("tipo") == "herramienta" and r["prompt"].startswith(prefix_text):
                suffix = r["prompt"][len(prefix_text) :]
                cases.append(tok.encode(suffix, add_special_tokens=False))
                if len(cases) >= n_cases:
                    break
    assert len(cases) == n_cases, f"Solo se encontraron {len(cases)} casos herramienta en {DEFAULT_CORPUS}"

    lbl = tag or model_path.stem
    with CudaCodiEngine(lib_path, model_path, device_index=threads) as eng:
        cpu_name, eff_t, isa = get_cpu_device_info(eng)
        # Warmup
        eng.reset_session(restore_prefix=True)
        eng.prefill(cases[0][:4])
        t0 = eng.run_codi_and_sample_graph(eng.info.codi_k)
        eng.verify_tokens([t0, t0])

        off_ms_tot = 0.0
        on_ms_tot = 0.0
        off_toks_tot = 0
        on_toks_tot = 0
        on_steps_tot = 0

        for idx, suffix_ids in enumerate(cases, start=1):
            # --- Trie OFF ---
            eng.reset_session(restore_prefix=True)
            eng.prefill(suffix_ids)
            first_off = eng.run_codi_and_sample_graph(eng.info.codi_k)
            gen_off = [first_off]
            cur = first_off
            t_d0 = time.perf_counter()
            while len(gen_off) < max_tokens and cur not in eos_ids:
                cur = eng.decode_step_graph(cur)
                gen_off.append(cur)
                if cur in eos_ids:
                    break
            off_ms_tot += (time.perf_counter() - t_d0) * 1000.0
            off_toks_tot += len(gen_off) - 1

            # --- Trie ON ---
            eng.reset_session(restore_prefix=True)
            eng.prefill(suffix_ids)
            first_on = eng.run_codi_and_sample_graph(eng.info.codi_k)
            gen_on = [first_on]
            cur = first_on
            t_d0 = time.perf_counter()
            while len(gen_on) < max_tokens and cur not in eos_ids:
                draft = trie.propose(gen_on, max_draft=6)
                rem = max_tokens - len(gen_on)
                if len(draft) >= rem:
                    draft = draft[: max(0, rem - 1)]
                acc = eng.verify_tokens([cur] + draft)
                on_steps_tot += 1
                for nt in acc:
                    gen_on.append(nt)
                    cur = nt
                    if cur in eos_ids or len(gen_on) >= max_tokens:
                        break
            on_ms_tot += (time.perf_counter() - t_d0) * 1000.0
            on_toks_tot += len(gen_on) - 1

            assert gen_on == gen_off, (
                f"{lbl} case {idx}: trie ON vs OFF mismatch!\n"
                f"  OFF ({len(gen_off)}): {gen_off}\n"
                f"  ON  ({len(gen_on)}):  {gen_on}"
            )
            print(
                f"@@TP hecho={idx} total={n_cases} unidad=casos detalle=\"{lbl} {eff_t}T caso={idx}/{n_cases} toks={len(gen_off)} exact=OK\"",
                flush=True,
            )

    off_tps = (off_toks_tot * 1000.0) / off_ms_tot if off_ms_tot > 0 else 0.0
    on_tps = (on_toks_tot * 1000.0) / on_ms_tot if on_ms_tot > 0 else 0.0
    avg_acc = on_toks_tot / on_steps_tot if on_steps_tot > 0 else 1.0
    speedup = off_ms_tot / on_ms_tot if on_ms_tot > 0 else 1.0
    print(
        f"  [trie-bench:{lbl} | {eff_t}T | {isa} | {n_cases} casos ({off_toks_tot} toks) | 100% lossless]\n"
        f"    Trie OFF: {off_ms_tot:7.1f} ms ({off_tps:5.2f} tok/s)\n"
        f"    Trie ON : {on_ms_tot:7.1f} ms ({on_tps:5.2f} tok/s) | avg_acc={avg_acc:.2f} tok/step | speedup={speedup:.2f}x",
        flush=True,
    )
    return {
        "label": lbl,
        "threads": eff_t,
        "cases": n_cases,
        "tokens": off_toks_tot,
        "off_ms": off_ms_tot,
        "on_ms": on_ms_tot,
        "off_tps": off_tps,
        "on_tps": on_tps,
        "avg_acc": avg_acc,
        "speedup": speedup,
    }


def run_real_model_benchmark(
    lib_path: Path,
    model_path: Path,
    thread_counts: list[int],
    decode_tokens: int = 8,
    tag: str = "",
) -> list[dict]:
    results: list[dict] = []
    t_open0 = time.perf_counter()
    with CudaCodiEngine(lib_path, model_path, device_index=thread_counts[0]) as eng:
        t_open1 = time.perf_counter()
        cpu_name, cur_t, isa = get_cpu_device_info(eng)
        info = eng.info
        lbl = tag or model_path.stem
        print(
            f"  [bench:{lbl}] Opened {model_path.name} on {cpu_name} ({isa}) in "
            f"{(t_open1 - t_open0):.2f}s | mmap={info.mmap_bytes / (1024**3):.2f} GiB, "
            f"state={info.vram_state_bytes / (1024**3):.2f} GiB, prefix={info.prefix_num_tokens}",
            flush=True,
        )

        use_snap = bool(info.has_prefix_snapshot and info.prefix_num_tokens > 0)
        prompt24 = [151644, 872, 198, 3838, 220, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31, 32, 33, 34]
        total_steps = len(thread_counts) * decode_tokens
        done_steps = 0
        ref_tokens: list[int] | None = None

        for nt in thread_counts:
            eff_t = set_cpu_threads(eng, nt)
            eng.reset_session(restore_prefix=use_snap)
            eng.prefill(prompt24)

            # Warmup CODI K=4
            _ = eng.run_codi_and_sample_graph(info.codi_k)

            # Timed Prefill (24 tok) + CODI K=4 -> TTFT
            eng.reset_session(restore_prefix=use_snap)
            t_p0 = time.perf_counter()
            eng.prefill(prompt24)
            t_p1 = time.perf_counter()
            tok = eng.run_codi_and_sample_graph(info.codi_k)
            t_c1 = time.perf_counter()
            prefill_ms = (t_p1 - t_p0) * 1000.0
            codi_ms = (t_c1 - t_p1) * 1000.0
            ttft_ms = (t_c1 - t_p0) * 1000.0

            # Warmup 1 decode step
            tok = eng.decode_step_graph(tok)

            gen_tokens = [tok]
            t_d0 = time.perf_counter()
            for _ in range(decode_tokens):
                tok = eng.decode_step_graph(tok)
                gen_tokens.append(tok)
                done_steps += 1
                print(
                    f"@@TP hecho={done_steps} total={total_steps} unidad=tokens detalle=\"{lbl} {eff_t}T tok={tok}\"",
                    flush=True,
                )
            t_d1 = time.perf_counter()
            dec_s = t_d1 - t_d0
            tok_s = decode_tokens / dec_s if dec_s > 0 else 0.0
            ms_per_tok = (dec_s * 1000.0) / decode_tokens

            if ref_tokens is None:
                ref_tokens = gen_tokens
            else:
                assert gen_tokens == ref_tokens, f"{lbl}: token mismatch between threads: {gen_tokens} != {ref_tokens}"

            print(
                f"  [bench:{lbl} | {eff_t:2d}T | {isa}] Prefill(24): {prefill_ms:.1f} ms | CODI K={info.codi_k}: {codi_ms:.1f} ms | "
                f"TTFT: {ttft_ms:.1f} ms | Decode ({decode_tokens} toks): {tok_s:.2f} tok/s ({ms_per_tok:.1f} ms/tok) | "
                f"first_toks={gen_tokens[:6]}",
                flush=True,
            )
            results.append({
                "label": lbl,
                "threads": eff_t,
                "isa": isa,
                "open_s": t_open1 - t_open0,
                "prefill24_ms": prefill_ms,
                "codi_k4_ms": codi_ms,
                "ttft_ms": ttft_ms,
                "decode_tok_s": tok_s,
                "decode_ms_per_tok": ms_per_tok,
                "first_toks": gen_tokens[:6],
            })
    return results


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--lib", type=Path, default=DEFAULT_LIB)
    ap.add_argument("--threads", type=str, default="8,16", help="Comma-separated thread counts for real benchmarks")
    ap.add_argument("--skip-real", action="store_true")
    ap.add_argument("--real-w4", type=Path, default=DEFAULT_REAL_W4)
    ap.add_argument("--real-e8", type=Path, default=DEFAULT_REAL_E8)
    ap.add_argument("--decode-tokens", type=int, default=8)
    ap.add_argument("--trie-bench", action="store_true", help="Ejecutar benchmark real de 15 casos tool-calling trie ON vs OFF")
    ap.add_argument("--trie-cases", type=int, default=15)
    args = ap.parse_args()

    thread_counts = [int(x.strip()) for x in args.threads.split(",") if x.strip()]

    if args.trie_bench:
        print("@@TP pasos=trie_w4,trie_e8", flush=True)
        print(f"@@TP fase=trie_w4 tope=600 detalle=\"Trie ON vs OFF ({args.trie_cases} casos) v10-codi-es-w4lm8g32 16T\"", flush=True)
        run_real_trie_benchmark(args.lib, args.real_w4, threads=16, n_cases=args.trie_cases, tag="w4_lm8_g32")
        print(f"@@TP fase=trie_e8 tope=600 detalle=\"Trie ON vs OFF ({args.trie_cases} casos) v10-codi-es-e8mlp 16T\"", flush=True)
        run_real_trie_benchmark(args.lib, args.real_e8, threads=16, n_cases=args.trie_cases, tag="e8_mlp_w3_gdn")
        print("@@TP resultado=\"ok benchmark trie ON vs OFF 100% lossless\"", flush=True)
        return 0

    print("@@TP pasos=export,parity,bench_w4,bench_e8", flush=True)
    print("@@TP fase=export tope=120 detalle=\"Exportando mini-Qwen3.5 (fp16_ref, w4_lm8_g32, w4_smart_mix, e8_mlp_w3_gdn)\"", flush=True)

    torch.manual_seed(20260924)
    model = MiniQwen35().eval()
    prefix = [1, 5, 9, 12, 20]
    suffix = [33, 44, 55]
    prompt = prefix + suffix

    logits_ref = model.forward_codi_ref(prompt, codi_k=4)
    top_tok = int(logits_ref.argmax().item())
    active_ids = sorted(set(list(range(63)) + [top_tok]))
    if len(active_ids) < 64:
        active_ids.append(63)

    with tempfile.TemporaryDirectory() as tmp:
        tmp_dir = Path(tmp)
        p_fp16 = tmp_dir / "mini_fp16_ref.bacodi"
        p_w4g32 = tmp_dir / "mini_w4_lm8_g32.bacodi"
        p_w4mix = tmp_dir / "mini_w4_smart_mix.bacodi"
        p_e8mlp = tmp_dir / "mini_e8_mlp_w3_gdn.bacodi"

        export_model_to_bacodi(
            model, out_path=p_fp16, profile="fp16_ref", codi_k=4,
            rotate_hadamard=True, had_down_block=128, had_o_block=64, had_out_block=32,
        )
        print("@@TP hecho=1 total=4 unidad=modelos detalle=\"fp16_ref exportado\"", flush=True)

        export_model_to_bacodi(
            model, out_path=p_w4g32, profile="w4_lm8_g32", codi_k=4,
            rotate_hadamard=True, had_down_block=128, had_o_block=64, had_out_block=32,
            active_vocab_ids=active_ids, prefix_token_ids=prefix,
        )
        print("@@TP hecho=2 total=4 unidad=modelos detalle=\"w4_lm8_g32 exportado\"", flush=True)

        export_model_to_bacodi(
            model, out_path=p_w4mix, profile="w4_smart_mix", codi_k=4,
            rotate_hadamard=True, had_down_block=128, had_o_block=64, had_out_block=32,
            active_vocab_ids=active_ids, prefix_token_ids=prefix,
        )
        print("@@TP hecho=3 total=4 unidad=modelos detalle=\"w4_smart_mix exportado\"", flush=True)

        export_model_to_bacodi(
            model, out_path=p_e8mlp, profile="e8_mlp_w3_gdn", codi_k=4,
            rotate_hadamard=True, had_down_block=128, had_o_block=64, had_out_block=32,
            active_vocab_ids=active_ids, prefix_token_ids=prefix,
        )
        print("@@TP hecho=4 total=4 unidad=modelos detalle=\"e8_mlp_w3_gdn exportado\"", flush=True)

        print("@@TP fase=parity tope=180 detalle=\"Paridad CPU AVX-512 vs CodiOracle(bit_exact) + prefill_batch + verify_tokens\"", flush=True)
        verify_case(args.lib, p_fp16, prompt, "fp16_ref", threads=8)
        print("@@TP hecho=1 total=10 unidad=casos detalle=\"fp16_ref OK\"", flush=True)

        verify_case(args.lib, p_w4g32, prompt, "w4_lm8_g32", threads=8)
        print("@@TP hecho=2 total=10 unidad=casos detalle=\"w4_lm8_g32 OK\"", flush=True)

        verify_case(
            args.lib, p_w4g32, prompt, "w4_lm8_g32_snap",
            threads=8, use_prefix_snapshot=True, suffix_ids=suffix,
        )
        print("@@TP hecho=3 total=10 unidad=casos detalle=\"w4_lm8_g32_snap OK\"", flush=True)

        verify_case(args.lib, p_w4mix, prompt, "w4_smart_mix", threads=8)
        print("@@TP hecho=4 total=10 unidad=casos detalle=\"w4_smart_mix OK\"", flush=True)

        verify_case(args.lib, p_e8mlp, prompt, "e8_mlp_w3_gdn", threads=8)
        print("@@TP hecho=5 total=10 unidad=casos detalle=\"e8_mlp_w3_gdn OK\"", flush=True)

        verify_pruned_w8_embed(args.lib, p_w4g32, active_ids, threads=8)
        print("@@TP hecho=6 total=10 unidad=casos detalle=\"embed_w8_pruned OK\"", flush=True)

        verify_prefill_batch_vs_1by1(args.lib, p_w4g32, "w4_lm8_g32", threads=8)
        print("@@TP hecho=7 total=10 unidad=casos detalle=\"prefill_batch_vs_1by1 w4 OK\"", flush=True)

        verify_prefill_batch_vs_1by1(args.lib, p_e8mlp, "e8_mlp_w3_gdn", threads=8)
        print("@@TP hecho=8 total=10 unidad=casos detalle=\"prefill_batch_vs_1by1 e8 OK\"", flush=True)

        verify_trie_speculative_parity(args.lib, p_w4g32, "w4_lm8_g32", threads=8)
        print("@@TP hecho=9 total=10 unidad=casos detalle=\"verify_tokens w4 OK\"", flush=True)

        verify_trie_speculative_parity(args.lib, p_e8mlp, "e8_mlp_w3_gdn", threads=8)
        print("@@TP hecho=10 total=10 unidad=casos detalle=\"verify_tokens e8 OK\"", flush=True)

    if not args.skip_real and args.real_w4.exists():
        print(f"@@TP fase=bench_w4 tope=240 detalle=\"Benchmark real v10-codi-es-w4lm8g32 ({args.threads} hilos)\"", flush=True)
        run_real_model_benchmark(args.lib, args.real_w4, thread_counts=thread_counts, decode_tokens=args.decode_tokens, tag="w4_lm8_g32")
    else:
        print("@@TP fase=bench_w4 tope=10 detalle=\"Benchmark w4 omitido\"", flush=True)
        print("@@TP hecho=1 total=1 unidad=items detalle=\"omitido\"", flush=True)

    if not args.skip_real and args.real_e8.exists():
        print(f"@@TP fase=bench_e8 tope=240 detalle=\"Benchmark real v10-codi-es-e8mlp ({args.threads} hilos)\"", flush=True)
        run_real_model_benchmark(args.lib, args.real_e8, thread_counts=thread_counts, decode_tokens=args.decode_tokens, tag="e8_mlp_w3_gdn")
    else:
        print("@@TP fase=bench_e8 tope=10 detalle=\"Benchmark e8 omitido\"", flush=True)
        print("@@TP hecho=1 total=1 unidad=items detalle=\"omitido\"", flush=True)

    print("@@TP resultado=\"ok paridad CPU + benchmarks W4/E8 completos\"", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
