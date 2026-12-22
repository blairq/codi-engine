#!/usr/bin/env python3
"""Pipeline 100% automático de release de codi-engine bajo testspane-run (progreso lineal @@TP).

Etapas:
  1. compilar         : CMake Release + CUDA sm_86 (--ftz=true --ptxas-options=-v)
  2. auditar_ptx      : Auditoría bloqueante ptxas -v (0 spills, regs <= 128)
  3. paridad_fase1    : CTest + tests unitarios Fase 1 (format, quant, hadamard)
  4. paridad_e2e_codi : Paridad CUDA release (CUDA Graph) vs CodiOracle dev (fp16_ref y w4_lm8_g32)
  5. determinismo     : 20 corridas consecutivas en RTX 3090 con SHA-256 bit-a-bit idéntico
  6. bench_puerta     : Benchmark real en RTX 3090 con geometría completa Qwen3.5-4B (w4_lm8_g32)
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "python"))
sys.path.insert(0, str(ROOT / "tests"))

from codi_dev.cuda_bridge import CudaCodiEngine
from codi_dev.exporter import export_model_to_bacodi
from codi_dev.format_io import BacodiWriter, Dtype, Flags, HadamardCodiSection, VocabSection
from codi_dev.hadamard import DEFAULT_SIGN_SEED, hadamard_20, make_sign_vector, pack_sign_bitmask
from codi_dev.oracle import CodiOracle


def tp(msg: str) -> None:
    print(f"@@TP {msg}", flush=True)


def find_nvcc() -> str:
    env_nvcc = os.environ.get("CUDACXX")
    if env_nvcc and Path(env_nvcc).exists():
        return env_nvcc
    which = shutil.which("nvcc")
    if which:
        return which
    for cand in sorted(Path("/usr/local").glob("cuda*/bin/nvcc"), reverse=True):
        if cand.exists():
            return str(cand)
    raise RuntimeError("No se encontró nvcc en PATH ni en /usr/local/cuda*/bin/nvcc")


def stage_compilar(build_dir: Path, cuda_arch: str) -> str:
    tp('fase=compilar tope=240 detalle="Compilando CMake Release + CUDA sm_86"')
    tp('hecho=0 total=3 unidad=pasos detalle="Configurando CMake"')

    if build_dir.exists():
        shutil.rmtree(build_dir)
    nvcc = find_nvcc()

    cfg_cmd = [
        "cmake",
        "-S", str(ROOT),
        "-B", str(build_dir),
        f"-DCMAKE_CUDA_COMPILER={nvcc}",
        "-DCMAKE_BUILD_TYPE=Release",
        f"-DCODI_CUDA_ARCH={cuda_arch}",
    ]
    res_cfg = subprocess.run(cfg_cmd, capture_output=True, text=True)
    if res_cfg.returncode != 0:
        print(res_cfg.stdout, res_cfg.stderr, file=sys.stderr, flush=True)
        raise RuntimeError("CMake configure falló")
    tp('hecho=1 total=3 unidad=pasos detalle="Compilando libcodi + super-kernels PTX"')

    bld_cmd = ["cmake", "--build", str(build_dir), "-j8"]
    res_bld = subprocess.run(bld_cmd, capture_output=True, text=True)
    combined_log = res_bld.stdout + "\n" + res_bld.stderr
    if res_bld.returncode != 0:
        print(combined_log, file=sys.stderr, flush=True)
        raise RuntimeError("CMake build falló")
    tp('hecho=2 total=3 unidad=pasos detalle="Ejecutando CTest"')

    res_ct = subprocess.run(["ctest", "--test-dir", str(build_dir), "--output-on-failure"], capture_output=True, text=True)
    if res_ct.returncode != 0:
        print(res_ct.stdout, res_ct.stderr, file=sys.stderr, flush=True)
        raise RuntimeError("CTest falló")
    tp('hecho=3 total=3 unidad=pasos detalle="Compilación completa"')
    tp('resultado="ok compilar: libcodi.so + codi-cli + ctest"')
    return combined_log


def stage_auditar_ptx(build_log: str, max_regs: int = 128) -> list[dict[str, Any]]:
    tp('fase=auditar_ptx tope=60 detalle="Auditando salida ptxas -v (0 spills, regs <= 128)"')
    # Parsear bloques de ptxas info
    entry_re = re.compile(r"Compiling entry function '([^']+)' for '(sm_\d+)'")
    spill_re = re.compile(r"(\d+) bytes stack frame, (\d+) bytes spill stores, (\d+) bytes spill loads")
    regs_re = re.compile(r"Used (\d+) registers")

    lines = build_log.splitlines()
    kernels: list[dict[str, Any]] = []
    cur: dict[str, Any] | None = None
    for line in lines:
        m = entry_re.search(line)
        if m:
            if cur is not None:
                kernels.append(cur)
            raw_name = m.group(1)
            # Extraer nombre legible del símbolo mangled
            readable = re.findall(r"(k_[a-zA-Z0-9_]+)", raw_name)
            cur = {
                "symbol": raw_name,
                "name": readable[0] if readable else raw_name,
                "arch": m.group(2),
                "stack_bytes": 0,
                "spill_stores": 0,
                "spill_loads": 0,
                "registers": 0,
            }
            continue
        if cur is not None:
            ms = spill_re.search(line)
            if ms:
                cur["stack_bytes"] = int(ms.group(1))
                cur["spill_stores"] = int(ms.group(2))
                cur["spill_loads"] = int(ms.group(3))
            mr = regs_re.search(line)
            if mr:
                cur["registers"] = int(mr.group(1))
    if cur is not None:
        kernels.append(cur)

    if len(kernels) < 10:
        raise RuntimeError(f"Auditoría PTX encontró muy pocos kernels ({len(kernels)}); revise --ptxas-options=-v")

    total = len(kernels)
    tp(f'hecho=0 total={total} unidad=kernels detalle="Auditando {total} kernels CUDA"')
    failures = []
    for i, k in enumerate(kernels, start=1):
        ok = (k["spill_stores"] == 0) and (k["spill_loads"] == 0) and (k["registers"] <= max_regs)
        if not ok:
            failures.append(k)
        tp(
            f'hecho={i} total={total} unidad=kernels '
            f'detalle="{k["name"]}: {k["registers"]} regs, spills={k["spill_stores"]}/{k["spill_loads"]}"'
        )

    if failures:
        tp(f'resultado="MAL auditar_ptx: {len(failures)} kernels con spills o exceso de registros"')
        raise RuntimeError(f"Auditoría PTX falló en: {failures}")

    max_r = max(k["registers"] for k in kernels)
    tp(f'resultado="ok auditar_ptx: {total} kernels, 0 spills, max_regs={max_r}"')
    return kernels


def stage_paridad_fase1() -> dict[str, int]:
    tp('fase=paridad_fase1 tope=120 detalle="Suite de tests Fase 1"')
    loader = unittest.TestLoader()
    mods = ["test_format_parity", "test_quant_roundtrip", "test_hadamard_codi_oracle"]
    suite = unittest.TestSuite([loader.loadTestsFromName(m) for m in mods])
    total = suite.countTestCases()
    tp(f'hecho=0 total={total} unidad=casos detalle="Corriendo {total} casos Fase 1"')

    class _Res(unittest.TestResult):
        def __init__(self) -> None:
            super().__init__()
            self.done = 0
            self.passed = 0
            self._ok = True

        def startTest(self, test) -> None:
            super().startTest(test)
            self._ok = True

        def addError(self, test, err) -> None:
            super().addError(test, err)
            self._ok = False
            print(self.errors[-1][1], file=sys.stderr, flush=True)

        def addFailure(self, test, err) -> None:
            super().addFailure(test, err)
            self._ok = False
            print(self.failures[-1][1], file=sys.stderr, flush=True)

        def stopTest(self, test) -> None:
            super().stopTest(test)
            self.done += 1
            if self._ok:
                self.passed += 1
            tp(f'hecho={self.done} total={total} unidad=casos detalle="{test.id().split(".")[-1]}"')

    res = _Res()
    suite.run(res)
    if res.failures or res.errors:
        tp(f'resultado="MAL paridad_fase1: {res.passed}/{total}"')
        raise RuntimeError(f"Tests Fase 1 fallaron: {len(res.failures)} fail, {len(res.errors)} err")
    tp(f'resultado="ok paridad_fase1: {res.passed}/{total} casos"')
    return {"passed": res.passed, "total": total}


def _cosine_sim(a: np.ndarray, b: np.ndarray) -> float:
    na = float(np.linalg.norm(a))
    nb = float(np.linalg.norm(b))
    if na == 0.0 or nb == 0.0:
        return 0.0
    return float(np.dot(a, b) / (na * nb))


def _kl_div(p_logits: np.ndarray, q_logits: np.ndarray) -> float:
    tp_t = torch.from_numpy(p_logits.astype(np.float32))
    tq_t = torch.from_numpy(q_logits.astype(np.float32))
    log_p = F.log_softmax(tp_t, dim=-1)
    log_q = F.log_softmax(tq_t, dim=-1)
    return float((log_p.exp() * (log_p - log_q)).sum().item())


def stage_paridad_e2e_codi(lib_path: Path, device_index: int) -> dict[str, Any]:
    from test_hadamard_codi_oracle import MiniQwen35

    tp('fase=paridad_e2e_codi tope=180 detalle="Paridad CUDA release vs CodiOracle dev (fp16_ref, w4_lm8_g32 y e8_mlp_w3_gdn)"')
    profiles = ["fp16_ref", "w4_lm8_g32", "e8_mlp_w3_gdn"]
    prompts = [
        [1, 7, 13, 42, 99, 3, 18],
        [5, 11, 22, 33, 44, 55],
        [2, 8, 16, 32, 64, 128, 192, 200],
        # Prompt de 21 tokens (> kPrefillTile=16) para ejercitar prefill batcheado M=16 + resto M=5
        [1, 3, 5, 7, 9, 11, 13, 15, 17, 19, 21, 23, 25, 27, 29, 31, 33, 35, 37, 39, 41],
    ]
    total_cases = len(profiles) * (len(prompts) + 3)  # +3: batch-vs-1by1, snapshot parity, hibernate/wake
    tp(f'hecho=0 total={total_cases} unidad=casos detalle="Preparando mini-Qwen3.5"')

    torch.manual_seed(20260924)
    model = MiniQwen35().eval()
    prefix = [1, 5, 9, 12, 20]
    suffix = [33, 44, 55]

    report: dict[str, Any] = {}
    done = 0

    with tempfile.TemporaryDirectory() as tmp:
        for prof in profiles:
            bacodi_path = Path(tmp) / f"mini_{prof}.bacodi"
            active_ids = list(range(128)) if prof in ("w4_lm8_g32", "e8_mlp_w3_gdn") else None
            # En MiniQwen35 (2 capas), desactivar sensitive_layers para ejercitar W2_E8_G64 y W3_LLOYD_G64 reales
            override_sens = set() if prof == "e8_mlp_w3_gdn" else None
            export_model_to_bacodi(
                model,
                out_path=bacodi_path,
                profile=prof,
                codi_k=4,
                rotate_hadamard=True,
                had_down_block=128,
                had_o_block=64,
                had_out_block=32,
                active_vocab_ids=active_ids,
                prefix_token_ids=prefix,
                override_sensitive_layers=override_sens,
            )
            if prof in ("w4_lm8_g32", "e8_mlp_w3_gdn"):
                from codi_dev.format_io import BacodiFile
                with BacodiFile(bacodi_path, verify_sha256=True) as bf:
                    emb_e = bf.get_entry("embed_tokens")
                    if emb_e.dtype != Dtype.W8_SYM_PC or emb_e.logical_shape()[0] != len(active_ids):
                        raise RuntimeError(f"embed_tokens no quedó podado+W8_SYM_PC en {prof}: {emb_e}")

            cos_list, kl_list, top1_hits = [], [], 0
            with CodiOracle(bacodi_path, mode="float_ref", device="cpu") as oracle, CudaCodiEngine(
                lib_path, bacodi_path, device_index=device_index
            ) as cuda_eng:
                for p in prompts:
                    st = oracle.new_empty_state()
                    h = oracle.prefill(p, st)
                    h_anc = oracle.run_codi_loop(h[-1], st, k=4)
                    lg_dev = oracle.logits(h_anc).numpy()

                    lg_rel = cuda_eng.eval_logits(p, run_codi=True, use_prefix_snapshot=False)
                    cos = _cosine_sim(lg_dev, lg_rel)
                    kl = _kl_div(lg_dev, lg_rel)
                    t1 = int(np.argmax(lg_dev) == np.argmax(lg_rel))
                    cos_list.append(cos)
                    kl_list.append(kl)
                    top1_hits += t1

                    done += 1
                    tp(f'hecho={done} total={total_cases} unidad=casos detalle="{prof}: cos={cos:.6f} KL={kl:.2e}"')
                    if cos < 0.9998 or kl >= 1e-3 or t1 != 1:
                        raise RuntimeError(f"Paridad falló en {prof}: cos={cos:.6f}, KL={kl:.6f}, top1={t1}")

                # Test paridad prefill batcheado (21 tok) vs prefill 1-a-1 (21 llamadas)
                p21 = prompts[-1]
                lg_batch = cuda_eng.eval_logits(p21, run_codi=True, use_prefix_snapshot=False)
                cuda_eng.reset_session(restore_prefix=False)
                for tid_1 in p21:
                    cuda_eng.prefill([tid_1])
                cuda_eng.run_codi_and_sample_graph(4)
                lg_1by1 = cuda_eng.copy_last_logits()
                cos_b = _cosine_sim(lg_batch, lg_1by1)
                kl_b = _kl_div(lg_batch, lg_1by1)
                if cos_b < 0.99999 or kl_b >= 1e-4 or int(np.argmax(lg_batch)) != int(np.argmax(lg_1by1)):
                    raise RuntimeError(f"Paridad prefill batch vs 1-a-1 falló en {prof}: cos={cos_b:.6f}, KL={kl_b:.2e}")
                done += 1
                tp(f'hecho={done} total={total_cases} unidad=casos detalle="{prof} batch-vs-1by1: cos={cos_b:.6f}"')

                # Test snapshot de prefijo (CUDA Graph vs CodiOracle)
                st_snap, _ = oracle.reset_to_prefix()
                h_snap = oracle.prefill(suffix, st_snap)
                lg_dev_snap = oracle.logits(oracle.run_codi_loop(h_snap[-1], st_snap, k=4)).numpy()
                lg_rel_snap = cuda_eng.eval_logits(suffix, run_codi=True, use_prefix_snapshot=True)
                cos_s = _cosine_sim(lg_dev_snap, lg_rel_snap)
                kl_s = _kl_div(lg_dev_snap, lg_rel_snap)
                if cos_s < 0.9998 or kl_s >= 1e-3 or int(np.argmax(lg_dev_snap)) != int(np.argmax(lg_rel_snap)):
                    raise RuntimeError(f"Paridad snapshot falló en {prof}: cos={cos_s:.6f}, KL={kl_s:.6f}")
                done += 1
                tp(f'hecho={done} total={total_cases} unidad=casos detalle="{prof} snapshot: cos={cos_s:.6f}"')

                # Test hibernate / wake
                cuda_eng.hibernate()
                if not cuda_eng.is_hibernated():
                    raise RuntimeError("hibernate() no marcó estado hibernado")
                cuda_eng.wake()
                lg_after_wake = cuda_eng.eval_logits(suffix, run_codi=True, use_prefix_snapshot=True)
                if not np.array_equal(lg_rel_snap, lg_after_wake):
                    raise RuntimeError("Logits cambiaron tras hibernate()/wake()")
                done += 1
                tp(f'hecho={done} total={total_cases} unidad=casos detalle="{prof} hibernate/wake OK"')

            report[prof] = {
                "cos_min": min(cos_list),
                "kl_max": max(kl_list),
                "top1_pct": 100.0 * top1_hits / len(prompts),
                "snapshot_cos": cos_s,
                "snapshot_kl": kl_s,
            }

    tp(
        f'resultado="ok paridad_e2e_codi: fp16_ref cos={report["fp16_ref"]["cos_min"]:.6f}, '
        f'w4_lm8_g32 cos={report["w4_lm8_g32"]["cos_min"]:.6f}, '
        f'e8_mlp_w3_gdn cos={report["e8_mlp_w3_gdn"]["cos_min"]:.6f}"'
    )
    return report


def stage_determinismo(lib_path: Path, device_index: int, runs: int = 20) -> dict[str, Any]:
    from test_hadamard_codi_oracle import MiniQwen35

    tp(f'fase=determinismo tope=120 detalle="Determinismo bit-a-bit ({runs} corridas consecutivas en RTX 3090)"')
    tp(f'hecho=0 total={runs} unidad=corridas detalle="Preparando modelo w4_lm8_g32"')

    torch.manual_seed(20260924)
    model = MiniQwen35().eval()
    prompt = [1, 7, 13, 42, 99, 3, 18]

    with tempfile.TemporaryDirectory() as tmp:
        bacodi_path = Path(tmp) / "det_w4_lm8_g32.bacodi"
        export_model_to_bacodi(
            model,
            out_path=bacodi_path,
            profile="w4_lm8_g32",
            codi_k=4,
            rotate_hadamard=True,
            had_down_block=128,
            had_o_block=64,
            had_out_block=32,
            active_vocab_ids=list(range(128)),
        )
        hashes: set[str] = set()
        ref_hash = ""
        with CudaCodiEngine(lib_path, bacodi_path, device_index=device_index) as cuda_eng:
            for r in range(1, runs + 1):
                lg = cuda_eng.eval_logits(prompt, run_codi=True, use_prefix_snapshot=False)
                h = hashlib.sha256(lg.tobytes()).hexdigest()
                hashes.add(h)
                if r == 1:
                    ref_hash = h
                tp(f'hecho={r} total={runs} unidad=corridas detalle="sha256={h[:12]}..."')

        if len(hashes) != 1:
            tp(f'resultado="MAL determinismo: {len(hashes)} hashes distintos en {runs} corridas"')
            raise RuntimeError(f"No determinista: se obtuvieron {len(hashes)} hashes distintos")

    tp(f'resultado="ok determinismo: {runs}/{runs} idénticos (sha256={ref_hash[:12]})"')
    return {"runs": runs, "unique_hashes": len(hashes), "sha256": ref_hash}


def _build_synthetic_qwen35_4b_bacodi(out_path: Path) -> None:
    """Construye rápidamente un .bacodi con geometría EXACTA de Qwen3.5-4B (w4_lm8_g32, ~1.97 GB)
    para medir ancho de banda y latencia reales en la RTX 3090 sin depender de pesos en disco."""
    D = 2560
    INTER = 9216
    NUM_LAYERS = 32
    V_ACT = 28672
    V_FULL = 28672
    HQ, HKV, HD = 16, 4, 256
    GDN_HK, GDN_HV, GDN_DK, GDN_DV, GDN_K = 16, 32, 128, 128, 4
    CONV_DIM = 2 * GDN_HK * GDN_DK + GDN_HV * GDN_DV  # 8192
    VAL_DIM = GDN_HV * GDN_DV  # 4096

    layer_types = ["full_attention" if (l % 4 == 3) else "linear_attention" for l in range(NUM_LAYERS)]
    manifest = {
        "architecture": "qwen3_5_hybrid",
        "profile": "w4_lm8_g32",
        "hidden_size": D,
        "intermediate_size": INTER,
        "num_layers": NUM_LAYERS,
        "layer_types": layer_types,
        "num_attention_heads": HQ,
        "num_key_value_heads": HKV,
        "head_dim": HD,
        "attn_output_gate": True,
        "partial_rotary_factor": 0.25,
        "rope_theta": 10000000.0,
        "rms_norm_eps": 1e-6,
        "linear_num_key_heads": GDN_HK,
        "linear_num_value_heads": GDN_HV,
        "linear_key_head_dim": GDN_DK,
        "linear_value_head_dim": GDN_DV,
        "linear_conv_kernel_dim": GDN_K,
        "full_vocab_size": V_FULL,
        "active_vocab_size": V_ACT,
        "codi_k": 4,
        "kv_int8_hadamard": True,
    }
    writer = BacodiWriter(manifest=manifest, flags=int(Flags.NONE))
    signs = make_sign_vector(D, seed=DEFAULT_SIGN_SEED)
    h20 = hadamard_20().numpy().astype(np.float32)
    gamma = np.ones(D, dtype=np.float32)
    writer.set_hadamard(
        HadamardCodiSection(
            hidden_size=D,
            had_down_block=512,
            had_o_block=256,
            had_out_block=128,
            codi_k=4,
            sign_seed=DEFAULT_SIGN_SEED,
            rms_norm_eps=1e-6,
            h_outer_dim=20,
            sign_bitmask=pack_sign_bitmask(signs),
            h_outer_matrix=h20,
            gamma_final=gamma,
        )
    )
    writer.set_vocab(
        VocabSection(
            full_vocab_size=V_FULL,
            act_to_orig=np.arange(V_ACT, dtype=np.uint32),
            orig_to_act=np.arange(V_FULL, dtype=np.int32),
        ),
        pruned=True,
    )

    # Reutilizar buffers pre-armados por shape para escribir 1.97 GB en ~1.5s
    cache_w4: dict[tuple[int, int], tuple[bytes, bytes]] = {}

    def _get_w4_g32(out_f: int, in_f: int) -> tuple[bytes, bytes]:
        key = (out_f, in_f)
        if key not in cache_w4:
            raw = bytes([0x88]) * (out_f * (in_f // 2))
            sc = np.full((out_f, in_f // 32), 0.01, dtype="<f2").tobytes()
            cache_w4[key] = (raw, sc)
        return cache_w4[key]

    def _add_w4(name: str, out_f: int, in_f: int) -> None:
        raw, sc = _get_w4_g32(out_f, in_f)
        sc_name = f"{name}.scales"
        writer.add_tensor(sc_name, sc, shape=(out_f, in_f // 32), dtype=Dtype.FP16)
        writer.add_tensor(name, raw, shape=(out_f, in_f), dtype=Dtype.W4_SYM_G32, group_size=32, scale_name=sc_name)

    # Embed FP16 y lm_head W8_SYM_PC
    writer.add_tensor("embed_tokens", np.full((V_FULL, D), 0.01, dtype="<f2").tobytes(), shape=(V_FULL, D), dtype=Dtype.FP16)
    lm_sc = np.full((V_ACT,), 0.01, dtype="<f2").tobytes()
    writer.add_tensor("lm_head.scales", lm_sc, shape=(V_ACT,), dtype=Dtype.FP16)
    writer.add_tensor("lm_head", bytes([1]) * (V_ACT * D), shape=(V_ACT, D), dtype=Dtype.W8_SYM_PC, scale_name="lm_head.scales")

    ab_raw = np.full((2 * GDN_HV, D), 0.01, dtype="<f2").tobytes()
    conv_raw = np.full((CONV_DIM, GDN_K), 0.01, dtype="<f4").tobytes()
    alog_raw = np.full((GDN_HV,), -1.0, dtype="<f4").tobytes()
    dt_raw = np.zeros((GDN_HV,), dtype="<f4").tobytes()
    gnorm_raw = np.ones((GDN_DV,), dtype="<f4").tobytes()
    qknorm_raw = np.ones((HD,), dtype="<f4").tobytes()

    for l in range(NUM_LAYERS):
        if layer_types[l] == "linear_attention":
            _add_w4(f"layers.{l}.gdn.w_qkvz", CONV_DIM + VAL_DIM, D)
            writer.add_tensor(f"layers.{l}.gdn.w_ab", ab_raw, shape=(2 * GDN_HV, D), dtype=Dtype.W16_FP16)
            writer.add_tensor(f"layers.{l}.gdn.conv1d.weight", conv_raw, shape=(CONV_DIM, GDN_K), dtype=Dtype.FP32)
            writer.add_tensor(f"layers.{l}.gdn.A_log", alog_raw, shape=(GDN_HV,), dtype=Dtype.FP32)
            writer.add_tensor(f"layers.{l}.gdn.dt_bias", dt_raw, shape=(GDN_HV,), dtype=Dtype.FP32)
            writer.add_tensor(f"layers.{l}.gdn.norm.weight", gnorm_raw, shape=(GDN_DV,), dtype=Dtype.FP32)
            _add_w4(f"layers.{l}.gdn.out_proj", D, VAL_DIM)
        else:
            _add_w4(f"layers.{l}.attn.w_qkvg", 2 * HQ * HD + 2 * HKV * HD, D)
            writer.add_tensor(f"layers.{l}.attn.q_norm.weight", qknorm_raw, shape=(HD,), dtype=Dtype.FP32)
            writer.add_tensor(f"layers.{l}.attn.k_norm.weight", qknorm_raw, shape=(HD,), dtype=Dtype.FP32)
            _add_w4(f"layers.{l}.attn.o_proj", D, HQ * HD)
        _add_w4(f"layers.{l}.mlp.w_gate_up", 2 * INTER, D)
        _add_w4(f"layers.{l}.mlp.down_proj", D, INTER)

    writer.write(out_path)


def stage_bench_puerta(cli_path: Path, device_index: int) -> dict[str, Any]:
    tp('fase=bench_puerta tope=300 detalle="Benchmark RTX 3090 (Qwen3.5-4B w4_lm8_g32, CODI K=4 + decode)"')
    tp('hecho=0 total=3 unidad=pasos detalle="Generando modelo sintético Qwen3.5-4B w4_lm8_g32"')

    with tempfile.TemporaryDirectory() as tmp:
        bench_model = Path(tmp) / "qwen35_4b_synth_w4_lm8_g32.bacodi"
        t0 = time.perf_counter()
        _build_synthetic_qwen35_4b_bacodi(bench_model)
        gen_s = time.perf_counter() - t0
        size_mb = bench_model.stat().st_size / (1024 * 1024)
        tp(f'hecho=1 total=3 unidad=pasos detalle="Modelo 4B generado ({size_mb:.1f} MB en {gen_s:.1f}s), midiendo en GPU {device_index}"')

        cmd = [
            str(cli_path),
            "-m", str(bench_model),
            "--device", str(device_index),
            "--bench-codi", "20",
            "--bench-decode", "64",
            "--profile",
        ]
        res = subprocess.run(cmd, capture_output=True, text=True)
        if res.returncode != 0:
            print(res.stdout, res.stderr, file=sys.stderr, flush=True)
            raise RuntimeError("codi-cli benchmark falló")
        tp('hecho=2 total=3 unidad=pasos detalle="Analizando métricas RTX 3090"')

        data = json.loads(res.stdout.strip().splitlines()[-1])
        tp(
            f'hecho=3 total=3 unidad=pasos '
            f'detalle="decode={data["decode_tok_per_s"]:.1f} tok/s, CODI K=4={data["codi_k_ms"]:.2f} ms"'
        )
        tp(
            f'resultado="ok bench_puerta: {data["decode_tok_per_s"]:.1f} tok/s '
            f'({data["decode_ms_per_tok"]:.2f} ms/tok), CODI K=4={data["codi_k_ms"]:.2f} ms"'
        )
        return data


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Pipeline automático de release de codi-engine")
    parser.add_argument("--device", type=int, default=0, help="Índice de GPU CUDA (default 0)")
    parser.add_argument("--cuda-arch", default="75-real;80-real;86-real;89-real;89-virtual",
                        help="Arquitecturas SM CUDA (default: Turing 75, Ampere 80/86, Ada 89 + PTX 89)")
    parser.add_argument("--build-dir", default=str(ROOT / "build"))
    parser.add_argument("--report-out", default=str(ROOT / "build" / "release_report.json"))
    args = parser.parse_args(argv)

    tp("pasos=compilar,auditar_ptx,paridad_fase1,paridad_e2e_codi,determinismo,bench_puerta")

    build_dir = Path(args.build_dir)
    report: dict[str, Any] = {"cuda_arch": args.cuda_arch, "device": args.device}

    build_log = stage_compilar(build_dir, args.cuda_arch)
    report["ptx_audit"] = stage_auditar_ptx(build_log, max_regs=128)
    report["phase1_tests"] = stage_paridad_fase1()

    lib_path = build_dir / "libcodi.so"
    cli_path = build_dir / "codi-cli"
    report["parity_e2e_codi"] = stage_paridad_e2e_codi(lib_path, args.device)
    report["determinism"] = stage_determinismo(lib_path, args.device, runs=20)
    report["benchmark_qwen35_4b"] = stage_bench_puerta(cli_path, args.device)

    out_path = Path(args.report_out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\n[release.py] COMPLETADO OK. Reporte en: {out_path}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
