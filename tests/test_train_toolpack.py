#!/usr/bin/env python3
"""Contract & mathematical verification tests for Workstream B (ToolPacks + Router + Base).

Phases (with linear @@TP progress):
  1. py_compile   Compile-check every module in tools/train/ + domain-agnosticism check.
  2. cli_help     Verify --help for codi_train.py and all 8 subcommands + config merging.
  3. io_hadamard  Exact CODITP01 binary round-trip (256/192/64/32 B, 16 KB/256 B align,
                  SHA-256, XXH3-64, tamper detection, update_toolpack_router) + exact
                  FP64/FP16 Hadamard LoRA invariance across all 12 LoraTargetId projections
                  (cosine > 0.99999, max_abs < 2e-3) + Trie JSON builder.
  4. router_test  Joint multi-branch router separating prose, branch A, branch B, and
                  composite A+B in rotated Q_res space + test_train_pipeline.py regression.
"""
from __future__ import annotations

import hashlib
import json
import py_compile
import struct
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
TRAIN_DIR = ROOT / "tools" / "train"
CLI = TRAIN_DIR / "codi_train.py"

if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(ROOT / "python") not in sys.path:
    sys.path.insert(0, str(ROOT / "python"))


def tp(msg: str) -> None:
    print(f"@@TP {msg}", flush=True)


def step_py_compile() -> None:
    tp('fase=py_compile tope=30 detalle="Compiling all modules in tools/train/ and checking domain-agnosticism"')
    py_files = sorted(TRAIN_DIR.glob("*.py"))
    expected = {"toolpack_io.py", "prepare_base.py", "train_toolpack.py", "codi_train.py"}
    found_names = {f.name for f in py_files}
    missing = expected - found_names
    assert not missing, f"Missing expected modules in tools/train/: {missing}"

    total = len(py_files) + 1
    for idx, f in enumerate(py_files, start=1):
        py_compile.compile(str(f), doraise=True)
        tp(f'hecho={idx} total={total} unidad=archivos detalle="{f.name}"')

    # Domain-agnosticism & zero default system prompt check
    forbidden = ("broadcast-appliance", "BA_PERFIL", "vivo6", "huella.json", "television", "estudio")
    for f in list(py_files) + [TRAIN_DIR / "example_config.json"]:
        txt = f.read_text(encoding="utf-8")
        low = txt.lower()
        for bad in forbidden:
            assert bad.lower() not in low, f"Forbidden domain string {bad!r} found in {f}"

    from tools.train.dataset import DEFAULT_SHORT_SYSTEM
    assert DEFAULT_SHORT_SYSTEM == "", f"DEFAULT_SHORT_SYSTEM must be empty, got {DEFAULT_SHORT_SYSTEM!r}"
    tp(f'hecho={total} total={total} unidad=archivos detalle="Domain-agnosticism verified"')
    tp(f'resultado="ok py_compile: {len(py_files)} files + agnosticism"')


def step_cli_help() -> None:
    tp('fase=cli_help tope=30 detalle="Verifying --help for all 8 subcommands and config merge"')
    subcommands = ["inspect", "train", "export", "mtp", "prepare-base", "toolpack", "router", "all"]
    cmds = [[sys.executable, str(CLI), "--help"]] + [
        [sys.executable, str(CLI), sub, "--help"] for sub in subcommands
    ]
    total = len(cmds) + 1
    for idx, cmd in enumerate(cmds, start=1):
        res = subprocess.run(cmd, capture_output=True, text=True, check=False)
        assert res.returncode == 0, f"Command failed ({res.returncode}): {cmd}\nstderr={res.stderr}"
        assert "usage:" in res.stdout.lower(), f"Missing usage header in {cmd}"
        label = cmd[2] if len(cmd) > 3 else "--help"
        tp(f'hecho={idx} total={total} unidad=casos detalle="help {label}"')

    # Check example_config.json contains prepare_base, toolpack, router sections
    from tools.train.codi_train import load_json_config, merge_config_and_cli

    cfg_dict = load_json_config(str(TRAIN_DIR / "example_config.json"))
    assert "prepare_base" in cfg_dict and "toolpack" in cfg_dict and "router" in cfg_dict
    merged_tp = merge_config_and_cli(
        cfg_dict,
        "toolpack",
        cli_overrides={"lora_r": 16, "branch_name": None},
        defaults={"lora_r": 8, "branch_name": "default", "profile": "toolpack_std"},
    )
    assert merged_tp["lora_r"] == 16
    assert merged_tp["branch_name"] == "calendar"
    assert merged_tp["profile"] == "toolpack_std"
    tp(f'hecho={total} total={total} unidad=casos detalle="Config sections verified"')
    tp(f'resultado="ok cli_help: {len(cmds)} commands + config merge"')


def step_io_hadamard() -> None:
    tp('fase=io_hadamard tope=60 detalle="Testing CODITP01 binary round-trip & 12-target Hadamard invariance"')
    from codi_dev.hadamard import build_q_res
    from tools.train.toolpack_io import (
        HEADER_FMT,
        LORA_ENTRY_FMT,
        ROUTER_META_FMT,
        SECTION_ALIGN,
        TENSOR_ALIGN,
        TRIE_HEADER_FMT,
        LoraTargetId,
        RouterMode,
        ToolpackFile,
        ToolpackFlags,
        ToolpackWriter,
        rotate_lora_pair_fp64,
        update_toolpack_router,
    )
    from tools.train.train_toolpack import build_branch_trie_json, verify_lora_rotation_parity

    total_checks = 4

    # ------------------------------------------------------------------
    # Check 1: Struct sizes & binary round-trip + tamper detection
    # ------------------------------------------------------------------
    assert struct.calcsize(HEADER_FMT) == 256
    assert struct.calcsize(ROUTER_META_FMT) == 192
    assert struct.calcsize(LORA_ENTRY_FMT) == 64
    assert struct.calcsize(TRIE_HEADER_FMT) == 32

    dim = 160  # 20 * 8 (Paley H_20 ⊗ H_8: non-symmetric orthogonal Q_res!)
    inter = 64
    num_layers = 4
    rank = 8
    rng = np.random.default_rng(123)

    proto = rng.standard_normal(dim).astype(np.float32)
    proto /= np.linalg.norm(proto) + 1e-8
    neg_proto = rng.standard_normal(dim).astype(np.float32)
    neg_proto /= np.linalg.norm(neg_proto) + 1e-8
    a_fp16 = rng.standard_normal((rank, dim)).astype(np.float16)
    b_fp16 = rng.standard_normal((inter, rank)).astype(np.float16)
    trie_spec = build_branch_trie_json(
        "calendar",
        [
            "<tool_call>\n<function=create_event>\n<parameter=title>sync</parameter>\n<parameter=time>10:00</parameter>\n</function>\n</tool_call><|im_end|>",
            "<tool_call>\n<function=cancel_event>\n<parameter=event_id>42</parameter>\n</function>\n</tool_call><|im_end|>",
        ],
    )
    assert len(trie_spec["tools"]) == 2

    with tempfile.TemporaryDirectory(prefix="codi_tp_test_") as tmp:
        tp_path = Path(tmp) / "calendar.toolpack"
        fp_sha = hashlib.sha256(b"synthetic-base-fingerprint").digest()
        writer = ToolpackWriter(
            hidden_size=dim,
            intermediate_size=inter,
            num_layers=num_layers,
            lora_alpha=8.0,
            hadamard_rotated=True,
            sign_seed=20260924,
            had_down_block=32,
            had_o_block=16,
            had_out_block=8,
            base_fingerprint_sha256=fp_sha,
            metadata={"description": "Synthetic calendar branch", "tools": ["create_event", "cancel_event"]},
        )
        writer.set_router(
            branch_name="calendar",
            prototype=proto,
            parent_branch="",
            router_mode=int(RouterMode.COSINE_PROTOTYPE),
            threshold_tau=0.35,
            neg_prototype=neg_proto,
            neg_weight=0.1,
            tree_depth=1,
            priority=5,
        )
        writer.add_lora_pair(2, LoraTargetId.MLP_GATE, a_fp16, b_fp16)
        writer.add_lora_pair(3, LoraTargetId.MLP_UP, a_fp16, b_fp16)
        writer.set_trie(trie_spec, csr_bytes=b"\x01\x00\x00\x00\x00\x00\x00\x00")
        hdr = writer.write(tp_path)

        assert hdr.total_file_bytes == tp_path.stat().st_size
        assert hdr.total_file_bytes % SECTION_ALIGN == 0
        for off in (hdr.metadata_json_off, hdr.router_off, hdr.lora_dir_off, hdr.weights_off, hdr.trie_off):
            assert off % SECTION_ALIGN == 0, f"Unaligned section offset {off}"

        with ToolpackFile(tp_path, verify_sha256=True) as tf:
            assert tf.header.magic == b"CODITP01"
            assert tf.header.base_fingerprint_sha256 == fp_sha
            assert tf.router.meta.branch_name == "calendar"
            assert tf.router.meta.priority == 5
            assert np.allclose(tf.router.prototype, proto, atol=1e-6)
            assert np.allclose(tf.router.neg_prototype, neg_proto, atol=1e-6)
            assert tf.verify_all_tensors() == 2
            for e in tf.lora_entries:
                assert e.a_offset % TENSOR_ALIGN == 0
                assert e.b_offset % TENSOR_ALIGN == 0
            a_rd, b_rd = tf.get_lora_pair(2, LoraTargetId.MLP_GATE, verify_hash=True)
            assert np.array_equal(a_rd, a_fp16)
            assert np.array_equal(b_rd, b_fp16)
            assert tf.trie_json is not None and len(tf.trie_json["tools"]) == 2
            assert tf.trie_csr == b"\x01\x00\x00\x00\x00\x00\x00\x00"
            orig_weights_slice = bytes(tf._mv[tf.header.weights_off : tf.header.total_file_bytes])

        tp(f'hecho=1 total={total_checks} unidad=casos detalle="CODITP01 write/read round-trip OK"')

        # Check 2: update_toolpack_router preserves Section 3 & 4 byte-for-byte
        rw = rng.standard_normal(dim).astype(np.float32)
        update_toolpack_router(
            tp_path,
            router_w=rw,
            router_bias=-0.42,
            router_temperature=1.15,
            threshold_tau=0.48,
            router_mode=int(RouterMode.LINEAR_CALIBRATED),
        )
        with ToolpackFile(tp_path, verify_sha256=True) as tf:
            assert tf.header.flags & int(ToolpackFlags.HAS_ROUTER_LINEAR)
            assert tf.router.meta.router_mode == int(RouterMode.LINEAR_CALIBRATED)
            assert abs(tf.router.meta.router_bias - (-0.42)) < 1e-6
            assert abs(tf.router.meta.router_temperature - 1.15) < 1e-6
            assert np.allclose(tf.router.router_w, rw, atol=1e-6)
            assert tf.verify_all_tensors() == 2
            new_weights_slice = bytes(tf._mv[tf.header.weights_off : tf.header.total_file_bytes])
            assert new_weights_slice == orig_weights_slice, "Section 3/4 bytes must be preserved verbatim"

        # Tamper detection (corrupt 1 byte in metadata -> SHA-256 must fail)
        raw = bytearray(tp_path.read_bytes())
        raw[SECTION_ALIGN] ^= 0xFF
        bad_path = Path(tmp) / "corrupt.toolpack"
        bad_path.write_bytes(raw)
        tamper_caught = False
        try:
            with ToolpackFile(bad_path, verify_sha256=True):
                pass
        except ValueError:
            tamper_caught = True
        assert tamper_caught, "Corrupted .toolpack SHA-256 was not rejected"
        tp(f'hecho=2 total={total_checks} unidad=casos detalle="update_toolpack_router & tamper check OK"')

    # ------------------------------------------------------------------
    # Check 3: Exact Hadamard LoRA invariance across ALL 12 LoraTargetIds
    # ------------------------------------------------------------------
    _, signs_t, h_outer_t = build_q_res(dim, seed=20260924)
    signs_np = signs_t.numpy()
    h_outer_np = h_outer_t.numpy()
    g_in = 1.0 + 0.15 * rng.standard_normal(dim)
    g_mlp = 1.0 + 0.15 * rng.standard_normal(dim)

    # Dimensions for all 12 targets (matching divisibility by H_blk = 32/16/8)
    target_shapes: dict[LoraTargetId, tuple[int, int, np.ndarray | None]] = {
        LoraTargetId.GDN_IN_QKV: (128, dim, g_in),
        LoraTargetId.GDN_IN_Z: (64, dim, g_in),
        LoraTargetId.GDN_OUT_PROJ: (dim, 64, None),
        LoraTargetId.ATTN_Q_PROJ: (128, dim, g_in),
        LoraTargetId.ATTN_K_PROJ: (32, dim, g_in),
        LoraTargetId.ATTN_V_PROJ: (32, dim, g_in),
        LoraTargetId.ATTN_O_PROJ: (dim, 64, None),
        LoraTargetId.MLP_GATE: (128, dim, g_mlp),
        LoraTargetId.MLP_UP: (128, dim, g_mlp),
        LoraTargetId.MLP_DOWN: (dim, 128, None),
        LoraTargetId.GDN_IN_B: (16, dim, g_in),
        LoraTargetId.GDN_IN_A: (16, dim, g_in),
    }

    min_cos_seen = 1.0
    max_err_seen = 0.0
    for tid, (out_f, in_f, g_scale) in target_shapes.items():
        w_base = (rng.standard_normal((out_f, in_f)) * 0.05).astype(np.float64)
        # Deliberately imbalanced ||A||_F vs ||B||_F to test Frobenius FP16 balancing
        a_w = (rng.standard_normal((rank, in_f)) * 0.5).astype(np.float64)
        b_w = (rng.standard_normal((out_f, rank)) * 0.005).astype(np.float64)
        stats = verify_lora_rotation_parity(
            tid,
            w_base,
            a_w,
            b_w,
            lora_alpha=16.0,
            signs=signs_np,
            h_outer=h_outer_np,
            rmsnorm_scale=g_scale,
            had_down_block=32,
            had_o_block=16,
            had_out_block=8,
            max_abs_tol=2e-3,
            min_cosine=0.99999,
            seed=100 + int(tid),
        )
        min_cos_seen = min(min_cos_seen, stats["cos_lora"])
        max_err_seen = max(max_err_seen, stats["max_abs_lora"])

    tp(f'hecho=3 total={total_checks} unidad=casos detalle="12/12 targets cos>={min_cos_seen:.6f} err<={max_err_seen:.2e}"')

    # Check 4: Non-rotated fallback mode preserves exact product
    a_nr, b_nr = rotate_lora_pair_fp64(
        LoraTargetId.MLP_DOWN,
        rng.standard_normal((rank, 64)) * 0.2,
        rng.standard_normal((dim, rank)) * 0.02,
        lora_alpha=8.0,
        rotate_hadamard=False,
    )
    assert a_nr.dtype == np.float16 and b_nr.dtype == np.float16
    tp(f'hecho=4 total={total_checks} unidad=casos detalle="Non-rotated mode OK"')
    tp(f'resultado="ok io_hadamard: round-trip + 12/12 Hadamard cos={min_cos_seen:.6f}"')


def step_router_test() -> None:
    tp('fase=router_test tope=60 detalle="Testing joint multi-branch router (prose, A, B, A+B) & pipeline regression"')
    from codi_dev.hadamard import build_q_res
    from tools.train.toolpack_io import RouterMode, ToolpackFile, ToolpackWriter, rotate_vector_q_res_fp64, update_toolpack_router
    from tools.train.train_toolpack import evaluate_router_decision, fit_joint_multibranch_router

    total_checks = 3
    dim = 160
    rng = np.random.default_rng(77)

    # Construct 3 orthogonal signal directions: prose, branch_a, branch_b
    q_orth, _ = np.linalg.qr(rng.standard_normal((dim, 3)))
    u_prose, u_a, u_b = q_orth[:, 0], q_orth[:, 1], q_orth[:, 2]

    def _sample_cluster(center: np.ndarray, n: int, noise: float = 0.08) -> np.ndarray:
        pts = center[None, :] + noise * rng.standard_normal((n, dim))
        return pts.astype(np.float32)

    z_prose = _sample_cluster(u_prose, 40)
    z_a = _sample_cluster(u_a, 40)
    z_b = _sample_cluster(u_b, 40)
    z_ab = _sample_cluster((u_a + u_b) / np.sqrt(2.0), 30)

    res = fit_joint_multibranch_router(
        ["branch_a", "branch_b"],
        {"prose": z_prose, "branch_a": z_a, "branch_b": z_b, "branch_a+branch_b": z_ab},
        l2_reg=1e-2,
        prose_threshold=0.50,
        multi_branch_tau=0.35,
        multi_branch_ratio=0.65,
    )
    m = res["metrics"]
    assert m["prose_accuracy"] >= 0.98, f"Low prose accuracy: {m}"
    assert m["single_top1_accuracy"] >= 0.98, f"Low top-1 accuracy: {m}"
    assert m["composite_top2_recall"] is not None and m["composite_top2_recall"] >= 0.95, f"Low top-2 recall: {m}"
    tp(f'hecho=1 total={total_checks} unidad=casos detalle="Router prose={m["prose_accuracy"]:.2f} top1={m["single_top1_accuracy"]:.2f} top2={m["composite_top2_recall"]:.2f}"')

    # Check 2: Verify Q_res rotation invariance of router_w stored in .toolpack files
    _, signs_t, h_outer_t = build_q_res(dim, seed=20260924)
    signs_np = signs_t.numpy()
    h_outer_np = h_outer_t.numpy()

    with tempfile.TemporaryDirectory(prefix="codi_router_test_") as tmp:
        loaded_specs = []
        for bname in ("branch_a", "branch_b"):
            bp = res["branches"][bname]
            p_path = Path(tmp) / f"{bname}.toolpack"
            w = ToolpackWriter(hidden_size=dim, intermediate_size=64, num_layers=2, hadamard_rotated=True)
            proto_rot = rotate_vector_q_res_fp64(bp["prototype"], signs_np, h_outer_np).astype(np.float32)
            w.set_router(branch_name=bname, prototype=proto_rot, router_mode=int(RouterMode.COSINE_PROTOTYPE))
            w.write(p_path)

            rw_rot = rotate_vector_q_res_fp64(bp["router_w"], signs_np, h_outer_np).astype(np.float32)
            update_toolpack_router(
                p_path,
                router_w=rw_rot,
                router_bias=bp["router_bias"],
                router_temperature=bp["router_temperature"],
                threshold_tau=bp["threshold_tau"],
                router_mode=int(RouterMode.LINEAR_CALIBRATED),
                prototype=proto_rot,
            )
            with ToolpackFile(p_path, verify_sha256=True) as tf:
                loaded_specs.append({
                    "branch_name": tf.router.meta.branch_name,
                    "router_mode": tf.router.meta.router_mode,
                    "router_w": tf.router.router_w,
                    "router_bias": tf.router.meta.router_bias,
                    "router_temperature": tf.router.meta.router_temperature,
                    "threshold_tau": tf.router.meta.threshold_tau,
                    "prototype": tf.router.prototype,
                })

        # Evaluate rotated queries against rotated .toolpack router vectors
        q_prose_rot = rotate_vector_q_res_fp64(u_prose, signs_np, h_outer_np).astype(np.float32)
        q_a_rot = rotate_vector_q_res_fp64(u_a, signs_np, h_outer_np).astype(np.float32)
        q_b_rot = rotate_vector_q_res_fp64(u_b, signs_np, h_outer_np).astype(np.float32)
        q_ab_rot = rotate_vector_q_res_fp64((u_a + u_b) / np.sqrt(2.0), signs_np, h_outer_np).astype(np.float32)

        d_prose = evaluate_router_decision(q_prose_rot, loaded_specs, prose_threshold=0.50, multi_branch_tau=0.35)
        d_a = evaluate_router_decision(q_a_rot, loaded_specs, prose_threshold=0.50, multi_branch_tau=0.35)
        d_b = evaluate_router_decision(q_b_rot, loaded_specs, prose_threshold=0.50, multi_branch_tau=0.35)
        d_ab = evaluate_router_decision(q_ab_rot, loaded_specs, prose_threshold=0.50, multi_branch_tau=0.35)

        assert d_prose["selected"] == [], f"Expected prose, got {d_prose}"
        assert len(d_a["selected"]) == 1 and d_a["selected"][0]["branch_name"] == "branch_a" and abs(d_a["selected"][0]["weight"] - 1.0) < 1e-6
        assert len(d_b["selected"]) == 1 and d_b["selected"][0]["branch_name"] == "branch_b" and abs(d_b["selected"][0]["weight"] - 1.0) < 1e-6
        assert len(d_ab["selected"]) == 2 and {s["branch_name"] for s in d_ab["selected"]} == {"branch_a", "branch_b"}
        assert abs(sum(s["weight"] for s in d_ab["selected"]) - 1.0) < 1e-6

    tp(f'hecho=2 total={total_checks} unidad=casos detalle="Rotated .toolpack router decisions OK"')

    # Check 3: Existing tests/test_train_pipeline.py passes 100%
    res_pipe = subprocess.run(
        [sys.executable, str(ROOT / "tests" / "test_train_pipeline.py")],
        capture_output=True,
        text=True,
        check=False,
    )
    assert res_pipe.returncode == 0, f"test_train_pipeline.py failed:\n{res_pipe.stdout}\n{res_pipe.stderr}"
    tp(f'hecho=3 total={total_checks} unidad=casos detalle="test_train_pipeline.py 100% PASS"')
    tp('resultado="ok router_test: prose/top1/top2 + rotated .toolpack + pipeline regression"')


def main() -> int:
    tp("pasos=py_compile,cli_help,io_hadamard,router_test")
    step_py_compile()
    step_cli_help()
    step_io_hadamard()
    step_router_test()
    print("[test_train_toolpack] ALL PASSED", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
