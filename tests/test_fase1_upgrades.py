#!/usr/bin/env python3
"""Verification suite for Fase 1B upgrades:
1. Mejora #5: Modular [z_0, z_4] fusion + Dual Anytime k=0 companion table in CODIRT03
   (synthetic round-trip + CLI + real k01234_w4_sweep.npz eval_1171 accuracy & avg layers).
2. Mejora #6: MiniFrontRouter (~3 ms pre-router + state_keys pre-filter + hot-plug)
   and DraftSpeculator / LinearMtpSpeculator interface.
3. CodiRuntime.route_slot_anytime with and without companion k=0 CODIRT03 table.
"""
from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path
from typing import Any

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
PY_ROOT = REPO_ROOT / "python"
if str(PY_ROOT) not in sys.path:
    sys.path.insert(0, str(PY_ROOT))
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from codi_runtime.engine import (  # noqa: E402
    CodiRuntime,
    RouteDecision,
    RoutedPack,
    _load_codirt03_table,
    _score_codirt03_table,
)
from codi_runtime.mini_front import (  # noqa: E402
    DraftSpeculator,
    LinearMtpSpeculator,
    MiniFrontRouter,
)
from tools.train.mini_encoder import MiniEncoder, MiniEncoderConfig, train_mini_encoder  # noqa: E402
from tools.train.toolpack_io import write_codirouter_mproto  # noqa: E402
from tools.train.train_mlp_router_tree import _fuse_k0_k4, _train_mproto  # noqa: E402

REAL_SWEEP_NPZ = Path("/home/usuario/entrenamientos/tooltree-es/v5_codi_k4/latents/k01234_w4_sweep.npz")


def _tp(msg: str) -> None:
    print(f"@@TP {msg}", flush=True)


def test_codirt03_fusion_and_dual_synthetic() -> str:
    """Verify [z_0, z_4] fusion, CODIRT03 binary round-trip, and companion k=0 export."""
    rng = np.random.default_rng(7)
    D = 128
    classes = ["prose", "weather", "timer", "calendar"]
    C = len(classes)
    n_per = 60

    # Orthonormal class centers for k=4 and slightly noisier centers for k=0
    q4, _ = np.linalg.qr(rng.standard_normal((D, C)).astype(np.float32))
    q0, _ = np.linalg.qr(rng.standard_normal((D, C)).astype(np.float32))
    centers_k4 = q4.T  # [C, D]
    centers_k0 = (0.75 * q4 + 0.25 * q0).T
    centers_k0 /= np.linalg.norm(centers_k0, axis=1, keepdims=True) + 1e-8

    z0_parts, z4_parts, y_parts = [], [], []
    for c in range(C):
        z4_parts.append(centers_k4[c] + 0.12 * rng.standard_normal((n_per, D)).astype(np.float32))
        z0_parts.append(centers_k0[c] + 0.16 * rng.standard_normal((n_per, D)).astype(np.float32))
        y_parts.append(np.full((n_per,), c, dtype=np.int64))

    Z0 = np.concatenate(z0_parts, axis=0)
    Z4 = np.concatenate(z4_parts, axis=0)
    y = np.concatenate(y_parts, axis=0)

    # 1. Verify _fuse_k0_k4 preserves dimension D and unit L2 norm
    Z_fused = _fuse_k0_k4(Z0, Z4, k0_weight=0.35)
    assert Z_fused.shape == (len(y), D), f"Unexpected fused shape: {Z_fused.shape}"
    norms = np.linalg.norm(Z_fused, axis=1)
    assert np.allclose(norms, 1.0, atol=1e-4), f"Fused vectors not unit-normalized: {norms[:5]}"

    # 2. Train CODIRT03 on fused [z_0, z_4] and companion k=0, write & read round-trip
    p_fused, cids_fused, tau_fused, acc_fused = _train_mproto(Z_fused, y, classes, protos_per_class=4, tau=20.0, seed=42)
    p_k0, cids_k0, tau_k0, acc_k0 = _train_mproto(Z0, y, classes, protos_per_class=4, tau=20.0, seed=42)
    assert acc_fused >= 0.95, f"Expected high fused val_acc, got {acc_fused:.4f}"
    assert acc_k0 >= 0.95, f"Expected high k=0 val_acc, got {acc_k0:.4f}"

    with tempfile.TemporaryDirectory() as td:
        td_p = Path(td)
        f_main = td_p / "root.codirouter"
        f_k0 = td_p / "root_k0.codirouter"

        write_codirouter_mproto(f_main, classes=classes, prototypes=p_fused, proto_class_ids=cids_fused, tau=tau_fused)
        write_codirouter_mproto(f_k0, classes=classes, prototypes=p_k0, proto_class_ids=cids_k0, tau=tau_k0)

        # Same binary size for fused vs companion (zero format overhead!)
        assert f_main.stat().st_size == f_k0.stat().st_size

        tbl_main = _load_codirt03_table(f_main)
        tbl_k0 = _load_codirt03_table(f_k0)
        assert tbl_main.classes == classes
        assert tbl_k0.classes == classes
        assert tbl_main.hidden_size == D

        probs_fused = _score_codirt03_table(tbl_main, Z_fused)
        probs_k0 = _score_codirt03_table(tbl_k0, Z0)
        assert probs_fused.shape == (len(y), C)
        assert float((probs_fused.argmax(axis=1) == y).mean()) >= 0.98
        assert float((probs_k0.argmax(axis=1) == y).mean()) >= 0.98

    return f"fused_acc={acc_fused*100:.1f}% k0_acc={acc_k0*100:.1f}% roundtrip=ok"


def test_codirt03_real_sweep_dual_anytime() -> str:
    """Evaluate CODIRT03 [z_0, z_4] fusion & Dual Anytime 0->4 halting on real k01234_w4_sweep.npz."""
    if not REAL_SWEEP_NPZ.is_file():
        return "skipped (k01234_w4_sweep.npz not found)"

    npz = np.load(REAL_SWEEP_NPZ, allow_pickle=True)
    Z_tr = npz["Z_tr"]  # [5, 9363, 2560]
    y_tr_str = [str(x) for x in npz["y_tr"]]
    Z_ev = npz["Z_ev"]  # [5, 1171, 2560]
    y_ev_str = [str(x) for x in npz["y_ev"]]

    classes = sorted(set(y_tr_str))
    cls_map = {c: i for i, c in enumerate(classes)}
    y_tr = np.array([cls_map[c] for c in y_tr_str], dtype=np.int64)
    y_ev = np.array([cls_map[c] for c in y_ev_str], dtype=np.int64)

    Z_tr_k0 = Z_tr[0].astype(np.float32)
    Z_tr_k4 = Z_tr[4].astype(np.float32)
    Z_ev_k0 = Z_ev[0].astype(np.float32)
    Z_ev_k4 = Z_ev[4].astype(np.float32)

    Z_tr_fused = _fuse_k0_k4(Z_tr_k0, Z_tr_k4, k0_weight=0.35)
    Z_ev_fused = _fuse_k0_k4(Z_ev_k0, Z_ev_k4, k0_weight=0.35)

    p_k4, c_k4, tau_k4, _ = _train_mproto(Z_tr_k4, y_tr, classes, protos_per_class=6, tau=20.0, seed=42)
    p_k0, c_k0, tau_k0, _ = _train_mproto(Z_tr_k0, y_tr, classes, protos_per_class=6, tau=20.0, seed=42)
    p_fs, c_fs, tau_fs, _ = _train_mproto(Z_tr_fused, y_tr, classes, protos_per_class=6, tau=20.0, seed=42)

    with tempfile.TemporaryDirectory() as td:
        td_p = Path(td)
        write_codirouter_mproto(td_p / "k4.codirouter", classes=classes, prototypes=p_k4, proto_class_ids=c_k4, tau=tau_k4)
        write_codirouter_mproto(td_p / "k0.codirouter", classes=classes, prototypes=p_k0, proto_class_ids=c_k0, tau=tau_k0)
        write_codirouter_mproto(td_p / "fused.codirouter", classes=classes, prototypes=p_fs, proto_class_ids=c_fs, tau=tau_fs)

        tbl_k4 = _load_codirt03_table(td_p / "k4.codirouter")
        tbl_k0 = _load_codirt03_table(td_p / "k0.codirouter")
        tbl_fs = _load_codirt03_table(td_p / "fused.codirouter")

        probs_k4 = _score_codirt03_table(tbl_k4, Z_ev_k4)
        probs_k0 = _score_codirt03_table(tbl_k0, Z_ev_k0)
        probs_fs = _score_codirt03_table(tbl_fs, Z_ev_fused)

    acc_k4 = float((probs_k4.argmax(axis=1) == y_ev).mean())
    acc_k0 = float((probs_k0.argmax(axis=1) == y_ev).mean())
    acc_fs = float((probs_fs.argmax(axis=1) == y_ev).mean())

    # Simulate Dual Anytime 0->4 halting at banach_tau = 0.70
    banach_tau = 0.70
    conf_k0 = probs_k0.max(axis=1)
    halt_k0 = conf_k0 >= banach_tau
    preds_dual = np.where(halt_k0, probs_k0.argmax(axis=1), probs_k4.argmax(axis=1))
    acc_dual = float((preds_dual == y_ev).mean())
    halt_rate = float(halt_k0.mean())
    avg_steps = float((~halt_k0).mean() * 4.0)
    avg_layers = avg_steps * 32.0

    # Sanity assertions on real eval_1171
    assert acc_k4 >= 0.90, f"Unexpectedly low k=4 eval_1171 acc: {acc_k4:.4f}"
    assert acc_fs >= 0.90, f"Unexpectedly low fused eval_1171 acc: {acc_fs:.4f}"
    assert acc_dual >= acc_k4 - 0.01, f"Dual anytime degraded too much: dual={acc_dual:.4f} vs k4={acc_k4:.4f}"
    assert halt_rate >= 0.50, f"Expected substantial k=0 halting, got {halt_rate:.3f}"

    return (
        f"eval_1171: k4={acc_k4*100:.2f}% k0={acc_k0*100:.2f}% fused={acc_fs*100:.2f}% "
        f"dual(tau=0.70)={acc_dual*100:.2f}% (delta={(acc_dual-acc_k4)*100:+.2f}%, "
        f"halt_k0={halt_rate*100:.1f}%, avg_layers={avg_layers:.1f}L)"
    )


def test_mini_front_router_and_speculator() -> str:
    """Test MiniFrontRouter end-to-end (tiny MiniEncoder + CODIRT03 + state_keys + hot-plug) & LinearMtpSpeculator."""
    rng = np.random.default_rng(123)
    D = 64
    classes = ["prose", "weather", "timer", "calendar"]
    q, _ = np.linalg.qr(rng.standard_normal((D, len(classes))).astype(np.float32))
    targets_by_cls = q.T  # [4, D]

    templates = {
        "prose": [
            "explain how binary search works {i}",
            "summarize the water cycle briefly {i}",
            "what is the difference between tcp and udp {i}",
            "define recursion in computer science {i}",
        ],
        "weather": [
            "check weather forecast for berlin {i}",
            "what is the temperature outside today {i}",
            "will it rain tomorrow morning {i}",
            "show weekly weather report {i}",
        ],
        "timer": [
            "set a countdown timer for {i} minutes",
            "start stopwatch alarm for {i} seconds",
            "pause the kitchen timer {i}",
            "cancel active timer number {i}",
        ],
        "calendar": [
            "create calendar event on friday {i}",
            "schedule a team meeting next week {i}",
            "list appointments for tomorrow {i}",
            "move calendar reminder to noon {i}",
        ],
    }

    prompts: list[str] = []
    latents: list[np.ndarray] = []
    labels: list[int] = []
    for c_idx, cname in enumerate(classes):
        for i in range(48):
            tpl = templates[cname][i % len(templates[cname])]
            prompts.append(tpl.format(i=i))
            latents.append(targets_by_cls[c_idx] + 0.03 * rng.standard_normal(D).astype(np.float32))
            labels.append(c_idx)

    Z_tgt = np.stack(latents, axis=0).astype(np.float32)
    y_arr = np.array(labels, dtype=np.int64)

    encoder, _metrics = train_mini_encoder(
        prompts,
        Z_tgt,
        d_mini=64,
        n_layers=1,
        n_heads=2,
        ffn_dim=128,
        max_len=64,
        epochs=18,
        batch_size=32,
        lr=3e-3,
        device="cpu",
        emit_tp=False,
        seed=42,
    )
    encoder.eval()

    Z_enc = encoder.encode_prompts(prompts, batch_size=64)
    protos, cids, tau, val_acc = _train_mproto(Z_enc, y_arr, classes, protos_per_class=2, tau=20.0, seed=42)
    assert val_acc >= 0.90, f"Expected MiniEncoder+CODIRT03 val_acc >= 0.90, got {val_acc:.3f}"

    state_keys_map = {
        "weather": ["location", "units"],
        "timer": ["active_timers"],
        "calendar": ["timezone", "upcoming_events"],
    }

    with tempfile.TemporaryDirectory() as td:
        td_p = Path(td)
        router_path = td_p / "mini_root.codirouter"
        ckpt_path = td_p / "mini_enc.pt"
        write_codirouter_mproto(router_path, classes=classes, prototypes=protos, proto_class_ids=cids, tau=tau)
        encoder.save(ckpt_path)

        # Load from checkpoint + binary .codirouter
        front = MiniFrontRouter(ckpt_path, router_path=router_path, device="cpu")

        # Warm-up 1 call so JIT/cache overhead doesn't skew latency measurement
        _ = front.pre_route("check weather forecast for berlin 1", margin_tau=0.65)

        # 1. Confident tool prompt with large JSON state -> filters state cleanly
        full_state = {
            "location": "Berlin",
            "units": "metric",
            "active_timers": [300],
            "timezone": "UTC+1",
            "upcoming_events": ["standup"],
            "unrelated_blob": "x" * 200,
        }
        raw_prompt = f"Estado: {json.dumps(full_state)}\ncheck weather forecast for berlin 5"
        res_conf = front.pre_route(raw_prompt, margin_tau=0.65, state_keys_map=state_keys_map)
        assert res_conf["branch"] == "weather", f"Expected weather, got {res_conf}"
        assert res_conf["confident"] is True, f"Expected confident=True, got {res_conf}"
        assert res_conf["filtered_prompt"] is not None
        assert "location" in res_conf["filtered_prompt"]
        assert "units" in res_conf["filtered_prompt"]
        assert "unrelated_blob" not in res_conf["filtered_prompt"]
        assert "active_timers" not in res_conf["filtered_prompt"]
        assert res_conf["latency_ms"] < 10.0, f"Expected latency < 10 ms, got {res_conf['latency_ms']:.2f} ms"

        # 2. ChatML-wrapped prompt filtering
        chatml_prompt = f"<|im_start|>user\n{raw_prompt}<|im_end|>\n<|im_start|>assistant\n"
        res_chat = front.pre_route(chatml_prompt, margin_tau=0.65, state_keys_map=state_keys_map)
        assert res_chat["confident"] is True and res_chat["filtered_prompt"] is not None
        assert res_chat["filtered_prompt"].startswith("<|im_start|>user\n")
        assert "unrelated_blob" not in res_chat["filtered_prompt"]

        # 3. Uncertain / high-threshold query -> confident=False, filtered_prompt=None (clean fallback)
        res_unc = front.pre_route(raw_prompt, margin_tau=1.01, state_keys_map=state_keys_map)
        assert res_unc["confident"] is False
        assert res_unc["filtered_prompt"] is None

        # 4. Hot-plug add_branch / remove_branch with zero coupling
        extra_proto = rng.standard_normal((2, D)).astype(np.float32)
        front.add_branch("notes", extra_proto)
        assert "notes" in front.classes
        assert front.remove_branch("notes") is True
        assert "notes" not in front.classes

    # 5. DraftSpeculator / LinearMtpSpeculator interface compatibility
    V = 32
    lm_head = np.eye(V, D, dtype=np.float32)
    step_proj = np.roll(np.eye(D, dtype=np.float32), shift=1, axis=0)
    spec: DraftSpeculator = LinearMtpSpeculator(lm_head=lm_head, step_proj=step_proj, eos_ids={999})
    z0 = np.zeros(D, dtype=np.float32)
    z0[2] = 1.0
    draft = spec.propose_draft(z0, last_token_id=2, max_draft=4)
    assert draft == [3, 4, 5, 6], f"Unexpected LinearMtpSpeculator draft: {draft}"

    # Verify compatibility with CodiRuntime.verify_tokens([cur] + draft)
    rt = CodiRuntime(mock=True)
    rt.prefill_slot(0, [1, 2, 3])
    verified = rt.verify_tokens([2] + draft)
    assert isinstance(verified, list) and len(verified) >= 1

    return f"val_acc={val_acc*100:.1f}% latency={res_conf['latency_ms']:.2f}ms draft={draft}"


def test_runtime_anytime_k0_and_backward_compat() -> str:
    """Verify CodiRuntime.route_slot_anytime with companion k=0 table and without (backward compat)."""
    D = 64
    classes = ["prose", "calendar", "email"]
    protos = np.zeros((3, D), dtype=np.float32)
    protos[0, 0] = 1.0  # prose
    protos[1, 1] = 1.0  # calendar
    protos[2, 2] = 1.0  # email
    cids = np.array([0, 1, 2], dtype=np.int64)

    with tempfile.TemporaryDirectory() as td:
        k0_path = Path(td) / "root_k0.codirouter"
        write_codirouter_mproto(k0_path, classes=classes, prototypes=protos, proto_class_ids=cids, tau=20.0)

        # Part A: Backward compatibility when no k=0 table is loaded
        rt_compat = CodiRuntime(mock=True, codi_k_override=4, toolpacks=["mock://calendar", "mock://email"])
        assert rt_compat._k0_router is None
        rt_compat.set_mock_prompt_hint(0, "agenda una reunion en el calendario")
        dec_c, steps_c = rt_compat.route_slot_anytime(0, banach_tau=0.70)
        assert steps_c == 0 and len(dec_c.packs) == 1 and dec_c.packs[0].name == "calendar"

        # Part B: Dual Anytime with companion k=0 table loaded on non-mock runtime path
        rt = CodiRuntime(mock=True, codi_k_override=4, toolpacks=["mock://calendar", "mock://email"])
        rt.info.hidden_size = D
        rt.load_anytime_k0_router(k0_path)
        assert rt._k0_router is not None

        # Simulate native (non-mock) execution path with spy hooks
        rt.mock = False
        cur_x = {"vec": np.zeros(D, dtype=np.float32)}
        step_calls: list[int] = []
        route_calls: list[int] = []

        def _fake_copy_x_res(slot_id: int = 0) -> np.ndarray:
            return cur_x["vec"].copy()

        def _fake_step(slot_ids: list[int], num_steps: int | None = None) -> None:
            step_calls.append(int(num_steps or 0))

        def _fake_route(slot_id: int, max_k: int | None = None) -> RouteDecision:
            route_calls.append(slot_id)
            return RouteDecision(
                packs=[RoutedPack(pack_id=2, name="email", weight=1.0)],
                confidence=0.92,
                prose_score=0.04,
            )

        rt.copy_slot_x_res = _fake_copy_x_res  # type: ignore[method-assign]
        rt.step_codi_batch = _fake_step  # type: ignore[method-assign]
        rt.route_slot = _fake_route  # type: ignore[method-assign]

        # B1: Confident k=0 vector aligned with "calendar" -> halts at s=0 via k=0 table!
        cur_x["vec"] = protos[1].copy()
        step_calls.clear()
        route_calls.clear()
        dec_b1, steps_b1 = rt.route_slot_anytime(0, max_steps=4, banach_tau=0.70)
        assert steps_b1 == 0, f"Expected k=0 halt, got steps={steps_b1}"
        assert len(dec_b1.packs) == 1 and dec_b1.packs[0].name == "calendar"
        assert dec_b1.confidence >= 0.70
        assert step_calls == [] and route_calls == []

        # B2: Ambiguous k=0 vector (midpoint between calendar & email) -> falls back to s>=1 route_slot!
        ambig = protos[1] + protos[2]
        cur_x["vec"] = ambig / np.linalg.norm(ambig)
        step_calls.clear()
        route_calls.clear()
        dec_b2, steps_b2 = rt.route_slot_anytime(0, max_steps=4, banach_tau=0.70)
        assert steps_b2 == 1, f"Expected fallback halt at s=1, got steps={steps_b2}"
        assert len(dec_b2.packs) == 1 and dec_b2.packs[0].name == "email"
        assert step_calls == [1] and route_calls == [0]

        # B3: Clearing companion k=0 table restores single-table behavior
        rt.load_anytime_k0_router(None)
        assert rt._k0_router is None

    return "k0_halt=s0 ambig_fallback=s1 compat=ok"


def main() -> int:
    tests = [
        ("codirt03_fusion_dual_synthetic", test_codirt03_fusion_and_dual_synthetic),
        ("codirt03_real_sweep_dual_anytime", test_codirt03_real_sweep_dual_anytime),
        ("mini_front_router_and_speculator", test_mini_front_router_and_speculator),
        ("runtime_anytime_k0_and_compat", test_runtime_anytime_k0_and_backward_compat),
    ]
    _tp("pasos=test_fase1_upgrades")
    _tp('fase=test_fase1_upgrades detalle="Ejecutando pruebas Fase 1B"')
    summaries: list[str] = []
    for idx, (name, fn) in enumerate(tests, start=1):
        res = fn()
        print(f"[PASS] {name}: {res}", flush=True)
        summaries.append(f"{name}={res}")
        _tp(f'hecho={idx} total={len(tests)} unidad=tests detalle="{name}"')
    _tp(f'resultado="ok {len(tests)}/{len(tests)} tests Fase 1B pasaron"')
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
