#!/usr/bin/env python3
"""Tests for Bloque 2 Runtime & Router upgrades:
1. Native NoOOV subword BPE fallback in CodiRuntime.encode().
2. Anytime Adaptive Banach Halting (route_slot_anytime) & U-shaped attractor
   invariant in ContinuousBatchScheduler + server CLI --banach-tau.
"""
from __future__ import annotations

import importlib.util
import sys
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
PY_ROOT = REPO_ROOT / "python"
if str(PY_ROOT) not in sys.path:
    sys.path.insert(0, str(PY_ROOT))

from codi_runtime.engine import CodiRuntime, RouteDecision, RoutedPack  # noqa: E402
from codi_runtime.scheduler import ContinuousBatchScheduler  # noqa: E402

REAL_BACODI_PATH = Path("/home/usuario/entrenamientos/tooltree-es/v5_codi_k4/base/base-k4-w4_lm8_g32.bacodi")


def _tp(msg: str) -> None:
    print(f"@@TP {msg}", flush=True)


class _SyntheticBpeTokenizer:
    """Minimal deterministic tokenizer for testing NoOOV subword fallback."""

    def __init__(self) -> None:
        self.eos_ids = {999}
        self._p2i: dict[str, int] = {
            "hello": 10,
            " ": 11,
            "world": 12,
            " world": 13,  # OOV merged token -> splits to " " (11) + "world" (12)
            "rare": 14,   # OOV token -> splits char-by-char: r, a, r, e
            "r": 20,
            "a": 21,
            "e": 22,
            "ok": 30,
        }
        self._i2p: dict[int, str] = {v: k for k, v in self._p2i.items()}

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        if text in self._p2i:
            return [self._p2i[text]]
        if text == "hello world rare":
            return [10, 13, 11, 14]
        if text == "hello ok":
            return [10, 11, 30]
        out: list[int] = []
        for ch in text:
            if ch in self._p2i:
                out.append(self._p2i[ch])
            else:
                out.append(ord(ch) + 1000)
        return out

    def decode(self, token_ids: list[int], skip_special_tokens: bool = False) -> str:
        return "".join(self._i2p.get(tid, "") for tid in token_ids)


def test_nooov_synthetic() -> None:
    rt = CodiRuntime(mock=True)
    rt.tokenizer = _SyntheticBpeTokenizer()  # type: ignore[assignment]
    rt._active_vocab = {10, 11, 12, 20, 21, 22, 30}

    assert rt.active_vocab == {10, 11, 12, 20, 21, 22, 30}

    # 1. In-vocab fast path: exact same token IDs
    ids_in = rt.encode("hello ok")
    assert ids_in == [10, 11, 30], f"Expected [10, 11, 30], got {ids_in}"

    # 2. OOV tokens: " world" (13) -> [11, 12]; "rare" (14) -> [20, 21, 20, 22]
    ids_oov = rt.encode("hello world rare")
    assert ids_oov == [10, 11, 12, 11, 20, 21, 20, 22], f"Unexpected NoOOV output: {ids_oov}"
    assert all(tid in rt.active_vocab for tid in ids_oov), "All emitted tokens must be in active_vocab"

    # 3. oov_fallback=False leaves original OOV IDs intact
    ids_raw = rt.encode("hello world rare", oov_fallback=False)
    assert ids_raw == [10, 13, 11, 14], f"Expected raw IDs, got {ids_raw}"


def test_nooov_real_bacodi() -> str:
    if not REAL_BACODI_PATH.is_file():
        return "skipped (real .bacodi not found)"

    from codi_dev.format_io import BacodiFile  # type: ignore

    with BacodiFile(REAL_BACODI_PATH, verify_sha256=False) as bf:
        assert bf.vocab is not None and bf.vocab.act_to_orig is not None
        active = set(int(x) for x in bf.vocab.act_to_orig.tolist())

    assert len(active) > 1000, f"Unexpectedly small active_vocab: {len(active)}"

    # Attach active_vocab to a mock runtime with real tokenizer if available
    rt = CodiRuntime(mock=True)
    rt._active_vocab = active

    tok_loaded = False
    try:
        from codi_runtime.engine import _load_tokenizer

        rt.tokenizer = _load_tokenizer("Qwen/Qwen3.5-4B", REAL_BACODI_PATH)
        tok_loaded = True
    except Exception:
        tok_loaded = False

    if not tok_loaded:
        return f"active_vocab loaded ({len(active)} tokens); real tokenizer unavailable offline"

    # Verify in-vocab ASCII text stays unchanged
    in_ids = rt.encode("hola mundo", oov_fallback=True)
    raw_in_ids = rt.encode("hola mundo", oov_fallback=False)
    if all(t in active for t in raw_in_ids):
        assert in_ids == raw_in_ids, "In-vocab real text should not be altered"

    # Find an OOV token in the full tokenizer vocab whose decoded piece is printable ASCII/Latin
    sample_oov_piece = None
    sample_oov_tid = None
    for probe in (" superfantastico", " desoxirribonucleico", " electroencefalograma", " anticonstitucional"):
        tids = rt.tokenizer.encode(probe, add_special_tokens=False)
        for tid in tids:
            if tid not in active:
                piece = rt.tokenizer.decode([tid], skip_special_tokens=False)
                if len(piece) > 1:
                    sample_oov_tid = tid
                    sample_oov_piece = piece
                    break
        if sample_oov_piece is not None:
            break

    if sample_oov_piece is not None:
        raw_ids = rt.encode(sample_oov_piece, oov_fallback=False)
        fixed_ids = rt.encode(sample_oov_piece, oov_fallback=True)
        assert sample_oov_tid in raw_ids
        assert sample_oov_tid not in fixed_ids, f"OOV token {sample_oov_tid} ({sample_oov_piece!r}) was not split"
        assert rt.decode(fixed_ids, skip_special_tokens=False) == sample_oov_piece
        return f"ok ({len(active)} active tokens; split OOV {sample_oov_tid}->{fixed_ids})"

    return f"ok ({len(active)} active tokens; all probes already in-vocab)"


def test_route_slot_anytime() -> None:
    rt = CodiRuntime(mock=True, codi_k_override=4, toolpacks=["mock://calendar", "mock://email"])
    step_calls: list[tuple[list[int], int | None]] = []
    orig_step = rt.step_codi_batch

    def _spy_step(slot_ids: list[int], num_steps: int | None = None) -> None:
        step_calls.append((list(slot_ids), num_steps))
        orig_step(slot_ids, num_steps=num_steps)

    rt.step_codi_batch = _spy_step  # type: ignore[method-assign]

    # Case A: High-confidence prose halts at s=0 (0 CODI steps)
    step_calls.clear()
    rt.set_mock_prompt_hint(0, "explica brevemente que es un algoritmo")
    dec, steps = rt.route_slot_anytime(0, banach_tau=0.70)
    assert dec.packs == [], f"Expected prose, got {dec.packs}"
    assert dec.prose_score >= 0.70
    assert steps == 0, f"Expected s=0 halt for confident prose, got {steps}"
    assert step_calls == [], f"Expected 0 step_codi_batch calls, got {step_calls}"

    # Case B: High-confidence tool halts at s=0 (0 CODI steps during routing)
    step_calls.clear()
    rt.set_mock_prompt_hint(0, "agenda una reunion en el calendario")
    dec, steps = rt.route_slot_anytime(0, banach_tau=0.70)
    assert len(dec.packs) == 1 and dec.packs[0].name == "calendar"
    assert dec.confidence >= 0.70
    assert steps == 0, f"Expected s=0 halt for confident tool, got {steps}"
    assert step_calls == [], f"Expected 0 step_codi_batch calls, got {step_calls}"

    # Case C: Low-confidence boundary query steps all the way to s=4
    step_calls.clear()
    call_idx = {"n": 0}
    orig_route = rt.route_slot

    def _low_conf_route(slot_id: int, max_k: int | None = None) -> RouteDecision:
        call_idx["n"] += 1
        return RouteDecision(
            packs=[RoutedPack(pack_id=1, name="calendar", weight=1.0)],
            confidence=0.45 + 0.05 * call_idx["n"],  # max 0.70 only at call 5 (step 4)
            prose_score=0.30,
        )

    rt.route_slot = _low_conf_route  # type: ignore[method-assign]
    dec, steps = rt.route_slot_anytime(0, max_steps=4, banach_tau=0.80)
    assert steps == 4, f"Expected s=4 for low-conf boundary query, got {steps}"
    assert len(step_calls) == 4 and all(ns == 1 for _, ns in step_calls), f"Unexpected step calls: {step_calls}"

    # Case D: Boundary query that crosses banach_tau at s=2 halts at s=2
    step_calls.clear()
    seq = [0.40, 0.55, 0.78, 0.90]
    idx2 = {"n": 0}

    def _mid_conf_route(slot_id: int, max_k: int | None = None) -> RouteDecision:
        c = seq[min(idx2["n"], len(seq) - 1)]
        idx2["n"] += 1
        return RouteDecision(
            packs=[RoutedPack(pack_id=1, name="calendar", weight=1.0)],
            confidence=c,
            prose_score=1.0 - c,
        )

    rt.route_slot = _mid_conf_route  # type: ignore[method-assign]
    dec, steps = rt.route_slot_anytime(0, max_steps=4, banach_tau=0.70)
    assert steps == 2, f"Expected s=2 halt, got {steps}"
    assert len(step_calls) == 2

    # Case E: banach_tau=0.0 runs full k_total in one call
    step_calls.clear()
    rt.route_slot = orig_route  # type: ignore[method-assign]
    dec, steps = rt.route_slot_anytime(0, max_steps=4, banach_tau=0.0)
    assert steps == 4
    assert step_calls == [([0], 4)], f"Expected single full step_codi_batch([0], 4), got {step_calls}"

    # Case F: max_steps=0 runs zero steps
    step_calls.clear()
    dec, steps = rt.route_slot_anytime(0, max_steps=0, banach_tau=0.70)
    assert steps == 0
    assert step_calls == []


def test_scheduler_banach_attractor_invariant() -> None:
    rt = CodiRuntime(mock=True, codi_k_override=4, toolpacks=["mock://calendar", "mock://email"])
    events: list[tuple[str, Any]] = []

    orig_step = rt.step_codi_batch
    orig_set_tp = rt.set_slot_toolpacks
    orig_run = rt.run_codi_batch

    def _spy_step(slot_ids: list[int], num_steps: int | None = None) -> None:
        events.append(("step_codi_batch", (list(slot_ids), num_steps)))
        orig_step(slot_ids, num_steps=num_steps)

    def _spy_set_tp(slot_id: int, pack_ids: list[int], weights: list[float]) -> None:
        events.append(("set_slot_toolpacks", (slot_id, list(pack_ids))))
        orig_set_tp(slot_id, pack_ids, weights)

    def _spy_run(slot_ids: list[int], num_steps: int | None = None) -> list[int]:
        events.append(("run_codi_batch", (list(slot_ids), num_steps)))
        return orig_run(slot_ids, num_steps=num_steps)

    rt.step_codi_batch = _spy_step  # type: ignore[method-assign]
    rt.set_slot_toolpacks = _spy_set_tp  # type: ignore[method-assign]
    rt.run_codi_batch = _spy_run  # type: ignore[method-assign]

    sched = ContinuousBatchScheduler(rt, banach_tau=0.70)
    sched.start()
    try:
        # 1. Confident prose -> 0 CODI steps executed, direct emit with num_steps=0!
        events.clear()
        res_prose = sched.generate(prompt="que es una estructura de datos", max_tokens=16)
        assert res_prose.routed_packs == []
        assert res_prose.banach_steps_used == 0
        assert res_prose.metrics_dict().get("banach_steps_used") == 0
        step_evts = [e for e in events if e[0] == "step_codi_batch"]
        assert step_evts == [], f"Prose must NOT run remaining CODI steps! Got {step_evts}"
        run_evts = [e for e in events if e[0] == "run_codi_batch"]
        assert run_evts == [("run_codi_batch", ([0], 0))], f"Expected direct emit num_steps=0, got {run_evts}"

        # 2. Confident tool (halts at s=0) -> MUST complete remaining 4 steps BEFORE set_slot_toolpacks + commit!
        events.clear()
        res_tool = sched.generate(prompt="crear evento en calendario para manana", max_tokens=16)
        assert len(res_tool.routed_packs) == 1 and res_tool.routed_packs[0]["name"] == "calendar"
        assert res_tool.banach_steps_used == 0
        assert events == [
            ("step_codi_batch", ([0], 4)),
            ("set_slot_toolpacks", (0, [1])),
            ("run_codi_batch", ([0], 1)),
        ], f"Unexpected U-shaped attractor sequence for s=0 tool: {events}"

        # 3. Mid-step tool (halts at s=2) -> 2 routing steps + 2 completion steps BEFORE set_slot_toolpacks!
        events.clear()
        orig_route = rt.route_slot
        confs = [0.40, 0.55, 0.85]
        idx = {"n": 0}

        def _mid_route(slot_id: int, max_k: int | None = None) -> RouteDecision:
            c = confs[min(idx["n"], len(confs) - 1)]
            idx["n"] += 1
            return RouteDecision(
                packs=[RoutedPack(pack_id=2, name="email", weight=1.0)],
                confidence=c,
                prose_score=1.0 - c,
            )

        rt.route_slot = _mid_route  # type: ignore[method-assign]
        try:
            res_mid = sched.generate(prompt="enviar correo de prueba", max_tokens=16)
        finally:
            rt.route_slot = orig_route  # type: ignore[method-assign]

        assert res_mid.banach_steps_used == 2
        assert events == [
            ("step_codi_batch", ([0], 1)),
            ("step_codi_batch", ([0], 1)),
            ("step_codi_batch", ([0], 2)),
            ("set_slot_toolpacks", (0, [2])),
            ("run_codi_batch", ([0], 1)),
        ], f"Unexpected U-shaped attractor sequence for s=2 tool: {events}"
    finally:
        sched.stop()

    # 4. Disabled Banach (banach_tau=0.0) -> exact legacy batched step_codi_batch(slot_ids)
    sched_off = ContinuousBatchScheduler(rt, banach_tau=0.0)
    sched_off.start()
    try:
        events.clear()
        res_off = sched_off.generate(prompt="que es un arbol binario", max_tokens=16)
        assert res_off.banach_steps_used is None
        assert "banach_steps_used" not in res_off.metrics_dict()
        assert events[0] == ("step_codi_batch", ([0], None)), f"Expected legacy batched step_codi_batch, got {events}"
    finally:
        sched_off.stop()


def test_server_cli_banach_tau() -> None:
    server_path = REPO_ROOT / "examples" / "codi_server" / "server.py"
    spec = importlib.util.spec_from_file_location("codi_server_mod", server_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    ap = mod.build_arg_parser()
    args_default = ap.parse_args(["--mock"])
    assert abs(args_default.banach_tau - 0.70) < 1e-9, f"Expected default 0.70, got {args_default.banach_tau}"

    args_zero = ap.parse_args(["--mock", "--banach-tau", "0.0"])
    assert args_zero.banach_tau == 0.0

    args_custom = ap.parse_args(["--mock", "--banach-tau", "0.85"])
    assert abs(args_custom.banach_tau - 0.85) < 1e-9


def main() -> int:
    tests: list[tuple[str, Any]] = [
        ("nooov_synthetic", test_nooov_synthetic),
        ("nooov_real_bacodi", test_nooov_real_bacodi),
        ("route_slot_anytime", test_route_slot_anytime),
        ("scheduler_banach_attractor_invariant", test_scheduler_banach_attractor_invariant),
        ("server_cli_banach_tau", test_server_cli_banach_tau),
    ]
    total = len(tests)
    _tp("pasos=runtime_v2")
    _tp(f'fase=runtime_v2 tope=120 detalle="Bloque 2 Runtime & Router v2 tests"')
    for idx, (name, fn) in enumerate(tests, start=1):
        _tp(f'hecho={idx - 1} total={total} unidad=casos detalle="Ejecutando {name}"')
        note = fn()
        suffix = f" ({note})" if isinstance(note, str) and note else ""
        print(f"[PASS] {name}{suffix}", flush=True)
        _tp(f'hecho={idx} total={total} unidad=casos detalle="OK {name}"')
    _tp(f'resultado="ok {total}/{total} casos aprobados"')
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
