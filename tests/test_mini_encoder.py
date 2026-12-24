#!/usr/bin/env python3
"""Standalone verification suite for Model-Coupled Mini-Encoder (#30)."""
from __future__ import annotations

import json
import os
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import torch

_REPO_ROOT = Path(__file__).resolve().parents[1]
_TRAIN_DIR = _REPO_ROOT / "tools" / "train"
_PY_DIR = _REPO_ROOT / "python"
for _p in (_TRAIN_DIR, _PY_DIR):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import mini_encoder as me  # noqa: E402

REAL_BACODI = Path("/home/usuario/entrenamientos/tooltree-es/v5_codi_k4/base/base-k4-w4_lm8_g32.bacodi")
REAL_TOKENIZER_DIR = Path("/home/usuario/entrenamientos/tooltree-es/v5_codi_k4/base_merged")


def _tp(msg: str) -> None:
    print(f"@@TP {msg}", flush=True)


class _MockTokenizer:
    """Minimal BPE-like mock tokenizer with some pruned whole-word tokens."""

    def __init__(self) -> None:
        self._vocab: dict[str, int] = {}
        self._inv: dict[int, str] = {}
        # Active printable ASCII characters in IDs [0..95]
        for i in range(96):
            ch = chr(32 + i)
            self._vocab[ch] = i
            self._inv[i] = ch
        # Multi-character tokens: some active (100..103), some pruned (200..203)
        extras = {
            "weather": 100,
            "timer": 101,
            "calendar": 102,
            "notes": 103,
            " forecast": 200,  # pruned, leading space
            "schedule": 201,   # pruned, no leading space
            " reminder": 202,  # pruned, leading space
            "xyzzy": 203,      # pruned rare word
        }
        for k, v in extras.items():
            self._vocab[k] = v
            self._inv[v] = k

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        if text in self._vocab:
            return [self._vocab[text]]
        ids: list[int] = []
        i = 0
        n = len(text)
        keys = sorted((k for k in self._vocab if len(k) > 1), key=len, reverse=True)
        while i < n:
            matched = False
            for k in keys:
                if text.startswith(k, i):
                    ids.append(self._vocab[k])
                    i += len(k)
                    matched = True
                    break
            if not matched:
                ch = text[i]
                ids.append(self._vocab.get(ch, 999))  # 999 = completely unknown
                i += 1
        return ids

    def decode(self, ids: list[int], skip_special_tokens: bool = False) -> str:
        return "".join(self._inv.get(int(i), "?") for i in ids)


def _make_synthetic_dataset(
    n_per_cluster: int = 40,
    hidden_size: int = 128,
    seed: int = 123,
) -> tuple[list[str], np.ndarray, np.ndarray, list[int]]:
    """Build 4 cleanly separable generic topic clusters with orthogonal target latents."""
    rng = np.random.default_rng(seed)
    templates = [
        [
            "check weather forecast in city {i}",
            "what is the temperature outside today {i}",
            "will it rain tomorrow morning {i}",
            "show weekly weather report {i}",
        ],
        [
            "set a countdown timer for {i} minutes",
            "start stopwatch alarm for {i} seconds",
            "pause the kitchen timer {i}",
            "cancel active timer number {i}",
        ],
        [
            "create calendar event on friday {i}",
            "schedule a team meeting next week {i}",
            "list appointments for tomorrow {i}",
            "move calendar reminder to noon {i}",
        ],
        [
            "save shopping list to notes {i}",
            "open text note titled project {i}",
            "append summary to my notes {i}",
            "search saved notes for keyword {i}",
        ],
    ]
    # 4 orthonormal target prototypes in R^hidden_size
    q, _ = np.linalg.qr(rng.standard_normal((hidden_size, 4)).astype(np.float32))
    prototypes = q.T.astype(np.float32)  # [4, D]

    prompts: list[str] = []
    latents: list[np.ndarray] = []
    labels: list[int] = []
    for c_idx, c_templates in enumerate(templates):
        for j in range(n_per_cluster):
            tmpl = c_templates[j % len(c_templates)]
            prompts.append(tmpl.format(i=j + 1))
            noise = rng.standard_normal(hidden_size).astype(np.float32) * (0.05 / np.sqrt(hidden_size))
            v = prototypes[c_idx] + noise
            v /= np.linalg.norm(v)
            latents.append(v)
            labels.append(c_idx)
    return prompts, np.stack(latents, axis=0), prototypes, labels


def test_no_oov_and_svd() -> None:
    tok = _MockTokenizer()
    # Active vocab: IDs [0..95] + [100..103] = 100 active tokens; IDs 200..203 are pruned (-1)
    act_to_orig = np.array(list(range(96)) + [100, 101, 102, 103], dtype=np.uint32)
    orig_to_act = np.full(250, -1, dtype=np.int32)
    orig_to_act[act_to_orig] = np.arange(len(act_to_orig), dtype=np.int32)

    enc = me.NoOOVEncoder(act_to_orig, orig_to_act, tokenizer=tok)
    samples = [
        "weather forecast today",
        "schedule a reminder for xyzzy",
        "unicode café 🚀 fallback",
        "",
    ]
    for s in samples:
        ids = enc.encode(s, max_len=64)
        assert len(ids) >= 1, f"Empty encoding for {s!r}"
        assert all(0 <= tid < len(act_to_orig) for tid in ids), f"OOV/out-of-range ID in {ids}"

    # Verify leading-space pruned token " forecast" decomposed cleanly without UNK
    ids_f = enc.encode(" forecast", max_len=32)
    assert len(ids_f) >= 2 and all(0 <= tid < len(act_to_orig) for tid in ids_f)

    # Verify SVD projection preserves dominant subspace
    rng = np.random.default_rng(7)
    base_e = rng.standard_normal((512, 128)).astype(np.float32)
    proj, v_svd = me.project_embeddings_svd(base_e, d_mini=32, device="cpu")
    assert proj.shape == (512, 32)
    assert v_svd.shape == (128, 32)
    # V_svd columns must be orthonormal
    gram = (v_svd.T @ v_svd).numpy()
    assert np.allclose(gram, np.eye(32, dtype=np.float32), atol=1e-4), "V_svd not orthonormal"


def test_synthetic_distillation_roundtrip_and_cli() -> None:
    prompts, targets, prototypes, _ = _make_synthetic_dataset(n_per_cluster=48, hidden_size=128)
    tok = _MockTokenizer()
    act_to_orig = np.array(list(range(96)) + [100, 101, 102, 103], dtype=np.uint32)
    orig_to_act = np.full(250, -1, dtype=np.int32)
    orig_to_act[act_to_orig] = np.arange(len(act_to_orig), dtype=np.int32)

    rng = np.random.default_rng(99)
    mock_embed = rng.standard_normal((len(act_to_orig), 128)).astype(np.float32) * 0.1

    with tempfile.TemporaryDirectory(prefix="mini_enc_unit_") as tmpdir:
        ckpt_path = Path(tmpdir) / "mini_enc_unit.pt"
        model, metrics = me.train_mini_encoder(
            prompts,
            targets,
            embed_matrix=mock_embed,
            act_to_orig=act_to_orig,
            orig_to_act=orig_to_act,
            tokenizer=tok,
            output_path=ckpt_path,
            d_mini=64,
            n_layers=2,
            n_heads=4,
            max_len=64,
            epochs=25,
            batch_size=32,
            lr=3e-3,
            val_fraction=0.15,
            device="cpu",
            emit_tp=False,
        )
        assert ckpt_path.exists()
        assert metrics["val_cos"] > 0.90, f"Expected val_cos > 0.90, got {metrics['val_cos']:.4f}"
        # First epoch vs best epoch must show clear convergence
        first_val = metrics["history"][0]["val_cos"]
        assert metrics["val_cos"] > first_val + 0.10, f"No clear convergence: {first_val:.4f} -> {metrics['val_cos']:.4f}"

        # Save/load round-trip parity
        reloaded = me.MiniEncoder.load(ckpt_path, tokenizer=tok, device="cpu")
        sample_p = prompts[:16]
        z_orig = model.encode_prompts(sample_p, batch_size=8)
        z_load = reloaded.encode_prompts(sample_p, batch_size=8)
        assert z_orig.shape == (16, 128) and z_orig.dtype == np.float32
        cos_rt = float(np.mean(np.sum(z_orig * z_load, axis=-1)))
        assert cos_rt > 0.999, f"Round-trip cosine too low: {cos_rt:.6f}"
        norms = np.linalg.norm(z_load, axis=-1)
        assert np.allclose(norms, 1.0, atol=1e-4), "Outputs not unit-normalized"

        # CLI train + encode smoke test
        prompts_file = Path(tmpdir) / "prompts.jsonl"
        latents_file = Path(tmpdir) / "latents.npy"
        cli_ckpt = Path(tmpdir) / "cli_mini.pt"
        cli_out = Path(tmpdir) / "encoded.npy"
        prompts_file.write_text(
            "\n".join(json.dumps({"prompt": p}) for p in prompts[:32]) + "\n",
            encoding="utf-8",
        )
        np.save(latents_file, targets[:32])
        rc_t = me.main(
            [
                "train",
                "--prompts",
                str(prompts_file),
                "--latents",
                str(latents_file),
                "--output",
                str(cli_ckpt),
                "--d-mini",
                "32",
                "--n-layers",
                "1",
                "--n-heads",
                "4",
                "--epochs",
                "2",
                "--batch-size",
                "16",
                "--device",
                "cpu",
            ]
        )
        assert rc_t == 0 and cli_ckpt.exists()
        rc_e = me.main(
            [
                "encode",
                "--checkpoint",
                str(cli_ckpt),
                "--prompts",
                str(prompts_file),
                "--output",
                str(cli_out),
                "--device",
                "cpu",
            ]
        )
        assert rc_e == 0 and cli_out.exists()
        enc_arr = np.load(cli_out)
        assert enc_arr.shape == (32, 128)

        # Online corpus filtering: dedup (in-batch + existing) + cross-branch collision rejection
        # 1) Existing latent is an orthogonal/distant point -> first weather candidate is kept,
        #    in-batch duplicates are rejected, and non-weather branches are rejected as collisions.
        existing_distant = np.stack([prototypes[3]], axis=0)
        candidates = [
            {"prompt": "will it rain tomorrow morning 77"},       # novel weather -> keep
            {"prompt": "will it rain tomorrow morning 77"},       # exact in-batch dup -> dedup reject
            {"prompt": "check weather forecast in city 1"},       # tight-cluster near-dup -> dedup reject
            {"prompt": "set a countdown timer for 15 minutes"},   # timer branch -> collision reject
            {"prompt": "create calendar event on friday 9"},      # calendar branch -> collision reject
        ]
        branch_protos = {
            "weather": prototypes[0],
            "timer": prototypes[1],
            "calendar": prototypes[2],
            "notes": prototypes[3],
        }
        kept, stats = me.filter_online_corpus_examples(
            reloaded,
            candidates,
            existing_latents=existing_distant,
            dedup_cos_threshold=0.97,
            branch_prototypes=branch_protos,
            target_branch="weather",
            min_margin=0.10,
        )
        assert stats["total_candidates"] == 5
        assert stats["kept"] == 1, f"Expected 1 kept row, got stats={stats}"
        assert stats["rejected_dedup"] == 2, f"Expected 2 dedup rejections, got stats={stats}"
        assert stats["rejected_collision"] == 2, f"Expected 2 collision rejections, got stats={stats}"
        assert kept[0]["prompt"] == "will it rain tomorrow morning 77"

        # 2) Passing existing_latents that already cover weather rejects all 3 weather candidates
        existing_weather = reloaded.encode_prompts(["will it rain tomorrow morning 77"])
        kept2, stats2 = me.filter_online_corpus_examples(
            reloaded,
            candidates,
            existing_latents=existing_weather,
            dedup_cos_threshold=0.97,
            branch_prototypes=branch_protos,
            target_branch="weather",
            min_margin=0.10,
        )
        assert stats2["kept"] == 0 and stats2["rejected_dedup"] == 3 and stats2["rejected_collision"] == 2


def test_real_bacodi_integration() -> dict[str, float | int | str]:
    if not REAL_BACODI.exists():
        return {"skipped": 1, "reason": f"Missing {REAL_BACODI}"}

    dev = "cuda:0" if torch.cuda.is_available() else "cpu"
    tok_id = str(REAL_TOKENIZER_DIR) if REAL_TOKENIZER_DIR.exists() else ""

    # Build 256 domain-agnostic prompts across 4 synthetic latent directions in D=2560
    prompts, targets, _, _ = _make_synthetic_dataset(n_per_cluster=64, hidden_size=2560, seed=2026)
    assert len(prompts) == 256 and targets.shape == (256, 2560)

    tmp_ckpt = Path(tempfile.gettempdir()) / f"mini_encoder_real_smoke_{os.getpid()}.pt"
    try:
        model, metrics = me.train_mini_encoder(
            prompts,
            targets,
            bacodi_path=REAL_BACODI,
            tokenizer_id=tok_id,
            output_path=tmp_ckpt,
            d_mini=256,
            n_layers=2,
            n_heads=4,
            max_len=128,
            epochs=3,
            batch_size=64,
            lr=2e-3,
            val_fraction=0.125,
            device=dev,
            emit_tp=False,
        )
        assert tmp_ckpt.exists()
        ckpt_mib = tmp_ckpt.stat().st_size / 1048576.0
        assert ckpt_mib < 35.0, f"Checkpoint too large: {ckpt_mib:.2f} MiB (expected < 35 MiB)"

        # Reload and benchmark throughput
        reloaded = me.MiniEncoder.load(tmp_ckpt, device=dev)
        bench_prompts = prompts * 2  # 512 prompts
        if dev.startswith("cuda"):
            # Warmup
            _ = reloaded.encode_prompts(prompts[:32], batch_size=32, max_len=128)
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        vecs = reloaded.encode_prompts(bench_prompts, batch_size=128, max_len=128)
        if dev.startswith("cuda"):
            torch.cuda.synchronize()
        elapsed = max(time.perf_counter() - t0, 1e-6)
        tps = len(bench_prompts) / elapsed

        assert vecs.shape == (512, 2560) and vecs.dtype == np.float32
        if dev.startswith("cuda"):
            assert tps > 500.0, f"GPU throughput too slow: {tps:.1f} prompts/s (expected > 500)"

        return {
            "skipped": 0,
            "device": dev,
            "vocab_size": int(metrics["vocab_size"]),
            "hidden_size": int(metrics["hidden_size"]),
            "val_cos": round(float(metrics["val_cos"]), 4),
            "ckpt_mib": round(ckpt_mib, 2),
            "throughput_prompts_per_s": round(tps, 1),
        }
    finally:
        if tmp_ckpt.exists():
            tmp_ckpt.unlink()


def main() -> int:
    _tp("pasos=unit_no_oov,unit_distill,real_bacodi")

    _tp('fase=unit_no_oov detalle="Probando NoOOV y proyeccion SVD"')
    _tp('hecho=0 total=1 unidad=casos detalle="NoOOV + SVD"')
    test_no_oov_and_svd()
    _tp('hecho=1 total=1 unidad=casos detalle="NoOOV + SVD OK"')

    _tp('fase=unit_distill detalle="Probando destilacion sintetica, round-trip, CLI y filtrado"')
    _tp('hecho=0 total=1 unidad=casos detalle="Destilacion + filtro online"')
    test_synthetic_distillation_roundtrip_and_cli()
    _tp('hecho=1 total=1 unidad=casos detalle="Destilacion + filtro online OK"')

    _tp('fase=real_bacodi detalle="Integracion real .bacodi (SVD + 3 epocas + throughput)"')
    _tp('hecho=0 total=1 unidad=casos detalle="Smoke real .bacodi"')
    real_info = test_real_bacodi_integration()
    _tp(f'hecho=1 total=1 unidad=casos detalle="{json.dumps(real_info)}"')

    _tp(f'resultado="ok test_mini_encoder completo ({json.dumps(real_info)})"')
    print("ALL MINI_ENCODER TESTS PASSED:", json.dumps(real_info, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
