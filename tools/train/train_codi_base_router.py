#!/usr/bin/env python3
"""Train a multi-step CODI base model (K=4..6) with routing geometry shaping,
LoRA+ (3x), calibrated rsLoRA, Outlier-Free Kurtosis reg, Hard-Example Boosting,
Prose KL preservation anchor, and optional L0..15 layer separation for Layer-15/16 mid-routing.

100% domain-agnostic; integrates directly with `codi_train.py prepare-base`.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import re
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
os.environ.setdefault("PYTHONWARNINGS", "ignore")

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT / "python") not in sys.path:
    sys.path.insert(0, str(ROOT / "python"))

from codi_runtime.state_filter import split_state_and_intent


def _tp(msg: str) -> None:
    print(f"@@TP {msg}", flush=True)


def _clean_intent_prompt(full_prompt: str) -> str:
    m = re.search(r"<\|im_start\|>user\n(.*?)<\|im_end\|>", full_prompt, flags=re.S)
    if not m:
        return full_prompt
    ut = m.group(1)
    _, _, intent = split_state_and_intent(ut)
    ic = intent.strip() or ut.strip()
    return f"<|im_start|>user\n{ic}<|im_end|>\n<|im_start|>assistant\n"


def _extract_layer_pre_norm(backbone: nn.Module, layer_idx: int, **kwargs: Any) -> tuple[Any, torch.Tensor]:
    """Capture residual state right after `layer_idx` (pre-norm, matching C++ x_res / h_15)."""
    captured: list[torch.Tensor] = []

    def _hook(_mod: nn.Module, _inp: Any, out: Any) -> None:
        h = out[0] if isinstance(out, tuple) else out
        captured.append(h[:, -1, :])

    layers = getattr(backbone, "layers", None)
    if layers is None:
        layers = backbone.model.layers
    target_layer = layers[layer_idx] if (0 <= layer_idx < len(layers)) else layers[-1]
    handle = target_layer.register_forward_hook(_hook)
    try:
        out = backbone(**kwargs)
    finally:
        handle.remove()
    return out, captured[-1]


def _cdnv_loss(z_batch: torch.Tensor, y_batch: torch.Tensor) -> torch.Tensor | None:
    """Differentiable directional CDNV loss over normalized latent states."""
    zn = F.normalize(z_batch.float(), dim=1) * math.sqrt(z_batch.shape[1])
    uniq = torch.unique(y_batch)
    if len(uniq) < 2:
        return None
    means, pts = {}, {}
    for c in uniq:
        m = (y_batch == c)
        if int(m.sum().item()) >= 2:
            zc = zn[m]
            means[int(c.item())] = zc.mean(dim=0)
            pts[int(c.item())] = zc
    keys = list(means.keys())
    if len(keys) < 2:
        return None
    losses = []
    for i in range(len(keys)):
        for j in range(i + 1, len(keys)):
            ca, cb = keys[i], keys[j]
            diff = means[ca] - means[cb]
            d2 = (diff * diff).sum().clamp_min(1e-4)
            u = diff / d2.sqrt()
            pa = ((pts[ca] - means[ca]) * u).sum(dim=1)
            pb = ((pts[cb] - means[cb]) * u).sum(dim=1)
            losses.append(((pa * pa).mean() + (pb * pb).mean()) / (2.0 * d2))
    return torch.stack(losses).mean() if losses else None


def _symmetric_ce_loss(
    logits: torch.Tensor,
    targets: torch.Tensor,
    weight: torch.Tensor | None = None,
    label_smoothing: float = 0.04,
    rce_weight: float = 0.10,
) -> torch.Tensor:
    """Symmetric Cross-Entropy (Item #22: soft label-outlier robustness without hard pruning)."""
    ce = F.cross_entropy(logits, targets, weight=weight, label_smoothing=label_smoothing, reduction="none")
    if rce_weight <= 0.0:
        return ce
    probs = F.softmax(logits, dim=1).clamp(1e-6, 1.0)
    one_hot = F.one_hot(targets, num_classes=logits.shape[1]).float().clamp(1e-4, 1.0)
    rce = -(probs * torch.log(one_hot)).sum(dim=1)
    return ce + float(rce_weight) * rce


def train_codi_k_base(
    *,
    base_model: str,
    train_data: str | Path,
    eval_data: str | Path | None,
    out_dir: str | Path,
    codi_k: int = 4,
    route_layer: int = -1,
    layer_start: int = 8,
    layer_end: int = 32,
    lora_r: int = 16,
    lora_plus_ratio: float = 3.0,
    use_rslora: bool = True,
    epochs: float = 2.0,
    micro_batch: int = 4,
    grad_accum: int = 4,
    lr: float = 1.5e-4,
    cdnv_weight: float = 0.12,
    kurtosis_weight: float = 0.005,
    kl_anchor_weight: float = 0.15,
    rce_weight: float = 0.10,
    clean_intent: bool = True,
    export_bacodi: bool = True,
    model_prefix: str = "base-k4",
    profiles: str = "w4_lm8_g32",
    device: str = "cuda:0",
    seed: int = 42,
) -> dict[str, Any]:
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from peft import LoraConfig, get_peft_model

    out_p = Path(out_dir)
    out_p.mkdir(parents=True, exist_ok=True)
    batch_size = max(1, int(micro_batch) * int(grad_accum))

    _tp("pasos=cargar_datos,entrenar_codi_base,merge_export_bacodi")
    _tp('fase=cargar_datos tope=5400 detalle="Cargando corpus y modelo base BF16"')
    _tp('hecho=0 total=2 unidad=pasos detalle="Leyendo splits"')

    def _load_xy(p: Path) -> list[tuple[str, str]]:
        rows = []
        with p.open("r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                r = json.loads(line)
                pr = str(r.get("prompt") or "")
                if not pr:
                    continue
                if clean_intent:
                    pr = _clean_intent_prompt(pr)
                lbl = str(r.get("branch") or r.get("rama") or "prose")
                rows.append((pr, lbl))
        return rows

    tr_rows = _load_xy(Path(train_data))
    if not tr_rows:
        raise RuntimeError(f"No rows loaded from {train_data}")
    ev_rows = _load_xy(Path(eval_data)) if (eval_data and Path(eval_data).is_file()) else []
    if not ev_rows:
        rng_s = np.random.default_rng(seed)
        idx_s = rng_s.permutation(len(tr_rows))
        n_ev = max(1, int(0.10 * len(tr_rows)))
        ev_rows = [tr_rows[i] for i in idx_s[:n_ev]]
        tr_rows = [tr_rows[i] for i in idx_s[n_ev:]]

    classes = sorted({b for _, b in tr_rows})
    c2i = {c: i for i, c in enumerate(classes)}
    C = len(classes)

    tok = AutoTokenizer.from_pretrained(base_model, trust_remote_code=True)
    if tok.pad_token_id is None:
        tok.pad_token_id = tok.eos_token_id
    tok.padding_side = "left"

    _tp('hecho=1 total=2 unidad=pasos detalle="Cargando modelo base + patch BPTT GDN"')
    model = AutoModelForCausalLM.from_pretrained(
        base_model, dtype=torch.bfloat16, trust_remote_code=True
    ).to(device)
    model.config.use_cache = True
    try:
        from transformers.models.qwen3_5.modeling_qwen3_5 import torch_recurrent_gated_delta_rule
        for _m in model.modules():
            if hasattr(_m, "recurrent_gated_delta_rule"):
                _m.recurrent_gated_delta_rule = torch_recurrent_gated_delta_rule
    except Exception:
        pass

    num_layers = int(getattr(model.config, "num_hidden_layers", 32) or 32)
    l_start = max(0, int(layer_start))
    l_end = min(num_layers, int(layer_end))
    # Calibrated alpha for rsLoRA (Item #21): alpha = 2 * sqrt(r) keeps exact 2.0 scale and prevents 16x overshooting
    eff_alpha = float(round(2.0 * math.sqrt(lora_r))) if use_rslora else float(2 * lora_r)
    target_modules = ["q_proj", "k_proj", "v_proj", "o_proj", "in_proj_qkv", "out_proj", "down_proj"]
    lcfg = LoraConfig(
        r=int(lora_r),
        lora_alpha=eff_alpha,
        lora_dropout=0.05,
        bias="none",
        use_rslora=bool(use_rslora),
        target_modules=target_modules,
        layers_to_transform=list(range(l_start, l_end)),
    )
    peft_model = get_peft_model(model, lcfg)
    backbone = peft_model.get_base_model().model
    lm_head = peft_model.get_base_model().lm_head
    D = int(model.config.hidden_size)
    cap_layer = int(route_layer) if (0 <= int(route_layer) < num_layers) else (num_layers - 1)

    cls_head = nn.Sequential(
        nn.Linear(D, 384),
        nn.SiLU(),
        nn.Dropout(0.20),
        nn.Linear(384, C),
    ).to(device)

    counts = np.bincount([c2i[b] for _, b in tr_rows], minlength=C).astype(np.float64)
    wts = (counts.sum() / np.maximum(counts, 1.0)) ** 0.65
    wts = wts / max(wts.mean(), 1e-8)
    ce_w = torch.tensor(wts, dtype=torch.float32, device=device)

    lora_a, lora_b, other = [], [], []
    for n_p, p in peft_model.named_parameters():
        if not p.requires_grad:
            continue
        if "lora_B" in n_p:
            lora_b.append(p)
        elif "lora_A" in n_p:
            lora_a.append(p)
        else:
            other.append(p)
    head_p = list(cls_head.parameters())
    trainable = lora_a + lora_b + other + head_p
    lp_mult = max(1.0, float(lora_plus_ratio))
    opt = torch.optim.AdamW(
        [
            {"params": lora_a + other, "lr": lr, "lr_mult": 1.0},
            {"params": lora_b, "lr": lr * lp_mult, "lr_mult": lp_mult},
            {"params": head_p, "lr": lr * 2.0, "lr_mult": 2.0},
        ],
        weight_decay=2e-2,
    )

    total_steps = int(math.ceil(len(tr_rows) * epochs / batch_size))
    _tp('hecho=2 total=2 unidad=pasos detalle="Modelo listo"')
    _tp(f'resultado="ok cargar_datos: train={len(tr_rows)}, eval={len(ev_rows)}, L={l_start}..{l_end-1}, cap={cap_layer}, K={codi_k}"')

    _tp(f'fase=entrenar_codi_base tope=5400 detalle="CODI K={codi_k} L{l_start}..{l_end-1} (LoRA+ {lp_mult}x, Kurtosis, KL={kl_anchor_weight})"')
    rng = np.random.default_rng(seed)
    order = rng.permutation(len(tr_rows)).tolist()
    ptr = 0

    def _run_k_steps(enc_dict: dict[str, torch.Tensor]) -> tuple[torch.Tensor, torch.Tensor]:
        """Run prefill + K CODI steps; returns (z_route_target, last_hidden_state_after_norm)."""
        out, z_last = _extract_layer_pre_norm(
            backbone, num_layers - 1, input_ids=enc_dict["input_ids"], attention_mask=enc_dict["attention_mask"], use_cache=True
        )
        pkv = out.past_key_values
        am = enc_dict["attention_mask"]
        z_target = z_last
        for k_i in range(codi_k):
            z_in = backbone.norm(z_last.unsqueeze(1))
            am = torch.cat([am, torch.ones((am.shape[0], 1), dtype=am.dtype, device=device)], dim=1)
            if k_i == codi_k - 1 and cap_layer < num_layers - 1:
                out, z_target = _extract_layer_pre_norm(
                    backbone, cap_layer, inputs_embeds=z_in, attention_mask=am, past_key_values=pkv, use_cache=True
                )
            else:
                out, z_last = _extract_layer_pre_norm(
                    backbone, num_layers - 1, inputs_embeds=z_in, attention_mask=am, past_key_values=pkv, use_cache=True
                )
                z_target = z_last
            pkv = out.past_key_values
        return z_target, out.last_hidden_state[:, -1, :]

    def _eval() -> float:
        peft_model.eval()
        cls_head.eval()
        ok = 0
        with torch.no_grad():
            for st in range(0, len(ev_rows), 32):
                chunk = ev_rows[st : st + 32]
                enc = tok([p for p, _ in chunk], return_tensors="pt", padding=True, truncation=True, max_length=128).to(device)
                z_t, _ = _run_k_steps(enc)
                zn = F.normalize(z_t.float(), dim=1) * math.sqrt(D)
                preds = cls_head(zn).argmax(dim=1).cpu().numpy()
                for pr, (_, gt) in zip(preds, chunk):
                    if gt in c2i and int(pr) == c2i[gt]:
                        ok += 1
        return ok / max(1, len(ev_rows))

    best_ev = 0.0
    best_lora_sd: dict[str, torch.Tensor] | None = None
    curve_log: list[dict[str, Any]] = []
    ex_last_loss = np.zeros(len(tr_rows), dtype=np.float32)
    ex_weights = np.ones(len(tr_rows), dtype=np.float32)
    boost_done = False
    boost_step = total_steps // 2
    t0 = time.perf_counter()

    for step in range(1, total_steps + 1):
        if not boost_done and step >= boost_step:
            boost_done = True
            k_hard = max(1, int(0.30 * len(tr_rows)))
            top_idx = np.argsort(-ex_last_loss)[:k_hard]
            ex_weights[:] = 1.0
            ex_weights[top_idx] = 3.0
            ex_weights /= float(ex_weights.mean())
            print(f"[pretune-k4] Hard-Example Boosting 3x at step {step}/{total_steps} ({k_hard} examples)", flush=True)

        peft_model.train()
        cls_head.train()
        warmup = max(1, int(0.05 * total_steps))
        if step < warmup:
            lr_cur = lr * step / warmup
        else:
            prog = (step - warmup) / max(1, total_steps - warmup)
            lr_cur = lr * (0.08 + 0.92 * 0.5 * (1.0 + math.cos(math.pi * prog)))
        for pg in opt.param_groups:
            pg["lr"] = lr_cur * float(pg.get("lr_mult", 1.0))

        batch_indices = []
        for _ in range(batch_size):
            if ptr >= len(order):
                order = rng.permutation(len(tr_rows)).tolist()
                ptr = 0
            batch_indices.append(order[ptr])
            ptr += 1

        opt.zero_grad(set_to_none=True)
        step_loss = 0.0
        for mb_i in range(grad_accum):
            mb_idx = batch_indices[mb_i * micro_batch : (mb_i + 1) * micro_batch]
            mb_items = [tr_rows[ii] for ii in mb_idx]
            enc = tok([p for p, _ in mb_items], return_tensors="pt", padding=True, truncation=True, max_length=128).to(device)
            yb = torch.tensor([c2i[b] for _, b in mb_items], dtype=torch.long, device=device)
            wb = torch.tensor([float(ex_weights[ii]) for ii in mb_idx], dtype=torch.float32, device=device)

            # Optional Prose/Base KL anchor (Item #20: zero fluency drift!)
            base_logits_kl = None
            if kl_anchor_weight > 0.0 and mb_i == 0:
                with peft_model.disable_adapter(), torch.no_grad():
                    out_b = backbone(input_ids=enc["input_ids"], attention_mask=enc["attention_mask"], use_cache=False)
                    base_logits_kl = lm_head(out_b.last_hidden_state[:, -1, :]).float()

            z_t, h_last = _run_k_steps(enc)
            zn = F.normalize(z_t.float(), dim=1) * math.sqrt(D)
            logits = cls_head(zn)
            loss_vec = _symmetric_ce_loss(logits, yb, weight=ce_w, label_smoothing=0.04, rce_weight=rce_weight)
            for ii, lv in zip(mb_idx, loss_vec.detach().cpu().tolist()):
                ex_last_loss[ii] = float(lv)
            loss_ce = (loss_vec * wb).mean()
            loss_cdnv = _cdnv_loss(z_t, yb)

            # Outlier-Free Kurtosis regularizer (Item #19)
            zf = z_t.float()
            z_std = zf.std(dim=1, keepdim=True).clamp_min(1e-4)
            z_nk = (zf - zf.mean(dim=1, keepdim=True)) / z_std
            loss_kurt = (z_nk.pow(4).mean() - 3.0).clamp_min(0.0)

            loss_kl = 0.0
            if base_logits_kl is not None:
                cur_logits = lm_head(h_last).float()
                loss_kl = F.kl_div(
                    F.log_softmax(cur_logits, dim=-1),
                    F.softmax(base_logits_kl, dim=-1),
                    reduction="batchmean",
                )

            loss_mb = (
                loss_ce
                + (float(cdnv_weight) * loss_cdnv if (loss_cdnv is not None and loss_cdnv.requires_grad) else 0.0)
                + float(kurtosis_weight) * loss_kurt
                + float(kl_anchor_weight) * loss_kl
            )
            (loss_mb / float(grad_accum)).backward()
            step_loss += float(loss_mb.detach().item()) / float(grad_accum)
        torch.nn.utils.clip_grad_norm_(trainable, 1.0)
        opt.step()

        if step % 25 == 0 or step == total_steps:
            msg = f"loss={step_loss:.4f} lr={lr_cur:.2e}"
            if step % 150 == 0 or step == total_steps:
                ev_acc = _eval()
                if ev_acc >= best_ev:
                    best_ev = ev_acc
                    best_lora_sd = {k: v.detach().cpu().clone() for k, v in peft_model.state_dict().items() if "lora_" in k}
                curve_log.append({"step": step, "eval_acc": round(ev_acc, 4), "min": round((time.perf_counter() - t0) / 60, 1)})
                msg += f" eval={ev_acc*100:.2f}% (best={best_ev*100:.2f}%)"
                print(f"[pretune-k4 step {step}/{total_steps}] {msg} ({(time.perf_counter()-t0)/60:.1f} min)", flush=True)
            _tp(f'hecho={step} total={total_steps} unidad=pasos detalle="{msg}"')

    # Restore best-eval LoRA weights before merging!
    if best_lora_sd is not None:
        cur_sd = peft_model.state_dict()
        for k, v in best_lora_sd.items():
            if k in cur_sd:
                cur_sd[k].copy_(v.to(cur_sd[k].device))

    _tp(f'resultado="ok entrenar_codi_base: best_eval={best_ev*100:.2f}%"')
    _tp('fase=merge_export_bacodi tope=5400 detalle="Mergeando mejor checkpoint en BF16 y exportando .bacodi"')
    _tp('hecho=0 total=2 unidad=pasos detalle="Guardando base_merged/"')

    merged_dir = out_p / "base_merged"
    merged_dir.mkdir(parents=True, exist_ok=True)
    merged = peft_model.merge_and_unload()
    merged.save_pretrained(merged_dir)
    tok.save_pretrained(merged_dir)
    del merged, peft_model, model, cls_head
    torch.cuda.empty_cache()

    if export_bacodi:
        _tp('hecho=1 total=2 unidad=pasos detalle="Ejecutando prepare-base"')
        base_out = out_p / "base"
        base_out.mkdir(parents=True, exist_ok=True)
        cmd_exp = [
            sys.executable,
            str(ROOT / "tools/train/codi_train.py"),
            "prepare-base",
            "--base", str(merged_dir),
            "--output", str(base_out),
            "--model-prefix", model_prefix,
            "--profiles", profiles,
            "--codi-steps", str(codi_k),
            "--vocab-corpus", str(train_data),
            "--device", device,
        ]
        proc = subprocess.run(cmd_exp, check=False)
        if proc.returncode != 0:
            raise RuntimeError(f"prepare-base failed with rc={proc.returncode}")

    rep = {
        "codi_k": codi_k,
        "layer_range": [l_start, l_end - 1],
        "capture_layer": cap_layer,
        "lora_r": lora_r,
        "lora_alpha": eff_alpha,
        "lora_plus_ratio": lp_mult,
        "use_rslora": use_rslora,
        "kurtosis_weight": kurtosis_weight,
        "kl_anchor_weight": kl_anchor_weight,
        "rce_weight": rce_weight,
        "best_eval_acc": round(best_ev, 4),
        "curve": curve_log,
    }
    (out_p / "pretune_k4_report.json").write_text(json.dumps(rep, indent=2), encoding="utf-8")
    _tp('hecho=2 total=2 unidad=pasos detalle="Exportacion completa"')
    _tp(f'resultado="ok merge_export_bacodi: best_eval={best_ev*100:.2f}%"')
    return rep


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Train CODI multi-step base (K=4..6) with LoRA+, rsLoRA, Kurtosis reg, KL anchor, and Symmetric CE.")
    ap.add_argument("--base", default="Qwen/Qwen3.5-4B")
    ap.add_argument("--data", required=True, help="Labeled calibration JSONL (e.g. split/router_cal.jsonl)")
    ap.add_argument("--eval-data", default="", help="Optional held-out eval JSONL")
    ap.add_argument("--out-dir", required=True, help="Output directory for base_merged/ and base/*.bacodi")
    ap.add_argument("--codi-k", type=int, default=4)
    ap.add_argument("--route-layer", type=int, default=-1, help="Target capture layer (-1 = final, 15 = mid-network L15/16)")
    ap.add_argument("--layer-start", type=int, default=8)
    ap.add_argument("--layer-end", type=int, default=32)
    ap.add_argument("--lora-r", type=int, default=16)
    ap.add_argument("--lora-plus-ratio", type=float, default=3.0)
    ap.add_argument("--use-rslora", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--epochs", type=float, default=2.0)
    ap.add_argument("--micro-batch", type=int, default=4)
    ap.add_argument("--grad-accum", type=int, default=4)
    ap.add_argument("--lr", type=float, default=1.5e-4)
    ap.add_argument("--cdnv-weight", type=float, default=0.12)
    ap.add_argument("--kurtosis-weight", type=float, default=0.005)
    ap.add_argument("--kl-anchor-weight", type=float, default=0.15)
    ap.add_argument("--rce-weight", type=float, default=0.10)
    ap.add_argument("--clean-intent", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--export-bacodi", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--model-prefix", default="base-k4")
    ap.add_argument("--profiles", default="w4_lm8_g32")
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args(argv)

    train_codi_k_base(
        base_model=args.base,
        train_data=args.data,
        eval_data=args.eval_data or None,
        out_dir=args.out_dir,
        codi_k=args.codi_k,
        route_layer=args.route_layer,
        layer_start=args.layer_start,
        layer_end=args.layer_end,
        lora_r=args.lora_r,
        lora_plus_ratio=args.lora_plus_ratio,
        use_rslora=args.use_rslora,
        epochs=args.epochs,
        micro_batch=args.micro_batch,
        grad_accum=args.grad_accum,
        lr=args.lr,
        cdnv_weight=args.cdnv_weight,
        kurtosis_weight=args.kurtosis_weight,
        kl_anchor_weight=args.kl_anchor_weight,
        rce_weight=args.rce_weight,
        clean_intent=args.clean_intent,
        export_bacodi=args.export_bacodi,
        model_prefix=args.model_prefix,
        profiles=args.profiles,
        device=args.device,
        seed=args.seed,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
