#!/usr/bin/env python3
"""Domain-agnostic experimental MTP prose head trainer (opt-in).

Wraps `MtpProsaHead` from `codi-engine/tools/entrenar_mtp_prosa.py`, filtering
`kind == "prose"` examples from any generic corpus (Format A or Format B) and
exporting a `CODIMTP1` binary (`.bacodi.mtp`).
"""
from __future__ import annotations

import math
import os
import shutil
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Sequence

ROOT = Path(__file__).resolve().parents[2]
for p in (str(ROOT / "python"), str(ROOT / "tools")):
    if p not in sys.path:
        sys.path.insert(0, p)

from .dataset import CorpusExample, load_splits


def _tp(msg: str) -> None:
    print(f"@@TP {msg}", flush=True)


@dataclass
class MtpConfig:
    base_model: str = "Qwen/Qwen3.5-4B"
    adapter_dir: str = ""
    data_path: str = ""
    output_path: str = ""
    link_to_bacodi: list[str] = None  # type: ignore[assignment]
    epochs: int = 6
    batch_size: int = 512
    lr: float = 1.5e-3
    device: str = "cuda:0"
    max_train: int = 0
    system_prompt: str = "You are a helpful assistant. Answer clearly and directly."
    use_chat_template: bool = False


def _filter_prose(examples: Sequence[CorpusExample], max_samples: int = 0) -> list[tuple[str, str]]:
    out: list[tuple[str, str]] = []
    for ex in examples:
        if ex.kind != "prose":
            continue
        user_txt = ex.user_text.strip()
        comp_clean = ex.completion.replace("<|im_end|>", "").strip()
        if user_txt and comp_clean and len(comp_clean) >= 8:
            out.append((user_txt, comp_clean))
            if max_samples > 0 and len(out) >= max_samples:
                break
    return out


def _build_prompt(system_prompt: str, user_text: str) -> str:
    return (
        f"<|im_start|>system\n{system_prompt}<|im_end|>\n"
        f"<|im_start|>user\n{user_text}<|im_end|>\n"
        "<|im_start|>assistant\n"
    )


def _extract_prose_features(model, tokenizer, examples: list[tuple[str, str]], system_prompt: str, device, batch_size: int, phase_label: str):
    import torch

    layers = model.model.layers if hasattr(model, "model") else model.base_model.model.model.layers
    captured: dict = {}

    def _hook(_mod, _inp, out):
        captured["h"] = out[0] if isinstance(out, tuple) else out

    handle = layers[-1].register_forward_hook(_hook)
    eos_id = tokenizer.eos_token_id
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else eos_id

    tok_pairs: list[tuple[list[int], int]] = []
    for user_txt, comp in examples:
        p_ids = tokenizer.encode(_build_prompt(system_prompt, user_txt), add_special_tokens=False)
        c_ids = tokenizer.encode(comp, add_special_tokens=False) + [eos_id]
        if len(c_ids) < 4:
            continue
        full = (p_ids + c_ids)[:384]
        if len(full) - len(p_ids) < 4:
            continue
        tok_pairs.append((full, len(p_ids)))
    tok_pairs.sort(key=lambda x: len(x[0]))

    all_h, all_h1, all_tin, all_tgt = [], [], [], []
    n_total = len(tok_pairs)
    try:
        with torch.no_grad():
            for i in range(0, n_total, batch_size):
                chunk = tok_pairs[i : i + batch_size]
                max_len = max(len(x[0]) for x in chunk)
                input_ids = torch.full((len(chunk), max_len), pad_id, dtype=torch.long, device=device)
                attn_mask = torch.zeros((len(chunk), max_len), dtype=torch.long, device=device)
                for b, (ids, _) in enumerate(chunk):
                    input_ids[b, : len(ids)] = torch.tensor(ids, dtype=torch.long, device=device)
                    attn_mask[b, : len(ids)] = 1

                _ = model.model(input_ids=input_ids, attention_mask=attn_mask, use_cache=False)
                h_res = captured["h"]

                for b, (ids, p_len) in enumerate(chunk):
                    L = len(ids)
                    start, end = p_len - 1, L - 2
                    if end <= start:
                        continue
                    n_pos = end - start
                    all_h.append(h_res[b, start:end].to(torch.float16).cpu())
                    all_h1.append(h_res[b, start + 1 : end + 1].to(torch.float16).cpu())
                    all_tin.append(torch.tensor([ids[p + 1] for p in range(start, end)], dtype=torch.int32))
                    tgt = torch.full((n_pos, 3), -100, dtype=torch.int32)
                    for idx_p, p in enumerate(range(start, end)):
                        if p + 2 < L:
                            tgt[idx_p, 0] = ids[p + 2]
                        if p + 3 < L:
                            tgt[idx_p, 1] = ids[p + 3]
                        if p + 4 < L:
                            tgt[idx_p, 2] = ids[p + 4]
                    all_tgt.append(tgt)

                done = min(i + batch_size, n_total)
                if done == n_total or (i // batch_size) % 10 == 0:
                    _tp(f'hecho={done} total={max(1, n_total)} unidad=items detalle="extract {phase_label} ({done}/{n_total})"')
    finally:
        handle.remove()

    if not all_h:
        raise RuntimeError(f"No valid prose token positions extracted for {phase_label}")
    return (
        torch.cat(all_h, dim=0),
        torch.cat(all_h1, dim=0),
        torch.cat(all_tin, dim=0),
        torch.cat(all_tgt, dim=0),
    )


def train_mtp_head(cfg: MtpConfig) -> Path:
    """Train a lightweight recursive MTP prose head (CODIMTP1) on `kind == 'prose'` examples."""
    import torch
    import torch.nn.functional as F
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from codi_dev.hadamard import rotate_qwen35_model
    from entrenar_mtp_prosa import MtpProsaHead

    device = torch.device(cfg.device)
    adapter_dir = Path(cfg.adapter_dir).expanduser()
    out_path = Path(cfg.output_path).expanduser()
    out_path.parent.mkdir(parents=True, exist_ok=True)

    _tp("pasos=load_base,extract_train,extract_val,train_mtp,export")
    _tp('fase=load_base detalle="Loading frozen base model + LoRA for MTP prose head"')
    t0 = time.perf_counter()

    tok_src = str(adapter_dir) if (adapter_dir / "tokenizer_config.json").exists() else cfg.base_model
    tok = AutoTokenizer.from_pretrained(tok_src)

    train_ex, val_ex, _, _ = load_splits(
        cfg.data_path, prefer_codi=False, tokenizer=tok, use_chat_template=cfg.use_chat_template
    )
    tr_prose = _filter_prose(train_ex, max_samples=cfg.max_train)
    va_prose = _filter_prose(val_ex)
    if not tr_prose or not va_prose:
        raise SystemExit(f"[mtp] Insufficient prose examples: train={len(tr_prose)}, val={len(va_prose)}")
    print(f"[mtp] Filtered prose examples: train={len(tr_prose)}, val={len(va_prose)}", flush=True)

    base_model = AutoModelForCausalLM.from_pretrained(cfg.base_model, dtype=torch.bfloat16, device_map={"": device})
    if (adapter_dir / "adapter_config.json").exists():
        model = PeftModel.from_pretrained(base_model, str(adapter_dir)).merge_and_unload()
    else:
        model = base_model
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)

    rotate_qwen35_model(model)
    embed_w = model.model.embed_tokens.weight.detach().to(device=device, dtype=torch.bfloat16)
    lm_head_w = model.lm_head.weight.detach().to(device=device, dtype=torch.bfloat16)
    D = int(model.config.hidden_size)
    _tp(f'hecho=1 total=1 unidad=modelos detalle="Loaded & Hadamard-rotated in {time.perf_counter() - t0:.1f}s (D={D})"')

    _tp('fase=extract_train detalle="Extracting prose hidden states (train)"')
    tr_h, tr_h1, tr_tin, tr_tgt = _extract_prose_features(model, tok, tr_prose, cfg.system_prompt, device, 24, "train")
    _tp('fase=extract_val detalle="Extracting prose hidden states (val)"')
    va_h, va_h1, va_tin, va_tgt = _extract_prose_features(model, tok, va_prose, cfg.system_prompt, device, 24, "val")

    del model, base_model
    torch.cuda.empty_cache()

    n_tr, n_va = tr_h.shape[0], va_h.shape[0]
    print(f"[mtp] Extracted features: N_tr={n_tr:,}, N_va={n_va:,}", flush=True)

    mtp = MtpProsaHead(hidden_size=D, inter_size=D, eps=1e-6).to(device=device, dtype=torch.bfloat16)
    with torch.no_grad():
        for m in (mtp.norm_h, mtp.norm_e, mtp.norm_ffn, mtp.norm_out):
            m.weight.data = torch.ones(D, dtype=torch.float32, device=device)

    opt = torch.optim.AdamW(mtp.parameters(), lr=cfg.lr, weight_decay=0.01)
    steps_per_ep = math.ceil(n_tr / cfg.batch_size)
    total_steps = steps_per_ep * cfg.epochs
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, total_steps), eta_min=cfg.lr * 0.05)

    _tp('fase=train_mtp detalle="Training MtpProsaHead (unroll K=3)"')
    best_acc = -1.0
    best_state = None
    step = 0
    step_weights = (1.0, 0.7, 0.5)

    for ep in range(1, cfg.epochs + 1):
        mtp.train()
        perm = torch.randperm(n_tr)
        ep_loss = 0.0
        n_b = 0
        for bi in range(0, n_tr, cfg.batch_size):
            idx = perm[bi : bi + cfg.batch_size]
            h_cur = tr_h[idx].to(device=device, dtype=torch.bfloat16)
            h_real1 = tr_h1[idx].to(device=device, dtype=torch.bfloat16)
            t_cur = tr_tin[idx].to(device=device, dtype=torch.long)
            tgt = tr_tgt[idx].to(device=device, dtype=torch.long)

            loss = torch.zeros((), device=device, dtype=torch.float32)
            for k in range(3):
                e = F.embedding(t_cur, embed_w)
                h_next, h_out = mtp.forward_step(h_cur, e)
                logits = F.linear(h_out, lm_head_w)
                tk = tgt[:, k]
                valid = tk != -100
                if valid.any():
                    loss = loss + step_weights[k] * F.cross_entropy(logits[valid].float(), tk[valid])
                if k == 0:
                    cos = F.cosine_similarity(h_next.float(), h_real1.float(), dim=-1).mean()
                    loss = loss + 0.5 * (1.0 - cos)
                if k < 2:
                    next_gt = torch.where(valid, tk, t_cur)
                    if k == 1 and ep >= 3:
                        pred_k = logits.argmax(dim=-1)
                        use_pred = torch.rand_like(pred_k.float()) < 0.35
                        t_cur = torch.where(use_pred, pred_k, next_gt)
                    else:
                        t_cur = next_gt
                    h_cur = h_next

            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(mtp.parameters(), 1.0)
            opt.step()
            sched.step()
            ep_loss += float(loss.item())
            n_b += 1
            step += 1
            if step % 100 == 0 or step == total_steps:
                _tp(f'hecho={step} total={total_steps} unidad=pasos detalle="ep {ep}/{cfg.epochs} loss={ep_loss/n_b:.3f}"')

        mtp.eval()
        with torch.no_grad():
            acc_sum, acc_cnt = 0.0, 0
            for bi in range(0, n_va, cfg.batch_size):
                h_cur = va_h[bi : bi + cfg.batch_size].to(device=device, dtype=torch.bfloat16)
                t_cur = va_tin[bi : bi + cfg.batch_size].to(device=device, dtype=torch.long)
                tgt = va_tgt[bi : bi + cfg.batch_size].to(device=device, dtype=torch.long)
                alive = torch.ones(h_cur.shape[0], dtype=torch.bool, device=device)
                streak = torch.ones(h_cur.shape[0], dtype=torch.float32, device=device)
                for k in range(3):
                    e = F.embedding(t_cur, embed_w)
                    h_next, h_out = mtp.forward_step(h_cur, e)
                    pred = F.linear(h_out, lm_head_w).argmax(dim=-1)
                    tk = tgt[:, k]
                    hit = (pred == tk) & (tk != -100)
                    alive = alive & hit
                    streak = streak + alive.float()
                    h_cur = h_next
                    t_cur = pred
                acc_sum += float(streak.sum())
                acc_cnt += int(h_cur.shape[0])
            exp_acc = acc_sum / max(1, acc_cnt)
            print(f"[mtp ep {ep}/{cfg.epochs}] loss={ep_loss/n_b:.3f} | val exp_acc={exp_acc:.2f} tok/step", flush=True)
            if exp_acc > best_acc:
                best_acc = exp_acc
                best_state = {k: v.detach().cpu().clone() for k, v in mtp.state_dict().items()}
                mtp.export_codimtp1(out_path)

    _tp('fase=export detalle="Writing CODIMTP1 binary"')
    if best_state is not None:
        mtp.load_state_dict(best_state)
    mtp.export_codimtp1(out_path)

    for extra_bacodi in cfg.link_to_bacodi or []:
        dst = Path(f"{extra_bacodi}.mtp")
        if dst.resolve() == out_path.resolve():
            continue
        dst.unlink(missing_ok=True)
        try:
            os.link(out_path, dst)
        except OSError:
            shutil.copy2(out_path, dst)

    sz_mb = out_path.stat().st_size / (1024 * 1024)
    _tp(f'hecho=1 total=1 unidad=archivos detalle="{out_path.name} ({sz_mb:.2f} MB)"')
    _tp(f'resultado="ok MTP exported ({sz_mb:.2f} MB), best exp_acc={best_acc:.2f} tok/step"')
    return out_path
