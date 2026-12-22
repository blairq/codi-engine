#!/usr/bin/env python3
"""Entrena una cabeza MTP recursiva liviana (CODIMTP1, ~65.6 MB FP16) para acelerar
generación de PROSA en español sin tocar los pesos del modelo base (100% congelado).

Flujo en 2 fases (con progreso lineal @@TP):
  1. extract: extrae hidden states residuales reales (pre-final-norm) de Qwen3.5-4B + LoRA v10
              sobre las ~4.082 charlas de entrenar.jsonl y ~206 de validar.jsonl.
  2. train:   entrena MtpProsaHead con unroll recursivo K=3 (Cross-Entropy + Cosine Alignment)
              usando el lm_head y embed_tokens congelados del modelo base, mide top1 y
              aceptación especulativa real en validación, y exporta <out>.bacodi.mtp.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import struct
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "python"))

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel
from codi_dev.hadamard import rotate_qwen35_model


def _align64(n: int) -> int:
    return (n + 63) & ~63


class StdRMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim, dtype=torch.float32))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        xf = x.float()
        inv = torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return (xf * inv * self.weight).to(x.dtype)


class MtpProsaHead(nn.Module):
    def __init__(self, hidden_size: int = 2560, inter_size: int = 2560, eps: float = 1e-6):
        super().__init__()
        self.hidden_size = hidden_size
        self.inter_size = inter_size
        self.eps = eps
        self.norm_h = StdRMSNorm(hidden_size, eps)
        self.norm_e = StdRMSNorm(hidden_size, eps)
        self.fc_fuse = nn.Linear(2 * hidden_size, hidden_size, bias=False)
        self.norm_ffn = StdRMSNorm(hidden_size, eps)
        self.w_gate = nn.Linear(hidden_size, inter_size, bias=False)
        self.w_up = nn.Linear(hidden_size, inter_size, bias=False)
        self.w_down = nn.Linear(inter_size, hidden_size, bias=False)
        self.norm_out = StdRMSNorm(hidden_size, eps)

    def forward_step(self, h_prev: torch.Tensor, tok_emb: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        hn = self.norm_h(h_prev)
        en = self.norm_e(tok_emb)
        cat = torch.cat([hn, en], dim=-1)
        x = self.fc_fuse(cat)
        u = self.norm_ffn(x)
        g = F.silu(self.w_gate(u)) * self.w_up(u)
        h_next = x + self.w_down(g)
        h_out = self.norm_out(h_next)
        return h_next, h_out

    def export_codimtp1(self, out_path: Path) -> None:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        header = struct.pack(
            "<8sIIIIf36s",
            b"CODIMTP1",
            1,
            self.hidden_size,
            self.inter_size,
            0,
            float(self.eps),
            b"\x00" * 36,
        )
        assert len(header) == 64

        tensors = [
            self.norm_h.weight.detach().cpu().float().contiguous(),
            self.norm_e.weight.detach().cpu().float().contiguous(),
            self.fc_fuse.weight.detach().cpu().half().contiguous(),
            self.norm_ffn.weight.detach().cpu().float().contiguous(),
            self.w_gate.weight.detach().cpu().half().contiguous(),
            self.w_up.weight.detach().cpu().half().contiguous(),
            self.w_down.weight.detach().cpu().half().contiguous(),
            self.norm_out.weight.detach().cpu().float().contiguous(),
        ]

        with open(out_path, "wb") as f:
            f.write(header)
            for t in tensors:
                pos = f.tell()
                pad = _align64(pos) - pos
                if pad:
                    f.write(b"\x00" * pad)
                f.write(t.numpy().tobytes())


def load_charla_examples(path: Path, max_samples: int = 0) -> list[tuple[str, str]]:
    out: list[tuple[str, str]] = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            d = json.loads(line)
            comp = d.get("completion", "")
            if d.get("tipo") == "charla" or ("<tool_call>" not in comp and len(comp.strip()) >= 12):
                frase = d.get("frase", "")
                if not frase:
                    # Fallback: extraer último turno user del prompt
                    p = d.get("prompt", "")
                    idx = p.rfind("<|im_start|>user\n")
                    if idx >= 0:
                        sub = p[idx + len("<|im_start|>user\n"):]
                        end = sub.find("<|im_end|>")
                        frase = sub[:end].strip() if end >= 0 else sub.strip()
                comp_clean = comp.replace("<|im_end|>", "").strip()
                if frase and comp_clean:
                    out.append((frase, comp_clean))
                    if max_samples > 0 and len(out) >= max_samples:
                        break
    return out


def build_short_prompt(frase: str) -> str:
    return (
        "<|im_start|>system\n"
        "Sos el asistente de producción de un estudio de televisión en vivo. "
        "Respondé en español rioplatense claro y directo.<|im_end|>\n"
        f"<|im_start|>user\n{frase}<|im_end|>\n"
        "<|im_start|>assistant\n"
    )


@torch.no_grad()
def extract_features(
    model: nn.Module,
    tokenizer,
    examples: list[tuple[str, str]],
    device: torch.device,
    batch_size: int = 24,
    phase_label: str = "train",
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Devuelve:
      H: [N, D] fp16 (hidden residual pre-final-norm en posición t)
      T_in: [N] int32 (token generado en t, que entra al MTP junto con H_t)
      T_tgt: [N, 3] int32 (tokens reales t+1, t+2, t+3; -100 si terminó)
      H_next1: [N, D] fp16 (hidden residual real en t+1, para cosine alignment)
    """
    # Hook en la última capa del decoder (antes de model.norm!)
    layers = model.model.layers if hasattr(model, "model") else model.base_model.model.model.layers
    last_layer = layers[-1]
    captured = {}

    def _hook(_mod, _inp, out):
        captured["h"] = out[0] if isinstance(out, tuple) else out

    handle = last_layer.register_forward_hook(_hook)

    all_h: list[torch.Tensor] = []
    all_h1: list[torch.Tensor] = []
    all_tin: list[torch.Tensor] = []
    all_tgt: list[torch.Tensor] = []

    eos_id = tokenizer.eos_token_id
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else eos_id

    # Pre-tokenizar pares
    tok_pairs: list[tuple[list[int], int]] = []
    for frase, comp in examples:
        p_ids = tokenizer.encode(build_short_prompt(frase), add_special_tokens=False)
        c_ids = tokenizer.encode(comp, add_special_tokens=False) + [eos_id]
        if len(c_ids) < 4:
            continue
        full = p_ids + c_ids
        if len(full) > 384:
            full = full[:384]
        if len(full) - len(p_ids) < 4:
            continue
        tok_pairs.append((full, len(p_ids)))

    # Ordenar por longitud para minimizar padding
    tok_pairs.sort(key=lambda x: len(x[0]))

    n_total = len(tok_pairs)
    try:
        for i in range(0, n_total, batch_size):
            chunk = tok_pairs[i : i + batch_size]
            max_len = max(len(x[0]) for x in chunk)
            input_ids = torch.full((len(chunk), max_len), pad_id, dtype=torch.long, device=device)
            attn_mask = torch.zeros((len(chunk), max_len), dtype=torch.long, device=device)
            for b, (ids, _) in enumerate(chunk):
                input_ids[b, : len(ids)] = torch.tensor(ids, dtype=torch.long, device=device)
                attn_mask[b, : len(ids)] = 1

            _ = model.model(input_ids=input_ids, attention_mask=attn_mask, use_cache=False)
            h_res = captured["h"]  # [B, L, D] bf16

            for b, (ids, p_len) in enumerate(chunk):
                L = len(ids)
                # Posición pos = p_len - 1 produce token ids[p_len] (primer token de comp).
                # Para cada pos en [p_len - 1 .. L - 3]:
                #   h_prev = h_res[b, pos]
                #   t_in   = ids[pos + 1]
                #   t_tgt0 = ids[pos + 2], t_tgt1 = ids[pos + 3], t_tgt2 = ids[pos + 4]
                # (exactamente lo que recibe codi_engine_mtp_draft tras emitir t_in en pos!)
                start = p_len - 1
                end = L - 2  # inclusive exclusive: necesita al menos pos+2 < L
                if end <= start:
                    continue
                n_pos = end - start
                h_slice = h_res[b, start:end].to(torch.float16).cpu()
                h1_slice = h_res[b, start + 1 : end + 1].to(torch.float16).cpu()
                tin = torch.tensor([ids[p + 1] for p in range(start, end)], dtype=torch.int32)
                tgt = torch.full((n_pos, 3), -100, dtype=torch.int32)
                for idx_p, p in enumerate(range(start, end)):
                    if p + 2 < L:
                        tgt[idx_p, 0] = ids[p + 2]
                    if p + 3 < L:
                        tgt[idx_p, 1] = ids[p + 3]
                    if p + 4 < L:
                        tgt[idx_p, 2] = ids[p + 4]
                all_h.append(h_slice)
                all_h1.append(h1_slice)
                all_tin.append(tin)
                all_tgt.append(tgt)

            done = min(i + batch_size, n_total)
            if done == n_total or (i // batch_size) % 10 == 0:
                print(
                    f'@@TP hecho={done} total={n_total} unidad=charlas detalle="extract {phase_label} ({done}/{n_total})"',
                    flush=True,
                )
    finally:
        handle.remove()

    return (
        torch.cat(all_h, dim=0),
        torch.cat(all_h1, dim=0),
        torch.cat(all_tin, dim=0),
        torch.cat(all_tgt, dim=0),
    )


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default="Qwen/Qwen3.5-4B")
    ap.add_argument("--lora", default="/home/usuario/entrenamientos/fabrica/v10-codi-es/adaptador")
    ap.add_argument("--train-jsonl", type=Path, default=Path("/home/usuario/entrenamientos/corpus/es/entrenar.jsonl"))
    ap.add_argument("--val-jsonl", type=Path, default=Path("/home/usuario/entrenamientos/corpus/es/validar.jsonl"))
    ap.add_argument("--out", type=Path, default=Path("/home/usuario/entrenamientos/fabrica/v10-codi-es/v10-codi-es-w4lm8g32.bacodi.mtp"))
    ap.add_argument("--epochs", type=int, default=8)
    ap.add_argument("--batch-size", type=int, default=256)
    ap.add_argument("--lr", type=float, default=1.5e-3)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--max-train", type=int, default=0)
    args = ap.parse_args()

    device = torch.device(args.device)
    print("@@TP pasos=load_base,extract_train,extract_val,train_mtp,export", flush=True)
    print('@@TP fase=load_base detalle="Cargando Qwen3.5-4B + LoRA v10 congelado"', flush=True)

    t0 = time.perf_counter()
    tok = AutoTokenizer.from_pretrained(args.lora)
    base_model = AutoModelForCausalLM.from_pretrained(
        args.base, dtype=torch.bfloat16, device_map={"": device}
    )
    model = PeftModel.from_pretrained(base_model, args.lora)
    model = model.merge_and_unload()
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)

    # CRÍTICO: rotar el modelo al mismo espacio Hadamard Q_res del .bacodi
    # (embed_tokens, x_res y lm_head viven en base rotada con final_norm absorbido en lm_head!)
    rotate_qwen35_model(model)

    # Guardar embed_tokens y lm_head rotados y congelados en GPU
    embed_w = model.model.embed_tokens.weight.detach().to(device=device, dtype=torch.bfloat16)
    lm_head_w = model.lm_head.weight.detach().to(device=device, dtype=torch.bfloat16)
    D = int(model.config.hidden_size)
    print(f'@@TP hecho=1 total=1 unidad=modelos detalle="Cargado y rotado Hadamard en {time.perf_counter()-t0:.1f}s (D={D})"', flush=True)

    train_ex = load_charla_examples(args.train_jsonl, max_samples=args.max_train)
    val_ex = load_charla_examples(args.val_jsonl)
    print(f"[datos] train_charlas={len(train_ex)}, val_charlas={len(val_ex)}", flush=True)

    print('@@TP fase=extract_train detalle="Extrayendo hidden states reales (train)"', flush=True)
    tr_h, tr_h1, tr_tin, tr_tgt = extract_features(model, tok, train_ex, device, batch_size=24, phase_label="train")
    print('@@TP fase=extract_val detalle="Extrayendo hidden states reales (val)"', flush=True)
    va_h, va_h1, va_tin, va_tgt = extract_features(model, tok, val_ex, device, batch_size=24, phase_label="val")

    # Liberar el modelo 4B de VRAM; solo necesitamos embed_w y lm_head_w!
    del model, base_model
    torch.cuda.empty_cache()

    N_tr = tr_h.shape[0]
    N_va = va_h.shape[0]
    print(f"[features] N_tr={N_tr:,} tokens, N_va={N_va:,} tokens", flush=True)

    # Inicializar MtpProsaHead (en base Hadamard Q_res, final_norm ya está absorbido en lm_head -> norm_out = ones!)
    mtp = MtpProsaHead(hidden_size=D, inter_size=D, eps=1e-6).to(device=device, dtype=torch.bfloat16)
    with torch.no_grad():
        for m in (mtp.norm_h, mtp.norm_e, mtp.norm_ffn, mtp.norm_out):
            m.weight.data = torch.ones(D, dtype=torch.float32, device=device)

    opt = torch.optim.AdamW(mtp.parameters(), lr=args.lr, weight_decay=0.01)
    steps_per_epoch = math.ceil(N_tr / args.batch_size)
    total_steps = steps_per_epoch * args.epochs
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=total_steps, eta_min=args.lr * 0.05)

    print('@@TP fase=train_mtp detalle="Entrenando MtpProsaHead (unroll K=3)"', flush=True)
    best_acc = -1.0
    best_state = None
    step = 0
    step_weights = (1.0, 0.7, 0.5)

    for ep in range(1, args.epochs + 1):
        mtp.train()
        perm = torch.randperm(N_tr)
        ep_loss = 0.0
        n_b = 0
        for bi in range(0, N_tr, args.batch_size):
            idx = perm[bi : bi + args.batch_size]
            h_cur = tr_h[idx].to(device=device, dtype=torch.bfloat16)
            h_real1 = tr_h1[idx].to(device=device, dtype=torch.bfloat16)
            t_cur = tr_tin[idx].to(device=device, dtype=torch.long)
            tgt = tr_tgt[idx].to(device=device, dtype=torch.long)  # [B, 3]

            loss = torch.zeros((), device=device, dtype=torch.float32)
            for k in range(3):
                e = F.embedding(t_cur, embed_w)
                h_next, h_out = mtp.forward_step(h_cur, e)
                logits = F.linear(h_out, lm_head_w)  # [B, V]
                tk = tgt[:, k]
                valid = tk != -100
                if valid.any():
                    ce = F.cross_entropy(logits[valid].float(), tk[valid])
                    loss = loss + step_weights[k] * ce
                if k == 0:
                    cos = F.cosine_similarity(h_next.float(), h_real1.float(), dim=-1).mean()
                    loss = loss + 0.5 * (1.0 - cos)
                # Teacher forcing en paso 0->1, 50% scheduled sampling en 1->2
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
                print(
                    f'@@TP hecho={step} total={total_steps} unidad=pasos detalle="ep {ep}/{args.epochs} loss={ep_loss/n_b:.3f}"',
                    flush=True,
                )

        # Validación: top1 d=0,1,2 y aceptación esperada (greedy autoregresivo sin teacher forcing!)
        mtp.eval()
        with torch.no_grad():
            c0 = c1 = c2 = n0 = n1 = n2 = 0
            acc_sum = 0.0
            acc_cnt = 0
            for bi in range(0, N_va, args.batch_size):
                h_cur = va_h[bi : bi + args.batch_size].to(device=device, dtype=torch.bfloat16)
                t_cur = va_tin[bi : bi + args.batch_size].to(device=device, dtype=torch.long)
                tgt = va_tgt[bi : bi + args.batch_size].to(device=device, dtype=torch.long)
                alive = torch.ones(h_cur.shape[0], dtype=torch.bool, device=device)
                # 1 token siempre aceptado (el bonus/actual) + los draft acertados en cadena
                streak = torch.ones(h_cur.shape[0], dtype=torch.float32, device=device)
                for k in range(3):
                    e = F.embedding(t_cur, embed_w)
                    h_next, h_out = mtp.forward_step(h_cur, e)
                    pred = F.linear(h_out, lm_head_w).argmax(dim=-1)
                    tk = tgt[:, k]
                    v = tk != -100
                    hit = (pred == tk) & v
                    if k == 0:
                        c0 += int(hit.sum()); n0 += int(v.sum())
                    elif k == 1:
                        c1 += int(hit.sum()); n1 += int(v.sum())
                    else:
                        c2 += int(hit.sum()); n2 += int(v.sum())
                    alive = alive & hit
                    streak = streak + alive.float()
                    h_cur = h_next
                    t_cur = pred
                acc_sum += float(streak.sum())
                acc_cnt += int(h_cur.shape[0])

            t1_0 = 100.0 * c0 / max(1, n0)
            t1_1 = 100.0 * c1 / max(1, n1)
            t1_2 = 100.0 * c2 / max(1, n2)
            exp_acc = acc_sum / max(1, acc_cnt)
            print(
                f"[ep {ep}/{args.epochs}] loss={ep_loss/n_b:.3f} | "
                f"val top1: d1={t1_0:.1f}% d2={t1_1:.1f}% d3={t1_2:.1f}% | exp_acc={exp_acc:.2f} tok/paso",
                flush=True,
            )
            if exp_acc > best_acc:
                best_acc = exp_acc
                best_state = {k: v.detach().cpu().clone() for k, v in mtp.state_dict().items()}
                mtp.export_codimtp1(args.out)

    print('@@TP fase=export detalle="Verificando .bacodi.mtp (CODIMTP1)"', flush=True)
    if best_state is not None:
        mtp.load_state_dict(best_state)
    mtp.export_codimtp1(args.out)
    sz_mb = args.out.stat().st_size / (1024 * 1024)
    print(f'@@TP hecho=1 total=1 unidad=archivos detalle="{args.out.name} ({sz_mb:.2f} MB)"', flush=True)
    print(f'@@TP resultado="ok MTP exportado ({sz_mb:.2f} MB), best val exp_acc={best_acc:.2f} tok/paso"', flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
