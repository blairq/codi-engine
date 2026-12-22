#!/usr/bin/env python3
"""Train a hierarchical N-level MlpRouterTree (CODIRT01) directly on quantized .bacodi W4 latents.

Reads `tree_spec.json` + `router_cal.jsonl` (or branch JSONLs), extracts native `z_{K-1}` via
`CodiRuntime.copy_slot_x_res` (zero BF16<->W4 quantization shift), and writes:
  - `<out-dir>/root.codirouter` (parent="", classes=["prose", <Level-1 nodes>])
  - `<out-dir>/<parent>.codirouter` for every internal parent node across levels 2..4.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT / "python") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "python"))
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from codi_runtime import CodiRuntime
from codi_runtime.hub import inspect_bacodi
from tools.train.toolpack_io import write_codirouter


def _build_hierarchy(tree_spec: dict[str, Any]) -> tuple[dict[str, list[str]], dict[str, list[str]]]:
    """Build parent -> direct children and leaf -> ancestor path [L1, L2, ..., leaf]."""
    branches = tree_spec.get("branches") if isinstance(tree_spec.get("branches"), dict) else {}
    children_by_parent: dict[str, list[str]] = {"": []}
    leaf_paths: dict[str, list[str]] = {}

    def _add_edge(parent: str, child: str) -> None:
        children_by_parent.setdefault(parent, [])
        if child not in children_by_parent[parent]:
            children_by_parent[parent].append(child)

    for b_name, meta in branches.items():
        raw_parent = str((meta or {}).get("parent") or "").strip().strip("/")
        if not raw_parent:
            _add_edge("", b_name)
            leaf_paths[b_name] = [b_name]
        else:
            parts = [seg for seg in raw_parent.split("/") if seg]
            cur_parent = ""
            path: list[str] = []
            acc = ""
            for seg in parts:
                acc = f"{acc}/{seg}" if acc else seg
                _add_edge(cur_parent, acc)
                path.append(acc)
                cur_parent = acc
            _add_edge(cur_parent, b_name)
            path.append(b_name)
            leaf_paths[b_name] = path

    return children_by_parent, leaf_paths


def _normalize_unit(Z: np.ndarray) -> np.ndarray:
    D = Z.shape[1]
    norms = np.linalg.norm(Z, axis=1, keepdims=True) + 1e-8
    return (Z / norms * math.sqrt(D)).astype(np.float32)


def _train_mlp(
    X: np.ndarray,
    y: np.ndarray,
    classes: list[str],
    hidden_dim: int = 128,
    epochs: int = 120,
    lr: float = 2e-3,
    device: str = "cuda:0",
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, float, float]:
    dev = torch.device(device if (device != "cpu" and torch.cuda.is_available()) else "cpu")
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    n = len(y)
    idx = rng.permutation(n)
    n_val = max(1, int(0.15 * n)) if n >= 10 else 0
    tr_idx = idx[n_val:] if n_val > 0 else idx
    va_idx = idx[:n_val] if n_val > 0 else idx

    X_tr = torch.from_numpy(X[tr_idx]).to(dev)
    Y_tr = torch.from_numpy(y[tr_idx]).long().to(dev)
    X_va = torch.from_numpy(X[va_idx]).to(dev)
    Y_va = torch.from_numpy(y[va_idx]).long().to(dev)

    counts = np.bincount(y[tr_idx], minlength=len(classes)).astype(np.float64)
    wts = (counts.sum() / np.maximum(counts, 1.0)) ** 0.5
    wts = wts / max(wts.mean(), 1e-8)
    ce = nn.CrossEntropyLoss(weight=torch.tensor(wts, dtype=torch.float32, device=dev), label_smoothing=0.03)

    D = X.shape[1]
    C = len(classes)
    model = nn.Sequential(
        nn.Linear(D, hidden_dim),
        nn.SiLU(),
        nn.Dropout(0.20),
        nn.Linear(hidden_dim, C),
    ).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=2e-2)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)

    best_acc = -1.0
    best_state = None
    bs = min(256, max(16, len(X_tr)))
    for _ in range(epochs):
        model.train()
        perm = torch.randperm(len(X_tr), device=dev)
        for s in range(0, len(X_tr), bs):
            b = perm[s : s + bs]
            xb = X_tr[b] + 0.02 * torch.randn_like(X_tr[b])
            opt.zero_grad(set_to_none=True)
            loss = ce(model(xb), Y_tr[b])
            loss.backward()
            opt.step()
        sched.step()
        model.eval()
        with torch.no_grad():
            acc = float((model(X_va).argmax(dim=1) == Y_va).float().mean().item())
            if acc >= best_acc:
                best_acc = acc
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    assert best_state is not None
    w1 = best_state["0.weight"].numpy().astype(np.float32)
    b1 = best_state["0.bias"].numpy().astype(np.float32)
    w2 = best_state["3.weight"].numpy().astype(np.float32)
    b2 = best_state["3.bias"].numpy().astype(np.float32)
    return w1, b1, w2, b2, 1.0, best_acc


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Train hierarchical N-level CODIRT01 MlpRouterTree on native .bacodi latents")
    ap.add_argument("--bacodi", required=True, help="Path to frozen .bacodi base model")
    ap.add_argument("--tree-spec", required=True, help="Path to tree_spec.json")
    ap.add_argument("--data", required=True, help="Calibration JSONL (e.g. split/router_cal.jsonl)")
    ap.add_argument("--out-dir", required=True, help="Directory to write root.codirouter and sub-routers")
    ap.add_argument("--tokenizer", default="Qwen/Qwen3.5-4B")
    ap.add_argument("--backend", default="auto")
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--hidden-dim", type=int, default=128)
    ap.add_argument("--epochs", type=int, default=120)
    args = ap.parse_args(argv)

    print("@@TP pasos=extraer_latentes_w4,entrenar_arbol_routers", flush=True)
    mf = inspect_bacodi(args.bacodi, verify_sha256=False)
    sign_seed = int(mf.get("sign_seed", 0))
    tree_spec = json.loads(Path(args.tree_spec).read_text(encoding="utf-8"))
    children_by_parent, leaf_paths = _build_hierarchy(tree_spec)

    rows: list[tuple[str, str]] = []
    with Path(args.data).open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            r = json.loads(line)
            p = str(r.get("prompt") or "")
            b = str(r.get("branch") or r.get("rama") or "prose")
            if p and (b == "prose" or b in leaf_paths):
                rows.append((p, b))
    if not rows:
        raise RuntimeError(f"No matching calibration rows in {args.data}")

    dev_idx = 0
    if args.device.startswith("cuda:"):
        dev_idx = int(args.device.split(":", 1)[1])

    print(f'@@TP fase=extraer_latentes_w4 detalle="Extrayendo {len(rows)} latentes W4 nativos"', flush=True)
    rt = CodiRuntime(
        model_path=args.bacodi,
        tokenizer=args.tokenizer,
        backend=args.backend,
        device_index=dev_idx,
        max_slots=1,
        enable_trie=False,
    )
    D = rt.info.hidden_size
    K = max(1, rt.info.codi_k)
    Z = np.empty((len(rows), D), dtype=np.float32)
    labels = [b for _, b in rows]
    try:
        for i, (p, _) in enumerate(rows):
            ids = rt.tokenizer.encode(p, add_special_tokens=False)
            rt.reset_slot(0, restore_prefix=False)
            rt.prefill_slot(0, ids)
            rt.step_codi_batch([0], num_steps=K)
            Z[i] = rt.copy_slot_x_res(0)
            if (i + 1) % 25 == 0 or (i + 1) == len(rows):
                print(f'@@TP hecho={i+1} total={len(rows)} unidad=prompts detalle="latentes W4"', flush=True)
    finally:
        rt.close()

    X = _normalize_unit(Z)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    # Remove stale routers before writing fresh tree
    for old in out_dir.glob("*.codirouter"):
        old.unlink(missing_ok=True)

    nodes_to_train = [(p, ch) for p, ch in children_by_parent.items() if len(ch) >= 2 or p == ""]
    print(f'@@TP fase=entrenar_arbol_routers detalle="Entrenando {len(nodes_to_train)} nodo(s) CODIRT01"', flush=True)

    for idx_n, (parent, direct_children) in enumerate(nodes_to_train, start=1):
        classes = (["prose"] + sorted(direct_children)) if parent == "" else sorted(direct_children)
        cls_map = {c: i for i, c in enumerate(classes)}
        sub_X_idx: list[int] = []
        sub_y: list[int] = []
        for i, lbl in enumerate(labels):
            if parent == "":
                if lbl == "prose":
                    sub_X_idx.append(i)
                    sub_y.append(cls_map["prose"])
                elif lbl in leaf_paths:
                    top = leaf_paths[lbl][0]
                    if top in cls_map:
                        sub_X_idx.append(i)
                        sub_y.append(cls_map[top])
            else:
                if lbl in leaf_paths:
                    path = leaf_paths[lbl]
                    if parent in path:
                        pos = path.index(parent)
                        if pos + 1 < len(path) and path[pos + 1] in cls_map:
                            sub_X_idx.append(i)
                            sub_y.append(cls_map[path[pos + 1]])
        if len(sub_X_idx) < 4:
            continue
        Xi = X[sub_X_idx]
        yi = np.array(sub_y, dtype=np.int64)
        hdim = args.hidden_dim if parent == "" else min(128, args.hidden_dim)
        w1, b1, w2, b2, T, acc = _train_mlp(Xi, yi, classes, hidden_dim=hdim, epochs=args.epochs, device=args.device)
        fname = "root.codirouter" if parent == "" else f"{parent.replace('/', '_')}.codirouter"
        write_codirouter(
            out_dir / fname,
            classes=classes,
            w1=w1,
            b1=b1,
            w2=w2,
            b2=b2,
            parent_branch=parent,
            temperature=T,
            already_rotated=True,
            sign_seed=sign_seed,
        )
        print(f"[router-tree] {fname} (parent={parent!r}, classes={classes}) val_acc={acc*100:.2f}%", flush=True)
        print(f'@@TP hecho={idx_n} total={len(nodes_to_train)} unidad=routers detalle="{fname} {acc*100:.1f}%"', flush=True)

    print(f'@@TP resultado="ok entrenar_arbol_routers: {len(nodes_to_train)} routers en {out_dir}"', flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
