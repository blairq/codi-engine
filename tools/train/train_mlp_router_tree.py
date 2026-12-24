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
from typing import Any, Optional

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
from tools.train.toolpack_io import write_codirouter, write_codirouter_gbdt, write_codirouter_mproto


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


def _fuse_k0_k4(Z_k0: np.ndarray, Z_k4: np.ndarray, k0_weight: float = 0.35) -> np.ndarray:
    """Fuse k=0 and k=4 latents in the same D-dimensional hypersphere (100% class-independent).

    Returns L2-normalized `(1 - w) * unit(Z_k4) + w * unit(Z_k0)` with shape `[N, D]`.
    """
    if Z_k0.shape != Z_k4.shape:
        raise ValueError(f"Z_k0 shape {Z_k0.shape} != Z_k4 shape {Z_k4.shape}")
    w = float(np.clip(k0_weight, 0.0, 1.0))
    u0 = Z_k0.astype(np.float32) / (np.linalg.norm(Z_k0, axis=1, keepdims=True).astype(np.float32) + 1e-8)
    u4 = Z_k4.astype(np.float32) / (np.linalg.norm(Z_k4, axis=1, keepdims=True).astype(np.float32) + 1e-8)
    fused = (1.0 - w) * u4 + w * u0
    return (fused / (np.linalg.norm(fused, axis=1, keepdims=True) + 1e-8)).astype(np.float32)


def _compute_fisher_lda_preconditioner(X: np.ndarray, y: np.ndarray, reg: float = 0.50) -> np.ndarray:
    """Compute regularized intra-class whitening matrix P_LDA [D, D] absorbed offline into W1 (0.00 ms runtime)."""
    D = X.shape[1]
    classes = np.unique(y)
    centered_parts = []
    for c in classes:
        xc = X[y == c]
        if len(xc) >= 2:
            centered_parts.append(xc - xc.mean(axis=0, keepdims=True))
    if not centered_parts:
        return np.eye(D, dtype=np.float32)
    x_c = np.concatenate(centered_parts, axis=0).astype(np.float64)
    n_tot = max(1, x_c.shape[0])
    _, s_vals, vt = np.linalg.svd(x_c, full_matrices=False)
    eig = (s_vals * s_vals) / float(n_tot)
    lam = max(1e-4, float(reg) * float(np.mean(eig)))
    # Bounded attenuation in [0.25, 1.0]: suppresses nuisance variance without amplifying null-space noise when N < D
    scales = np.maximum(0.25, np.sqrt(lam / (eig + lam))) - 1.0  # [R]
    # P = I + V @ diag(scales) @ V^T  (symmetric PSD)
    P = np.eye(D, dtype=np.float64) + (vt.T * scales) @ vt
    return P.astype(np.float32)


def _train_mlp(
    X: np.ndarray,
    y: np.ndarray,
    classes: list[str],
    hidden_dim: int = 128,
    epochs: int = 120,
    lr: float = 2e-3,
    device: str = "cuda:0",
    seed: int = 42,
    use_fisher_lda: bool = True,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, float, float]:
    X = _normalize_unit(X)
    dev = torch.device(device if (device != "cpu" and torch.cuda.is_available()) else "cpu")
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    n = len(y)
    idx = rng.permutation(n)
    n_val = max(1, int(0.15 * n)) if n >= 10 else 0
    tr_idx = idx[n_val:] if n_val > 0 else idx
    va_idx = idx[:n_val] if n_val > 0 else idx

    if use_fisher_lda:
        P_lda = _compute_fisher_lda_preconditioner(X[tr_idx], y[tr_idx])
        X_eff = (X @ P_lda.T).astype(np.float32)
    else:
        P_lda = None
        X_eff = X

    X_tr = torch.from_numpy(X_eff[tr_idx]).to(dev)
    Y_tr = torch.from_numpy(y[tr_idx]).long().to(dev)
    X_va = torch.from_numpy(X_eff[va_idx]).to(dev)
    Y_va = torch.from_numpy(y[va_idx]).long().to(dev)

    counts = np.bincount(y[tr_idx], minlength=len(classes)).astype(np.float64)
    wts = (counts.sum() / np.maximum(counts, 1.0)) ** 0.75
    wts = wts / max(wts.mean(), 1e-8)
    w_t = torch.tensor(wts, dtype=torch.float32, device=dev)

    D = X.shape[1]
    C = len(classes)
    model = nn.Sequential(
        nn.Linear(D, hidden_dim),
        nn.SiLU(),
        nn.Dropout(0.30),
        nn.Linear(hidden_dim, C),
    ).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=4e-2)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)

    best_acc = -1.0
    best_state = None
    swa_sd = None
    swa_n = 0
    bs = min(256, max(16, len(X_tr)))
    mixup_cut = int(epochs * 0.85)
    swa_start = int(epochs * 0.75)
    for ep in range(epochs):
        model.train()
        perm = torch.randperm(len(X_tr), device=dev)
        for s in range(0, len(X_tr), bs):
            b = perm[s : s + bs]
            xb = X_tr[b] + 0.02 * torch.randn_like(X_tr[b])
            yb = Y_tr[b]
            opt.zero_grad(set_to_none=True)
            if ep < mixup_cut and len(xb) >= 8:
                lam = float(rng.beta(0.25, 0.25))
                p2 = torch.randperm(len(xb), device=dev)
                xb_m = lam * xb + (1.0 - lam) * xb[p2]
                lg = model(xb_m)
                loss = (
                    lam * torch.nn.functional.cross_entropy(lg, yb, weight=w_t, label_smoothing=0.04)
                    + (1.0 - lam) * torch.nn.functional.cross_entropy(lg, yb[p2], weight=w_t, label_smoothing=0.04)
                )
            else:
                loss = torch.nn.functional.cross_entropy(model(xb), yb, weight=w_t, label_smoothing=0.04)
            loss.backward()
            opt.step()
        sched.step()
        if ep >= swa_start:
            if swa_sd is None:
                swa_sd = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                swa_n = 1
            else:
                for k, v in model.state_dict().items():
                    swa_sd[k] += v.detach().cpu()
                swa_n += 1
        model.eval()
        with torch.no_grad():
            acc = float((model(X_va).argmax(dim=1) == Y_va).float().mean().item())
            if acc >= best_acc:
                best_acc = acc
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    if swa_sd is not None and swa_n > 0:
        avg_sd = {k: v / float(swa_n) for k, v in swa_sd.items()}
        model.load_state_dict({k: v.to(dev) for k, v in avg_sd.items()})
        model.eval()
        with torch.no_grad():
            swa_acc = float((model(X_va).argmax(dim=1) == Y_va).float().mean().item())
        if swa_acc >= best_acc - 0.005:
            best_acc = max(best_acc, swa_acc)
            best_state = avg_sd

    assert best_state is not None
    w1 = best_state["0.weight"].numpy().astype(np.float32)
    if P_lda is not None:
        # Absorb Fisher-LDA whitening matrix offline into W1: W1_export @ x == W1 @ (P_lda @ x), 0.00 ms runtime!
        w1 = (w1 @ P_lda).astype(np.float32)
    b1 = best_state["0.bias"].numpy().astype(np.float32)
    w2 = best_state["3.weight"].numpy().astype(np.float32)
    b2 = best_state["3.bias"].numpy().astype(np.float32)
    return w1, b1, w2, b2, 1.0, best_acc


def _fit_regression_tree_depth3(
    F_mat: np.ndarray,
    grad: np.ndarray,
    hess: np.ndarray,
    max_depth: int = 3,
    l2_reg: float = 8.0,
    l1_reg: float = 0.25,
    min_child_hess: float = 2.0,
    col_idx: Optional[np.ndarray] = None,
    n_bins: int = 48,
) -> np.ndarray:
    """Fit a compact binary regression tree using vectorized 48-bin exact int16/1024 histogram gain."""
    n_nodes_cap = (1 << (max_depth + 1)) - 1
    nodes = np.zeros((n_nodes_cap, 4), dtype=np.int32)
    nodes[:, 1] = -1  # default leaf
    nodes[:, 2] = -1
    next_id = [1]
    feats = col_idx if col_idx is not None else np.arange(F_mat.shape[1])
    qs = np.linspace(0.02, 0.98, n_bins)

    def _leaf_w(gs: float, hs: float) -> float:
        if l1_reg > 0.0:
            if gs > l1_reg:
                gs -= l1_reg
            elif gs < -l1_reg:
                gs += l1_reg
            else:
                return 0.0
        return -gs / max(hs + l2_reg, 1e-6)

    def _gain_term(gs: Any, hs: Any) -> Any:
        if l1_reg > 0.0:
            gs = np.maximum(np.abs(gs) - l1_reg, 0.0)
        return (gs * gs) / np.maximum(hs + l2_reg, 1e-6)

    def _build(idx_arr: np.ndarray, node_id: int, depth: int) -> None:
        g_sum = float(grad[idx_arr].sum())
        h_sum = float(hess[idx_arr].sum())
        leaf_val = _leaf_w(g_sum, h_sum)
        if depth >= max_depth or len(idx_arr) < 8 or h_sum < 2.0 * min_child_hess or next_id[0] + 2 > n_nodes_cap:
            nodes[node_id] = [0, -1, -1, int(np.clip(round(leaf_val * 1024.0), -32000, 32000))]
            return

        parent_gain = float(_gain_term(g_sum, h_sum))
        best_gain = 1e-3
        best_feat = -1
        best_thr = 0.0
        sub_F = F_mat[idx_arr]
        sub_g = grad[idx_arr]
        sub_h = hess[idx_arr]

        for f in feats:
            vals = sub_F[:, int(f)]
            thrs_q = np.unique(np.clip(np.round(np.quantile(vals, qs) * 1024.0), -32000, 32000) / 1024.0)
            if len(thrs_q) == 0:
                continue
            order = np.argsort(vals, kind="mergesort")
            pos = np.searchsorted(vals[order], thrs_q, side="right")
            valid = (pos >= 4) & (pos <= len(idx_arr) - 4)
            if not np.any(valid):
                continue
            pos = pos[valid]
            thrs_v = thrs_q[valid]
            gl = np.cumsum(sub_g[order])[pos - 1]
            hl = np.cumsum(sub_h[order])[pos - 1]
            gr = g_sum - gl
            hr = h_sum - hl
            ok_h = (hl >= min_child_hess) & (hr >= min_child_hess)
            if not np.any(ok_h):
                continue
            gains = _gain_term(gl[ok_h], hl[ok_h]) + _gain_term(gr[ok_h], hr[ok_h]) - parent_gain
            bi = int(np.argmax(gains))
            if float(gains[bi]) > best_gain:
                best_gain = float(gains[bi])
                best_feat = int(f)
                best_thr = float(thrs_v[ok_h][bi])

        if best_feat < 0:
            nodes[node_id] = [0, -1, -1, int(np.clip(round(leaf_val * 1024.0), -32000, 32000))]
            return

        lmask = sub_F[:, best_feat] <= best_thr
        if int(lmask.sum()) < 4 or int((~lmask).sum()) < 4:
            nodes[node_id] = [0, -1, -1, int(np.clip(round(leaf_val * 1024.0), -32000, 32000))]
            return

        lid = next_id[0]
        rid = next_id[0] + 1
        next_id[0] += 2
        nodes[node_id] = [best_feat, lid, rid, int(np.clip(round(best_thr * 1024.0), -32000, 32000))]
        _build(idx_arr[lmask], lid, depth + 1)
        _build(idx_arr[~lmask], rid, depth + 1)

    _build(np.arange(len(grad)), 0, 0)
    return nodes


def _eval_tree_batch(F_mat: np.ndarray, tree: np.ndarray) -> np.ndarray:
    N = len(F_mat)
    idx = np.zeros(N, dtype=np.int32)
    INV_Q = 1.0 / 1024.0
    for _ in range(16):
        cur = tree[idx]
        leaf = cur[:, 1] < 0
        if np.all(leaf):
            break
        vals = F_mat[np.arange(N), cur[:, 0]]
        nxt = np.where(vals <= cur[:, 3] * INV_Q, cur[:, 1], cur[:, 2])
        idx = np.where(leaf, idx, nxt)
    return (tree[idx, 3] * INV_Q).astype(np.float32)


def _compute_boundary_jacobian_dirs(
    X_tr: np.ndarray,
    w1: np.ndarray,
    b1: np.ndarray,
    w2: np.ndarray,
    b2: np.ndarray,
    n_jac: int = 6,
) -> np.ndarray:
    """Extract top-K boundary hyperplane normals via SVD of Teacher MLP Jacobians on lowest-margin points."""
    z = X_tr @ w1.T + b1
    sig = 1.0 / (1.0 + np.exp(-np.clip(z, -40.0, 40.0)))
    logits = (z * sig) @ w2.T + b2
    lg_s = logits - logits.max(axis=1, keepdims=True)
    p = np.exp(lg_s)
    p /= np.maximum(p.sum(axis=1, keepdims=True), 1e-8)
    top2 = np.argsort(-p, axis=1)[:, :2]
    margins = p[np.arange(len(X_tr)), top2[:, 0]] - p[np.arange(len(X_tr)), top2[:, 1]]
    bnd = np.argsort(margins)[: min(300, len(X_tr))]
    dsilu = sig[bnd] * (1.0 + z[bnd] * (1.0 - sig[bnd]))
    J = ((w2[top2[bnd, 0]] - w2[top2[bnd, 1]]) * dsilu) @ w1
    _, _, Vt = np.linalg.svd(J * (1.0 - margins[bnd])[:, None], full_matrices=False)
    return Vt[: min(n_jac, len(Vt))].astype(np.float32)


def _train_mproto(
    X: np.ndarray,
    y: np.ndarray,
    classes: list[str],
    protos_per_class: int = 6,
    tau: float = 20.0,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray, float, float]:
    """Train CODIRT03 Multi-Prototype Spherical K-Means INT8 router (~165 KB, ~15 us, zero gradient overfit).

    Recommended best router technique to date: captures multi-modal branch sub-clusters on the
    unit hypersphere via 3-restart Spherical K-Means++ without overfitting training outliers.
    Returns (prototypes [K, D], proto_class_ids [K], tau, val_acc).
    """
    norms = np.linalg.norm(X, axis=1, keepdims=True) + 1e-8
    U = (X / norms).astype(np.float32)
    rng = np.random.default_rng(seed)
    n = len(y)
    C = len(classes)

    idx = rng.permutation(n)
    n_val = max(1, int(0.15 * n)) if n >= 10 else 0
    tr_idx = idx[n_val:] if n_val > 0 else idx
    va_idx = idx[:n_val] if n_val > 0 else idx

    def _fit_clusters(U_fit: np.ndarray, y_fit: np.ndarray, run_seed: int) -> tuple[np.ndarray, np.ndarray]:
        r_loc = np.random.default_rng(run_seed)
        protos_list: list[np.ndarray] = []
        cids_list: list[int] = []
        for c in range(C):
            Uc = U_fit[y_fit == c]
            if len(Uc) == 0:
                continue
            Mc = min(max(1, int(protos_per_class)), len(Uc))
            pts = [Uc[int(r_loc.integers(len(Uc)))]]
            for _ in range(Mc - 1):
                d2 = np.min(1.0 - Uc @ np.stack(pts).T, axis=1).clip(min=1e-6)
                pts.append(Uc[int(r_loc.choice(len(Uc), p=d2 / d2.sum()))])
            Cm = np.stack(pts).astype(np.float32)
            Cm /= np.linalg.norm(Cm, axis=1, keepdims=True) + 1e-8
            for _ in range(20):
                asg = (Uc @ Cm.T).argmax(axis=1)
                for m in range(Mc):
                    mask = asg == m
                    if mask.any():
                        v = Uc[mask].mean(axis=0)
                        Cm[m] = v / (float(np.linalg.norm(v)) + 1e-8)
            protos_list.append(Cm)
            cids_list.extend([c] * Mc)
        return np.concatenate(protos_list, axis=0).astype(np.float32), np.array(cids_list, dtype=np.int64)

    # Pick the best K-Means++ seed by held-out INT8 validation accuracy
    best_val_acc = -1.0
    best_seed = int(seed)
    for cand_seed in (seed, seed + 17, seed + 53):
        P_tr, cids_tr = _fit_clusters(U[tr_idx], y[tr_idx], cand_seed)
        sc_v = np.maximum(np.max(np.abs(P_tr), axis=1, keepdims=True) / 127.0, 1e-8)
        P_vq = np.clip(np.round(P_tr / sc_v), -127, 127) * sc_v
        S_va = (U[va_idx] @ P_vq.T) * float(tau)
        lg_va = np.full((len(va_idx), C), -1e9, dtype=np.float32)
        for c in range(C):
            mask_c = cids_tr == c
            if mask_c.any():
                sub = S_va[:, mask_c]
                mx = sub.max(axis=1)
                lg_va[:, c] = mx + np.log(np.exp(sub - mx[:, None]).sum(axis=1))
        acc_c = float((lg_va.argmax(axis=1) == y[va_idx]).mean())
        if acc_c > best_val_acc:
            best_val_acc = acc_c
            best_seed = cand_seed

    # Fit final prototypes on 100% of available data using the winning K-Means++ seed
    P_full, cids_full = _fit_clusters(U, y, best_seed)
    return P_full, cids_full, float(tau), best_val_acc


def _train_gbdt(
    X: np.ndarray,
    y: np.ndarray,
    classes: list[str],
    num_trees: int = 16,
    max_depth: int = 3,
    lr: float = 0.10,
    seed: int = 42,
    distill_mlp: bool = True,
    device: str = "cpu",
) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    """Train CODIRT02 ResLin+GBDT INT8 router (~86 KB, ~14 us): distilled CE linear shortcut + Boundary-Jacobian GBDT."""
    import torch.nn.functional as F

    X = _normalize_unit(X)
    rng = np.random.default_rng(seed)
    n, D = X.shape
    C = len(classes)
    idx = rng.permutation(n)
    n_val = max(1, int(0.15 * n)) if n >= 10 else 0
    tr_idx = idx[n_val:] if n_val > 0 else idx
    va_idx = idx[:n_val] if n_val > 0 else idx

    Y_oh = np.zeros((n, C), dtype=np.float32)
    Y_oh[np.arange(n), y] = 1.0

    # Distill from Teacher MLP + extract Boundary-Jacobian oblique directions
    Y_target = Y_oh
    V_jac: Optional[np.ndarray] = None
    n_jac = 6 if C > 2 else 4
    if distill_mlp and len(tr_idx) >= 32:
        w1_t, b1_t, w2_t, b2_t, _, _ = _train_mlp(
            X[tr_idx],
            y[tr_idx],
            classes,
            hidden_dim=min(256, max(64, C * 24)),
            epochs=90,
            device=device,
            use_fisher_lda=False,
            seed=seed,
        )
        z_t = X @ w1_t.T + b1_t
        h_t = z_t / (1.0 + np.exp(-np.clip(z_t, -40.0, 40.0)))
        t_logits = (h_t @ w2_t.T + b2_t).astype(np.float32)
        tl = t_logits / 2.0
        tl -= tl.max(axis=1, keepdims=True)
        p_soft = np.exp(tl)
        p_soft /= np.maximum(p_soft.sum(axis=1, keepdims=True), 1e-8)
        Y_target = 0.30 * Y_oh + 0.70 * p_soft
        V_jac = _compute_boundary_jacobian_dirs(X[tr_idx], w1_t, b1_t, w2_t, b2_t, n_jac=n_jac)

    # Exact L2-regularized Multinomial Softmax Linear base (L-BFGS on CPU)
    xt_tr = torch.from_numpy(X[tr_idx])
    yt_tr = torch.from_numpy(Y_target[tr_idx])
    cnts = np.bincount(y[tr_idx], minlength=C).astype(np.float32)
    cw = (cnts.mean() / np.maximum(cnts, 1.0)) ** 0.40
    cw /= max(float(cw.mean()), 1e-8)
    sw_t = torch.from_numpy(cw[y[tr_idx]])
    W_lin = torch.zeros((C, D), dtype=torch.float32, requires_grad=True)
    b_lin = torch.zeros((C,), dtype=torch.float32, requires_grad=True)
    opt = torch.optim.LBFGS([W_lin, b_lin], lr=1.0, max_iter=100, line_search_fn="strong_wolfe")

    def _clos() -> torch.Tensor:
        opt.zero_grad()
        lg = xt_tr @ W_lin.T + b_lin
        loss = (-(yt_tr * F.log_softmax(lg, dim=1)).sum(dim=1) * sw_t).mean() + 0.5 * 0.05 * (W_lin * W_lin).sum()
        loss.backward()
        return loss

    opt.step(_clos)
    W_ce = W_lin.detach().numpy().astype(np.float32)
    b_ce = b_lin.detach().numpy().astype(np.float32)

    # First C rows of P_export are exact linear class logits (used by ResLin shortcut); next rows are Boundary-Jacobian SVDs
    parts = [W_ce]
    if V_jac is not None and len(V_jac) > 0:
        raw_j = X[tr_idx] @ V_jac.T
        p99 = np.percentile(np.abs(raw_j), 99.5, axis=0)
        V_scaled = V_jac * np.where(p99 > 1e-6, 16.0 / p99, 1.0).astype(np.float32)[:, None]
        parts.append(V_scaled)
    P_export = np.concatenate(parts, axis=0).astype(np.float32)

    # Simulate exact CODIRT02 INT8 quantization during tree training
    max_abs = np.max(np.abs(P_export), axis=1)
    scales = np.where(max_abs > 1e-8, max_abs / 127.0, 1.0).astype(np.float32)
    P_q = np.clip(np.round(P_export / scales[:, None]), -127, 127).astype(np.float32) * scales[:, None]

    F_all = (X @ P_q.T).astype(np.float32)
    F_tr = F_all[tr_idx]
    F_va, y_va = F_all[va_idx], y[va_idx]

    n_trees_eff = max(1, min(int(num_trees), 24))
    n_nodes = (1 << (max_depth + 1)) - 1
    trees = np.zeros((C, n_trees_eff, n_nodes, 4), dtype=np.int32)
    # Start boosting from exact INT8 linear residual shortcut!
    logits_tr = F_tr[:, :C] + b_ce[None, :]
    logits_va = F_va[:, :C] + b_ce[None, :]
    sw_np = cw[y[tr_idx]].astype(np.float32)
    K_feat = F_tr.shape[1]
    col_k = max(4, int(round(K_feat * 0.75)))

    for t in range(n_trees_eff):
        m = logits_tr.max(axis=1, keepdims=True)
        ex = np.exp(logits_tr - m)
        probs = ex / np.maximum(ex.sum(axis=1, keepdims=True), 1e-8)
        sub_idx = rng.choice(len(tr_idx), size=max(16, int(round(len(tr_idx) * 0.80))), replace=False)
        for c in range(C):
            g = ((probs[sub_idx, c] - Y_target[tr_idx[sub_idx], c]) * sw_np[sub_idx]).astype(np.float32)
            h = (np.maximum(probs[sub_idx, c] * (1.0 - probs[sub_idx, c]), 1e-3) * sw_np[sub_idx]).astype(np.float32)
            col_c = rng.choice(K_feat, size=min(K_feat, col_k), replace=False)
            tree = _fit_regression_tree_depth3(
                F_tr[sub_idx],
                g,
                h,
                max_depth=max_depth,
                l2_reg=8.0,
                l1_reg=0.25,
                min_child_hess=2.0,
                col_idx=col_c,
                n_bins=48,
            )
            leaf_mask = tree[:, 1] < 0
            tree[leaf_mask, 3] = np.clip(np.round(tree[leaf_mask, 3] * lr), -32000, 32000).astype(np.int32)
            trees[c, t] = tree
            logits_tr[:, c] += _eval_tree_batch(F_tr, tree)
            logits_va[:, c] += _eval_tree_batch(F_va, tree)

    val_acc = float((logits_va.argmax(axis=1) == y_va).mean())
    return P_export, trees, b_ce, val_acc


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
    ap.add_argument("--fisher-lda", action=argparse.BooleanOptionalAction, default=True, help="Absorb Fisher-LDA intra-class whitening offline into W1 (0.00 ms runtime).")
    ap.add_argument("--router-type", choices=["mproto", "gbdt", "mlp"], default="mproto", help="Router format: 'mproto' (CODIRT03 Spherical K-Means INT8, recommended best), 'gbdt' (CODIRT02 ResLin+GBDT INT8), or 'mlp' (CODIRT01).")
    ap.add_argument("--gbdt-trees", type=int, default=16, help="Trees per class for CODIRT02 ResLin+GBDT router (default: 16).")
    ap.add_argument("--mproto-k", type=int, default=6, help="Spherical K-Means prototypes per class for CODIRT03 mproto router (default: 6).")
    ap.add_argument("--mproto-tau", type=float, default=20.0, help="Cosine LogSumExp sharpness tau for CODIRT03 mproto router (default: 20.0).")
    ap.add_argument("--flat-leaves", action=argparse.BooleanOptionalAction, default=None, help="Emit single flat-leaf root.codirouter (default: auto-True for mproto when <= 64 leaves, False for hierarchical).")
    ap.add_argument("--route-layer", type=int, default=31, help="Residual layer index to extract/route on (31 = final post-CODI; 15 = mid-network layer 15/16).")
    ap.add_argument("--clean-intent", action=argparse.BooleanOptionalAction, default=False, help="Strip leading Estado/State JSON block before extracting router latents (Upgrade #6).")
    ap.add_argument("--fuse-k0-k4", action=argparse.BooleanOptionalAction, default=False, help="Fuse k=0 and k=4 latents via L2-normalized (1-w)*unit(z_4) + w*unit(z_0) in same dim D.")
    ap.add_argument("--k0-weight", type=float, default=0.35, help="Fusion weight for unit(z_0) when --fuse-k0-k4 is enabled (default: 0.35).")
    ap.add_argument("--dual-anytime", action=argparse.BooleanOptionalAction, default=False, help="Also train & export a companion k=0 CODIRT03 table (<stem>_k0.codirouter) for dual anytime 0->4 halting.")
    ap.add_argument("--latents-cache", default="", help="Optional .npz cache path to save/load extracted W4 latents.")
    args = ap.parse_args(argv)

    print("@@TP pasos=extraer_latentes_w4,entrenar_arbol_routers", flush=True)
    mf = inspect_bacodi(args.bacodi, verify_sha256=False)
    sign_seed = int(mf.get("sign_seed", 0))
    tree_spec = json.loads(Path(args.tree_spec).read_text(encoding="utf-8"))
    children_by_parent, leaf_paths = _build_hierarchy(tree_spec)

    from codi_runtime.state_filter import split_state_and_intent as _split_si
    import re as _re

    def _maybe_clean(prompt_str: str) -> str:
        if not args.clean_intent:
            return prompt_str
        m = _re.search(r"<\|im_start\|>user\n(.*?)<\|im_end\|>", prompt_str, flags=_re.S)
        if not m:
            return prompt_str
        _, _, intent = _split_si(m.group(1))
        ic = intent.strip() or m.group(1).strip()
        return f"<|im_start|>user\n{ic}<|im_end|>\n<|im_start|>assistant\n"

    rows: list[tuple[str, str]] = []
    with Path(args.data).open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            r = json.loads(line)
            p = _maybe_clean(str(r.get("prompt") or ""))
            b = str(r.get("branch") or r.get("rama") or "prose")
            if p and (b == "prose" or b in leaf_paths):
                rows.append((p, b))
    if not rows:
        raise RuntimeError(f"No matching calibration rows in {args.data}")

    dev_idx = 0
    if args.device.startswith("cuda:"):
        dev_idx = int(args.device.split(":", 1)[1])

    print(f'@@TP fase=extraer_latentes_w4 detalle="Extrayendo {len(rows)} latentes W4 nativos"', flush=True)
    num_layers = int(mf.get("num_layers", 32) or 32)
    req_layer = int(args.route_layer)
    export_route_layer = req_layer if (0 < req_layer < num_layers - 1) else 0
    D = int(mf.get("hidden_size", 2560))
    labels = [b for _, b in rows]
    Z_k0: Optional[np.ndarray] = None
    need_k0 = bool(args.fuse_k0_k4) or bool(args.dual_anytime)
    cache_p = Path(args.latents_cache) if args.latents_cache else None
    if cache_p and cache_p.is_file():
        npz = np.load(cache_p, allow_pickle=True)
        if "Z_tr" in npz:
            Z_sweep = npz["Z_tr"]
            Z_k0 = Z_sweep[0].astype(np.float32)
            Z = Z_sweep[-1].astype(np.float32)
            lbl_key = "y_tr" if "y_tr" in npz else "labels"
            labels = [str(x) for x in npz[lbl_key]]
        else:
            Z = npz["Z"].astype(np.float32)
            if "Z_k0" in npz:
                Z_k0 = npz["Z_k0"].astype(np.float32)
            labels = [str(x) for x in npz["labels"]]
        D = int(Z.shape[1])
        print(f'@@TP hecho={len(labels)} total={len(labels)} unidad=prompts detalle="latentes cargados de cache"', flush=True)
    else:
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
        use_mid_layer = (0 < req_layer < num_layers - 1) and hasattr(rt, "copy_slot_x_res_layer")
        Z = np.empty((len(rows), D), dtype=np.float32)
        if need_k0:
            Z_k0 = np.empty((len(rows), D), dtype=np.float32)
        try:
            for i, (p, _) in enumerate(rows):
                ids = rt.tokenizer.encode(p, add_special_tokens=False)
                rt.reset_slot(0, restore_prefix=False)
                rt.prefill_slot(0, ids)
                if Z_k0 is not None:
                    Z_k0[i] = rt.copy_slot_x_res_layer(0, req_layer) if use_mid_layer else rt.copy_slot_x_res(0)
                rt.step_codi_batch([0], num_steps=K)
                Z[i] = rt.copy_slot_x_res_layer(0, req_layer) if use_mid_layer else rt.copy_slot_x_res(0)
                if (i + 1) % 25 == 0 or (i + 1) == len(rows):
                    print(f'@@TP hecho={i+1} total={len(rows)} unidad=prompts detalle="latentes W4 (layer={req_layer})"', flush=True)
        finally:
            rt.close()
        if cache_p:
            cache_p.parent.mkdir(parents=True, exist_ok=True)
            if Z_k0 is not None:
                np.savez(cache_p, Z=Z, Z_k0=Z_k0, labels=np.array(labels))
            else:
                np.savez(cache_p, Z=Z, labels=np.array(labels))

    if args.fuse_k0_k4:
        if Z_k0 is None:
            raise RuntimeError("--fuse-k0-k4 requires k=0 latents (Z_k0 or Z_tr[0] in cache)")
        Z_main = _fuse_k0_k4(Z_k0, Z, k0_weight=float(args.k0_weight))
    else:
        Z_main = Z

    X = _normalize_unit(Z_main)
    X_k0 = _normalize_unit(Z_k0) if Z_k0 is not None else None
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    # Remove stale routers before writing fresh tree
    for old in out_dir.glob("*.codirouter"):
        old.unlink(missing_ok=True)

    use_flat_leaves = (
        bool(args.flat_leaves)
        if args.flat_leaves is not None
        else (args.router_type == "mproto" and len(leaf_paths) <= 64)
    )
    if use_flat_leaves:
        nodes_to_train = [("", sorted(leaf_paths.keys()))]
    else:
        nodes_to_train = [(p, ch) for p, ch in children_by_parent.items() if len(ch) >= 2 or p == ""]
    rt_tag = "CODIRT03" if args.router_type == "mproto" else ("CODIRT02" if args.router_type == "gbdt" else "CODIRT01")
    print(f'@@TP fase=entrenar_arbol_routers detalle="Entrenando {len(nodes_to_train)} nodo(s) {rt_tag}"', flush=True)

    for idx_n, (parent, direct_children) in enumerate(nodes_to_train, start=1):
        classes = (["prose"] + sorted(direct_children)) if parent == "" else sorted(direct_children)
        cls_map = {c: i for i, c in enumerate(classes)}
        sub_X_idx: list[int] = []
        sub_y: list[int] = []
        for i, lbl in enumerate(labels):
            if use_flat_leaves and parent == "":
                if lbl in cls_map:
                    sub_X_idx.append(i)
                    sub_y.append(cls_map[lbl])
            elif parent == "":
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
        fname = "root.codirouter" if parent == "" else f"{parent.replace('/', '_')}.codirouter"
        if args.router_type == "mproto":
            protos_m, cids_m, tau_m, acc = _train_mproto(
                Xi, yi, classes, protos_per_class=int(args.mproto_k), tau=float(args.mproto_tau)
            )
            write_codirouter_mproto(
                out_dir / fname,
                classes=classes,
                prototypes=protos_m,
                proto_class_ids=cids_m,
                tau=tau_m,
                parent_branch=parent,
                temperature=1.0,
                already_rotated=True,
                sign_seed=sign_seed,
                route_layer=export_route_layer,
            )
            sz_kb = (out_dir / fname).stat().st_size / 1024.0
            fuse_tag = f", fuse_k0={float(args.k0_weight):.2f}" if args.fuse_k0_k4 else ""
            print(f"[router-tree] {fname} (CODIRT03 MProto INT8 {sz_kb:.1f} KB, K={len(protos_m)}, tau={tau_m:.1f}, layer={req_layer}, flat={use_flat_leaves}{fuse_tag}, classes={len(classes)}) val_acc={acc*100:.2f}%", flush=True)
            if args.dual_anytime and X_k0 is not None:
                k0_fname = f"{Path(fname).stem}_k0.codirouter"
                protos_k0, cids_k0, tau_k0, acc_k0 = _train_mproto(
                    X_k0[sub_X_idx], yi, classes, protos_per_class=int(args.mproto_k), tau=float(args.mproto_tau)
                )
                write_codirouter_mproto(
                    out_dir / k0_fname,
                    classes=classes,
                    prototypes=protos_k0,
                    proto_class_ids=cids_k0,
                    tau=tau_k0,
                    parent_branch=parent,
                    temperature=1.0,
                    already_rotated=True,
                    sign_seed=sign_seed,
                    route_layer=export_route_layer,
                )
                sz_k0_kb = (out_dir / k0_fname).stat().st_size / 1024.0
                print(f"[router-tree] {k0_fname} (CODIRT03 k=0 Companion INT8 {sz_k0_kb:.1f} KB, K={len(protos_k0)}, tau={tau_k0:.1f}, layer={req_layer}, classes={len(classes)}) val_acc={acc_k0*100:.2f}%", flush=True)
        elif args.router_type == "gbdt":
            proj_m, trees_n, bias_v, acc = _train_gbdt(
                Xi, yi, classes, num_trees=int(args.gbdt_trees), device=args.device
            )
            write_codirouter_gbdt(
                out_dir / fname,
                classes=classes,
                hidden_size=D,
                proj_matrix=proj_m,
                trees_nodes=trees_n,
                bias=bias_v,
                parent_branch=parent,
                temperature=1.0,
                already_rotated=True,
                sign_seed=sign_seed,
                route_layer=export_route_layer,
                linear_residual=True,
            )
            sz_kb = (out_dir / fname).stat().st_size / 1024.0
            print(f"[router-tree] {fname} (CODIRT02 ResLin+GBDT {sz_kb:.1f} KB, layer={req_layer}, parent={parent!r}, classes={classes}) val_acc={acc*100:.2f}%", flush=True)
        else:
            hdim = args.hidden_dim if parent == "" else min(128, args.hidden_dim)
            # Upgrade #12: regime-aware Fisher-LDA gating (avoid whitening inversion when N < 1.2*D or --clean-intent)
            eff_lda = bool(args.fisher_lda) and (not bool(args.clean_intent)) and (len(Xi) >= int(1.2 * D))
            w1, b1, w2, b2, T, acc = _train_mlp(
                Xi, yi, classes, hidden_dim=hdim, epochs=args.epochs, device=args.device, use_fisher_lda=eff_lda
            )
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
                route_layer=export_route_layer,
            )
            print(f"[router-tree] {fname} (CODIRT01 MLP, lda={args.fisher_lda}, layer={req_layer}, parent={parent!r}, classes={classes}) val_acc={acc*100:.2f}%", flush=True)
        print(f'@@TP hecho={idx_n} total={len(nodes_to_train)} unidad=routers detalle="{fname} {acc*100:.1f}%"', flush=True)

    print(f'@@TP resultado="ok entrenar_arbol_routers: {len(nodes_to_train)} routers en {out_dir}"', flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
