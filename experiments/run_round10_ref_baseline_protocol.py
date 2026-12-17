#!/usr/bin/env python3
"""Round 10: Redesigned Continual Learning Experiment with Independent Reference Baseline.

Protocol:
1. Reference baseline (Fresh Adam):
   - For each task T_i (i = 1..30 on Permuted MNIST, train=2000, val=2000),
     independently train a freshly initialized PlainMLP (784-256-256-10 ReLU)
     using Adam (lr=1e-3, bs=256, 35 epochs).
   - Track validation accuracy every epoch; save best checkpoint f_i^* with
     maximum validation accuracy A_i^*.
   - Saved once per seed & task sequence and reused across all modifications.

2. Continual Learning:
   - Initialize model ONCE before T_1.
   - Sequentially train on T_1, ..., T_30.
   - Track train_loss, train_acc, val_acc every epoch.
   - Save best checkpoint (by val_acc) on T_i, record A_i = max_ep val_acc.
   - Transition to T_{i+1} using the best checkpoint of T_i (no re-init).

3. Metrics per task T_i and modification:
   - A_i: Best Validation Accuracy
   - A_i^*: Reference Validation Accuracy
   - P_i = A_i / A_i^*: Relative Plasticity
   - G_i = A_i^* - A_i: Absolute Performance Gap
   - Diagnostics: dead_pct, kappa

4. Methods evaluated (3 seeds: 0, 1, 2):
   - Reference_Fresh_Adam
   - Adam (continual baseline)
   - AdamO (lam=0.01)
   - STR_f5 (Projected STR, epoch-cached, first 5 epochs)
   - STR_frozen_cos (Frozen Residual STR + cosine relaxation)
   - Hybrid_frozen_cos (AdamO + STR_frozen_cos)
   - AdamO_DeadGradCorr (AdamO + dead-neuron weight gradient correction)
"""

import copy
import csv
import math
import time
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import datasets, transforms

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
OUT_DIR = Path(__file__).resolve().parent


class PlainMLP(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc1 = nn.Linear(784, 256)
        self.fc2 = nn.Linear(256, 256)
        self.fc3 = nn.Linear(256, 10)

    def mats(self):
        return [self.fc1.weight, self.fc2.weight, self.fc3.weight]

    def forward_with_acts(self, x):
        x0 = x
        h1 = F.relu(self.fc1(x0))
        h2 = F.relu(self.fc2(h1))
        out = self.fc3(h2)
        return out, [x0, h1, h2], [h1, h2]

    def forward(self, x):
        h1 = F.relu(self.fc1(x))
        h2 = F.relu(self.fc2(h1))
        return self.fc3(h2)


def load_mnist_split(n_tr=2000, n_val=2000):
    ds_tr = datasets.MNIST("./data", train=True, download=True, transform=transforms.ToTensor())
    ds_va = datasets.MNIST("./data", train=False, download=True, transform=transforms.ToTensor())
    X_tr = ds_tr.data[:n_tr].float().view(n_tr, -1) / 255.0
    mu = X_tr.mean(0, keepdim=True)
    sd = X_tr.std(0, keepdim=True) + 1e-6
    X_tr = (X_tr - mu) / sd
    y_tr = ds_tr.targets[:n_tr].long().to(DEVICE)

    X_va = ds_va.data[:n_val].float().view(n_val, -1) / 255.0
    X_va = (X_va - mu) / sd
    y_va = ds_va.targets[:n_val].long().to(DEVICE)
    return X_tr.to(DEVICE), y_tr, X_va.to(DEVICE), y_va


def build_task_permutations(seed, n_tasks=30):
    rng = np.random.RandomState(2000 + seed)
    perms = []
    for t in range(n_tasks):
        if t == 0:
            perms.append(torch.arange(784, device=DEVICE, dtype=torch.long))
        else:
            perms.append(torch.tensor(rng.permutation(784), device=DEVICE, dtype=torch.long))
    return perms


@torch.no_grad()
def compute_svd_all(m, alpha=1.0, eps=1e-3):
    out = []
    for W in m.mats():
        U, S, Vh = torch.linalg.svd(W.detach().float(), full_matrices=False)
        s = (S + eps).pow(-alpha)
        s = s / s.mean().clamp_min(1e-12)
        out.append((U, s, Vh))
    return out


@torch.no_grad()
def apply_projected_str(m, svd_list):
    for W, (U, s, Vh) in zip(m.mats(), svd_list):
        if W.grad is None:
            continue
        G = W.grad.float()
        Gp = U.T @ G @ Vh.T
        W.grad.copy_((U @ (s.unsqueeze(1) * Gp) @ Vh).to(W.grad.dtype))


@torch.no_grad()
def apply_residual_str(m, svd_list, gamma=1.0):
    if gamma <= 0.0:
        return
    for W, (U, s, Vh) in zip(m.mats(), svd_list):
        if W.grad is None:
            continue
        G = W.grad.float()
        Gp = U.T @ G @ Vh.T
        G_new = G + gamma * (U @ ((s.unsqueeze(1) - 1.0) * Gp) @ Vh)
        W.grad.copy_(G_new.to(W.grad.dtype))


@torch.no_grad()
def apply_dead_neuron_grad_correction(weight, batch_in, batch_post_act, beta=0.25, grad_tol=1e-12, fallback_scale=1e-2):
    if weight.grad is None:
        return
    G = weight.grad.float()
    row_norms = G.norm(dim=1)
    dead_mask = (batch_post_act.max(dim=0).values <= 0.0) | (row_norms <= grad_tol)
    n_dead = int(dead_mask.sum().item())
    if n_dead == 0:
        return
    active_mask = ~dead_mask
    ref_scale = float(row_norms[active_mask].mean().clamp_min(fallback_scale).item()) if active_mask.any() else float(fallback_scale)
    x_bar = batch_in.detach().float().mean(dim=0)
    x_hat = x_bar / x_bar.norm().clamp_min(1e-12)
    dirs = x_hat.unsqueeze(0).repeat(n_dead, 1)
    if active_mask.any():
        W_act = weight.detach().float()[active_mask]
        Q, _ = torch.linalg.qr(W_act.T, mode="reduced")
        x_orth = x_hat - Q @ (Q.T @ x_hat)
        if x_orth.norm() > 0.1:
            dirs = (x_orth / x_orth.norm()).unsqueeze(0).repeat(n_dead, 1)
    dead_idx = dead_mask.nonzero(as_tuple=True)[0]
    G[dead_idx] = G[dead_idx] - beta * ref_scale * dirs
    weight.grad.copy_(G.to(weight.grad.dtype))


@torch.no_grad()
def apply_adamo(m, lr=1e-3, lam=0.01):
    for W in m.mats():
        Wf = W.float()
        r, c = Wf.shape
        gr = 4.0 * (Wf @ (Wf.T @ Wf - torch.eye(c, device=DEVICE))) if r >= c else 4.0 * ((Wf @ Wf.T - torch.eye(r, device=DEVICE)) @ Wf)
        W.sub_(lr * lam * gr.to(W.dtype))


@torch.no_grad()
def eval_split(m, X, y, compute_diag=False):
    logits, _, posts = m.forward_with_acts(X)
    loss = float(F.cross_entropy(logits, y).item())
    acc = float((logits.argmax(1) == y).float().mean().item())
    if not compute_diag:
        return loss, acc, None, None
    d1 = float((posts[0].max(0).values <= 0.0).float().mean().item())
    d2 = float((posts[1].max(0).values <= 0.0).float().mean().item())
    kappas = []
    for W in (m.fc1.weight, m.fc2.weight):
        s = torch.linalg.svdvals(W.float())
        kappas.append(float((s[0] / s[-1].clamp_min(1e-12)).item()))
    return loss, acc, 0.5 * (d1 + d2), float(np.mean(kappas))


def train_one_task(m, opt, X_t, y_tr, X_v, y_va, method_name, n_ep=35, bs=256):
    use_adamo = "AdamO" in method_name or "Hybrid" in method_name
    use_proj_f5 = method_name == "STR_f5"
    use_frozen_cos = "frozen_cos" in method_name
    use_dead_corr = "DeadGradCorr" in method_name

    svd0 = compute_svd_all(m) if use_frozen_cos else None
    best_val_acc = -1.0
    best_state = None
    best_diag = (0.0, 0.0)
    ep_logs = []

    for ep in range(n_ep):
        svd_cur = compute_svd_all(m) if (use_proj_f5 and ep < 5) else svd0
        gamma = 0.5 * (1.0 + math.cos(math.pi * ep / (n_ep - 1))) if use_frozen_cos else 0.0
        perm = torch.randperm(X_t.shape[0], device=DEVICE)

        for i in range(0, X_t.shape[0], bs):
            idx = perm[i : i + bs]
            xb, yb = X_t[idx], y_tr[idx]
            opt.zero_grad()
            logits, ins, posts = m.forward_with_acts(xb)
            loss = F.cross_entropy(logits, yb)
            loss.backward()

            if use_dead_corr:
                apply_dead_neuron_grad_correction(m.fc1.weight, ins[0], posts[0], beta=0.25)
                apply_dead_neuron_grad_correction(m.fc2.weight, ins[1], posts[1], beta=0.25)

            if use_proj_f5 and ep < 5:
                apply_projected_str(m, svd_cur)
            elif use_frozen_cos:
                apply_residual_str(m, svd0, gamma=gamma)

            opt.step()
            if use_adamo:
                apply_adamo(m, lr=1e-3, lam=0.01)

        tr_loss, tr_acc, _, _ = eval_split(m, X_t, y_tr, compute_diag=False)
        _, va_acc, va_dead, va_kap = eval_split(m, X_v, y_va, compute_diag=True)
        ep_logs.append((ep, tr_loss, tr_acc, va_acc, va_dead, va_kap))

        if va_acc > best_val_acc:
            best_val_acc = va_acc
            best_state = copy.deepcopy(m.state_dict())
            best_diag = (va_dead, va_kap)

    return best_val_acc, best_state, best_diag, ep_logs


def main():
    X_tr, y_tr, X_va, y_va = load_mnist_split(2000, 2000)
    seeds = (0, 1, 2)
    n_tasks = 30
    n_ep = 35
    bs = 256

    t_all = time.time()
    # 1. Independent Reference Baseline (Fresh Adam per task)
    ref_acc = {}  # (seed, task_idx) -> A_i^*
    ref_rows = []
    curve_rows = []
    t0 = time.time()
    for s in seeds:
        perms = build_task_permutations(s, n_tasks)
        for ti, p in enumerate(perms):
            torch.manual_seed(s * 1000 + ti)
            m = PlainMLP().to(DEVICE)
            opt = torch.optim.Adam(m.parameters(), lr=1e-3)
            best_va, _, (b_dead, b_kap), ep_logs = train_one_task(
                m, opt, X_tr[:, p], y_tr, X_va[:, p], y_va, "Reference_Fresh_Adam", n_ep=n_ep, bs=bs
            )
            ref_acc[(s, ti + 1)] = best_va
            ref_rows.append([s, ti + 1, f"{best_va:.6f}", f"{b_dead * 100:.2f}", f"{b_kap:.2f}"])
            for ep, tr_l, tr_a, va_a, va_d, va_k in ep_logs:
                curve_rows.append(["Reference_Fresh_Adam", s, ti + 1, ep, f"{tr_l:.6f}", f"{tr_a:.6f}", f"{va_a:.6f}", f"{va_d * 100:.2f}", f"{va_k:.2f}"])

    ref_vals = list(ref_acc.values())
    ref_line = f"  Reference_Fresh_Adam           | mean_A*={np.mean(ref_vals):.4f}±{np.std(ref_vals, ddof=1):.4f} | {time.time() - t0:5.1f}s"
    print("=== ROUND 10: REDESIGNED CONTINUAL LEARNING (Permuted MNIST, val_acc + best-ckpt transition) ===", flush=True)
    print(ref_line, flush=True)
    summary_lines = ["=== ROUND 10: REDESIGNED CONTINUAL LEARNING (Permuted MNIST, val_acc + best-ckpt transition) ===", ref_line]

    # 2. Continual Learning Modifications
    methods = [
        "Adam",
        "AdamO",
        "STR_f5",
        "STR_frozen_cos",
        "Hybrid_frozen_cos",
        "AdamO_DeadGradCorr",
    ]
    task_rows = []
    for meth in methods:
        tm = time.time()
        a_means, p_means, g_means, d_ends, k_ends = [], [], [], [], []
        for s in seeds:
            perms = build_task_permutations(s, n_tasks)
            torch.manual_seed(s)
            m = PlainMLP().to(DEVICE)
            opt = torch.optim.Adam(m.parameters(), lr=1e-3)
            a_list, p_list, g_list = [], [], []
            for ti, p in enumerate(perms):
                best_va, best_state, (b_dead, b_kap), ep_logs = train_one_task(
                    m, opt, X_tr[:, p], y_tr, X_va[:, p], y_va, meth, n_ep=n_ep, bs=bs
                )
                # Transition to next task using best checkpoint of current task
                m.load_state_dict(best_state)

                a_star = ref_acc[(s, ti + 1)]
                rel_p = best_va / max(a_star, 1e-12)
                abs_g = a_star - best_va
                a_list.append(best_va)
                p_list.append(rel_p)
                g_list.append(abs_g)
                task_rows.append([
                    meth, s, ti + 1,
                    f"{best_va:.6f}", f"{a_star:.6f}", f"{rel_p:.6f}", f"{abs_g:.6f}",
                    f"{b_dead * 100:.2f}", f"{b_kap:.2f}"
                ])
                for ep, tr_l, tr_a, va_a, va_d, va_k in ep_logs:
                    curve_rows.append([meth, s, ti + 1, ep, f"{tr_l:.6f}", f"{tr_a:.6f}", f"{va_a:.6f}", f"{va_d * 100:.2f}", f"{va_k:.2f}"])

            a_means.append(float(np.mean(a_list)))
            p_means.append(float(np.mean(p_list)))
            g_means.append(float(np.mean(g_list)))
            d_ends.append(b_dead)
            k_ends.append(b_kap)

        line = (
            f"  {meth:30s} | A={np.mean(a_means):.4f}±{np.std(a_means, ddof=1):.4f} | "
            f"P={np.mean(p_means):.4f} | G={np.mean(g_means):+.4f} | "
            f"dead={np.mean(d_ends):.3f} | kappa={np.mean(k_ends):6.1f} | {time.time() - tm:5.1f}s"
        )
        print(line, flush=True)
        summary_lines.append(line)

    footer = f"Total elapsed: {time.time() - t_all:.1f}s"
    print(footer, flush=True)
    summary_lines.append(footer)

    (OUT_DIR / "round10_summary.txt").write_text("\n".join(summary_lines) + "\n")
    with open(OUT_DIR / "round10_ref_baseline.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["seed", "task", "A_star", "dead_pct", "kappa"])
        w.writerows(ref_rows)
    with open(OUT_DIR / "round10_continual_metrics.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["method", "seed", "task", "A_i", "A_i_star", "P_i", "G_i", "dead_pct", "kappa"])
        w.writerows(task_rows)
    with open(OUT_DIR / "round10_learning_curves.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["method", "seed", "task", "epoch", "train_loss", "train_acc", "val_acc", "dead_pct", "kappa"])
        w.writerows(curve_rows)


if __name__ == "__main__":
    main()
