#!/usr/bin/env python3
"""Round 9: 5-Method Per-Task/Per-Epoch Benchmark + Dead-Neuron Gradient Correction.

Evaluates on 30-task Random-Label MNIST (784-256-256-10 plain ReLU, n=2000,
35 epochs/task, bs=256, lr=1e-3, 3 seeds):
  1) Adam
  2) AdamO_all (lam=0.01)
  3) STR_f5 (Projected STR, epoch-cached, K=5)
  4) STR_frozen_cos (Frozen Residual STR, cosine relaxation)
  5) Hybrid_frozen_cos (AdamO_all + STR_frozen_cos)
  6) Adam_DeadGradCorr (Adam + dead-neuron weight gradient correction)
  7) AdamO_DeadGradCorr (AdamO_all + dead-neuron weight gradient correction)
  8) Hybrid_frozen_cos_DeadGradCorr (AdamO_all + STR_frozen_cos + DeadGradCorr)

Outputs:
  - round9_summary.txt
  - round9_per_task.csv  (method, seed, task, acc_end, dead_pct, kappa)
  - round9_per_epoch.csv (method, seed, task, epoch, loss, acc, dead_pct)
"""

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


def load_mnist(n=2000):
    ds = datasets.MNIST("./data", train=True, download=True, transform=transforms.ToTensor())
    X = ds.data[:n].float().view(n, -1) / 255.0
    X = (X - X.mean(0, keepdim=True)) / (X.std(0, keepdim=True) + 1e-6)
    return X.to(DEVICE)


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
def eval_stats(m, X, y):
    logits, _, posts = m.forward_with_acts(X)
    loss = float(F.cross_entropy(logits, y).item())
    acc = float((logits.argmax(1) == y).float().mean().item())
    d1 = float((posts[0].max(0).values <= 0.0).float().mean().item())
    d2 = float((posts[1].max(0).values <= 0.0).float().mean().item())
    kappas = []
    for W in (m.fc1.weight, m.fc2.weight):
        s = torch.linalg.svdvals(W.float())
        kappas.append(float((s[0] / s[-1].clamp_min(1e-12)).item()))
    return loss, acc, 0.5 * (d1 + d2), float(np.mean(kappas))


def run_config(cfg_name, X, n_tasks=30, n_ep=35, bs=256, seeds=(0, 1, 2)):
    t0 = time.time()
    task_rows = []
    epoch_rows = []
    f5_list, mean_list, l5_list, dead_list, kap_list = [], [], [], [], []

    use_adamo = "AdamO" in cfg_name or "Hybrid" in cfg_name
    use_proj_f5 = cfg_name == "STR_f5"
    use_frozen_cos = "frozen_cos" in cfg_name
    use_dead_corr = "DeadGradCorr" in cfg_name

    for s in seeds:
        torch.manual_seed(s)
        m = PlainMLP().to(DEVICE)
        opt = torch.optim.Adam(m.parameters(), lr=1e-3)
        rng = np.random.RandomState(1000 + s)
        accs = []

        for t in range(n_tasks):
            y = torch.tensor(rng.randint(0, 10, size=X.shape[0]), device=DEVICE, dtype=torch.long)
            svd0 = compute_svd_all(m) if use_frozen_cos else None

            for ep in range(n_ep):
                svd_cur = compute_svd_all(m) if (use_proj_f5 and ep < 5) else svd0
                gamma = 0.5 * (1.0 + math.cos(math.pi * ep / (n_ep - 1))) if use_frozen_cos else 0.0
                perm = torch.randperm(X.shape[0], device=DEVICE)

                for i in range(0, X.shape[0], bs):
                    idx = perm[i : i + bs]
                    xb, yb = X[idx], y[idx]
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

                ep_loss, ep_acc, ep_dead, _ = eval_stats(m, X, y)
                epoch_rows.append([cfg_name, s, t + 1, ep, f"{ep_loss:.6f}", f"{ep_acc:.6f}", f"{ep_dead * 100:.2f}"])

            _, t_acc, t_dead, t_kap = eval_stats(m, X, y)
            accs.append(t_acc)
            task_rows.append([cfg_name, s, t + 1, f"{t_acc:.6f}", f"{t_dead * 100:.2f}", f"{t_kap:.2f}"])

        f5_list.append(float(np.mean(accs[:5])))
        mean_list.append(float(np.mean(accs)))
        l5_list.append(float(np.mean(accs[-5:])))
        dead_list.append(t_dead)
        kap_list.append(t_kap)

    elapsed = time.time() - t0
    line = (
        f"  {cfg_name:30s} | first5={np.mean(f5_list):.4f} | "
        f"mean={np.mean(mean_list):.4f}±{np.std(mean_list, ddof=1):.4f} | "
        f"last5={np.mean(l5_list):.4f}±{np.std(l5_list, ddof=1):.4f} | "
        f"dead={np.mean(dead_list):.3f} | kappa={np.mean(kap_list):6.1f} | {elapsed:5.1f}s"
    )
    print(line, flush=True)
    return line, task_rows, epoch_rows


def main():
    X = load_mnist(2000)
    configs = [
        "Adam",
        "AdamO_all",
        "STR_f5",
        "STR_frozen_cos",
        "Hybrid_frozen_cos",
        "Adam_DeadGradCorr",
        "AdamO_DeadGradCorr",
        "Hybrid_frozen_cos_DeadGradCorr",
    ]
    header = "=== ROUND 9: 5-METHOD PER-TASK/PER-EPOCH + DEAD-NEURON GRAD CORRECTION (3 seeds, 30 tasks x 35 ep, bs=256) ==="
    print(header, flush=True)
    lines = [header]
    all_tasks = []
    all_epochs = []

    t_all = time.time()
    for cfg in configs:
        line, t_rows, e_rows = run_config(cfg, X)
        lines.append(line)
        all_tasks.extend(t_rows)
        all_epochs.extend(e_rows)

    footer = f"Total elapsed: {time.time() - t_all:.1f}s"
    print(footer, flush=True)
    lines.append(footer)

    (OUT_DIR / "round9_summary.txt").write_text("\n".join(lines) + "\n")
    with open(OUT_DIR / "round9_per_task.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["method", "seed", "task", "acc_end", "dead_pct", "kappa"])
        w.writerows(all_tasks)
    with open(OUT_DIR / "round9_per_epoch.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["method", "seed", "task", "epoch", "loss", "acc", "dead_pct"])
        w.writerows(all_epochs)


if __name__ == "__main__":
    main()
