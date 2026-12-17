"""
Round 7: Relaxed All-Epoch Frozen-Basis STR (Continual 30-Task Random-Label MNIST)
Tests user's hypothesis:
- Freeze (U_0, s_k, V_0^T) ONCE at the transition to each new task (end of task t-1, 1 SVD/task = 30 SVDs total).
- Apply Residual STR on ALL 35 epochs with a smooth relaxation schedule gamma_e in [0, 1]:
    G_STR(gamma_e) = G + gamma_e * U_0 @ ((s_0 - 1)[:, None] * (U_0^T @ G @ V_0)) @ V_0^T
  (equivalently, effective singular multipliers s_k(e) = 1 + gamma_e * (s_{k,0} - 1)).

Protocol matches Part E (unified continual 30-task Random-Label MNIST, 3 seeds 0..2):
- Arch: Deep Plain ReLU MLP (784 -> 256 -> 256 -> 10)
- n=2000, 30 tasks x 35 epochs, batch_size=256, Adam lr=1e-3, alpha=1.0, eps=1e-3, all matrix layers.
Branches:
1. Adam (baseline)
2. STR_f5_epoch     (hard cutoff K=5, epoch-cached SVD)
3. STR_frozen_const (frozen U0,s0,V0^T, gamma_e = 1.0 all 35 ep)
4. STR_frozen_exp   (frozen U0,s0,V0^T, gamma_e = exp(-e / 5.0) all 35 ep -> 1.0 -> 0.001)
5. STR_frozen_cos   (frozen U0,s0,V0^T, gamma_e = 0.5*(1 + cos(pi*e/34)) all 35 ep -> 1.0 -> 0.0)
6. Hybrid_frozen_exp (STR_frozen_exp + continuous AdamO lam=0.01)
"""
import time, json, math
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import datasets

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

def set_seed(s):
    torch.manual_seed(s); torch.cuda.manual_seed_all(s); np.random.seed(s)

def load_mnist(n=2000):
    ds = datasets.MNIST("/tmp/mnist_data", train=True, download=True)
    X = ds.data[:n].float().view(n, -1) / 255.0
    return ((X - X.mean()) / (X.std() + 1e-8)).to(DEVICE)

class DeepMLP(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc1 = nn.Linear(784, 256); self.fc2 = nn.Linear(256, 256); self.fc3 = nn.Linear(256, 10)
    def forward(self, x): return self.fc3(F.relu(self.fc2(F.relu(self.fc1(x)))))
    def acts(self, x):
        h1 = F.relu(self.fc1(x)); h2 = F.relu(self.fc2(h1))
        return self.fc3(h2), h1, h2
    def mats(self):
        return (self.fc1.weight, self.fc2.weight, self.fc3.weight)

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
def apply_adamo(m, lr=1e-3, lam=0.01):
    for W in m.mats():
        Wf = W.float(); r, c = Wf.shape
        gr = 4.0 * (Wf @ (Wf.T @ Wf - torch.eye(c, device=DEVICE))) if r >= c else 4.0 * ((Wf @ Wf.T - torch.eye(r, device=DEVICE)) @ Wf)
        W.sub_(lr * lam * gr.to(W.dtype))

@torch.no_grad()
def eval_stats(m, X, y):
    logits, h1, h2 = m.acts(X)
    acc = float((logits.argmax(1) == y).float().mean().item())
    d1 = float((h1.max(0).values <= 0.0).float().mean().item())
    d2 = float((h2.max(0).values <= 0.0).float().mean().item())
    kappas = []
    for W in (m.fc1.weight, m.fc2.weight):
        s = torch.linalg.svdvals(W.float())
        kappas.append(float((s[0] / s[-1].clamp_min(1e-12)).item()))
    return acc, 0.5 * (d1 + d2), float(np.mean(kappas))

def gamma_schedule(mode, ep, n_ep=35):
    if mode == "none":
        return 0.0
    if mode == "f5":
        return 1.0 if ep < 5 else 0.0
    if mode == "const":
        return 1.0
    if mode == "exp5":
        return math.exp(-ep / 5.0)
    if mode == "cos":
        return 0.5 * (1.0 + math.cos(math.pi * ep / (n_ep - 1)))
    raise ValueError(mode)

def run_config(X, name, svd_mode, sched_mode, use_ao=False):
    t0 = time.time()
    n = X.shape[0]
    seed_runs = []
    for s in (0, 1, 2):
        set_seed(s)
        m = DeepMLP().to(DEVICE)
        opt = torch.optim.Adam(m.parameters(), lr=1e-3)
        rng = np.random.RandomState(1000 + s)
        labels = [torch.tensor(rng.randint(0, 10, n), dtype=torch.long, device=DEVICE) for _ in range(30)]
        accs = []
        for t in range(30):
            yt = labels[t]
            frozen_svd = compute_svd_all(m) if (svd_mode == "frozen" and sched_mode != "none") else None
            for ep in range(35):
                g_e = gamma_schedule(sched_mode, ep, 35)
                if g_e > 0.0:
                    cur_svd = frozen_svd if svd_mode == "frozen" else compute_svd_all(m)
                else:
                    cur_svd = None
                idx = torch.randperm(n, device=DEVICE)
                for st in range(0, n, 256):
                    b = idx[st:st+256]
                    opt.zero_grad(set_to_none=True)
                    F.cross_entropy(m(X[b]), yt[b]).backward()
                    if cur_svd is not None:
                        apply_residual_str(m, cur_svd, gamma=g_e)
                    opt.step()
                    if use_ao:
                        apply_adamo(m)
            acc, dead, kap = eval_stats(m, X, yt)
            accs.append(acc)
        seed_runs.append({
            "seed": s,
            "first5": float(np.mean(accs[:5])),
            "mean": float(np.mean(accs)),
            "last5": float(np.mean(accs[-5:])),
            "dead": dead,
            "kappa": kap,
            "accs": accs,
        })
    dt = time.time() - t0
    f5 = np.mean([r["first5"] for r in seed_runs])
    mn_m, mn_s = np.mean([r["mean"] for r in seed_runs]), np.std([r["mean"] for r in seed_runs], ddof=1)
    l5_m, l5_s = np.mean([r["last5"] for r in seed_runs]), np.std([r["last5"] for r in seed_runs], ddof=1)
    dd = np.mean([r["dead"] for r in seed_runs])
    kp = np.mean([r["kappa"] for r in seed_runs])
    line = f"  {name:18s} | first5={f5:.4f} | mean={mn_m:.4f}±{mn_s:.4f} | last5={l5_m:.4f}±{l5_s:.4f} | dead={dd:.3f} | kappa={kp:6.1f} | {dt:5.1f}s"
    print(line, flush=True)
    return line, seed_runs

def main():
    t0 = time.time()
    X = load_mnist(2000)
    print(f"=== ROUND 7: RELAXED ALL-EPOCH FROZEN-BASIS STR (3 seeds, 30 tasks x 35 ep, bs=256, {DEVICE}) ===", flush=True)
    configs = [
        ("Adam",              "none",   "none",  False),
        ("STR_f5_epoch",      "epoch",  "f5",    False),
        ("STR_frozen_const",  "frozen", "const", False),
        ("STR_frozen_exp5",   "frozen", "exp5",  False),
        ("STR_frozen_cos",    "frozen", "cos",   False),
        ("Hybrid_frozen_exp5","frozen", "exp5",  True),
    ]
    lines = ["=== ROUND 7: RELAXED ALL-EPOCH FROZEN-BASIS STR (3 seeds, 30 tasks x 35 ep, bs=256) ==="]
    all_res = {}
    for name, svd_m, sch_m, ao in configs:
        line, runs = run_config(X, name, svd_m, sch_m, ao)
        lines.append(line)
        all_res[name] = runs
    lines.append(f"Total elapsed: {time.time()-t0:.1f}s")
    open("/tmp/round7_summary.txt", "w").write("\n".join(lines) + "\n")
    open("/tmp/round7_per_seed.json", "w").write(json.dumps(all_res, indent=2))

if __name__ == "__main__":
    main()
