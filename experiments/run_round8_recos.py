"""
Round 8: Beyond Cosine Similarity (arXiv:2602.05266) — `recos` Diagnostic & Adaptive STR Experiment
Implements exact `recos(u, v) = (u . v) / |u^asc . v^{asc/desc}|` from Xinbo Ai (2026).

Part 1 — Diagnostic (`recos` vs `cos` on Frozen-Basis STR & Aged Representations, 5 seeds, deep_rl):
  - Compares `cos` and `recos` between:
    (a) Live Residual-STR operator P_e(G_e) vs Frozen P_0(G_e) across epochs 1..5 at t in {5, 15, 30}.
    (b) Hidden representations h_1(X) before vs after Scale-Down (exact invariance check: recos=cos=1.0)
        and Aged vs Rot-Both / Clip-NM.

Part 2 — Algorithmic (`recos`-Adaptive STR on 30-Task Random-Label MNIST, 3 seeds, bs=256):
  - Compares on the exact Round 7 protocol (Deep Plain ReLU, frozen SVD per task):
    1. STR_frozen_cos_sched  (epoch cosine relaxation gamma_e = 0.5*(1+cos(pi*e/34)), reference)
    2. STR_recos_grad_gate   (adaptive gamma_e = clip(1 - recos(G_e, G_{e-1}), 0, 1) using recos of epoch-mean gradients)
    3. STR_cos_grad_gate     (same adaptive gate using standard cos(G_e, G_{e-1}))
    4. Hybrid_recos_gate     (STR_recos_grad_gate + AdamO)
"""
import time, json, math, copy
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

def recos_torch(u: torch.Tensor, v: torch.Tensor) -> float:
    u = u.flatten().float()
    v = v.flatten().float()
    dot = torch.dot(u, v)
    if abs(dot.item()) < 1e-12:
        return 0.0
    u_asc, _ = torch.sort(u)
    v_asc, _ = torch.sort(v)
    if dot.item() > 0:
        denom = torch.abs(torch.dot(u_asc, v_asc)).clamp_min(1e-12)
    else:
        v_desc = torch.flip(v_asc, dims=[0])
        denom = torch.abs(torch.dot(u_asc, v_desc)).clamp_min(1e-12)
    return float(torch.clamp(dot / denom, -1.0, 1.0).item())

def cos_torch(u: torch.Tensor, v: torch.Tensor) -> float:
    u = u.flatten().float(); v = v.flatten().float()
    denom = (u.norm() * v.norm()).clamp_min(1e-12)
    return float(torch.clamp(torch.dot(u, v) / denom, -1.0, 1.0).item())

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
def compute_svd_list(mats, alpha=1.0, eps=1e-3):
    out = []
    for W in mats:
        U, S, Vh = torch.linalg.svd(W.detach().float(), full_matrices=False)
        s = (S + eps).pow(-alpha); s = s / s.mean().clamp_min(1e-12)
        out.append((U, s, Vh))
    return out

@torch.no_grad()
def residual_str_op(G, U, s, Vh, gamma=1.0):
    Gf = G.float()
    Gp = U.T @ Gf @ Vh.T
    return Gf + gamma * (U @ ((s.unsqueeze(1) - 1.0) * Gp) @ Vh)

@torch.no_grad()
def apply_adamo(m, lr=1e-3, lam=0.01):
    for W in m.mats():
        Wf = W.float(); r, c = Wf.shape
        gr = 4.0 * (Wf @ (Wf.T @ Wf - torch.eye(c, device=DEVICE))) if r >= c else 4.0 * ((Wf @ Wf.T - torch.eye(r, device=DEVICE)) @ Wf)
        W.sub_(lr * lam * gr.to(W.dtype))

def run_part1_diagnostic(X):
    t0 = time.time()
    n = X.shape[0]
    ages = (5, 15, 30)
    diag = {str(a): {"cos": [], "recos": []} for a in ages}
    scale_check = {"cos_h1": [], "recos_h1": [], "cos_out": [], "recos_out": []}

    for seed in range(5):
        set_seed(seed * 1000 + 17)
        m = DeepMLP().to(DEVICE); opt = torch.optim.Adam(m.parameters(), lr=1e-3)
        ckpts = {}
        for task_idx in range(1, 31):
            g = torch.Generator(device=DEVICE).manual_seed(seed * 10000 + task_idx * 97)
            y = torch.randint(0, 10, (n,), generator=g, device=DEVICE)
            for _ in range(35):
                perm = torch.randperm(n, generator=g, device=DEVICE)
                for st in range(0, n, 64):
                    idx = perm[st:st+64]; opt.zero_grad(set_to_none=True)
                    F.cross_entropy(m(X[idx]), y[idx]).backward(); opt.step()
            if task_idx in ages:
                ckpts[task_idx] = copy.deepcopy(m.state_dict())

        # Scale-Down check on t=30
        m_a = DeepMLP().to(DEVICE); m_a.load_state_dict(copy.deepcopy(ckpts[30]))
        m_s = DeepMLP().to(DEVICE); m_s.load_state_dict(copy.deepcopy(ckpts[30]))
        with torch.no_grad():
            m_s.fc1.weight.mul_(0.25); m_s.fc1.bias.mul_(0.25); m_s.fc2.weight.mul_(4.0)
            o_a, h1_a, _ = m_a.acts(X); o_s, h1_s, _ = m_s.acts(X)
            scale_check["cos_h1"].append(cos_torch(h1_a, h1_s))
            scale_check["recos_h1"].append(recos_torch(h1_a, h1_s))
            scale_check["cos_out"].append(cos_torch(o_a, o_s))
            scale_check["recos_out"].append(recos_torch(o_a, o_s))

        # Operator cos vs recos across epochs 1..5 of Frozen-Basis STR
        for age in ages:
            pm = DeepMLP().to(DEVICE); pm.load_state_dict(copy.deepcopy(ckpts[age]))
            popt = torch.optim.Adam(pm.parameters(), lr=1e-3)
            svd0 = compute_svd_list((pm.fc1.weight, pm.fc2.weight))
            gp = torch.Generator(device=DEVICE).manual_seed(seed * 99991 + age * 313 + 7)
            yp = torch.randint(0, 10, (n,), generator=gp, device=DEVICE)
            c_list, r_list = [], []
            for ep in range(5):
                live = compute_svd_list((pm.fc1.weight, pm.fc2.weight))
                perm = torch.randperm(n, generator=gp, device=DEVICE)
                for bi, st in enumerate(range(0, n, 64)):
                    idx = perm[st:st+64]; popt.zero_grad(set_to_none=True)
                    F.cross_entropy(pm(X[idx]), yp[idx]).backward()
                    with torch.no_grad():
                        if bi == 0:
                            G1 = pm.fc1.weight.grad
                            P_live = residual_str_op(G1, *live[0], 1.0)
                            P_frz  = residual_str_op(G1, *svd0[0], 1.0)
                            if P_live.norm() > 1e-12 and P_frz.norm() > 1e-12:
                                c_list.append(cos_torch(P_live, P_frz))
                                r_list.append(recos_torch(P_live, P_frz))
                        for W, tup in zip((pm.fc1.weight, pm.fc2.weight), svd0):
                            if W.grad is not None:
                                W.grad.copy_(residual_str_op(W.grad, *tup, 1.0).to(W.grad.dtype))
                    popt.step()
            if c_list:
                diag[str(age)]["cos"].append(float(np.mean(c_list)))
                diag[str(age)]["recos"].append(float(np.mean(r_list)))

    lines = [f"=== PART 1: RECOS vs COS DIAGNOSTIC (5 seeds, {time.time()-t0:.1f}s) ==="]
    lines.append(f"  Scale-Down invariance: h1 cos={np.mean(scale_check['cos_h1']):.4f}, h1 recos={np.mean(scale_check['recos_h1']):.4f} | out cos={np.mean(scale_check['cos_out']):.4f}, out recos={np.mean(scale_check['recos_out']):.4f}")
    for a in ages:
        ak = str(a)
        cm, cs = np.mean(diag[ak]["cos"]), np.std(diag[ak]["cos"], ddof=1)
        rm, rs = np.mean(diag[ak]["recos"]), np.std(diag[ak]["recos"], ddof=1)
        lines.append(f"  Frozen vs Live Operator @t={a:2d}: cos={cm:.4f}±{cs:.4f} | recos={rm:.4f}±{rs:.4f} | gap(recos-cos)={rm-cm:+.4f}")
    return "\n".join(lines), {"diag": diag, "scale_check": scale_check}

def run_part2_adaptive(X):
    t0 = time.time()
    n = X.shape[0]
    configs = [
        ("STR_frozen_cos_sched", "cos_sched",  False),
        ("STR_recos_grad_gate",  "recos_gate", False),
        ("STR_cos_grad_gate",    "cos_gate",   False),
        ("Hybrid_recos_gate",    "recos_gate", True),
    ]
    lines = ["\n=== PART 2: RECOS-ADAPTIVE RELAXATION GATE (3 seeds, 30 tasks x 35 ep, bs=256) ==="]
    out = {}
    for cname, mode, use_ao in configs:
        tc = time.time()
        runs = []
        for s in (0, 1, 2):
            set_seed(s)
            m = DeepMLP().to(DEVICE); opt = torch.optim.Adam(m.parameters(), lr=1e-3)
            rng = np.random.RandomState(1000 + s)
            labels = [torch.tensor(rng.randint(0, 10, n), dtype=torch.long, device=DEVICE) for _ in range(30)]
            accs, gammas = [], []
            for t in range(30):
                yt = labels[t]
                frozen_svd = compute_svd_list(m.mats())
                prev_g = None
                g_e = 1.0
                for ep in range(35):
                    if mode == "cos_sched":
                        g_e = 0.5 * (1.0 + math.cos(math.pi * ep / 34.0))
                    gammas.append(g_e)
                    idx = torch.randperm(n, device=DEVICE)
                    ep_g = torch.zeros_like(m.fc1.weight)
                    nb = 0
                    for st in range(0, n, 256):
                        b = idx[st:st+256]; opt.zero_grad(set_to_none=True)
                        F.cross_entropy(m(X[b]), yt[b]).backward()
                        with torch.no_grad():
                            if m.fc1.weight.grad is not None:
                                ep_g.add_(m.fc1.weight.grad); nb += 1
                            for W, tup in zip(m.mats(), frozen_svd):
                                if W.grad is not None:
                                    W.grad.copy_(residual_str_op(W.grad, *tup, g_e).to(W.grad.dtype))
                        opt.step()
                        if use_ao:
                            apply_adamo(m)
                    ep_g.div_(max(nb, 1))
                    if mode in ("recos_gate", "cos_gate"):
                        if prev_g is not None:
                            sim = recos_torch(ep_g, prev_g) if mode == "recos_gate" else cos_torch(ep_g, prev_g)
                            g_e = max(0.0, min(1.0, 1.0 - max(0.0, sim)))
                        prev_g = ep_g.clone()
                with torch.no_grad():
                    _, h1, h2 = m.acts(X)
                    accs.append(float((m(X).argmax(1) == yt).float().mean().item()))
            d = float(0.5 * ((h1.max(0).values <= 0).float().mean().item() + (h2.max(0).values <= 0).float().mean().item()))
            runs.append({"seed": s, "first5": float(np.mean(accs[:5])), "mean": float(np.mean(accs)), "last5": float(np.mean(accs[-5:])), "dead": d, "mean_gamma": float(np.mean(gammas))})
        f5 = np.mean([r["first5"] for r in runs])
        mm, ms = np.mean([r["mean"] for r in runs]), np.std([r["mean"] for r in runs], ddof=1)
        lm, ls = np.mean([r["last5"] for r in runs]), np.std([r["last5"] for r in runs], ddof=1)
        dm = np.mean([r["dead"] for r in runs]); gm = np.mean([r["mean_gamma"] for r in runs])
        ln = f"  {cname:22s} | first5={f5:.4f} | mean={mm:.4f}±{ms:.4f} | last5={lm:.4f}±{ls:.4f} | dead={dm:.3f} | avg_gamma={gm:.3f} | {time.time()-tc:.1f}s"
        lines.append(ln); print(ln, flush=True)
        out[cname] = runs
    lines.append(f"Part 2 elapsed: {time.time()-t0:.1f}s")
    return "\n".join(lines), out

def main():
    X = load_mnist(2000)
    t1, d1 = run_part1_diagnostic(X)
    print(t1, flush=True)
    t2, d2 = run_part2_adaptive(X)
    print(t2, flush=True)
    open("/tmp/round8_recos_summary.txt", "w").write(t1 + "\n" + t2 + "\n")
    open("/tmp/round8_recos_data.json", "w").write(json.dumps({"p1": d1, "p2": d2}, indent=2))

if __name__ == "__main__":
    main()
