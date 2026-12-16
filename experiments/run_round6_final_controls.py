"""
Round 6: Final 3 Surgical Controls (Closing ALL Astra 6.3 & Mentor Pavlenko Blockers)
1. Control A (Head-Reset Ablation + 2x2 Accuracy & log-CE curves, 5 paired seeds):
   - shallow_rl (784-256-10 LN->ReLU) & deep_rl (784-256-256-10 plain ReLU)
   - Retained aged head vs. identical freshly reset head for Aged, Clip-NM, Rot-Both, White (+ Fresh ref)
   - Logs epoch 0..35 training accuracy & full CE loss, initial logit RMS, online & final acc + 95% t-CI.
2. Control B (5-Branch Dead-ReLU Revival Mechanism Isolation, 5 paired seeds, t in {5, 30}):
   - Adam | Proj-Only (G V V^T) | Residual-STR (Eq.1) | Projected-STR (R5) | Projected-STR-MaskDead (knockout!)
   - Logs online/final acc, rev@5, rev@35, paired 95% t-CI.
3. Control C (Frozen-Basis STR — Teammate #3, 5 paired seeds, t in {5, 15, 30}):
   - Residual STR_epoch vs STR_frozen & Hybrid_epoch vs Hybrid_frozen (1 SVD at t-1 vs 5 per-epoch SVDs)
   - Logs online/final acc, rev@1, rev@5, wall-clock, operator drift d_e & cosine similarity.
"""
import os, time, json, math, copy
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import datasets

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
T_DF4 = 2.7764451051977987

def set_seed(s):
    torch.manual_seed(s); torch.cuda.manual_seed_all(s); np.random.seed(s)

def load_mnist(n=2000):
    ds = datasets.MNIST("/tmp/mnist_data", train=True, download=True)
    X = ds.data[:n].float().view(n, -1) / 255.0
    return ((X - X.mean()) / (X.std() + 1e-8)).to(DEVICE)

class ShallowLN(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc1 = nn.Linear(784, 256); self.ln1 = nn.LayerNorm(256); self.fc2 = nn.Linear(256, 10)
    def forward(self, x): return self.fc2(F.relu(self.ln1(self.fc1(x))))

class DeepMLP(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc1 = nn.Linear(784, 256); self.fc2 = nn.Linear(256, 256); self.fc3 = nn.Linear(256, 10)
    def forward(self, x): return self.fc3(F.relu(self.fc2(F.relu(self.fc1(x)))))
    def acts(self, x):
        h1 = F.relu(self.fc1(x)); h2 = F.relu(self.fc2(h1))
        return self.fc3(h2), h1, h2

def haar(n, g):
    Q, R = torch.linalg.qr(torch.randn(n, n, generator=g, device=DEVICE))
    return Q * torch.sign(torch.diag(R)).unsqueeze(0)

def rot_both(W, g):
    U, S, Vh = torch.linalg.svd(W.float(), full_matrices=False)
    return (haar(W.shape[0], g) @ U @ torch.diag(S) @ Vh @ haar(W.shape[1], g).T).to(W.dtype)

def clip_nm(W, c=2.0):
    U, S, Vh = torch.linalg.svd(W.float(), full_matrices=False)
    rms = torch.sqrt(torch.mean(S**2))
    Sc = S.clamp(rms / c, rms * c)
    Sc = Sc * (S.norm() / Sc.norm().clamp_min(1e-12))
    return (U @ torch.diag(Sc) @ Vh).to(W.dtype)

def whiten_nm(W):
    U, S, Vh = torch.linalg.svd(W.float(), full_matrices=False)
    Sw = torch.full_like(S, S.norm().item() / math.sqrt(S.numel()))
    return (U @ torch.diag(Sw) @ Vh).to(W.dtype)

def pstats(vals):
    a = np.array(vals, dtype=float)
    m = float(a.mean()); sd = float(a.std(ddof=1)) if len(a) > 1 else 0.0
    return m, sd, float(T_DF4 * sd / math.sqrt(len(a)))

@torch.no_grad()
def dead_masks(m, X):
    _, h1, h2 = m.acts(X)
    return (h1.max(0).values <= 0.0), (h2.max(0).values <= 0.0)

@torch.no_grad()
def svd_cache_hidden(m):
    out = []
    for W in (m.fc1.weight, m.fc2.weight):
        U, S, Vh = torch.linalg.svd(W.float(), full_matrices=False)
        s = (S + 1e-3).pow(-1.0); s = s / s.mean().clamp_min(1e-12)
        out.append((U, s, Vh))
    return out

@torch.no_grad()
def transform_grad(G, U, s, Vh, mode):
    Gf = G.float()
    if mode == "proj_only":
        return (Gf @ Vh.T @ Vh).to(G.dtype)
    Gp = U.T @ Gf @ Vh.T
    if mode == "residual":
        return (Gf + U @ ((s.unsqueeze(1) - 1.0) * Gp) @ Vh).to(G.dtype)
    if mode in ("projected", "projected_maskdead"):
        return (U @ (s.unsqueeze(1) * Gp) @ Vh).to(G.dtype)
    return G

@torch.no_grad()
def adamo_step(m, lr=1e-3, lam=0.01):
    for W in (m.fc1.weight, m.fc2.weight):
        Wf = W.float(); r, c = Wf.shape
        gr = 4.0 * (Wf @ (Wf.T @ Wf - torch.eye(c, device=DEVICE))) if r >= c else 4.0 * ((Wf @ Wf.T - torch.eye(r, device=DEVICE)) @ Wf)
        W.sub_(lr * lam * gr.to(W.dtype))

def run_control_A(X):
    t0 = time.time()
    n = X.shape[0]
    curves = {"shallow": {}, "deep": {}}
    metrics = {"shallow": {}, "deep": {}}
    branches = ["Fresh", "Aged", "Aged+HR", "Clip-NM", "Clip-NM+HR", "Rot-Both", "Rot-Both+HR", "White", "White+HR"]
    for arch in ("shallow", "deep"):
        for b in branches:
            curves[arch][b] = {"acc": [], "loss": []}
            metrics[arch][b] = {"online": [], "final": [], "logit_rms0": []}

    for seed in range(5):
        for arch, cls, head_k in [("shallow", ShallowLN, "fc2"), ("deep", DeepMLP, "fc3")]:
            set_seed(seed * 100 + 7)
            m = cls().to(DEVICE); opt = torch.optim.Adam(m.parameters(), lr=1e-3)
            g = torch.Generator(device=DEVICE).manual_seed(seed * 1000 + 1)
            for _ in range(30):
                y = torch.randint(0, 10, (n,), generator=g, device=DEVICE)
                for _ in range(35):
                    p = torch.randperm(n, generator=g, device=DEVICE)
                    for st in range(0, n, 256):
                        b = p[st:st+256]; opt.zero_grad(set_to_none=True)
                        F.cross_entropy(m(X[b]), y[b]).backward(); opt.step()
            aged = copy.deepcopy(m.state_dict())
            set_seed(seed * 555 + 99)
            fresh_m = cls().to(DEVICE)
            fresh_st = copy.deepcopy(fresh_m.state_dict())
            y_p = torch.randint(0, 10, (n,), generator=g, device=DEVICE)
            perms = [torch.randperm(n, generator=g, device=DEVICE) for _ in range(35)]

            def make_st(base_mode, reset_head):
                if base_mode == "Fresh":
                    return copy.deepcopy(fresh_st)
                st = copy.deepcopy(aged)
                g_i = torch.Generator(device=DEVICE).manual_seed(seed * 777 + 13)
                if base_mode == "Clip-NM":
                    st["fc1.weight"] = clip_nm(st["fc1.weight"])
                    if arch == "deep": st["fc2.weight"] = clip_nm(st["fc2.weight"])
                elif base_mode == "Rot-Both":
                    st["fc1.weight"] = rot_both(st["fc1.weight"], g_i)
                    if arch == "deep": st["fc2.weight"] = rot_both(st["fc2.weight"], g_i)
                elif base_mode == "White":
                    st["fc1.weight"] = whiten_nm(st["fc1.weight"])
                    if arch == "deep": st["fc2.weight"] = whiten_nm(st["fc2.weight"])
                if reset_head:
                    st[f"{head_k}.weight"] = fresh_st[f"{head_k}.weight"].clone()
                    st[f"{head_k}.bias"] = fresh_st[f"{head_k}.bias"].clone()
                return st

            for bname in branches:
                rh = bname.endswith("+HR")
                base = bname.replace("+HR", "")
                st = make_st(base, rh)
                pm = cls().to(DEVICE); pm.load_state_dict(st)
                popt = torch.optim.Adam(pm.parameters(), lr=1e-3)
                with torch.no_grad():
                    lg0 = pm(X)
                    rms0 = float(torch.sqrt((lg0**2).mean()).item())
                    acc_c = [round(float((lg0.argmax(1) == y_p).float().mean().item() * 100.0), 3)]
                    loss_c = [round(float(F.cross_entropy(lg0, y_p).item()), 4)]
                oc, ot = 0, 0
                for perm in perms:
                    for s0 in range(0, n, 256):
                        idx = perm[s0:s0+256]; xb, yb = X[idx], y_p[idx]
                        popt.zero_grad(set_to_none=True)
                        lg = pm(xb)
                        with torch.no_grad():
                            oc += int((lg.argmax(1) == yb).sum().item()); ot += int(yb.numel())
                        F.cross_entropy(lg, yb).backward(); popt.step()
                    with torch.no_grad():
                        lge = pm(X)
                        acc_c.append(round(float((lge.argmax(1) == y_p).float().mean().item() * 100.0), 3))
                        loss_c.append(round(float(F.cross_entropy(lge, y_p).item()), 4))
                curves[arch][bname]["acc"].append(acc_c)
                curves[arch][bname]["loss"].append(loss_c)
                metrics[arch][bname]["online"].append(100.0 * oc / ot)
                metrics[arch][bname]["final"].append(acc_c[-1])
                metrics[arch][bname]["logit_rms0"].append(rms0)
    lines = [f"=== CONTROL A: HEAD-RESET ABLATION & 2x2 CURVES (5 seeds, 95% t-CI, {time.time()-t0:.1f}s) ==="]
    for arch in ("shallow", "deep"):
        lines.append(f"\n--- {arch}_rl ---")
        for b in branches:
            om, _, oci = pstats(metrics[arch][b]["online"])
            fm, _, fci = pstats(metrics[arch][b]["final"])
            rm = float(np.mean(metrics[arch][b]["logit_rms0"]))
            a0 = float(np.mean([c[0] for c in curves[arch][b]["acc"]]))
            l0 = float(np.mean([c[0] for c in curves[arch][b]["loss"]]))
            lines.append(f"  {b:12s} | ep0_acc={a0:5.2f}% | ep0_CE={l0:6.3f} | logit_RMS={rm:5.2f} | online={om:5.2f}±{oci:4.2f}% | final={fm:5.2f}±{fci:4.2f}%")
    return "\n".join(lines), {"curves": curves, "metrics": metrics}

def run_controls_B_and_C(X):
    t0 = time.time()
    n = X.shape[0]
    ages_all = (5, 15, 30)
    b_modes = ["Adam", "Proj-Only", "Residual-STR", "Projected-STR", "Proj-STR-MaskDead"]
    c_modes = ["STR_epoch", "STR_frozen", "Hybrid_epoch", "Hybrid_frozen"]
    res_B = {str(a): {m: [] for m in b_modes} for a in (5, 30)}
    res_C = {str(a): {m: [] for m in c_modes} for a in ages_all}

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
            if task_idx in ages_all:
                ckpts[task_idx] = copy.deepcopy(m.state_dict())

        for age in ages_all:
            gp = torch.Generator(device=DEVICE).manual_seed(seed * 99991 + age * 313 + 7)
            y_p = torch.randint(0, 10, (n,), generator=gp, device=DEVICE)
            perms = [torch.randperm(n, generator=gp, device=DEVICE) for _ in range(35)]

            def run_probe(mode, use_ao=False, frozen=False):
                tp = time.time()
                pm = DeepMLP().to(DEVICE); pm.load_state_dict(copy.deepcopy(ckpts[age]))
                popt = torch.optim.Adam(pm.parameters(), lr=1e-3)
                d1_0, d2_0 = dead_masks(pm, X)
                n1, n2 = int(d1_0.sum().item()), int(d2_0.sum().item())
                svd0 = svd_cache_hidden(pm) if mode != "adam" else None
                oc, ot = 0, 0
                rev1_e1 = rev1_e5 = rev1_e35 = float("nan")
                drifts, coses = [], []
                for ep in range(35):
                    cur_svd = None
                    if mode != "adam" and ep < 5:
                        cur_svd = svd0 if frozen else svd_cache_hidden(pm)
                    live_svd = svd_cache_hidden(pm) if (frozen and ep < 5) else None
                    perm = perms[ep]
                    for b_i, s0 in enumerate(range(0, n, 64)):
                        idx = perm[s0:s0+64]; xb, yb = X[idx], y_p[idx]
                        popt.zero_grad(set_to_none=True)
                        lg = pm(xb)
                        with torch.no_grad():
                            oc += int((lg.argmax(1) == yb).sum().item()); ot += int(yb.numel())
                        F.cross_entropy(lg, yb).backward()
                        if cur_svd is not None:
                            with torch.no_grad():
                                if frozen and b_i == 0 and live_svd is not None:
                                    # measure operator drift on fc1
                                    G1 = pm.fc1.weight.grad
                                    P_live = transform_grad(G1, *live_svd[0], "residual").float()
                                    P_frz  = transform_grad(G1, *svd0[0], "residual").float()
                                    drifts.append(float((P_live - P_frz).norm() / (P_live.norm() + 1e-8)))
                                    coses.append(float(F.cosine_similarity(P_live.flatten(), P_frz.flatten(), dim=0)))
                                for li, (W, tup) in enumerate(zip((pm.fc1.weight, pm.fc2.weight), cur_svd)):
                                    if W.grad is None: continue
                                    tG = transform_grad(W.grad, *tup, mode)
                                    if mode == "projected_maskdead" and li == 0:
                                        tG[d1_0] = 0.0
                                    W.grad.copy_(tG)
                        popt.step()
                        if use_ao: adamo_step(pm)
                    if (ep + 1) in (1, 5, 35):
                        d1, _ = dead_masks(pm, X)
                        rv = float((d1_0 & (~d1)).sum().item() / n1) if n1 > 0 else float("nan")
                        if ep + 1 == 1: rev1_e1 = rv
                        elif ep + 1 == 5: rev1_e5 = rv
                        else: rev1_e35 = rv
                with torch.no_grad():
                    f_acc = float((pm(X).argmax(1) == y_p).float().mean().item() * 100.0)
                return {
                    "online": 100.0 * oc / ot, "final": f_acc,
                    "rev1_e1": rev1_e1, "rev1_e5": rev1_e5, "rev1_e35": rev1_e35,
                    "wall_s": time.time() - tp, "drift_mean": float(np.mean(drifts)) if drifts else 0.0,
                    "cos_mean": float(np.mean(coses)) if coses else 1.0,
                }

            if age in (5, 30):
                res_B[str(age)]["Adam"].append(run_probe("adam"))
                res_B[str(age)]["Proj-Only"].append(run_probe("proj_only"))
                res_B[str(age)]["Residual-STR"].append(run_probe("residual"))
                res_B[str(age)]["Projected-STR"].append(run_probe("projected"))
                res_B[str(age)]["Proj-STR-MaskDead"].append(run_probe("projected_maskdead"))

            res_C[str(age)]["STR_epoch"].append(run_probe("residual", use_ao=False, frozen=False))
            res_C[str(age)]["STR_frozen"].append(run_probe("residual", use_ao=False, frozen=True))
            res_C[str(age)]["Hybrid_epoch"].append(run_probe("residual", use_ao=True, frozen=False))
            res_C[str(age)]["Hybrid_frozen"].append(run_probe("residual", use_ao=True, frozen=True))
        print(f"[Controls B+C seed {seed}] done", flush=True)

    lines = [f"\n=== CONTROL B: 5-BRANCH REVIVAL MECHANISM ISOLATION (5 paired seeds, 95% t-CI) ==="]
    for age in (5, 30):
        ak = str(age)
        lines.append(f"\n--- Age t = {age} ---")
        for mname in b_modes:
            om, _, oci = pstats([r["online"] for r in res_B[ak][mname]])
            fm, _, fci = pstats([r["final"] for r in res_B[ak][mname]])
            r5 = float(np.nanmean([r["rev1_e5"] for r in res_B[ak][mname]]))
            r35 = float(np.nanmean([r["rev1_e35"] for r in res_B[ak][mname]]))
            lines.append(f"  {mname:18s} | online={om:5.2f}±{oci:4.2f}% | final={fm:5.2f}±{fci:4.2f}% | revL1@5={r5:.2f} | revL1@35={r35:.2f}")

    lines.append(f"\n=== CONTROL C: FROZEN-BASIS STR vs EPOCH-CACHED RESIDUAL STR (5 paired seeds, 95% t-CI) ===")
    for age in ages_all:
        ak = str(age)
        lines.append(f"\n--- Age t = {age} ---")
        for mname in c_modes:
            om, _, oci = pstats([r["online"] for r in res_C[ak][mname]])
            fm, _, fci = pstats([r["final"] for r in res_C[ak][mname]])
            r1 = float(np.nanmean([r["rev1_e1"] for r in res_C[ak][mname]]))
            r5 = float(np.nanmean([r["rev1_e5"] for r in res_C[ak][mname]]))
            ws = float(np.mean([r["wall_s"] for r in res_C[ak][mname]]))
            dr = float(np.mean([r["drift_mean"] for r in res_C[ak][mname]]))
            cs = float(np.mean([r["cos_mean"] for r in res_C[ak][mname]]))
            lines.append(f"  {mname:14s} | online={om:5.2f}±{oci:4.2f}% | final={fm:5.2f}±{fci:4.2f}% | revL1@1/5={r1:.2f}/{r5:.2f} | wall={ws:.2f}s | drift={dr:.3f} | cos={cs:.3f}")
        d_str = [res_C[ak]["STR_frozen"][i]["online"] - res_C[ak]["STR_epoch"][i]["online"] for i in range(5)]
        d_hyb = [res_C[ak]["Hybrid_frozen"][i]["online"] - res_C[ak]["Hybrid_epoch"][i]["online"] for i in range(5)]
        m1, _, c1 = pstats(d_str); m2, _, c2 = pstats(d_hyb)
        lines.append(f"  Paired Frozen - Epoch (online, pp): STR={m1:+5.2f}±{c1:4.2f} | Hybrid={m2:+5.2f}±{c2:4.2f}")
    lines.append(f"\nTotal Controls B+C elapsed: {time.time()-t0:.1f}s")
    return "\n".join(lines), {"B": res_B, "C": res_C}

def main():
    t_all = time.time()
    X = load_mnist(2000)
    txtA, dataA = run_control_A(X)
    print(txtA, flush=True)
    txtBC, dataBC = run_controls_B_and_C(X)
    print(txtBC, flush=True)
    full_txt = txtA + "\n" + txtBC + f"\n\n=== GRAND TOTAL ELAPSED: {time.time()-t_all:.1f}s on {DEVICE} ===\n"
    open("/tmp/round6_controls_summary.txt", "w").write(full_txt)
    open("/tmp/round6_controls_data.json", "w").write(json.dumps({"A": dataA, "BC": dataBC}))

if __name__ == "__main__":
    main()
