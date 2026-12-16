"""
Round 5: Matched Intervention Timing Experiment (Bridging Continual STR+AdamO and Probe Collapse)
Protocol (designed with Codex Astra 6.3):
- Architecture: deep_rl (784 -> 256 -> 256 -> 10, plain ReLU, no LayerNorm)
- Task: Random-Label MNIST (2,000 training examples, 35 epochs/task, batch_size=64, Adam lr=1e-3)
- Paired 5 seeds (0..4):
  1. Age ONE Adam trajectory per seed for 30 tasks, saving checkpoints at ages t in {0, 5, 15, 30}.
  2. From each checkpoint t, run 4 matched probe branches on IDENTICAL probe labels, minibatch order,
     and freshly reset Adam state:
     - Adam:   no STR, no AdamO
     - STR:    epoch-cached STR (alpha=1.0, eps=1e-3, first K=5 epochs), hidden layers only
     - AdamO:  continuous decoupled AdamO (lambda=0.01), hidden layers only
     - Hybrid: epoch-cached STR (alpha=1.0, K=5) + continuous AdamO (lambda=0.01), hidden layers only
- Logs at epochs {0 (checkpoint), 1, 5, 35}:
  - online accuracy (sample-weighted across all probe steps)
  - final memorization accuracy (on probe train set at epoch 35)
  - per-layer dead-unit fraction (ReLU post-activation == 0 on all 2,000 examples)
  - fraction of initially dead units at epoch 0 that become active (revived) at epochs 1, 5, 35
  - per-layer gradient Frobenius norm ||grad W_l||_F
  - per-layer condition number kappa(W_l) = sigma_1 / sigma_r
- Computes paired seed-level contrasts + 95% t-CI (df=4, t=2.7764):
  - Delta_STR(t)     = A_STR(t)    - A_Adam(t)
  - Delta_STR|AO(t)  = A_Hybrid(t) - A_AdamO(t)
  - I(t)             = Delta_STR|AO(t) - Delta_STR(t)
- Saves BOTH per-seed JSON (`round5_timing_per_seed.json`) and formatted summary (`round5_timing_summary.txt`).
"""
import os, sys, time, json, math, copy
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import datasets, transforms

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
T_CRIT_DF4 = 2.7764451051977987

def set_seed(seed: int):
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)

def load_mnist_subset(n_train=2000):
    ds = datasets.MNIST("/tmp/mnist_data", train=True, download=True)
    X = ds.data[:n_train].float().view(n_train, -1) / 255.0
    X = (X - X.mean()) / (X.std() + 1e-8)
    return X.to(DEVICE)

class DeepReLUMLP(nn.Module):
    def __init__(self, in_dim=784, hidden=256, out_dim=10):
        super().__init__()
        self.fc1 = nn.Linear(in_dim, hidden)
        self.fc2 = nn.Linear(hidden, hidden)
        self.fc3 = nn.Linear(hidden, out_dim)

    def forward(self, x):
        h1 = F.relu(self.fc1(x))
        h2 = F.relu(self.fc2(h1))
        return self.fc3(h2)

    def forward_with_acts(self, x):
        h1 = F.relu(self.fc1(x))
        h2 = F.relu(self.fc2(h1))
        return self.fc3(h2), h1, h2

def hidden_weights(model):
    return [model.fc1.weight, model.fc2.weight]

@torch.no_grad()
def compute_dead_masks(model, X):
    _, h1, h2 = model.forward_with_acts(X)
    dead1 = (h1.max(dim=0).values <= 0.0)
    dead2 = (h2.max(dim=0).values <= 0.0)
    return dead1, dead2

@torch.no_grad()
def compute_kappas(model):
    kappas = []
    for W in hidden_weights(model):
        s = torch.linalg.svdvals(W.float())
        kappas.append(float((s[0] / s[-1].clamp_min(1e-12)).item()))
    return kappas

@torch.no_grad()
def eval_acc(model, X, y):
    logits = model(X)
    return float((logits.argmax(dim=1) == y).float().mean().item())

def compute_grad_norms(model, X, y):
    model.zero_grad(set_to_none=True)
    loss = F.cross_entropy(model(X), y)
    loss.backward()
    norms = [float(W.grad.norm().item()) if W.grad is not None else 0.0 for W in hidden_weights(model)]
    model.zero_grad(set_to_none=True)
    return norms

@torch.no_grad()
def cache_svd(model):
    cached = []
    for W in hidden_weights(model):
        U, S, Vh = torch.linalg.svd(W.float(), full_matrices=False)
        cached.append((U, S, Vh))
    return cached

@torch.no_grad()
def apply_str_to_grads(model, cached_svd, alpha=1.0, eps=1e-3):
    for W, (U, S, Vh) in zip(hidden_weights(model), cached_svd):
        if W.grad is None:
            continue
        G = W.grad.float()
        w = (S + eps).pow(-alpha)
        w = w / w.mean().clamp_min(1e-12)
        G_proj = U.T @ G @ Vh.T
        G_scaled = (w.unsqueeze(1) * G_proj)
        W.grad.copy_((U @ G_scaled @ Vh).to(W.grad.dtype))

@torch.no_grad()
def apply_adamo_decay(model, lr=1e-3, lam=0.01):
    for W in hidden_weights(model):
        Wf = W.float()
        m, n = Wf.shape
        if m >= n:
            gram = Wf.T @ Wf - torch.eye(n, device=Wf.device, dtype=Wf.dtype)
            grad_o = 4.0 * (Wf @ gram)
        else:
            gram = Wf @ Wf.T - torch.eye(m, device=Wf.device, dtype=Wf.dtype)
            grad_o = 4.0 * (gram @ Wf)
        W.sub_(lr * lam * grad_o.to(W.dtype))

def train_aging_trajectory(X, seed, ages=(0, 5, 15, 30), epochs=35, bs=64, lr=1e-3):
    set_seed(seed * 1000 + 17)
    model = DeepReLUMLP().to(DEVICE)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    ckpts = {}
    if 0 in ages:
        ckpts[0] = copy.deepcopy(model.state_dict())
    max_t = max(ages)
    n = X.shape[0]
    for task_idx in range(1, max_t + 1):
        g = torch.Generator(device=DEVICE).manual_seed(seed * 10000 + task_idx * 97)
        y = torch.randint(0, 10, (n,), generator=g, device=DEVICE)
        for ep in range(epochs):
            perm = torch.randperm(n, generator=g, device=DEVICE)
            for start in range(0, n, bs):
                idx = perm[start:start + bs]
                opt.zero_grad(set_to_none=True)
                loss = F.cross_entropy(model(X[idx]), y[idx])
                loss.backward()
                opt.step()
        if task_idx in ages:
            ckpts[task_idx] = copy.deepcopy(model.state_dict())
    return ckpts

def run_probe_branch(X, y_probe, perms, init_state, branch, alpha=1.0, K=5, lam=0.01, lr=1e-3, bs=64):
    model = DeepReLUMLP().to(DEVICE)
    model.load_state_dict(copy.deepcopy(init_state))
    opt = torch.optim.Adam(model.parameters(), lr=lr)

    use_str = branch in ("STR", "Hybrid")
    use_adamo = branch in ("AdamO", "Hybrid")

    dead1_0, dead2_0 = compute_dead_masks(model, X)
    n_dead1_0 = int(dead1_0.sum().item())
    n_dead2_0 = int(dead2_0.sum().item())

    def snapshot(ep_idx):
        d1, d2 = compute_dead_masks(model, X)
        rev1 = float((dead1_0 & (~d1)).sum().item() / n_dead1_0) if n_dead1_0 > 0 else float("nan")
        rev2 = float((dead2_0 & (~d2)).sum().item() / n_dead2_0) if n_dead2_0 > 0 else float("nan")
        k1, k2 = compute_kappas(model)
        gn1, gn2 = compute_grad_norms(model, X, y_probe)
        acc = eval_acc(model, X, y_probe)
        return {
            "epoch": ep_idx,
            "acc": acc,
            "dead_l1": float(d1.float().mean().item()),
            "dead_l2": float(d2.float().mean().item()),
            "dead_mean": float(0.5 * (d1.float().mean().item() + d2.float().mean().item())),
            "revived_l1": rev1,
            "revived_l2": rev2,
            "grad_norm_l1": gn1,
            "grad_norm_l2": gn2,
            "kappa_l1": k1,
            "kappa_l2": k2,
        }

    snaps = {0: snapshot(0)}
    online_correct = 0
    online_total = 0
    n = X.shape[0]
    epochs = len(perms)

    for ep in range(epochs):
        cached = cache_svd(model) if (use_str and ep < K) else None
        perm = perms[ep]
        for start in range(0, n, bs):
            idx = perm[start:start + bs]
            xb, yb = X[idx], y_probe[idx]
            opt.zero_grad(set_to_none=True)
            logits = model(xb)
            with torch.no_grad():
                online_correct += int((logits.argmax(dim=1) == yb).sum().item())
                online_total += int(yb.numel())
            loss = F.cross_entropy(logits, yb)
            loss.backward()
            if cached is not None:
                apply_str_to_grads(model, cached, alpha=alpha, eps=1e-3)
            opt.step()
            if use_adamo:
                apply_adamo_decay(model, lr=lr, lam=lam)
        if (ep + 1) in (1, 5, 35):
            snaps[ep + 1] = snapshot(ep + 1)

    return {
        "online_acc": online_correct / online_total,
        "final_acc": snaps[35]["acc"],
        "n_dead1_0": n_dead1_0,
        "n_dead2_0": n_dead2_0,
        "snapshots": snaps,
    }

def paired_stats(vals):
    arr = np.array(vals, dtype=float)
    mean = float(np.mean(arr))
    sd = float(np.std(arr, ddof=1))
    ci = float(T_CRIT_DF4 * sd / math.sqrt(len(arr)))
    return mean, sd, ci

def main():
    t0 = time.time()
    X = load_mnist_subset(2000)
    ages = (0, 5, 15, 30)
    branches = ("Adam", "STR", "AdamO", "Hybrid")
    seeds = list(range(5))
    n = X.shape[0]
    epochs = 35

    results = {str(age): {b: [] for b in branches} for age in ages}

    for seed in seeds:
        ts = time.time()
        ckpts = train_aging_trajectory(X, seed=seed, ages=ages, epochs=epochs)
        # Identical probe labels and minibatch order per (seed, age) across all 4 branches
        for age in ages:
            gp = torch.Generator(device=DEVICE).manual_seed(seed * 99991 + age * 313 + 7)
            y_probe = torch.randint(0, 10, (n,), generator=gp, device=DEVICE)
            perms = [torch.randperm(n, generator=gp, device=DEVICE) for _ in range(epochs)]
            for b in branches:
                res = run_probe_branch(X, y_probe, perms, ckpts[age], branch=b)
                res["seed"] = seed
                results[str(age)][b].append(res)
        print(f"[seed {seed}] done in {time.time()-ts:.1f}s", flush=True)

    elapsed = time.time() - t0
    out_json = {
        "protocol": {
            "arch": "784-256-256-10 plain ReLU",
            "dataset": "Random-Label MNIST (n=2000, 35 epochs, bs=64)",
            "optimizer": "Adam lr=1e-3 (freshly reset at probe)",
            "str": "epoch-cached SVD, alpha=1.0, eps=1e-3, K=5, hidden layers only",
            "adamo": "continuous decoupled lambda=0.01, hidden layers only",
            "ages": list(ages),
            "seeds": seeds,
            "device": str(DEVICE),
            "elapsed_sec": elapsed,
        },
        "results": results,
    }
    with open("/tmp/round5_timing_per_seed.json", "w") as f:
        json.dump(out_json, f, indent=2)

    lines = []
    lines.append(f"=== ROUND 5: MATCHED INTERVENTION TIMING EXPERIMENT (elapsed {elapsed:.1f}s on {DEVICE}) ===")
    lines.append("Arch: 784-256-256-10 plain ReLU | Random-Label MNIST (n=2000, 35 ep, bs=64, Adam lr=1e-3)")
    lines.append("Matched: epoch-cached SVD, alpha=1.0, K=5, lam=0.01, hidden layers only, 5 paired seeds, 95% t-CI (df=4)\n")

    for age in ages:
        akey = str(age)
        lines.append(f"--- Checkpoint Age t = {age} ---")
        d0_l1 = np.mean([r["snapshots"][0]["dead_l1"] for r in results[akey]["Adam"]])
        d0_l2 = np.mean([r["snapshots"][0]["dead_l2"] for r in results[akey]["Adam"]])
        k0_l1 = np.mean([r["snapshots"][0]["kappa_l1"] for r in results[akey]["Adam"]])
        k0_l2 = np.mean([r["snapshots"][0]["kappa_l2"] for r in results[akey]["Adam"]])
        g0_l1 = np.mean([r["snapshots"][0]["grad_norm_l1"] for r in results[akey]["Adam"]])
        g0_l2 = np.mean([r["snapshots"][0]["grad_norm_l2"] for r in results[akey]["Adam"]])
        lines.append(f"  Init @ep0: dead=(L1:{d0_l1:.3f}, L2:{d0_l2:.3f}) | kappa=(L1:{k0_l1:.1f}, L2:{k0_l2:.1f}) | ||grad||=(L1:{g0_l1:.4f}, L2:{g0_l2:.4f})")
        for b in branches:
            on_m, on_s, on_ci = paired_stats([100.0 * r["online_acc"] for r in results[akey][b]])
            fn_m, fn_s, fn_ci = paired_stats([100.0 * r["final_acc"] for r in results[akey][b]])
            d5 = np.mean([r["snapshots"][5]["dead_mean"] for r in results[akey][b]])
            d35 = np.mean([r["snapshots"][35]["dead_mean"] for r in results[akey][b]])
            rev5_l1 = np.nanmean([r["snapshots"][5]["revived_l1"] for r in results[akey][b]])
            rev5_l2 = np.nanmean([r["snapshots"][5]["revived_l2"] for r in results[akey][b]])
            rev35_l1 = np.nanmean([r["snapshots"][35]["revived_l1"] for r in results[akey][b]])
            rev35_l2 = np.nanmean([r["snapshots"][35]["revived_l2"] for r in results[akey][b]])
            lines.append(
                f"  {b:6s} | online={on_m:5.2f}±{on_ci:4.2f}% | final={fn_m:5.2f}±{fn_ci:4.2f}% | "
                f"dead(ep5/35)={d5:.3f}/{d35:.3f} | rev@5=({rev5_l1:.2f},{rev5_l2:.2f}) | rev@35=({rev35_l1:.2f},{rev35_l2:.2f})"
            )
        # Paired contrasts (online & final, raw pp)
        for metric in ("online_acc", "final_acc"):
            d_str = [100.0 * (results[akey]["STR"][i][metric] - results[akey]["Adam"][i][metric]) for i in range(5)]
            d_str_ao = [100.0 * (results[akey]["Hybrid"][i][metric] - results[akey]["AdamO"][i][metric]) for i in range(5)]
            inter = [d_str_ao[i] - d_str[i] for i in range(5)]
            m1, _, ci1 = paired_stats(d_str)
            m2, _, ci2 = paired_stats(d_str_ao)
            mi, _, cii = paired_stats(inter)
            mname = "ONLINE" if metric == "online_acc" else "FINAL "
            lines.append(
                f"  Contrasts ({mname}, pp): Delta_STR={m1:+6.2f}±{ci1:4.2f} | "
                f"Delta_STR|AO={m2:+6.2f}±{ci2:4.2f} | I(t)={mi:+6.2f}±{cii:4.2f} | "
                f"seeds_I={[round(x,2) for x in inter]}"
            )
        lines.append("")

    summary = "\n".join(lines)
    with open("/tmp/round5_timing_summary.txt", "w") as f:
        f.write(summary)
    print(summary, flush=True)

    # === PART E (Unified Epoch-Cached SVD Continual Comparison, 3 seeds, closes ISSUE-0005) ===
    t_e0 = time.time()
    print("\n=== PART E: UNIFIED EPOCH-CACHED SVD CONTINUAL COMPARISON (3 seeds, 30 tasks x 35 ep, bs=256) ===", flush=True)
    e_configs = [
        ("Adam",      dict(use_str=False, str_K=0,  use_ao=False, ao_K=0)),
        ("STR_f5",    dict(use_str=True,  str_K=5,  use_ao=False, ao_K=0)),
        ("STR_all",   dict(use_str=True,  str_K=35, use_ao=False, ao_K=0)),
        ("AdamO_f5",  dict(use_str=False, str_K=0,  use_ao=True,  ao_K=5)),
        ("AdamO_all", dict(use_str=False, str_K=0,  use_ao=True,  ao_K=35)),
        ("Hybrid_f5", dict(use_str=True,  str_K=5,  use_ao=True,  ao_K=35)),
    ]
    e_results = {}
    e_lines = ["=== PART E: UNIFIED EPOCH-CACHED SVD CONTINUAL COMPARISON (3 seeds, 30 tasks x 35 ep, bs=256, lr=1e-3, all matrix layers) ==="]
    for cname, cfg in e_configs:
        seed_runs = []
        for s in (0, 1, 2):
            set_seed(s)
            m = DeepReLUMLP().to(DEVICE)
            opt = torch.optim.Adam(m.parameters(), lr=1e-3)
            rng = np.random.RandomState(1000 + s)
            all_y = [torch.tensor(rng.randint(0, 10, n), dtype=torch.long, device=DEVICE) for _ in range(30)]
            accs = []
            for t in range(30):
                yt = all_y[t]
                for ep in range(35):
                    # Cache SVD once per epoch across ALL matrix params (fc1, fc2, fc3)
                    cached_all = None
                    if cfg["use_str"] and ep < cfg["str_K"]:
                        cached_all = []
                        for W in (m.fc1.weight, m.fc2.weight, m.fc3.weight):
                            U, S, Vh = torch.linalg.svd(W.detach().float(), full_matrices=False)
                            w_s = (S + 1e-3).pow(-1.0)
                            w_s = w_s / w_s.mean().clamp_min(1e-12)
                            cached_all.append((U, w_s, Vh))
                    idx = torch.randperm(n, device=DEVICE)
                    for st in range(0, n, 256):
                        b = idx[st:st + 256]
                        opt.zero_grad(set_to_none=True)
                        F.cross_entropy(m(X[b]), yt[b]).backward()
                        if cached_all is not None:
                            with torch.no_grad():
                                for W, (U, w_s, Vh) in zip((m.fc1.weight, m.fc2.weight, m.fc3.weight), cached_all):
                                    if W.grad is None:
                                        continue
                                    G = W.grad.float()
                                    Gp = U.T @ G @ Vh.T
                                    W.grad.copy_((U @ (w_s.unsqueeze(1) * Gp) @ Vh).to(W.grad.dtype))
                        opt.step()
                        if cfg["use_ao"] and ep < cfg["ao_K"]:
                            with torch.no_grad():
                                for W in (m.fc1.weight, m.fc2.weight, m.fc3.weight):
                                    Wf = W.float()
                                    r_m, c_n = Wf.shape
                                    if r_m >= c_n:
                                        gr = 4.0 * (Wf @ (Wf.T @ Wf - torch.eye(c_n, device=DEVICE)))
                                    else:
                                        gr = 4.0 * ((Wf @ Wf.T - torch.eye(r_m, device=DEVICE)) @ Wf)
                                    W.sub_(1e-3 * 0.01 * gr.to(W.dtype))
                accs.append(eval_acc(m, X, yt))
            d1, d2 = compute_dead_masks(m, X)
            dead_f = float(0.5 * (d1.float().mean().item() + d2.float().mean().item()))
            kappas = compute_kappas(m)
            seed_runs.append({
                "seed": s,
                "first5": float(np.mean(accs[:5])),
                "last5": float(np.mean(accs[-5:])),
                "mean": float(np.mean(accs)),
                "dead": dead_f,
                "kappa_mean": float(np.mean(kappas)),
                "accs": accs,
            })
        e_results[cname] = seed_runs
        f5_m = np.mean([r["first5"] for r in seed_runs])
        l5_m, l5_s = np.mean([r["last5"] for r in seed_runs]), np.std([r["last5"] for r in seed_runs], ddof=1)
        mn_m, mn_s = np.mean([r["mean"] for r in seed_runs]), np.std([r["mean"] for r in seed_runs], ddof=1)
        dd_m = np.mean([r["dead"] for r in seed_runs])
        kp_m = np.mean([r["kappa_mean"] for r in seed_runs])
        line = f"  {cname:10s} | first5={f5_m:.4f} | mean={mn_m:.4f}±{mn_s:.4f} | last5={l5_m:.4f}±{l5_s:.4f} | dead={dd_m:.3f} | kappa={kp_m:.1f}"
        e_lines.append(line)
        print(line, flush=True)

    e_elapsed = time.time() - t_e0
    e_lines.append(f"Part E elapsed: {e_elapsed:.1f}s")
    out_json["part_e_unified_cached"] = e_results
    with open("/tmp/round5_timing_per_seed.json", "w") as f:
        json.dump(out_json, f, indent=2)
    with open("/tmp/round5_timing_summary.txt", "a") as f:
        f.write("\n" + "\n".join(e_lines) + "\n")

if __name__ == "__main__":
    main()
