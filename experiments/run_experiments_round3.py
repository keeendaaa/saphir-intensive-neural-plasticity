import os, sys, time, json, math, argparse
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import datasets

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def set_seed(seed):
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def load_mnist_gpu():
    train_ds = datasets.MNIST("/tmp/mnist", train=True, download=True)
    X = train_ds.data.float().view(-1, 784) / 255.0
    y = train_ds.targets.long()
    X = ((X - X.mean()) / X.std()).to(DEVICE)
    return X, y.to(DEVICE)


def load_cifar10_gpu():
    tr = datasets.CIFAR10("/tmp/cifar10", train=True, download=True)
    te = datasets.CIFAR10("/tmp/cifar10", train=False, download=True)
    X_tr = torch.tensor(tr.data, dtype=torch.float32).permute(0, 3, 1, 2) / 255.0
    y_tr = torch.tensor(tr.targets, dtype=torch.long)
    X_te = torch.tensor(te.data, dtype=torch.float32).permute(0, 3, 1, 2) / 255.0
    y_te = torch.tensor(te.targets, dtype=torch.long)
    mean = X_tr.mean(dim=(0, 2, 3), keepdim=True)
    std = X_tr.std(dim=(0, 2, 3), keepdim=True)
    return ((X_tr - mean) / std).to(DEVICE), y_tr.to(DEVICE), ((X_te - mean) / std).to(DEVICE), y_te.to(DEVICE)


class MLP(nn.Module):
    def __init__(self, hidden=256):
        super().__init__()
        self.fc1 = nn.Linear(784, hidden)
        self.fc2 = nn.Linear(hidden, hidden)
        self.fc3 = nn.Linear(hidden, 10)

    def forward(self, x):
        h1 = F.relu(self.fc1(x))
        h2 = F.relu(self.fc2(h1))
        return self.fc3(h2)

    def matrix_params(self):
        return [self.fc1.weight, self.fc2.weight, self.fc3.weight]


class SmallCNN(nn.Module):
    """32-64-128 CNN recommended by Codex for CIFAR-10 plasticity."""
    def __init__(self):
        super().__init__()
        self.conv1 = nn.Conv2d(3, 32, 3, padding=1)
        self.conv2 = nn.Conv2d(32, 64, 3, padding=1)
        self.conv3 = nn.Conv2d(64, 128, 3, padding=1)
        self.fc1 = nn.Linear(128 * 4 * 4, 256)
        self.fc2 = nn.Linear(256, 10)

    def forward(self, x):
        x = F.max_pool2d(F.relu(self.conv1(x)), 2)  # 16x16
        x = F.max_pool2d(F.relu(self.conv2(x)), 2)  # 8x8
        x = F.max_pool2d(F.relu(self.conv3(x)), 2)  # 4x4
        x = x.flatten(1)
        x = F.relu(self.fc1(x))
        return self.fc2(x)

    def matrix_params(self):
        return [self.conv1.weight, self.conv2.weight, self.conv3.weight, self.fc1.weight, self.fc2.weight]


@torch.no_grad()
def compute_cond_norm(model):
    conds, norms = [], []
    for W in model.matrix_params()[:-1]:
        M = W.view(W.shape[0], -1)
        s = torch.linalg.svdvals(M)
        conds.append((s[0] / (s[-1] + 1e-8)).item())
        norms.append(M.norm().item())
    return float(np.mean(conds)), float(np.mean(norms))


@torch.no_grad()
def apply_adamo_step(model, lr_iso, lam):
    for W in model.matrix_params():
        M = W.view(W.shape[0], -1)
        d_out, d_in = M.shape
        if d_out >= d_in:
            G = M.t() @ M - torch.eye(d_in, device=M.device)
            r = 4.0 * (M @ G)
        else:
            G = M @ M.t() - torch.eye(d_out, device=M.device)
            r = 4.0 * (G @ M)
        M.add_(r, alpha=-lr_iso * lam)


@torch.no_grad()
def newton_schulz_5(G, eps=1e-7):
    """5-step Newton-Schulz orthogonalization (Muon-style)."""
    X = G.float()
    transposed = False
    if X.shape[0] > X.shape[1]:
        X = X.t()
        transposed = True
    X = X / (X.norm() + eps)
    a, b, c = 3.4445, -4.7750, 2.0315
    for _ in range(5):
        A = X @ X.t()
        B = b * A + c * (A @ A)
        X = a * X + B @ X
    if transposed:
        X = X.t()
    return X


@torch.no_grad()
def scale_spectral_grad(model, alpha, shuffle=False, eps=1e-3, prop1_stats=None):
    """Apply STR in singular basis of each weight matrix (cached per epoch)."""
    for W in model.matrix_params():
        g = W.grad
        if g is None:
            continue
        M = W.view(W.shape[0], -1)
        G = g.view(W.shape[0], -1)
        cache = getattr(W, "_svd_cache", None)
        if cache is None:
            U, S, Vh = torch.linalg.svd(M, full_matrices=False)
            s_mult = (S + eps).pow(-alpha)
            s_mult = s_mult / (s_mult.mean() + 1e-12)
            if shuffle:
                perm = torch.randperm(len(s_mult), device=M.device)
                s_mult = s_mult[perm]
            W._svd_cache = (U, S, s_mult, Vh)
        else:
            U, S, s_mult, Vh = cache

        G_proj = U.t() @ G @ Vh.t()
        if prop1_stats is not None:
            # Proposition 1 empirical check: LHS = (s_r - 1)*|g_r|/sigma_r vs RHS = (1 - s_1)*g_1/sigma_1
            g1 = G_proj[0, 0].item()
            gr = G_proj[-1, -1].item()
            s1, sr = s_mult[0].item(), s_mult[-1].item()
            sig1, sigr = S[0].item() + 1e-8, S[-1].item() + 1e-8
            lhs = (sr - 1.0) * abs(gr) / sigr
            rhs = (1.0 - s1) * g1 / sig1
            prop1_stats.append((lhs, rhs, lhs > rhs))

        delta = (s_mult.unsqueeze(1) - 1.0) * G_proj
        G.add_(U @ delta @ Vh)


def adam_step_norm_matched(model, opt, alpha, shuffle=False, eps=1e-3):
    """
    Codex P0 exact mechanistic control:
    1) Compute reference Adam update norm ||Delta W_Adam||_F per matrix param WITHOUT mutating state.
    2) Apply STR (or shuffled STR) to p.grad.
    3) Execute actual Adam step, then rescale each layer's actual parameter displacement Delta W
       to EXACTLY match ||Delta W_Adam||_F!
    """
    ref_norms = {}
    old_weights = {}
    with torch.no_grad():
        for group in opt.param_groups:
            lr = group["lr"]
            beta1, beta2 = group["betas"]
            aeps = group["eps"]
            for p in group["params"]:
                if p.grad is None:
                    continue
                old_weights[p] = p.data.clone()
                if p.ndim >= 2:
                    st = opt.state.get(p, {})
                    step = (st["step"].item() if torch.is_tensor(st.get("step", 0)) else st.get("step", 0)) + 1
                    m_prev = st.get("exp_avg", torch.zeros_like(p))
                    v_prev = st.get("exp_avg_sq", torch.zeros_like(p))
                    g = p.grad
                    m_hat = (beta1 * m_prev + (1 - beta1) * g) / (1 - beta1 ** step)
                    v_hat = (beta2 * v_prev + (1 - beta2) * (g * g)) / (1 - beta2 ** step)
                    upd = -lr * m_hat / (v_hat.sqrt() + aeps)
                    ref_norms[p] = upd.norm().item()

    # Now apply STR (or shuffled STR) to grads
    scale_spectral_grad(model, alpha=alpha, shuffle=shuffle, eps=eps)
    # Take real Adam step
    opt.step()
    # Rescale actual displacement per matrix param to match Adam's exact update norm!
    with torch.no_grad():
        for p, target_norm in ref_norms.items():
            old = old_weights[p]
            disp = p.data - old
            cur_norm = disp.norm().item()
            if cur_norm > 1e-12 and target_norm > 0:
                p.data.copy_(old + disp * (target_norm / cur_norm))


@torch.no_grad()
def eval_acc(model, X, y, batch_size=512):
    correct = 0
    for i in range(0, len(X), batch_size):
        preds = model(X[i:i+batch_size]).argmax(dim=1)
        correct += (preds == y[i:i+batch_size]).sum().item()
    return correct / len(X)


# ============================================================
# P0: Mechanistic Controls on Random-Label MNIST (ReLU)
# ============================================================
def run_p0_mnist(X_all, mode, alpha=2.0, seed=0, n_tasks=30, n_epochs=35, batch_size=256, lr=1e-3):
    set_seed(seed)
    model = MLP(hidden=256).to(DEVICE)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    rng = np.random.RandomState(1000 + seed)
    X_tr = X_all[:2000]
    rand_labels = [torch.tensor(rng.randint(0, 10, size=2000), dtype=torch.long, device=DEVICE) for _ in range(n_tasks)]

    accs = []
    prop1_stats = [] if mode == "str_raw_prop1" else None
    t0 = time.time()
    for t in range(n_tasks):
        y_tr = rand_labels[t]
        for ep in range(n_epochs):
            for W in model.matrix_params():
                if hasattr(W, "_svd_cache"):
                    delattr(W, "_svd_cache")
            win_on = (ep < 5)
            idx = torch.randperm(len(X_tr), device=DEVICE)
            for i in range(0, len(X_tr), batch_size):
                b = idx[i:i+batch_size]
                opt.zero_grad(set_to_none=True)
                loss = F.cross_entropy(model(X_tr[b]), y_tr[b])
                loss.backward()
                if mode == "adam" or not win_on:
                    opt.step()
                elif mode in ("str_raw", "str_raw_prop1"):
                    scale_spectral_grad(model, alpha=alpha, shuffle=False, prop1_stats=prop1_stats if (t >= 1 and ep == 0 and i == 0) else None)
                    opt.step()
                elif mode == "str_norm_matched":
                    adam_step_norm_matched(model, opt, alpha=alpha, shuffle=False)
                elif mode == "str_shuffled_norm_matched":
                    adam_step_norm_matched(model, opt, alpha=alpha, shuffle=True)
        accs.append(eval_acc(model, X_tr, y_tr))

    dt = time.time() - t0
    cn, wn = compute_cond_norm(model)
    out = {
        "first5": float(np.mean(accs[:5])),
        "last5": float(np.mean(accs[-5:])),
        "mean": float(np.mean(accs)),
        "cond": cn,
        "norm": wn,
        "time_s": dt,
    }
    if prop1_stats:
        out["prop1_hold_rate"] = float(np.mean([x[2] for x in prop1_stats]))
        out["prop1_lhs_med"] = float(np.median([x[0] for x in prop1_stats]))
        out["prop1_rhs_med"] = float(np.median([x[1] for x in prop1_stats]))
    return out


# ============================================================
# P1: CIFAR-10 Small CNN (Label-Shuffled + Random-Label)
# ============================================================
def run_p1_cifar(X_tr_all, y_tr_all, X_te_all, y_te_all, task_type="label_shuffle", method="adam", seed=0, lr=1e-3, batch_size=256):
    set_seed(seed)
    model = SmallCNN().to(DEVICE)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    rng = np.random.RandomState(2000 + seed)

    if task_type == "label_shuffle":
        n_tasks, n_epochs = 15, 8
        X_tr, y_tr_base = X_tr_all[:25000], y_tr_all[:25000]
        X_te, y_te_base = X_te_all[:5000], y_te_all[:5000]
        label_maps = [torch.tensor(rng.permutation(10), dtype=torch.long, device=DEVICE) for _ in range(n_tasks)]
        str_k = 2
    else:  # random_label_cifar (hard plasticity stress test on CNN)
        n_tasks, n_epochs = 15, 25
        X_tr = X_tr_all[:4000]
        rand_labels = [torch.tensor(rng.randint(0, 10, size=4000), dtype=torch.long, device=DEVICE) for _ in range(n_tasks)]
        str_k = 4

    accs = []
    t0 = time.time()
    for t in range(n_tasks):
        if task_type == "label_shuffle":
            m = label_maps[t]
            y_tr, y_te = m[y_tr_base], m[y_te_base]
            X_ev, y_ev = X_te, y_te
        else:
            y_tr = rand_labels[t]
            X_ev, y_ev = X_tr, y_tr

        for ep in range(n_epochs):
            for W in model.matrix_params():
                if hasattr(W, "_svd_cache"):
                    delattr(W, "_svd_cache")
            win_on = (ep < str_k)
            idx = torch.randperm(len(X_tr), device=DEVICE)
            for i in range(0, len(X_tr), batch_size):
                b = idx[i:i+batch_size]
                opt.zero_grad(set_to_none=True)
                loss = F.cross_entropy(model(X_tr[b]), y_tr[b])
                loss.backward()

                if method == "muon":
                    # Muon-style orthogonalized gradient on matrix params (matched RMS scale)
                    with torch.no_grad():
                        for W in model.matrix_params():
                            if W.grad is not None:
                                G = W.grad.view(W.shape[0], -1)
                                gn = G.norm()
                                O = newton_schulz_5(G)
                                G.copy_(O * (gn / (O.norm() + 1e-8)))
                    opt.step()
                elif method == "str" and win_on:
                    scale_spectral_grad(model, alpha=1.0, shuffle=False)
                    opt.step()
                elif method == "str_nm" and win_on:
                    adam_step_norm_matched(model, opt, alpha=1.0, shuffle=False)
                elif method == "hybrid":
                    if win_on:
                        scale_spectral_grad(model, alpha=1.0, shuffle=False)
                    opt.step()
                    apply_adamo_step(model, lr_iso=lr, lam=1e-2)
                elif method == "hybrid_nm":
                    if win_on:
                        adam_step_norm_matched(model, opt, alpha=1.0, shuffle=False)
                    else:
                        opt.step()
                    apply_adamo_step(model, lr_iso=lr, lam=1e-2)
                elif method == "adamo":
                    opt.step()
                    apply_adamo_step(model, lr_iso=lr, lam=1e-2)
                else:
                    opt.step()

        accs.append(eval_acc(model, X_ev, y_ev))

    dt = time.time() - t0
    cn, wn = compute_cond_norm(model)
    return {
        "first3": float(np.mean(accs[:3])),
        "last3": float(np.mean(accs[-3:])),
        "mean": float(np.mean(accs)),
        "cond": cn,
        "norm": wn,
        "time_s": dt,
        "accs": [round(a, 4) for a in accs],
    }


def build_jobs():
    jobs = []
    # P0: Mechanistic controls on Random-Label MNIST (alpha=1.0 and alpha=2.0)
    jobs.append(("P0_Controls_RL_MNIST", "Adam", ("p0", dict(mode="adam", alpha=0.0))))
    for a in (1.0, 2.0):
        jobs.append(("P0_Controls_RL_MNIST", f"STR_raw_a{a}", ("p0", dict(mode="str_raw_prop1" if a == 1.0 else "str_raw", alpha=a))))
        jobs.append(("P0_Controls_RL_MNIST", f"STR_NormMatched_a{a}", ("p0", dict(mode="str_norm_matched", alpha=a))))
        jobs.append(("P0_Controls_RL_MNIST", f"STR_Shuffled_NM_a{a}", ("p0", dict(mode="str_shuffled_norm_matched", alpha=a))))

    # P1a: CIFAR-10 Label-Shuffled (Small CNN, test acc)
    for m in ("adam", "adamo", "muon", "str", "hybrid", "hybrid_nm"):
        jobs.append(("P1a_CIFAR10_LabelShuf_CNN", m, ("p1", dict(task_type="label_shuffle", method=m))))

    # P1b: CIFAR-10 Random-Label (Small CNN, hard plasticity stress test)
    for m in ("adam", "adamo", "muon", "str", "str_nm", "hybrid", "hybrid_nm"):
        jobs.append(("P1b_CIFAR10_RandLabel_CNN", m, ("p1", dict(task_type="random_label", method=m))))
    return jobs


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--shard", type=int, default=0)
    parser.add_argument("--num_shards", type=int, default=1)
    args = parser.parse_args()

    X_m, _ = load_mnist_gpu()
    X_ctr, y_ctr, X_cte, y_cte = load_cifar10_gpu()
    jobs = build_jobs()
    my_jobs = [j for idx, j in enumerate(jobs) if idx % args.num_shards == args.shard]
    print(f"[R3 Shard {args.shard}/{args.num_shards}] Running {len(my_jobs)}/{len(jobs)} jobs on {torch.cuda.get_device_name(0)}", flush=True)

    for section, name, (kind, kw) in my_jobs:
        if kind == "p0":
            runs = [run_p0_mnist(X_m, seed=s, **kw) for s in (0, 1, 2)]
            f_m = np.mean([r["first5"] for r in runs])
            l_m, l_s = np.mean([r["last5"] for r in runs]), np.std([r["last5"] for r in runs])
            m_m = np.mean([r["mean"] for r in runs])
            cn, wn = np.mean([r["cond"] for r in runs]), np.mean([r["norm"] for r in runs])
            ts = sum(r["time_s"] for r in runs)
            extra = ""
            if "prop1_hold_rate" in runs[0]:
                hr = np.mean([r["prop1_hold_rate"] for r in runs])
                lhs = np.mean([r["prop1_lhs_med"] for r in runs])
                rhs = np.mean([r["prop1_rhs_med"] for r in runs])
                extra = f" | Prop1_hold={hr:.3f} (lhs={lhs:.3e}, rhs={rhs:.3e})"
            print(f"[R3S{args.shard}][{section}] {name:24s} | f5={f_m:.4f} l5={l_m:.4f}±{l_s:.4f} mean={m_m:.4f} | cond={cn:.1f} norm={wn:.2f} ({ts:.1f}s){extra}", flush=True)
        else:
            runs = [run_p1_cifar(X_ctr, y_ctr, X_cte, y_cte, seed=s, **kw) for s in (0, 1, 2)]
            f_m = np.mean([r["first3"] for r in runs])
            l_m, l_s = np.mean([r["last3"] for r in runs]), np.std([r["last3"] for r in runs])
            m_m = np.mean([r["mean"] for r in runs])
            cn, wn = np.mean([r["cond"] for r in runs]), np.mean([r["norm"] for r in runs])
            ts = sum(r["time_s"] for r in runs)
            print(f"[R3S{args.shard}][{section}] {name:24s} | f3={f_m:.4f} l3={l_m:.4f}±{l_s:.4f} mean={m_m:.4f} | cond={cn:.1f} norm={wn:.2f} ({ts:.1f}s)", flush=True)

    print(f"[R3 Shard {args.shard}] DONE", flush=True)


if __name__ == "__main__":
    main()
