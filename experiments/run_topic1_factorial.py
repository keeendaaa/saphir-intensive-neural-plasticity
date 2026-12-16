import os, sys, time, json, math, copy, argparse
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
    tr = datasets.MNIST("/tmp/mnist", train=True, download=True)
    te = datasets.MNIST("/tmp/mnist", train=False, download=True)
    X_tr = tr.data.float().view(-1, 784) / 255.0
    y_tr = tr.targets.long()
    X_te = te.data.float().view(-1, 784) / 255.0
    y_te = te.targets.long()
    mean, std = X_tr.mean(), X_tr.std()
    return ((X_tr - mean) / std).to(DEVICE), y_tr.to(DEVICE), ((X_te - mean) / std).to(DEVICE), y_te.to(DEVICE)


class ShallowLNMLP(nn.Module):
    """SingularClip Appendix A architecture: Linear -> LayerNorm -> ReLU -> Linear."""
    def __init__(self, hidden=256):
        super().__init__()
        self.fc1 = nn.Linear(784, hidden)
        self.ln1 = nn.LayerNorm(hidden)
        self.fc2 = nn.Linear(hidden, 10)

    def forward(self, x):
        return self.fc2(F.relu(self.ln1(self.fc1(x))))

    def hidden_linears(self):
        return [self.fc1]


class DeepPlainMLP(nn.Module):
    """Plain ReLU MLP 784-256-256-10 (supports exact function-preserving rescaling)."""
    def __init__(self, hidden=256):
        super().__init__()
        self.fc1 = nn.Linear(784, hidden)
        self.fc2 = nn.Linear(hidden, hidden)
        self.fc3 = nn.Linear(hidden, 10)

    def forward(self, x):
        h1 = F.relu(self.fc1(x))
        h2 = F.relu(self.fc2(h1))
        return self.fc3(h2)

    def hidden_linears(self):
        return [self.fc1, self.fc2]


@torch.no_grad()
def random_haar_orthogonal(n, gen):
    M = torch.randn(n, n, generator=gen, device=DEVICE)
    Q, R = torch.linalg.qr(M)
    d = torch.sign(torch.diag(R))
    d[d == 0] = 1.0
    return Q * d.unsqueeze(0)


@torch.no_grad()
def apply_adamo_hidden(model, lr_iso, lam):
    for layer in model.hidden_linears():
        W = layer.weight
        d_out, d_in = W.shape
        if d_out >= d_in:
            G = W.t() @ W - torch.eye(d_in, device=W.device)
            r = 4.0 * (W @ G)
        else:
            G = W @ W.t() - torch.eye(d_out, device=W.device)
            r = 4.0 * (G @ W)
        W.add_(r, alpha=-lr_iso * lam)


@torch.no_grad()
def scale_str_hidden(model, alpha=2.0, eps=1e-3):
    for layer in model.hidden_linears():
        W = layer.weight
        g = W.grad
        if g is None:
            continue
        cache = getattr(layer, "_svd_cache", None)
        if cache is None:
            U, S, Vh = torch.linalg.svd(W, full_matrices=False)
            s_mult = (S + eps).pow(-alpha)
            s_mult = s_mult / (s_mult.mean() + 1e-12)
            layer._svd_cache = (U, s_mult, Vh)
        else:
            U, s_mult, Vh = cache
        G_proj = U.t() @ g @ Vh.t()
        delta = (s_mult.unsqueeze(1) - 1.0) * G_proj
        g.add_(U @ delta @ Vh)


@torch.no_grad()
def eval_acc(model, X, y, batch_size=1024):
    correct = 0
    for i in range(0, len(X), batch_size):
        preds = model(X[i:i+batch_size]).argmax(dim=1)
        correct += (preds == y[i:i+batch_size]).sum().item()
    return correct / len(X)


@torch.no_grad()
def hidden_cond_norm(model):
    conds, norms = [], []
    for layer in model.hidden_linears():
        s = torch.linalg.svdvals(layer.weight)
        conds.append((s[0] / (s[-1] + 1e-8)).item())
        norms.append(layer.weight.norm().item())
    return float(np.mean(conds)), float(np.mean(norms))


def train_one_task(model, opt, X_tr, y_tr, X_ev, y_ev, n_epochs, batch_size,
                   batch_orders=None, str_alpha=0.0, str_k=0, adamo_lam=0.0, lr=1e-3):
    online_correct, online_total = 0, 0
    for ep in range(n_epochs):
        for layer in model.hidden_linears():
            if hasattr(layer, "_svd_cache"):
                delattr(layer, "_svd_cache")
        idx = batch_orders[ep] if batch_orders is not None else torch.randperm(len(X_tr), device=DEVICE)
        str_on = (str_alpha != 0.0 and ep < str_k)
        for i in range(0, len(X_tr), batch_size):
            b = idx[i:i+batch_size]
            xb, yb = X_tr[b], y_tr[b]
            opt.zero_grad(set_to_none=True)
            out = model(xb)
            with torch.no_grad():
                online_correct += (out.argmax(dim=1) == yb).sum().item()
                online_total += len(yb)
            loss = F.cross_entropy(out, yb)
            loss.backward()
            if str_on:
                scale_str_hidden(model, alpha=str_alpha)
            opt.step()
            if adamo_lam > 0.0:
                apply_adamo_hidden(model, lr_iso=lr, lam=adamo_lam)
    online_acc = online_correct / max(online_total, 1)
    final_acc = eval_acc(model, X_ev, y_ev)
    return online_acc, final_acc


@torch.no_grad()
def apply_intervention(aged_model, branch, svd_data, haar_data, X_check):
    model = copy.deepcopy(aged_model)
    max_func_diff = None

    if branch in ("Aged", "Aged-KeepOpt", "STR", "AdamO", "STR+AdamO"):
        return model, max_func_diff

    if branch == "Bias-Zero":
        for layer in model.hidden_linears():
            if layer.bias is not None:
                layer.bias.zero_()
        return model, max_func_diff

    if branch in ("Rot-Both", "Rot-Left", "Rot-Right", "Clip-NM", "White", "Rot-Clip", "Rot-White", "White+STR"):
        for idx, layer in enumerate(model.hidden_linears()):
            U, S, Vh, orig_norm = svd_data[idx]
            QL, QR = haar_data[idx]
            r = len(S)
            s_rms = math.sqrt((orig_norm ** 2) / r)

            if branch in ("Clip-NM", "Rot-Clip"):
                S_new = S.clamp(0.5 * s_rms, 2.0 * s_rms)
                S_new = S_new * (orig_norm / (S_new.norm() + 1e-12))
            elif branch in ("White", "Rot-White", "White+STR"):
                S_new = torch.full_like(S, s_rms)
            else:
                S_new = S

            W_new = (U * S_new.unsqueeze(0)) @ Vh
            if branch in ("Rot-Both", "Rot-Clip", "Rot-White"):
                W_new = QL @ W_new @ QR.t()
            elif branch == "Rot-Left":
                W_new = QL @ W_new
            elif branch == "Rot-Right":
                W_new = W_new @ QR.t()
            layer.weight.copy_(W_new)
        return model, max_func_diff

    # Exact function-preserving rescaling (DeepPlainMLP only: fc1 -> ReLU -> fc2 -> ReLU -> fc3)
    if branch in ("Scale-Down", "Scale-Up", "Random-D", "Balance-D"):
        y_before = aged_model(X_check)
        if branch in ("Scale-Down", "Scale-Up"):
            c = 0.25 if branch == "Scale-Down" else 4.0
            # Scale fc1 by c, fc2 by 1/c -> h2 is identical!
            model.fc1.weight.mul_(c)
            model.fc1.bias.mul_(c)
            model.fc2.weight.div_(c)
        elif branch == "Random-D":
            gen = torch.Generator(device=DEVICE).manual_seed(777)
            log_d1 = torch.empty(model.fc1.out_features, device=DEVICE).uniform_(math.log(1/8), math.log(8), generator=gen)
            d1 = log_d1.exp()
            model.fc1.weight.mul_(d1.unsqueeze(1))
            model.fc1.bias.mul_(d1)
            model.fc2.weight.div_(d1.unsqueeze(0))
            log_d2 = torch.empty(model.fc2.out_features, device=DEVICE).uniform_(math.log(1/8), math.log(8), generator=gen)
            d2 = log_d2.exp()
            model.fc2.weight.mul_(d2.unsqueeze(1))
            model.fc2.bias.mul_(d2)
            model.fc3.weight.div_(d2.unsqueeze(0))
        elif branch == "Balance-D":
            # Balance incoming/outgoing neuron norms for layer 1 and layer 2
            d1 = torch.sqrt((model.fc2.weight.norm(dim=0) + 1e-8) / (model.fc1.weight.norm(dim=1) + 1e-8)).clamp(1/8, 8.0)
            model.fc1.weight.mul_(d1.unsqueeze(1))
            model.fc1.bias.mul_(d1)
            model.fc2.weight.div_(d1.unsqueeze(0))
            d2 = torch.sqrt((model.fc3.weight.norm(dim=0) + 1e-8) / (model.fc2.weight.norm(dim=1) + 1e-8)).clamp(1/8, 8.0)
            model.fc2.weight.mul_(d2.unsqueeze(1))
            model.fc2.bias.mul_(d2)
            model.fc3.weight.div_(d2.unsqueeze(0))
        y_after = model(X_check)
        max_func_diff = (y_after - y_before).abs().max().item()
        return model, max_func_diff

    raise ValueError(branch)


def run_combo(X_tr_all, y_tr_all, X_te_all, y_te_all, arch, bench, seeds=(0, 1, 2, 3, 4)):
    t_combo = time.time()
    # Exact Codex Table 5 config
    if arch == "shallow":
        if bench == "pmnist":
            n_train, n_test, n_tasks, n_ep, bs, str_k = 10000, 2000, 100, 10, 500, 2
        else:
            n_train, n_test, n_tasks, n_ep, bs, str_k = 2048, 2048, 100, 10, 512, 5
        branches = [
            "Fresh", "Aged", "Aged-KeepOpt",
            "Rot-Both", "Rot-Left", "Rot-Right",
            "Clip-NM", "White", "Rot-Clip", "Rot-White",
            "Bias-Zero", "STR", "AdamO", "STR+AdamO", "White+STR",
        ]
    else:  # deep
        if bench == "pmnist":
            n_train, n_test, n_tasks, n_ep, bs, str_k = 10000, 2000, 50, 8, 256, 2
        else:
            n_train, n_test, n_tasks, n_ep, bs, str_k = 2000, 2000, 30, 35, 256, 5
        branches = [
            "Fresh", "Aged", "Aged-KeepOpt",
            "Rot-Both", "Rot-Left", "Rot-Right",
            "Clip-NM", "White", "Rot-Clip", "Rot-White",
            "Bias-Zero", "Scale-Down", "Scale-Up", "Random-D", "Balance-D",
            "STR", "AdamO", "STR+AdamO", "White+STR",
        ]

    per_branch = {b: {"online": [], "final": [], "cond_pre": [], "func_diff": []} for b in branches}

    for seed in seeds:
        set_seed(seed)
        model = ShallowLNMLP().to(DEVICE) if arch == "shallow" else DeepPlainMLP().to(DEVICE)
        opt = torch.optim.Adam(model.parameters(), lr=1e-3)
        rng = np.random.RandomState(5000 + seed)

        if bench == "pmnist":
            X_tr_base, y_tr_base = X_tr_all[:n_train], y_tr_all[:n_train]
            X_te_base, y_te_base = X_te_all[:n_test], y_te_all[:n_test]
            perms = [torch.tensor(rng.permutation(784), device=DEVICE) for _ in range(n_tasks + 1)]
        else:
            X_tr_base = X_tr_all[:n_train]
            rand_labels = [torch.tensor(rng.randint(0, 10, size=n_train), dtype=torch.long, device=DEVICE) for _ in range(n_tasks + 1)]

        # 1. Age for T tasks (keeping Adam state throughout aging!)
        for t in range(n_tasks):
            if bench == "pmnist":
                p = perms[t]
                train_one_task(model, opt, X_tr_base[:, p], y_tr_base, X_te_base[:, p], y_te_base, n_ep, bs)
            else:
                train_one_task(model, opt, X_tr_base, rand_labels[t], X_tr_base, rand_labels[t], n_ep, bs)

        aged_model = copy.deepcopy(model)
        aged_opt_state = copy.deepcopy(opt.state_dict())

        # Precompute SVD & Haar orthogonal matrices once per seed (reused across all branches!)
        svd_data, haar_data = [], []
        gen = torch.Generator(device=DEVICE).manual_seed(9000 + seed)
        with torch.no_grad():
            for layer in aged_model.hidden_linears():
                W = layer.weight
                U, S, Vh = torch.linalg.svd(W, full_matrices=False)
                svd_data.append((U, S, Vh, W.norm().item()))
                QL = random_haar_orthogonal(W.shape[0], gen)
                QR = random_haar_orthogonal(W.shape[1], gen)
                haar_data.append((QL, QR))

        # Identical probe task T+1 and identical minibatch orders for ALL branches!
        if bench == "pmnist":
            p_probe = perms[n_tasks]
            Xp_tr, yp_tr = X_tr_base[:, p_probe], y_tr_base
            Xp_ev, yp_ev = X_te_base[:, p_probe], y_te_base
        else:
            Xp_tr, yp_tr = X_tr_base, rand_labels[n_tasks]
            Xp_ev, yp_ev = Xp_tr, yp_tr

        order_gen = torch.Generator(device=DEVICE).manual_seed(12000 + seed)
        batch_orders = [torch.randperm(len(Xp_tr), generator=order_gen, device=DEVICE) for _ in range(n_ep)]

        # 2. Run all probe branches from identical checkpoint / probe data
        for b in branches:
            if b == "Fresh":
                set_seed(20000 + seed)
                bm = ShallowLNMLP().to(DEVICE) if arch == "shallow" else DeepPlainMLP().to(DEVICE)
                fdiff = None
            else:
                bm, fdiff = apply_intervention(aged_model, b, svd_data, haar_data, Xp_tr[:256])

            b_opt = torch.optim.Adam(bm.parameters(), lr=1e-3)
            if b == "Aged-KeepOpt":
                b_opt.load_state_dict(copy.deepcopy(aged_opt_state))

            cn_pre, _ = hidden_cond_norm(bm)
            str_a = 2.0 if b in ("STR", "STR+AdamO", "White+STR") else 0.0
            ao_lam = 1e-2 if b in ("AdamO", "STR+AdamO") else 0.0

            on_acc, fin_acc = train_one_task(
                bm, b_opt, Xp_tr, yp_tr, Xp_ev, yp_ev, n_ep, bs,
                batch_orders=batch_orders, str_alpha=str_a, str_k=str_k, adamo_lam=ao_lam, lr=1e-3
            )
            per_branch[b]["online"].append(on_acc)
            per_branch[b]["final"].append(fin_acc)
            per_branch[b]["cond_pre"].append(cn_pre)
            if fdiff is not None:
                per_branch[b]["func_diff"].append(fdiff)

    # Summarize with exact paired recovery & 95% CI (t-crit for df=4 is 2.776)
    aged_on = np.array(per_branch["Aged"]["online"])
    fresh_on = np.array(per_branch["Fresh"]["online"])
    gap_on = float(np.mean(fresh_on - aged_on))
    aged_fin = np.array(per_branch["Aged"]["final"])
    fresh_fin = np.array(per_branch["Fresh"]["final"])
    gap_fin = float(np.mean(fresh_fin - aged_fin))

    tag = f"{arch}_{bench}"
    print(f"\n=== [{tag}] DONE in {time.time()-t_combo:.1f}s | Fresh-Aged gap: online={gap_on*100:.2f}pp, final={gap_fin*100:.2f}pp ===", flush=True)
    summary = {"gap_online": round(gap_on, 4), "gap_final": round(gap_fin, 4), "branches": {}}
    for b in branches:
        on_arr = np.array(per_branch[b]["online"])
        fin_arr = np.array(per_branch[b]["final"])
        d_on = on_arr - aged_on
        d_fin = fin_arr - aged_fin
        rec_on = float(np.mean(d_on) / gap_on) if abs(gap_on) > 1e-6 else float("nan")
        rec_fin = float(np.mean(d_fin) / gap_fin) if abs(gap_fin) > 1e-6 else float("nan")
        ci_on = float(2.776 * np.std(d_on, ddof=1) / math.sqrt(len(seeds)))
        cn = float(np.mean(per_branch[b]["cond_pre"]))
        fd = max(per_branch[b]["func_diff"]) if per_branch[b]["func_diff"] else None
        fd_str = f" | max|df|={fd:.1e}" if fd is not None else ""
        print(
            f"[{tag}] {b:14s} | on={np.mean(on_arr):.4f} (d={np.mean(d_on)*100:+6.2f}±{ci_on*100:4.2f}pp, R={rec_on*100:+6.1f}%) "
            f"| fin={np.mean(fin_arr):.4f} (R={rec_fin*100:+6.1f}%) | cond={cn:7.1f}{fd_str}",
            flush=True,
        )
        summary["branches"][b] = {
            "online_mean": round(float(np.mean(on_arr)), 4),
            "online_std": round(float(np.std(on_arr)), 4),
            "online_rec": round(rec_on, 4),
            "online_ci95_pp": round(ci_on * 100, 2),
            "final_mean": round(float(np.mean(fin_arr)), 4),
            "final_std": round(float(np.std(fin_arr)), 4),
            "final_rec": round(rec_fin, 4),
            "cond_pre": round(cn, 2),
            "max_func_diff": fd,
            "online_seeds": [round(float(x), 4) for x in on_arr],
            "final_seeds": [round(float(x), 4) for x in fin_arr],
        }
    return summary


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--combo", type=str, required=True, choices=["shallow_pmnist", "shallow_rl", "deep_pmnist", "deep_rl"])
    args = parser.parse_args()
    arch, bench = args.combo.split("_")
    X_tr, y_tr, X_te, y_te = load_mnist_gpu()
    res = run_combo(X_tr, y_tr, X_te, y_te, arch=arch, bench=bench, seeds=(0, 1, 2, 3, 4))
    out_path = f"/tmp/r4_{args.combo}.json"
    with open(out_path, "w") as f:
        json.dump(res, f, indent=2)
    print(f"SAVED {out_path}", flush=True)


if __name__ == "__main__":
    main()
