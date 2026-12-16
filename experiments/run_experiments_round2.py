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
    test_ds = datasets.MNIST("/tmp/mnist", train=False, download=True)
    X_tr = train_ds.data.float().view(-1, 784) / 255.0
    y_tr = train_ds.targets.long()
    X_te = test_ds.data.float().view(-1, 784) / 255.0
    y_te = test_ds.targets.long()
    mean, std = X_tr.mean(), X_tr.std()
    X_tr = ((X_tr - mean) / std).to(DEVICE)
    y_tr = y_tr.to(DEVICE)
    X_te = ((X_te - mean) / std).to(DEVICE)
    y_te = y_te.to(DEVICE)
    return X_tr, y_tr, X_te, y_te


class DeepMLP(nn.Module):
    def __init__(self, act="relu", hidden=256, n_hidden=2):
        super().__init__()
        self.act_name = act
        layers = [nn.Linear(784, hidden)]
        for _ in range(n_hidden - 1):
            layers.append(nn.Linear(hidden, hidden))
        layers.append(nn.Linear(hidden, 10))
        self.layers = nn.ModuleList(layers)

    def act(self, x):
        if self.act_name == "relu":
            return F.relu(x)
        elif self.act_name == "gelu":
            return F.gelu(x)
        raise ValueError(self.act_name)

    def forward(self, x, return_acts=False):
        acts, pre_acts = [], []
        h = x
        for layer in self.layers[:-1]:
            z = layer(h)
            h = self.act(z)
            if return_acts:
                pre_acts.append(z)
                acts.append(h)
        out = self.layers[-1](h)
        if return_acts:
            return out, acts, pre_acts
        return out

    def linear_layers(self):
        return list(self.layers)


@torch.no_grad()
def compute_spectral_stats(model):
    conds, norms = [], []
    for layer in model.layers[:-1]:
        s = torch.linalg.svdvals(layer.weight)
        conds.append((s[0] / (s[-1] + 1e-8)).item())
        norms.append(layer.weight.norm().item())
    return float(np.mean(conds)), float(np.mean(norms))


def compute_activity_stats(model, X_batch, y_batch, tau=0.01):
    model.zero_grad()
    out, acts, pre_acts = model(X_batch, return_acts=True)
    for z in pre_acts:
        z.retain_grad()
    loss = F.cross_entropy(out, y_batch)
    loss.backward()
    dormant, grama, total = 0, 0, 0
    for h, z in zip(acts, pre_acts):
        a = h.detach().abs().mean(dim=0)
        dormant += ((a / (a.mean() + 1e-12)) <= tau).sum().item()
        g = z.grad.detach().abs().mean(dim=0)
        grama += ((g / (g.mean() + 1e-12)) <= tau).sum().item()
        total += h.shape[1]
    model.zero_grad()
    return dormant / total, grama / total


@torch.no_grad()
def apply_adamo_step(model, lr_iso, lam):
    for layer in model.linear_layers():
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
def scale_spectral_grad(model, alpha, eps=1e-3, active_layers=None):
    layers = model.linear_layers()
    idxs = range(len(layers)) if active_layers is None else active_layers
    for idx in idxs:
        layer = layers[idx]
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


def run_benchmark(
    X_tr_all, y_tr_all, X_te_all, y_te_all,
    benchmark="random_label",
    seed=0,
    act="relu",
    n_hidden=2,
    lr=1e-3,
    weight_decay=0.0,
    n_tasks=30,
    n_epochs=35,
    batch_size=256,
    spec_alpha=0.0,      # 0.0 = off; >0 recruit small sigma; <0 anti-control!
    spec_window="none",  # "none", "first_5", "first_2", "all", "auto_trigger"
    spec_layers=None,    # None = all layers, or tuple of indices
    adamo_lam=0.0,       # 0.0 = off; >0 = decoupled AdamO every step
    trigger_epochs=5,    # for auto_trigger: how many epochs to keep spec active
):
    set_seed(seed)
    model = DeepMLP(act=act, hidden=256, n_hidden=n_hidden).to(DEVICE)
    if weight_decay > 0.0:
        opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    else:
        opt = torch.optim.Adam(model.parameters(), lr=lr)

    rng = np.random.RandomState(1000 + seed)
    if benchmark == "permuted":
        n_train, n_test = 10000, 2000
        perms = [torch.tensor(rng.permutation(784), device=DEVICE) for _ in range(n_tasks)]
        X_tr_base, y_tr_base = X_tr_all[:n_train], y_tr_all[:n_train]
        X_te_base, y_te_base = X_te_all[:n_test], y_te_all[:n_test]
    elif benchmark == "random_label":
        n_train = 2000
        X_tr_base = X_tr_all[:n_train]
        rand_labels = [torch.tensor(rng.randint(0, 10, size=n_train), dtype=torch.long, device=DEVICE) for _ in range(n_tasks)]
    elif benchmark == "cyclic":
        n_train, n_test, n_unique = 8000, 1000, 10
        base_perms = [torch.tensor(rng.permutation(784), device=DEVICE) for _ in range(n_unique)]
        perms = [base_perms[t % n_unique] for t in range(n_tasks)]
        X_tr_base, y_tr_base = X_tr_all[:n_train], y_tr_all[:n_train]
        X_te_base, y_te_base = X_te_all[:n_test], y_te_all[:n_test]
    else:
        raise ValueError(benchmark)

    accs, retentions, dead_relus, grama_inacts, cond_nums, w_norms = [], [], [], [], [], []
    # Auto-trigger state (task-agnostic!)
    ema_loss = None
    ema_var = 0.01
    trigger_left = 0
    trigger_fires = 0

    for t in range(n_tasks):
        if benchmark in ("permuted", "cyclic"):
            p = perms[t]
            X_tr, y_tr = X_tr_base[:, p], y_tr_base
            X_te, y_te = X_te_base[:, p], y_te_base
        else:
            X_tr, y_tr = X_tr_base, rand_labels[t]
            X_te, y_te = X_tr, y_tr

        for ep in range(n_epochs):
            for _l in model.linear_layers():
                if hasattr(_l, "_svd_cache"):
                    delattr(_l, "_svd_cache")

            # Determine if spectral recruiting is active this epoch
            if spec_alpha == 0.0 or spec_window == "none":
                spec_on = False
            elif spec_window == "all":
                spec_on = True
            elif spec_window.startswith("first_"):
                spec_on = ep < int(spec_window.split("_")[1])
            elif spec_window == "auto_trigger":
                # Check loss on first minibatch before updating
                with torch.no_grad():
                    probe_loss = F.cross_entropy(model(X_tr[:batch_size]), y_tr[:batch_size]).item()
                if ema_loss is None:
                    ema_loss = probe_loss
                else:
                    if probe_loss > ema_loss + 2.0 * math.sqrt(ema_var + 1e-4) and trigger_left == 0:
                        trigger_left = trigger_epochs
                        trigger_fires += 1
                    diff = probe_loss - ema_loss
                    ema_loss = 0.9 * ema_loss + 0.1 * probe_loss
                    ema_var = 0.9 * ema_var + 0.1 * (diff * diff)
                spec_on = trigger_left > 0
                if trigger_left > 0:
                    trigger_left -= 1
            else:
                spec_on = False

            idx = torch.randperm(len(X_tr), device=DEVICE)
            for i in range(0, len(X_tr), batch_size):
                b = idx[i:i+batch_size]
                xb, yb = X_tr[b], y_tr[b]
                opt.zero_grad(set_to_none=True)
                loss = F.cross_entropy(model(xb), yb)
                loss.backward()
                if spec_on:
                    scale_spectral_grad(model, alpha=spec_alpha, active_layers=spec_layers)
                opt.step()
                if adamo_lam > 0.0:
                    apply_adamo_step(model, lr_iso=lr, lam=adamo_lam)

        cur_acc = eval_acc(model, X_te, y_te)
        accs.append(round(cur_acc, 4))

        if benchmark == "cyclic":
            seen = min(t + 1, 10)
            ret = np.mean([eval_acc(model, X_te_base[:, base_perms[k]], y_te_base) for k in range(seen)])
            retentions.append(round(float(ret), 4))

        if t % 5 == 0 or t == n_tasks - 1:
            dr, gi = compute_activity_stats(model, X_tr[:512], y_tr[:512], tau=0.01)
            cn, wn = compute_spectral_stats(model)
            dead_relus.append(round(dr, 4))
            grama_inacts.append(round(gi, 4))
            cond_nums.append(round(cn, 2))
            w_norms.append(round(wn, 3))

    return {
        "first5_acc": round(float(np.mean(accs[:5])), 4),
        "last5_acc": round(float(np.mean(accs[-5:])), 4),
        "mean_acc": round(float(np.mean(accs)), 4),
        "retention_last": round(float(np.mean(retentions[-10:])), 4) if retentions else None,
        "dead_relus": dead_relus,
        "grama_inacts": grama_inacts,
        "cond_nums": cond_nums,
        "w_norms": w_norms,
        "trigger_fires": trigger_fires,
    }


def run_multi_seed(X_tr, y_tr, X_te, y_te, seeds=(0, 1, 2), **kwargs):
    t0 = time.time()
    runs = [run_benchmark(X_tr, y_tr, X_te, y_te, seed=s, **kwargs) for s in seeds]
    dt = time.time() - t0
    return {
        "first5_mean": round(float(np.mean([r["first5_acc"] for r in runs])), 4),
        "last5_mean": round(float(np.mean([r["last5_acc"] for r in runs])), 4),
        "last5_std": round(float(np.std([r["last5_acc"] for r in runs])), 4),
        "mean_acc": round(float(np.mean([r["mean_acc"] for r in runs])), 4),
        "final_dead_relu": round(float(np.mean([r["dead_relus"][-1] for r in runs])), 4),
        "final_grama": round(float(np.mean([r["grama_inacts"][-1] for r in runs])), 4),
        "final_cond": round(float(np.mean([r["cond_nums"][-1] for r in runs])), 2),
        "final_norm": round(float(np.mean([r["w_norms"][-1] for r in runs])), 3),
        "retention_last": round(float(np.mean([r["retention_last"] for r in runs])), 4) if runs[0]["retention_last"] is not None else None,
        "trigger_fires": round(float(np.mean([r["trigger_fires"] for r in runs])), 1),
        "time_s": round(dt, 1),
    }


def build_jobs():
    jobs = []
    rl = dict(benchmark="random_label", n_tasks=30, n_epochs=35, batch_size=256, lr=1e-3, seeds=(0, 1, 2))
    pm = dict(benchmark="permuted", n_tasks=50, n_epochs=8, batch_size=256, lr=1e-3, seeds=(0, 1, 2))
    cyc = dict(benchmark="cyclic", n_tasks=50, n_epochs=6, batch_size=256, lr=1e-3, seeds=(0, 1, 2))

    # H7: Hybrid (H3_Spectral first_K + soft AdamO / AdamW) on RL (ReLU + GELU), PM, Cyclic
    for lam in (2e-3, 5e-3, 1e-2):
        jobs.append(("H7_Hybrid_RL_ReLU", f"AdamO_lam{lam}", dict(adamo_lam=lam, **rl)))
        jobs.append(("H7_Hybrid_RL_ReLU", f"Hybrid_S1.0f5_AO{lam}", dict(spec_alpha=1.0, spec_window="first_5", adamo_lam=lam, **rl)))
    jobs.append(("H7_Hybrid_RL_ReLU", "AdamW_wd1e-2", dict(weight_decay=1e-2, **rl)))
    jobs.append(("H7_Hybrid_RL_ReLU", "Hybrid_S1.0f5_WD1e-2", dict(spec_alpha=1.0, spec_window="first_5", weight_decay=1e-2, **rl)))

    # H7 on GELU
    rl_g = dict(rl, act="gelu")
    jobs.append(("H7_Hybrid_RL_GELU", "AdamO_lam1e-2", dict(adamo_lam=1e-2, **rl_g)))
    jobs.append(("H7_Hybrid_RL_GELU", "Hybrid_S1.0f5_AO5e-3", dict(spec_alpha=1.0, spec_window="first_5", adamo_lam=5e-3, **rl_g)))
    jobs.append(("H7_Hybrid_RL_GELU", "Hybrid_S1.0f5_AO1e-2", dict(spec_alpha=1.0, spec_window="first_5", adamo_lam=1e-2, **rl_g)))

    # H7 on Permuted MNIST
    for lam in (5e-3, 1e-2):
        jobs.append(("H7_Hybrid_PM_ReLU", f"AdamO_lam{lam}", dict(adamo_lam=lam, **pm)))
        jobs.append(("H7_Hybrid_PM_ReLU", f"Hybrid_S1.0f2_AO{lam}", dict(spec_alpha=1.0, spec_window="first_2", adamo_lam=lam, **pm)))
    jobs.append(("H7_Hybrid_PM_ReLU", "Hybrid_S0.5f2_AO1e-2", dict(spec_alpha=0.5, spec_window="first_2", adamo_lam=1e-2, **pm)))

    # H7 on Cyclic Permuted MNIST (Pareto)
    jobs.append(("H7_Hybrid_Cyclic", "Hybrid_S0.5f2_AO5e-3", dict(spec_alpha=0.5, spec_window="first_2", adamo_lam=5e-3, **cyc)))
    jobs.append(("H7_Hybrid_Cyclic", "Hybrid_S1.0f2_AO5e-3", dict(spec_alpha=1.0, spec_window="first_2", adamo_lam=5e-3, **cyc)))

    # H8: Layer-wise asymmetry for H3_Spectral (RL vs PM)
    for lname, lyrs in [("L0_only", (0,)), ("L1_only", (1,)), ("Head_only", (2,)), ("Hidden_L0L1", (0, 1)), ("All", (0, 1, 2))]:
        jobs.append(("H8_SpecLayers_RL", f"Spec1.0f5_{lname}", dict(spec_alpha=1.0, spec_window="first_5", spec_layers=lyrs, **rl)))
        jobs.append(("H8_SpecLayers_PM", f"Spec1.0f2_{lname}", dict(spec_alpha=1.0, spec_window="first_2", spec_layers=lyrs, **pm)))

    # H9: Sign-inversion causality control (alpha = -1.0, -0.5, 0.0, 0.5, 1.0, 1.5, 2.0) on RL
    for a in (-1.0, -0.5, 0.0, 0.5, 1.0, 1.5, 2.0):
        jobs.append(("H9_AlphaCurve_RL", f"Spec_alpha={a:+.1f}_f5", dict(spec_alpha=a, spec_window="first_5" if a != 0.0 else "none", **rl)))

    # H10: Depth scaling (n_hidden = 2, 4, 6) on RL
    for d in (4, 6):
        rl_d = dict(rl, n_hidden=d)
        jobs.append(("H10_Depth_RL", f"Depth{d}_Adam", dict(**rl_d)))
        jobs.append(("H10_Depth_RL", f"Depth{d}_AdamO1e-2", dict(adamo_lam=1e-2, **rl_d)))
        jobs.append(("H10_Depth_RL", f"Depth{d}_Spec1.0f5", dict(spec_alpha=1.0, spec_window="first_5", **rl_d)))
        jobs.append(("H10_Depth_RL", f"Depth{d}_Hybrid_S1f5_AO1e-2", dict(spec_alpha=1.0, spec_window="first_5", adamo_lam=1e-2, **rl_d)))

    # H11: Task-agnostic auto-trigger (no task boundary knowledge!)
    jobs.append(("H11_AutoTrigger_RL", "Spec1.0_AutoTrigger", dict(spec_alpha=1.0, spec_window="auto_trigger", trigger_epochs=5, **rl)))
    jobs.append(("H11_AutoTrigger_RL", "Hybrid_AutoTrigger_AO5e-3", dict(spec_alpha=1.0, spec_window="auto_trigger", trigger_epochs=5, adamo_lam=5e-3, **rl)))
    jobs.append(("H11_AutoTrigger_RL", "Hybrid_AutoTrigger_AO1e-2", dict(spec_alpha=1.0, spec_window="auto_trigger", trigger_epochs=5, adamo_lam=1e-2, **rl)))
    return jobs


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--shard", type=int, default=0)
    parser.add_argument("--num_shards", type=int, default=1)
    args = parser.parse_args()

    X_tr, y_tr, X_te, y_te = load_mnist_gpu()
    jobs = build_jobs()
    my_jobs = [j for idx, j in enumerate(jobs) if idx % args.num_shards == args.shard]
    print(f"[R2 Shard {args.shard}/{args.num_shards}] Running {len(my_jobs)}/{len(jobs)} jobs on {torch.cuda.get_device_name(0)}", flush=True)

    t0 = time.time()
    for section, name, kw in my_jobs:
        res = run_multi_seed(X_tr, y_tr, X_te, y_te, **kw)
        ret_str = f" | ret={res['retention_last']:.4f}" if res["retention_last"] is not None else ""
        trg_str = f" | fires={res['trigger_fires']}" if kw.get("spec_window") == "auto_trigger" else ""
        print(
            f"[R2S{args.shard}][{section}] {name:28s} | f5={res['first5_mean']:.4f} l5={res['last5_mean']:.4f}±{res['last5_std']:.4f} "
            f"mean={res['mean_acc']:.4f} | dead={res['final_dead_relu']:.3f} grama={res['final_grama']:.3f} "
            f"cond={res['final_cond']:.1f} norm={res['final_norm']:.2f}{ret_str}{trg_str} ({res['time_s']}s)",
            flush=True,
        )
    print(f"[R2 Shard {args.shard}] DONE in {time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
