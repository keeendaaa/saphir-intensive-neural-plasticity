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
    train_ds = datasets.MNIST("/tmp/mnist", train=True, download=False)
    test_ds = datasets.MNIST("/tmp/mnist", train=False, download=False)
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


class MLP(nn.Module):
    def __init__(self, act="relu", hidden=256):
        super().__init__()
        self.fc1 = nn.Linear(784, hidden)
        self.fc2 = nn.Linear(hidden, hidden)
        self.fc3 = nn.Linear(hidden, 10)
        self.act_name = act

    def act(self, x):
        if self.act_name == "relu":
            return F.relu(x)
        elif self.act_name == "gelu":
            return F.gelu(x)
        elif self.act_name == "leaky_relu":
            return F.leaky_relu(x, 0.1)
        raise ValueError(self.act_name)

    def forward(self, x, return_acts=False):
        z1 = self.fc1(x)
        h1 = self.act(z1)
        z2 = self.fc2(h1)
        h2 = self.act(z2)
        out = self.fc3(h2)
        if return_acts:
            return out, [h1, h2], [z1, z2]
        return out

    def linear_layers(self):
        return [self.fc1, self.fc2, self.fc3]


@torch.no_grad()
def compute_spectral_stats(model):
    conds, norms = [], []
    for layer in [model.fc1, model.fc2]:
        s = torch.linalg.svdvals(layer.weight)
        conds.append((s[0] / (s[-1] + 1e-8)).item())
        norms.append(layer.weight.norm().item())
    return float(np.mean(conds)), float(np.mean(norms))


def compute_activity_stats(model, X_batch, y_batch, tau=0.01):
    """Returns (redo_dormant_ratio, grama_inactive_ratio)."""
    model.zero_grad()
    out, acts, pre_acts = model(X_batch, return_acts=True)
    for z in pre_acts:
        z.retain_grad()
    loss = F.cross_entropy(out, y_batch)
    loss.backward()

    dormant_counts, grama_counts, total = 0, 0, 0
    for h, z in zip(acts, pre_acts):
        act_mean = h.detach().abs().mean(dim=0)
        s_act = act_mean / (act_mean.mean() + 1e-12)
        dormant_counts += (s_act <= tau).sum().item()

        g_mean = z.grad.detach().abs().mean(dim=0)
        s_grad = g_mean / (g_mean.mean() + 1e-12)
        grama_counts += (s_grad <= tau).sum().item()
        total += h.shape[1]

    model.zero_grad()
    return dormant_counts / total, grama_counts / total


def reset_neurons(model, X_batch, y_batch, mode="grama", tau=0.01):
    """ReDo (activations) or ReGraMa (pre-activation gradients) neuron reset."""
    model.zero_grad()
    out, acts, pre_acts = model(X_batch, return_acts=True)
    for z in pre_acts:
        z.retain_grad()
    loss = F.cross_entropy(out, y_batch)
    loss.backward()

    pairs = [(model.fc1, model.fc2, acts[0], pre_acts[0]), (model.fc2, model.fc3, acts[1], pre_acts[1])]
    with torch.no_grad():
        for in_layer, out_layer, h, z in pairs:
            if mode == "grama":
                score = z.grad.detach().abs().mean(dim=0)
            else:
                score = h.detach().abs().mean(dim=0)
            norm_score = score / (score.mean() + 1e-12)
            mask = norm_score <= tau
            if mask.any():
                fan_in = in_layer.weight.shape[1]
                bound = 1.0 / math.sqrt(fan_in)
                in_layer.weight[mask].uniform_(-bound, bound)
                if in_layer.bias is not None:
                    in_layer.bias[mask].zero_()
                out_layer.weight[:, mask].zero_()
    model.zero_grad()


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
def scale_gradients(model, mode, alpha, eps=1e-3, active_layers=(0, 1, 2)):
    layers = model.linear_layers()
    for idx in active_layers:
        layer = layers[idx]
        W = layer.weight
        g = W.grad
        if g is None:
            continue
        if mode == "elem":
            m = (W.abs() + eps).pow(-alpha)
            m = m / (m.mean() + 1e-12)
            g.mul_(m)
        elif mode == "neuron":
            row_norm = W.norm(dim=1, keepdim=True)
            m = (row_norm + eps).pow(-alpha)
            m = m / (m.mean() + 1e-12)
            g.mul_(m)
        elif mode == "spectral":
            U, S, Vh = torch.linalg.svd(W, full_matrices=False)
            s_mult = (S + eps).pow(-alpha)
            s_mult = s_mult / (s_mult.mean() + 1e-12)
            G_proj = U.t() @ g @ Vh.t()
            delta = (s_mult.unsqueeze(1) - 1.0) * G_proj
            g.add_(U @ delta @ Vh)


def maybe_decay_adam_v_on_flip(optimizer, decay=0.5):
    for group in optimizer.param_groups:
        for p in group["params"]:
            if p.grad is None:
                continue
            state = optimizer.state.get(p)
            if not state or "exp_avg" not in state:
                continue
            flip = (p.grad * state["exp_avg"]) < 0
            if flip.any():
                state["exp_avg_sq"][flip] *= decay


def reset_adam_state(optimizer):
    for group in optimizer.param_groups:
        for p in group["params"]:
            state = optimizer.state.get(p)
            if state:
                if "exp_avg" in state:
                    state["exp_avg"].zero_()
                if "exp_avg_sq" in state:
                    state["exp_avg_sq"].zero_()
                if "step" in state:
                    if torch.is_tensor(state["step"]):
                        state["step"].zero_()
                    else:
                        state["step"] = 0


@torch.no_grad()
def eval_acc(model, X, y, batch_size=1024):
    correct = 0
    for i in range(0, len(X), batch_size):
        preds = model(X[i:i+batch_size]).argmax(dim=1)
        correct += (preds == y[i:i+batch_size]).sum().item()
    return correct / len(X)


def is_window_active(window, epoch, n_epochs):
    if window == "all":
        return True
    if window.startswith("first_"):
        return epoch < int(window.split("_")[1])
    if window.startswith("last_"):
        return epoch >= (n_epochs - int(window.split("_")[1]))
    return False


def run_benchmark(
    X_tr_all, y_tr_all, X_te_all, y_te_all,
    benchmark="permuted",
    method="adam",
    seed=0,
    act="relu",
    lr=1e-3,
    n_tasks=50,
    n_epochs=8,
    batch_size=256,
    alpha=0.5,
    window="first_2",
    active_layers=(0, 1, 2),
    adamo_lam=1e-2,
    reset_tau=0.01,
    v_mode="none",
    log_inner_tasks=(),
):
    set_seed(seed)
    model = MLP(act=act, hidden=256).to(DEVICE)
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
    inner_logs = {}

    for t in range(n_tasks):
        if benchmark in ("permuted", "cyclic"):
            p = perms[t]
            X_tr, y_tr = X_tr_base[:, p], y_tr_base
            X_te, y_te = X_te_base[:, p], y_te_base
        else:
            X_tr, y_tr = X_tr_base, rand_labels[t]
            X_te, y_te = X_tr, y_tr

        if t > 0 and v_mode == "reset_switch":
            reset_adam_state(opt)

        if t in log_inner_tasks:
            inner_logs[t] = []

        for ep in range(n_epochs):
            idx = torch.randperm(len(X_tr), device=DEVICE)
            win_on = is_window_active(window, ep, n_epochs)
            for i in range(0, len(X_tr), batch_size):
                b = idx[i:i+batch_size]
                xb, yb = X_tr[b], y_tr[b]
                opt.zero_grad(set_to_none=True)
                loss = F.cross_entropy(model(xb), yb)
                loss.backward()

                if v_mode == "flip_decay" and win_on:
                    maybe_decay_adam_v_on_flip(opt, decay=0.5)

                if method in ("elem", "neuron", "spectral") and win_on:
                    scale_gradients(model, mode=method, alpha=alpha, active_layers=active_layers)

                opt.step()

                if method == "adamo" and win_on:
                    apply_adamo_step(model, lr_iso=lr, lam=adamo_lam)

            if t in log_inner_tasks and (ep < 6 or ep == n_epochs - 1):
                cn, wn = compute_spectral_stats(model)
                ep_acc = eval_acc(model, X_te, y_te)
                inner_logs[t].append({"ep": ep, "acc": round(ep_acc, 4), "cond": round(cn, 2), "norm": round(wn, 3)})

        if method == "regrama":
            reset_neurons(model, X_tr[:512], y_tr[:512], mode="grama", tau=reset_tau)
        elif method == "redo":
            reset_neurons(model, X_tr[:512], y_tr[:512], mode="redo", tau=reset_tau)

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
        "accs": accs,
        "first5_acc": round(float(np.mean(accs[:5])), 4),
        "last5_acc": round(float(np.mean(accs[-5:])), 4),
        "mean_acc": round(float(np.mean(accs)), 4),
        "retention_last": round(float(np.mean(retentions[-10:])), 4) if retentions else None,
        "dead_relus": dead_relus,
        "grama_inacts": grama_inacts,
        "cond_nums": cond_nums,
        "w_norms": w_norms,
        "inner_logs": inner_logs,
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
        "mean_std": round(float(np.std([r["mean_acc"] for r in runs])), 4),
        "drop": round(float(np.mean([r["first5_acc"] - r["last5_acc"] for r in runs])), 4),
        "final_dead_relu": round(float(np.mean([r["dead_relus"][-1] for r in runs])), 4),
        "final_grama": round(float(np.mean([r["grama_inacts"][-1] for r in runs])), 4),
        "final_cond": round(float(np.mean([r["cond_nums"][-1] for r in runs])), 2),
        "final_norm": round(float(np.mean([r["w_norms"][-1] for r in runs])), 3),
        "retention_last": round(float(np.mean([r["retention_last"] for r in runs])), 4) if runs[0]["retention_last"] is not None else None,
        "retention_std": round(float(np.std([r["retention_last"] for r in runs])), 4) if runs[0]["retention_last"] is not None else None,
        "time_s": round(dt, 1),
        "accs_curve": [round(float(x), 4) for x in np.mean([r["accs"] for r in runs], axis=0)],
        "inner_logs_s0": runs[0]["inner_logs"],
    }


def build_jobs():
    jobs = []
    rl_cfg = dict(benchmark="random_label", n_tasks=30, n_epochs=35, batch_size=256, lr=1e-3, seeds=(0, 1, 2))
    pm_cfg = dict(benchmark="permuted", n_tasks=50, n_epochs=8, batch_size=256, lr=1e-3, seeds=(0, 1, 2))
    cyc_cfg = dict(benchmark="cyclic", n_tasks=50, n_epochs=6, batch_size=256, lr=1e-3, seeds=(0, 1, 2))

    # EXP 1: H1 + H3 + Baselines on Random-Label MNIST (ReLU)
    jobs.append(("H1_H3_RL_ReLU", "Adam", dict(method="adam", **rl_cfg)))
    jobs.append(("H1_H3_RL_ReLU", "AdamO_lam1e-2", dict(method="adamo", adamo_lam=1e-2, window="all", **rl_cfg)))
    jobs.append(("H1_H3_RL_ReLU", "ReGraMa_tau0.01", dict(method="regrama", reset_tau=0.01, **rl_cfg)))
    jobs.append(("H1_H3_RL_ReLU", "ReDo_tau0.01", dict(method="redo", reset_tau=0.01, **rl_cfg)))
    for alpha in (0.25, 0.5, 1.0):
        jobs.append(("H1_H3_RL_ReLU", f"H1_Elem_a{alpha}_f5", dict(method="elem", alpha=alpha, window="first_5", **rl_cfg)))
        jobs.append(("H1_H3_RL_ReLU", f"H1_Neuron_a{alpha}_f5", dict(method="neuron", alpha=alpha, window="first_5", **rl_cfg)))
    for alpha in (0.5, 1.0):
        jobs.append(("H1_H3_RL_ReLU", f"H3_Spectral_a{alpha}_f5", dict(method="spectral", alpha=alpha, window="first_5", **rl_cfg)))
        jobs.append(("H1_H3_RL_ReLU", f"H3_Spectral_a{alpha}_all", dict(method="spectral", alpha=alpha, window="all", **rl_cfg)))

    # EXP 1b: GELU control
    rl_gelu = dict(rl_cfg, act="gelu")
    jobs.append(("H1_H3_RL_GELU", "Adam", dict(method="adam", **rl_gelu)))
    jobs.append(("H1_H3_RL_GELU", "AdamO_lam1e-2", dict(method="adamo", adamo_lam=1e-2, window="all", **rl_gelu)))
    jobs.append(("H1_H3_RL_GELU", "H1_Elem_a0.5_f5", dict(method="elem", alpha=0.5, window="first_5", **rl_gelu)))
    jobs.append(("H1_H3_RL_GELU", "H1_Neuron_a0.5_f5", dict(method="neuron", alpha=0.5, window="first_5", **rl_gelu)))
    jobs.append(("H1_H3_RL_GELU", "H3_Spectral_a0.5_f5", dict(method="spectral", alpha=0.5, window="first_5", **rl_gelu)))

    # EXP 2: Permuted MNIST (ReLU)
    jobs.append(("H1_H3_PM_ReLU", "Adam", dict(method="adam", **pm_cfg)))
    jobs.append(("H1_H3_PM_ReLU", "AdamO_lam1e-2", dict(method="adamo", adamo_lam=1e-2, window="all", **pm_cfg)))
    jobs.append(("H1_H3_PM_ReLU", "ReGraMa_tau0.01", dict(method="regrama", reset_tau=0.01, **pm_cfg)))
    jobs.append(("H1_H3_PM_ReLU", "ReDo_tau0.01", dict(method="redo", reset_tau=0.01, **pm_cfg)))
    for alpha in (0.25, 0.5, 1.0):
        jobs.append(("H1_H3_PM_ReLU", f"H1_Elem_a{alpha}_f2", dict(method="elem", alpha=alpha, window="first_2", **pm_cfg)))
        jobs.append(("H1_H3_PM_ReLU", f"H1_Neuron_a{alpha}_f2", dict(method="neuron", alpha=alpha, window="first_2", **pm_cfg)))
    for alpha in (0.5, 1.0):
        jobs.append(("H1_H3_PM_ReLU", f"H3_Spectral_a{alpha}_f2", dict(method="spectral", alpha=alpha, window="first_2", **pm_cfg)))
        jobs.append(("H1_H3_PM_ReLU", f"H3_Spectral_a{alpha}_all", dict(method="spectral", alpha=alpha, window="all", **pm_cfg)))

    # EXP 3: H2 Transition Shock Window Ablation
    h2_cfg = dict(rl_cfg, log_inner_tasks=(0, 14, 29))
    for win in ("first_2", "first_5", "all", "last_5"):
        jobs.append(("H2_Window_RL", f"H1_Neuron_a0.5_{win}", dict(method="neuron", alpha=0.5, window=win, **h2_cfg)))
        jobs.append(("H2_Window_RL", f"H1_Elem_a0.5_{win}", dict(method="elem", alpha=0.5, window=win, **h2_cfg)))
        jobs.append(("H2_Window_RL", f"AdamO_{win}", dict(method="adamo", adamo_lam=1e-2, window=win, **h2_cfg)))

    # EXP 4: H4 Adam v_t inertia 2x2
    for v_mode in ("none", "reset_switch", "flip_decay"):
        jobs.append(("H4_AdamV_RL", f"Adam_v={v_mode}", dict(method="adam", v_mode=v_mode, window="first_5", **rl_cfg)))
        jobs.append(("H4_AdamV_RL", f"H1_Neuron_v={v_mode}", dict(method="neuron", alpha=0.5, v_mode=v_mode, window="first_5", **rl_cfg)))
        jobs.append(("H4_AdamV_PM", f"Adam_v={v_mode}", dict(method="adam", v_mode=v_mode, window="first_2", **pm_cfg)))
        jobs.append(("H4_AdamV_PM", f"H1_Neuron_v={v_mode}", dict(method="neuron", alpha=0.5, v_mode=v_mode, window="first_2", **pm_cfg)))

    # EXP 5: H5 Layer-wise asymmetry
    for lname, layers in [("L0_only", (0,)), ("L1_only", (1,)), ("Head_only", (2,)), ("All", (0, 1, 2))]:
        jobs.append(("H5_Layers_PM", f"H1_Neuron_{lname}", dict(method="neuron", alpha=0.5, window="first_2", active_layers=layers, **pm_cfg)))
        jobs.append(("H5_Layers_RL", f"H1_Neuron_{lname}", dict(method="neuron", alpha=0.5, window="first_5", active_layers=layers, **rl_cfg)))

    # EXP 6: H6 Pareto (Cyclic Permuted MNIST)
    jobs.append(("H6_Pareto_Cyclic", "Adam", dict(method="adam", **cyc_cfg)))
    jobs.append(("H6_Pareto_Cyclic", "AdamO_lam5e-3", dict(method="adamo", adamo_lam=5e-3, window="all", **cyc_cfg)))
    jobs.append(("H6_Pareto_Cyclic", "AdamO_lam2e-2", dict(method="adamo", adamo_lam=2e-2, window="all", **cyc_cfg)))
    jobs.append(("H6_Pareto_Cyclic", "ReGraMa_tau0.01", dict(method="regrama", reset_tau=0.01, **cyc_cfg)))
    jobs.append(("H6_Pareto_Cyclic", "ReGraMa_tau0.05", dict(method="regrama", reset_tau=0.05, **cyc_cfg)))
    jobs.append(("H6_Pareto_Cyclic", "H1_Neuron_a0.5_f2", dict(method="neuron", alpha=0.5, window="first_2", **cyc_cfg)))
    jobs.append(("H6_Pareto_Cyclic", "H1_Neuron_a1.0_f2", dict(method="neuron", alpha=1.0, window="first_2", **cyc_cfg)))
    jobs.append(("H6_Pareto_Cyclic", "H1_Elem_a0.5_f2", dict(method="elem", alpha=0.5, window="first_2", **cyc_cfg)))
    jobs.append(("H6_Pareto_Cyclic", "H3_Spectral_a0.5_f2", dict(method="spectral", alpha=0.5, window="first_2", **cyc_cfg)))
    jobs.append(("H6_Pareto_Cyclic", "H3_Spectral_a1.0_all", dict(method="spectral", alpha=1.0, window="all", **cyc_cfg)))
    return jobs


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--shard", type=int, default=0)
    parser.add_argument("--num_shards", type=int, default=1)
    args = parser.parse_args()

    X_tr, y_tr, X_te, y_te = load_mnist_gpu()
    jobs = build_jobs()
    my_jobs = [j for idx, j in enumerate(jobs) if idx % args.num_shards == args.shard]
    print(f"[Shard {args.shard}/{args.num_shards}] Running {len(my_jobs)}/{len(jobs)} jobs on {torch.cuda.get_device_name(0)}", flush=True)

    results = {}
    t0 = time.time()
    for section, name, kw in my_jobs:
        res = run_multi_seed(X_tr, y_tr, X_te, y_te, **kw)
        results.setdefault(section, {})[name] = res
        ret_str = f" | ret={res['retention_last']:.4f}" if res["retention_last"] is not None else ""
        print(
            f"[S{args.shard}][{section}] {name:26s} | f5={res['first5_mean']:.4f} l5={res['last5_mean']:.4f}±{res['last5_std']:.4f} "
            f"mean={res['mean_acc']:.4f} | dead={res['final_dead_relu']:.3f} grama={res['final_grama']:.3f} "
            f"cond={res['final_cond']:.1f} norm={res['final_norm']:.2f}{ret_str} ({res['time_s']}s)",
            flush=True,
        )

    out_path = f"/tmp/results_shard_{args.shard}.json"
    with open(out_path, "w") as f:
        json.dump(results, f)
    print(f"[Shard {args.shard}] DONE in {time.time()-t0:.1f}s -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
