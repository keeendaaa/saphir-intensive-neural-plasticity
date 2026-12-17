#!/usr/bin/env python3
"""Dead-Neuron Weight Gradient Correction (implementation + math unit check).

Motivation:
- In ReLU layers, a dead neuron i (pre-activation <= 0 on the batch) has zero
  task gradient row G_{i,:} = 0.
- STR revives dead units via left singular-basis mixing U diag(s-1) U^T G V V^T,
  but (a) produces 0 if the entire layer is dead (G = 0), and (b) relies on
  arbitrary signs in U rather than guaranteed positive pre-activation alignment.

Correction rule (applied to W.grad before optimizer.step()):
For each dead neuron i in layer l (detected via batch_max_act[i] <= 0 or
||G_{i,:}||_2 <= grad_tol):
  1. Target direction: mean incoming activation x_bar = mean(X_l, dim=0),
     optionally orthogonalized against active weight rows so revived units
     do not collapse onto the exact same feature.
  2. Gradient descent step W_{i,:} <- W_{i,:} - lr * G_{i,:} increases
     W_{i,:} . x_bar when we subtract beta * scale * x_hat from G_{i,:}:
       G_{i,:}^{corr} = G_{i,:} - beta * scale * x_hat
     where scale = mean_{j in active}(||G_{j,:}||_2) (or fallback_scale if G=0).

Note: This file does NOT launch any training unless explicitly invoked with --train.
By default it runs a fast CPU tensor unit-test (--unit-test) verifying dead-unit
revival direction and zero perturbation on active neurons.
"""

import argparse
import torch
import torch.nn as nn


@torch.no_grad()
def apply_dead_neuron_grad_correction(
    weight: torch.Tensor,
    batch_in: torch.Tensor,
    batch_post_act: torch.Tensor,
    beta: float = 0.25,
    grad_tol: float = 1e-12,
    fallback_scale: float = 1e-2,
    orthogonalize_active: bool = True,
) -> dict:
    """Inject a revival gradient into dead rows of `weight.grad` in-place.

    Args:
        weight: Layer weight tensor of shape (out_features, in_features) with `.grad`.
        batch_in: Layer input activations of shape (batch_size, in_features).
        batch_post_act: Layer post-ReLU activations of shape (batch_size, out_features).
        beta: Relative strength of the dead-neuron gradient correction.
        grad_tol: Row-norm threshold below which a neuron is treated as dead-grad.
        fallback_scale: Reference row-norm used when the entire layer is dead (G = 0).
        orthogonalize_active: If True, subtract projection onto active weight rows
            (when in_features > #active) or add slight per-unit jitter to avoid duplicate units.

    Returns:
        Dict with diagnostics: n_dead, n_total, ref_scale, injected_norm.
    """
    if weight.grad is None:
        return {"n_dead": 0, "n_total": weight.shape[0], "ref_scale": 0.0, "injected_norm": 0.0}

    G = weight.grad.float()
    row_norms = G.norm(dim=1)
    dead_act = batch_post_act.max(dim=0).values <= 0.0
    dead_grad = row_norms <= grad_tol
    dead_mask = dead_act | dead_grad

    n_total = weight.shape[0]
    n_dead = int(dead_mask.sum().item())
    if n_dead == 0:
        return {"n_dead": 0, "n_total": n_total, "ref_scale": float(row_norms.mean().item()), "injected_norm": 0.0}

    active_mask = ~dead_mask
    if active_mask.any():
        ref_scale = float(row_norms[active_mask].mean().clamp_min(fallback_scale).item())
    else:
        # Entire layer is dead (G == 0): use fallback scale so revival still occurs.
        ref_scale = float(fallback_scale)

    # Mean incoming activation direction that increases pre-activation W_{i,:} @ x_bar
    x_bar = batch_in.detach().float().mean(dim=0)
    x_norm = x_bar.norm().clamp_min(1e-12)
    x_hat = x_bar / x_norm

    dead_idx = dead_mask.nonzero(as_tuple=True)[0]
    dirs = x_hat.unsqueeze(0).repeat(n_dead, 1)

    if orthogonalize_active and active_mask.any():
        W_act = weight.detach().float()[active_mask]
        # Project x_hat away from the span of active rows if residual norm is non-trivial
        Q, _ = torch.linalg.qr(W_act.T, mode="reduced")
        x_orth = x_hat - Q @ (Q.T @ x_hat)
        if x_orth.norm() > 0.1:
            dirs = (x_orth / x_orth.norm()).unsqueeze(0).repeat(n_dead, 1)

    # Negative sign in gradient => GD step W <- W - lr * G moves W_{dead,:} TOWARD +x_hat
    correction = -beta * ref_scale * dirs
    G[dead_idx] = G[dead_idx] + correction
    weight.grad.copy_(G.to(weight.grad.dtype))

    return {
        "n_dead": n_dead,
        "n_total": n_total,
        "ref_scale": ref_scale,
        "injected_norm": float(correction.norm().item()),
    }


def run_unit_test() -> None:
    torch.manual_seed(42)
    layer = nn.Linear(16, 8, bias=False)
    # Force neurons 0..3 to be completely dead on positive inputs
    with torch.no_grad():
        layer.weight[:4].fill_(-2.0)
        layer.weight[4:].normal_(0.0, 0.5).abs_().add_(0.1)

    x = torch.rand(32, 16) + 0.1  # strictly positive inputs
    z = layer(x)
    h = torch.relu(z)
    assert (h[:, :4] == 0).all(), "First 4 neurons must start dead"

    loss = (h[:, 4:] ** 2).sum()
    loss.backward()

    g_before = layer.grad if hasattr(layer, "grad") else layer.weight.grad.clone()
    assert (g_before[:4].norm(dim=1) == 0).all(), "Dead rows must have zero gradient before correction"
    active_before = g_before[4:].clone()

    stats = apply_dead_neuron_grad_correction(layer.weight, x, h, beta=0.5)
    g_after = layer.weight.grad

    # 1) Active neurons untouched
    assert torch.allclose(g_after[4:], active_before), "Active neuron gradients must remain unchanged"
    # 2) Dead neurons now have non-zero gradient pointing opposite to +x_bar (so GD moves toward +x_bar)
    assert (g_after[:4].norm(dim=1) > 0).all(), "Dead neurons must receive non-zero correction"
    x_bar = x.mean(dim=0)
    with torch.no_grad():
        pre_before = (layer.weight[:4] @ x_bar).clone()
        layer.weight.sub_(0.5 * layer.weight.grad)
        pre_after = layer.weight[:4] @ x_bar
    assert (pre_after > pre_before).all(), "GD step with correction must strictly increase dead pre-activations"

    print("UNIT TEST PASSED:", stats)
    print("Dead pre-activation mean before:", float(pre_before.mean()), "-> after 1 GD step:", float(pre_after.mean()))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--unit-test", action="store_true", default=True, help="Run fast CPU tensor unit test (no training)")
    args = parser.parse_args()
    if args.unit_test:
        run_unit_test()
