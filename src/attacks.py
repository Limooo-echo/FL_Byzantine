"""Attacks act on raw uploaded changes, before server step normalization."""

import torch

from .preprocessing import step_normalize


ALIE_Z = 1.5
ATTACKS = ("none", "sign_flip", "whitebox_copy_norm", "alie", "min_max")
SUPPORTED_ATTACKS = (*ATTACKS, "whitebox_copy_raw")  # Raw replication for the older manifests.


def _inverse_scale(step_count, e_ref, norm_cap):
    """Undo server-side step normalization (including an optional cap)."""
    scale = float(step_count) / e_ref
    if norm_cap is not None:
        scale = max(scale, 1.0 / norm_cap)
    return scale


def _alie_vector(honest, z=ALIE_Z):
    """Sign-aligned ALIE variant (Baruch et al., 2019) with population standard deviation."""
    mu = honest.mean(dim=0)
    sigma = honest.std(dim=0, unbiased=False)
    return mu - z * torch.sign(mu) * sigma


def _min_max_vector(honest):
    """Closed-form Min-Max (Shejwalkar & Houmansadr, 2021) along -mu/||mu||.

    Maximizes gamma >= 0 subject to max_i ||(mu + gamma * delta_p) - u_i||_2
    <= max_{i,j} ||u_i - u_j||_2 among honest clients before bucketing.
    """
    h64 = honest.to(torch.float64)
    mu = h64.mean(dim=0)
    mu_norm = mu.norm()
    if len(h64) < 2 or mu_norm <= 1e-12:
        return (-mu).to(honest.dtype)
    d2 = h64.new_zeros(())
    for i in range(len(h64) - 1):
        row_max = (h64[i + 1:] - h64[i]).square().sum(dim=1).max()
        d2 = torch.maximum(d2, row_max)
    if d2 <= 1e-24:
        return mu.to(honest.dtype)
    delta_p = -mu / mu_norm
    # Each honest row imposes gamma² + 2 b_i gamma + ||r_i||² <= d².
    # The smallest upper root is the last point inside every ball.
    r = mu - h64
    r2 = (r * r).sum(dim=1)
    b = (r * delta_p).sum(dim=1)
    disc = (b * b + (d2 - r2).clamp_min(0.0)).clamp_min(0.0)
    gamma = (-b + torch.sqrt(disc)).min().clamp_min(0.0)
    return (mu + gamma * delta_p).to(honest.dtype)


def apply_attack(name, updates, local_steps, malicious_mask, step_norm, e_ref=5.0, *, norm_cap=None):
    """Return attacked raw uploads and the targeted honest row (or None).

    copy_norm, alie and min_max act in the normalized client space and inverse-scale
    each attacker's raw upload so all malicious inputs coincide after server
    step normalization (including a cap). copy_raw copies in raw space.
    """
    result = updates.clone()
    mask = torch.as_tensor(malicious_mask, dtype=torch.bool, device=updates.device)
    if mask.shape != (len(updates),):
        raise ValueError("Need one malicious flag per participating client.")
    if name not in SUPPORTED_ATTACKS:
        raise ValueError(f"Unknown attack: {name}")
    if name == "none" or not mask.any():
        return result, None
    if name == "sign_flip":
        result[mask] *= -5.0
        return result, None
    honest_rows = torch.where(~mask)[0]
    if not len(honest_rows):
        raise ValueError("White-box attacks require at least one honest participant.")
    in_norm_space = step_norm and name != "whitebox_copy_raw"
    inputs = step_normalize(updates, local_steps, e_ref, cap=norm_cap) if in_norm_space else updates
    honest = inputs[honest_rows]
    target = None
    if name == "alie":
        crafted = _alie_vector(honest)
    elif name == "min_max":
        crafted = _min_max_vector(honest)
    else:
        farthest = (honest - honest.mean(dim=0)).square().sum(dim=1).argmax()
        target = int(honest_rows[farthest])
        crafted = inputs[target]

    for row in torch.where(mask)[0].tolist():
        scale = _inverse_scale(local_steps[row], e_ref, norm_cap) if in_norm_space else 1.0
        result[row].copy_(crafted * scale)
    return result, target
