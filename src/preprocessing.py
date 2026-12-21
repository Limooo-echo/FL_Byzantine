"""Step scaling and optional random buckets, before reduction by any aggregator."""

import math

import torch


NORMALIZATIONS = ("raw", "standard", "capped")
BUCKET_AGGREGATORS = ("median", "krum")


def normalize(uploads, steps, mode, e_ref=5.0, norm_cap=2.5):
    """Return one vector per client. White-box attacks target this space."""
    if mode not in NORMALIZATIONS:
        raise ValueError(f"Unknown normalization: {mode}")
    if mode == "raw":
        return uploads
    return step_normalize(uploads, steps, e_ref, cap=norm_cap if mode == "capped" else None)


def step_normalize(updates, local_steps, e_ref=5.0, cap=None):
    """Scale submitted deltas by E_ref / E_i, optionally capping the factor."""
    steps = torch.as_tensor(local_steps, dtype=updates.dtype, device=updates.device)
    if steps.shape != (len(updates),) or torch.any(steps <= 0) or e_ref <= 0:
        raise ValueError("Need one positive step count per update and positive E_ref.")
    factors = e_ref / steps[:, None]
    if cap is not None:
        if not math.isfinite(cap) or cap <= 0:
            raise ValueError("Normalization cap must be finite and positive.")
        factors = factors.clamp_max(cap)
    return updates * factors


def bucket_means(U, order, size):
    """Partition a supplied random permutation; a final short bucket uses its own size."""
    if not isinstance(size, int) or size <= 0 or sorted(order) != list(range(len(U))):
        raise ValueError("Need a positive bucket size and a permutation of the input rows.")
    shuffled = U[order]
    n = len(U) - len(U) % size
    means = shuffled[:n].reshape(n // size, size, U.size(1)).mean(dim=1)
    if n < len(U):
        means = torch.cat((means, shuffled[n:].mean(dim=0, keepdim=True)))
    return means
