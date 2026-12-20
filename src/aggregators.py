"""Aggregation of an (m, d) tensor of uploaded parameter changes."""

import math
import time
import torch


# Median of the 3,000 standard-normalized uploads in the seed-42 clean Mean run.
# This radius stays fixed across rounds, seeds and attacks.
NORM_CLIP_REFERENCE = 0.3332323431968689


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


def agg_mean(U):
    return U.mean(dim=0)


def agg_norm_clipping(U, radius, *, diagnostics=None):
    """Project each input onto a fixed L2 ball about zero, then average."""
    if not math.isfinite(radius) or radius <= 0:
        raise ValueError("Norm clipping radius must be finite and positive.")
    # The denominator remains one for zero, interior and boundary inputs.
    factors = (U.norm(dim=1) / radius).clamp_min(1).reciprocal()
    if diagnostics is not None:
        diagnostics.update(clip_radius=float(radius), norm_clip_factors=factors.tolist())
    return (U * factors[:, None]).mean(dim=0)


def agg_median(U):
    """Coordinate median; average the middle pair for even m."""
    values = U.sort(dim=0).values
    m = len(U)
    return (values[(m - 1) // 2] + values[m // 2]) / 2


def _squared_distances(U):
    # Direct differences avoid cancellation in ||x||²+||y||²-2<x,y>.
    distances = U.new_zeros((len(U), len(U)))
    for i in range(len(U) - 1):
        values = (U[i + 1:] - U[i]).square().sum(dim=1)
        distances[i, i + 1:] = values
        distances[i + 1:, i] = values
    distances.fill_diagonal_(float("inf"))
    return distances


def _krum_scores(distances, b):
    """Sum the m-b-2 nearest OTHER squared distances for each input."""
    neighbors = len(distances) - b - 2
    if neighbors < 0:
        raise ValueError("Negative Krum neighbor count.")
    return distances.sort(dim=1).values[:, :neighbors].sum(dim=1)


def agg_krum(U, b, *, diagnostics=None):
    """Krum requires m > 2b+2; ties select the first input."""
    if b < 0 or len(U) <= 2 * b + 2:
        raise ValueError("Krum requires b >= 0 and m > 2*b + 2.")
    scores = _krum_scores(_squared_distances(U), b)
    winner = int(scores.argmin())
    if diagnostics is not None:
        diagnostics.update(selected_rows=[winner], krum_scores=scores.tolist())
    return U[winner].clone()


def agg_bulyan(U, b, *, diagnostics=None):
    """Select theta=m-2b by shrinking-pool Krum, then trim to beta=m-4b.

    The outer admissibility check applies to the original pool. Inner scores
    use m_remaining-b-2 neighbors, without the standalone Krum check.
    For b=1 the final score has zero neighbors (first remaining input wins).
    For b=0 all candidates and all coordinates are retained: ordinary mean.
    """
    m = len(U)
    if b < 0 or m < 4 * b + 3:
        raise ValueError("Bulyan requires b >= 0 and m >= 4*b + 3.")
    if b == 0:
        if diagnostics is not None:
            diagnostics.update(selected_rows=list(range(m)), bulyan_coordinate_counts=[U.size(1)] * m)
        return agg_mean(U)
    distances = _squared_distances(U)
    remaining = torch.arange(m, device=U.device)
    selected = []
    for _ in range(m - 2 * b):
        pool = distances[remaining][:, remaining]
        scores = _krum_scores(pool, b)
        if diagnostics is not None and not selected:
            diagnostics["krum_scores"] = scores.tolist()
        index = int(scores.argmin())
        selected.append(int(remaining[index]))
        remaining = torch.cat((remaining[:index], remaining[index + 1:]))
    candidates = U[selected]
    median = agg_median(candidates)
    order = (candidates - median).abs().argsort(dim=0, stable=True)
    retained = order[:m - 4 * b]
    if diagnostics is not None:
        # Count on CPU: bincount on CUDA can violate deterministic mode.
        counts = torch.bincount(retained.cpu().reshape(-1), minlength=len(selected)).tolist()
        by_row = [0] * m
        for row, count in zip(selected, counts):
            by_row[row] = count
        diagnostics.update(selected_rows=selected, bulyan_coordinate_counts=by_row)
    return candidates.gather(0, retained).mean(dim=0)


def agg_centered_clipping(U, center=None, iterations=3, radius_scale=1.0, *, diagnostics=None):
    """Iterate with one adaptive radius, fixed using distances to the initial center."""
    if not isinstance(iterations, int) or iterations < 1 or not math.isfinite(radius_scale) or radius_scale <= 0:
        raise ValueError("Expected positive clipping iterations and radius scale.")
    v = torch.zeros_like(U[0]) if center is None else center
    if v.shape != U[0].shape:
        raise ValueError("Clipping center must match one update vector.")
    residual = U - v
    norms = residual.norm(dim=1)
    radius = (agg_median(norms) * radius_scale).clamp_min(1e-8)
    if diagnostics is not None:
        diagnostics["clip_radius"] = float(radius)
    for i in range(iterations):
        if i:
            residual = U - v
            norms = residual.norm(dim=1)
        weights = (radius / (norms + 1e-8)).clamp_max(1)
        v = v + (residual * weights[:, None]).mean(dim=0)
    return v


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


def aggregate(name, U, b, *, diagnostics=None, bucket_order=None, bucket_size=1,
              center=None, clip_iterations=3, clip_radius_scale=1.0):
    """Return (aggregate, elapsed ms). Optional diagnostics use local input rows.

    Timing includes any enabled diagnostics. For isolated benchmark comparisons
    leave diagnostics disabled and synchronize the entire preprocessing pipeline.
    """
    if U.ndim != 2 or len(U) == 0 or not torch.isfinite(U).all():
        raise ValueError("Updates must be a finite, nonempty (m, d) tensor.")
    if U.is_cuda:
        torch.cuda.synchronize(U.device)
    start = time.perf_counter()
    if bucket_size != 1:
        if name not in {"median", "krum"} or bucket_order is None:
            raise ValueError("Provide a bucket permutation for bucketed median or Krum.")
        U = bucket_means(U, bucket_order, bucket_size)
        if name == "median" and len(U) <= 2 * b:
            raise ValueError("Too few buckets for a majority of honest buckets.")
    if name == "mean":
        result = agg_mean(U)
    elif name == "norm_clipping":
        result = agg_norm_clipping(U, NORM_CLIP_REFERENCE * clip_radius_scale, diagnostics=diagnostics)
    elif name == "median":
        result = agg_median(U)
    elif name == "krum":
        result = agg_krum(U, b, diagnostics=diagnostics)
    elif name == "bulyan":
        result = agg_bulyan(U, b, diagnostics=diagnostics)
    elif name == "centered_clipping":
        result = agg_centered_clipping(U, center, clip_iterations, clip_radius_scale, diagnostics=diagnostics)
    else:
        raise ValueError(f"Unknown aggregator: {name}")
    if U.is_cuda:
        torch.cuda.synchronize(U.device)
    return result, 1000 * (time.perf_counter() - start)
