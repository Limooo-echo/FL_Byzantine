"""Aggregation of an (m, d) tensor of uploaded parameter changes."""

import time
import torch


def step_normalize(updates, local_steps, e_ref=5.0):
    """Compute u_i = (E_ref / E_i) v_i."""
    steps = torch.as_tensor(local_steps, dtype=updates.dtype, device=updates.device)
    if steps.shape != (len(updates),) or torch.any(steps <= 0) or e_ref <= 0:
        raise ValueError("Need one positive step count per update and positive E_ref.")
    return updates * (e_ref / steps[:, None])


def agg_mean(U):
    return U.mean(dim=0)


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


def _krum_index(distances, b):
    """Index minimizing the sum of m-b-2 nearest OTHER distances."""
    neighbors = len(distances) - b - 2
    if neighbors < 0:
        raise ValueError("Negative Krum neighbor count.")
    scores = distances.sort(dim=1).values[:, :neighbors].sum(dim=1)
    return int(scores.argmin())


def agg_krum(U, b):
    """Krum requires m > 2b+2; ties select the first input."""
    if b < 0 or len(U) <= 2 * b + 2:
        raise ValueError("Krum requires b >= 0 and m > 2*b + 2.")
    return U[_krum_index(_squared_distances(U), b)].clone()


def agg_bulyan(U, b):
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
        return agg_mean(U)
    distances = _squared_distances(U)
    remaining = torch.arange(m, device=U.device)
    selected = []
    for _ in range(m - 2 * b):
        pool = distances[remaining][:, remaining]
        index = _krum_index(pool, b)
        selected.append(int(remaining[index]))
        remaining = torch.cat((remaining[:index], remaining[index + 1:]))
    candidates = U[selected]
    median = agg_median(candidates)
    order = (candidates - median).abs().argsort(dim=0, stable=True)
    return candidates.gather(0, order[:m - 4 * b]).mean(dim=0)


def aggregate(name, U, b):
    """Return (aggregate, elapsed milliseconds), including GPU execution."""
    if U.ndim != 2 or len(U) == 0 or not torch.isfinite(U).all():
        raise ValueError("Updates must be a finite, nonempty (m, d) tensor.")
    if U.is_cuda:
        torch.cuda.synchronize(U.device)
    start = time.perf_counter()
    if name == "mean":
        result = agg_mean(U)
    elif name == "median":
        result = agg_median(U)
    elif name == "krum":
        result = agg_krum(U, b)
    elif name == "bulyan":
        result = agg_bulyan(U, b)
    else:
        raise ValueError(f"Unknown aggregator: {name}")
    if U.is_cuda:
        torch.cuda.synchronize(U.device)
    return result, 1000 * (time.perf_counter() - start)
