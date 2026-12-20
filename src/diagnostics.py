"""Offline diagnostics only: honest identities never enter the aggregation decision."""

import math

import torch

from .aggregators import agg_krum, bucket_means, step_normalize


def _finite(values):
    """Retain valid trace measurements while making numeric overflows explicit in JSON."""
    return [v if math.isfinite(v) else None for v in values]


def _geometry(aggregate, honest_mean):
    a, h = aggregate.norm(), honest_mean.norm()
    ratio = float(a / h) if h > 1e-8 else None
    cosine = float(torch.dot(aggregate / a, honest_mean / h).clamp(-1, 1)) if a > 1e-8 and h > 1e-8 else None
    return dict(norm_ratio=ratio, cosine=cosine,
                aggregate_norm=float(a), honest_mean_norm=float(h))


def _counterfactual(config, attacked, steps, active, actual):
    """Change only scaling on the current trajectory. Never feed alternate winners back."""
    choices = {}
    identical_scales = all(e == config.e_ref for e in steps) and config.norm_cap >= 1
    for mode in ("raw", "standard", "capped"):
        if config.normalization == mode or identical_scales:
            choices[mode] = actual
            continue
        cap = config.norm_cap if mode == "capped" else None
        u = attacked if mode == "raw" else step_normalize(attacked, steps, config.e_ref, cap=cap)
        trace = {}
        agg_krum(u, config.byzantine_bound, diagnostics=trace)
        choices[mode] = active[trace["selected_rows"][0]]
    return choices


@torch.no_grad()
def round_diagnostics(config, trace, active, steps, malicious, raw, uploads, attacked,
                      inputs, mask, agg_vec, dispersion, bucket_order, target):
    """Map temporary row indices to global IDs. Per-row arrays follow active_ids."""
    out = dict(coordinate_dim=inputs.size(1), raw_norms=_finite(raw.norm(dim=1).tolist()),
               input_norms=_finite(inputs.norm(dim=1).tolist()), honest_input_dispersion=dispersion)
    out.update(_geometry(agg_vec, inputs[~mask].mean(dim=0)))
    if config.momentum_beta:
        out["smoothed_norms"] = _finite(uploads.norm(dim=1).tolist())
    if target is not None:
        factors = [1.0] * len(active)
        if config.step_norm:
            factors = [config.e_ref / count for count in steps]
            if config.normalization == "capped":
                factors = [min(config.norm_cap, factor) for factor in factors]
        # Input multiplier relative to the honest target. Also store directly
        # measured norm ratios to expose any floating point round-trip error.
        ratios = [factors[i] / factors[target] if config.attack == "whitebox_copy_raw" else 1.0
                  for i, client in enumerate(active) if client in malicious]
        target_norm = out["input_norms"][target]
        observed = [v / target_norm if v is not None and target_norm else None
                    for i, v in enumerate(out["input_norms"]) if active[i] in malicious]
        out.update(target_steps=steps[target], target_raw_norm=float(uploads[target].norm()),
                   target_input_norm=target_norm, copy_factors=ratios, observed_copy_factors=observed)
    if "krum_scores" in trace:
        out["krum_scores"] = _finite(trace["krum_scores"])
    for name in ("clip_radius", "norm_clip_factors", "bulyan_coordinate_counts"):
        if name in trace:
            out[name] = trace[name]
    if bucket_order is not None:
        size = config.bucket_size
        buckets = [[active[i] for i in bucket_order[j:j + size]] for j in range(0, len(active), size)]
        clean = [j for j, bucket in enumerate(buckets) if malicious.isdisjoint(bucket)]
        spread = None
        if clean:
            u = bucket_means(inputs, bucket_order, size)[clean]
            spread = float((u - u.mean(dim=0)).square().sum(dim=1).mean())
        out.update(buckets=buckets, clean_bucket_count=len(clean),
                   contaminated_bucket_count=len(buckets) - len(clean), clean_bucket_dispersion=spread)
        if "selected_rows" in trace:
            winner = trace["selected_rows"][0]
            out.update(selected_bucket=winner, selected_ids=buckets[winner])
    elif "selected_rows" in trace:
        out["selected_ids"] = [active[i] for i in trace["selected_rows"]]
        if config.aggregator == "krum" and config.attack in {"none", "sign_flip"}:
            out["counterfactual_krum"] = _counterfactual(config, attacked, steps, active, out["selected_ids"][0])
    return out
