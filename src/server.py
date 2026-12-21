"""One server round: w_next = w + eta_s * A(B(N(uploads)))."""

from dataclasses import dataclass

import numpy as np
import torch

from .aggregators import aggregate
from .config import ExperimentConfig, derived_seed
from .preprocessing import normalize


@dataclass
class ServerStep:
    """Keep per-client inputs for post-hoc diagnostics, before any bucket averaging."""

    inputs: torch.Tensor
    bucket_order: list[int] | None = None
    trace: dict | None = None
    elapsed_ms: float | None = None
    update: torch.Tensor | None = None
    parameters: torch.Tensor | None = None  # None signals numerical divergence.


class Server:
    """Only centered clipping carries an aggregate over to the next round."""

    def __init__(self, config: ExperimentConfig):
        self.config = config
        self.center = None

    @torch.no_grad()
    def step(self, parameters, uploads, steps, round_index) -> ServerStep:
        """Process submitted vectors without client identities or an attack mask."""
        c = self.config
        inputs = normalize(uploads, steps, c.normalization, c.e_ref, c.norm_cap)
        result = ServerStep(inputs, trace={} if c.record_diagnostics else None)
        if not torch.isfinite(inputs).all():
            return result

        # Keep the original timing boundary: bucket averaging and reduction are timed together.
        if c.bucket_size > 1:
            rng = np.random.default_rng(derived_seed(c.seed, 8, round_index))
            result.bucket_order = rng.permutation(len(inputs)).tolist()
        result.update, result.elapsed_ms = aggregate(
            c.aggregator, inputs, c.byzantine_bound,
            bucket_order=result.bucket_order, bucket_size=c.bucket_size,
            center=self.center, clip_iterations=c.clip_iterations,
            clip_radius_scale=c.clip_radius_scale, diagnostics=result.trace,
        )

        candidate = parameters + c.eta_s * result.update
        if torch.isfinite(candidate).all():
            result.parameters = candidate
            if c.aggregator == "centered_clipping":
                self.center = result.update
        return result
