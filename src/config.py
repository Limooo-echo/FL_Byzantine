"""Validated experiment settings. Keep the serialized fields stable for archive IDs."""

from dataclasses import dataclass

import numpy as np

from .aggregators import AGGREGATORS
from .attacks import SUPPORTED_ATTACKS
from .preprocessing import BUCKET_AGGREGATORS, NORMALIZATIONS


@dataclass
class ExperimentConfig:
    data_dir: str = "data"
    partition_type: str = "iid"
    alpha: float = 0.5
    system_mode: str = "homo"
    step_norm: bool = False
    dropout_k: int = 0
    attack: str = "none"
    num_malicious: int = 0
    byzantine_bound: int = 6
    aggregator: str = "mean"
    num_clients: int = 30
    num_rounds: int = 100
    batch_size: int = 64
    eta_l: float = 0.01
    eta_s: float = 1.0
    e_ref: float = 5.0
    seed: int = 42
    zeta_eval_every: int = 10
    device: str = "cpu"
    # None keeps legacy dataclasses.replace(..., step_norm=True) working.
    norm_mode: str | None = None
    norm_cap: float = 2.5
    bucket_size: int = 1
    momentum_beta: float = 0.0
    clip_iterations: int = 3
    clip_radius_scale: float = 1.0
    record_diagnostics: bool = False

    @property
    def normalization(self):
        return self.norm_mode or ("standard" if self.step_norm else "raw")

    def __post_init__(self):
        choices = {"partition_type": {"iid", "dirichlet"}, "system_mode": {"homo", "hetero"},
                   "attack": SUPPORTED_ATTACKS,
                   "aggregator": AGGREGATORS,
                   "norm_mode": (None, *NORMALIZATIONS)}
        for name, allowed in choices.items():
            if getattr(self, name) not in allowed:
                raise ValueError(f"Invalid {name}: {getattr(self, name)}")
        if self.norm_mode is not None:
            self.step_norm = self.norm_mode != "raw"
        if self.bucket_size not in (1, 2) or not isinstance(self.bucket_size, int):
            raise ValueError("Only singleton inputs and two-client buckets are supported.")
        if self.bucket_size > 1 and self.aggregator not in BUCKET_AGGREGATORS:
            raise ValueError("Bucketing requires Krum or Median.")
        if not 0 <= self.momentum_beta < 1:
            raise ValueError("Expected momentum_beta in [0, 1).")
        if not isinstance(self.clip_iterations, int) or self.clip_iterations < 1:
            raise ValueError("Expected a positive number of clipping iterations.")
        if not all(np.isfinite(x) and x > 0 for x in (self.norm_cap, self.clip_radius_scale)):
            raise ValueError("Expected positive, finite norm cap and clipping scale.")
        if min(self.num_clients, self.num_rounds, self.batch_size, self.zeta_eval_every) <= 0:
            raise ValueError("Counts and checkpoint interval must be positive.")
        if not 0 <= self.num_malicious <= self.byzantine_bound < self.num_clients:
            raise ValueError("Require 0 <= f <= b < N.")
        if not 0 <= self.dropout_k < self.num_clients - self.num_malicious:
            raise ValueError("Dropout must leave at least one honest participant.")
        if min(self.eta_l, self.eta_s, self.e_ref, self.alpha) <= 0:
            raise ValueError("Learning rates, reference steps and alpha must be positive.")
        if self.system_mode == "hetero" and self.num_clients % 3:
            raise ValueError("Heterogeneous steps require N divisible by 3.")
        m = (self.num_clients - self.dropout_k + self.bucket_size - 1) // self.bucket_size
        if self.bucket_size > 1 and self.aggregator == "median" and m <= 2 * self.byzantine_bound:
            raise ValueError("Too few buckets for Median.")
        if self.aggregator == "krum" and m <= 2 * self.byzantine_bound + 2:
            raise ValueError("Too few participants for Krum.")
        if self.aggregator == "bulyan" and m < 4 * self.byzantine_bound + 3:
            raise ValueError("Too few participants for Bulyan.")


def derived_seed(seed, stream, *indices):
    """Stable seed derivation; never use Python's randomized hash()."""
    return int(np.random.SeedSequence([seed, stream, *indices]).generate_state(1)[0])
