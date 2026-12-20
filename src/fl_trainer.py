"""A sequential FL simulator with independently seeded, paired randomness."""

import copy
import hashlib
import os
import random
from dataclasses import asdict, dataclass

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import numpy as np
import torch
from torch.nn import functional as F

from .aggregators import aggregate, step_normalize
from .attacks import apply_attack
from .data import load_fashion_mnist, partition_dirichlet, partition_iid, summarize_partition
from .metrics import compute_aggregation_error, compute_gradient_heterogeneity, evaluate_model
from .model import TwoLayerCNN, get_flat_params, set_flat_params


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

    def __post_init__(self):
        choices = {"partition_type": {"iid", "dirichlet"}, "system_mode": {"homo", "hetero"},
                   "attack": {"none", "sign_flip", "whitebox_copy_norm", "whitebox_copy_raw"},
                   "aggregator": {"mean", "median", "krum", "bulyan"}}
        for name, allowed in choices.items():
            if getattr(self, name) not in allowed:
                raise ValueError(f"Invalid {name}: {getattr(self, name)}")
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
        m = self.num_clients - self.dropout_k
        if self.aggregator == "krum" and m <= 2 * self.byzantine_bound + 2:
            raise ValueError("Too few participants for Krum.")
        if self.aggregator == "bulyan" and m < 4 * self.byzantine_bound + 3:
            raise ValueError("Too few participants for Bulyan.")


def derived_seed(seed, stream, *indices):
    """Stable seed derivation; never use Python's randomized hash()."""
    return int(np.random.SeedSequence([seed, stream, *indices]).generate_state(1)[0])


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.use_deterministic_algorithms(True)


def make_schedule(config):
    """Predetermine E_i, S_t and nested malicious subsets independently."""
    n = config.num_clients
    steps = np.full(n, 5, dtype=int)
    if config.system_mode == "hetero":
        steps = np.random.default_rng(derived_seed(config.seed, 3)).permutation(np.repeat([1, 5, 9], n // 3))
    order = np.random.default_rng(derived_seed(config.seed, 4)).permutation(n)
    malicious = sorted(order[:config.num_malicious].tolist())
    rng = np.random.default_rng(derived_seed(config.seed, 5))
    participants = [sorted(rng.choice(n, n - config.dropout_k, replace=False).tolist())
                    for _ in range(config.num_rounds)]
    return dict(local_steps=steps.tolist(), malicious_ids=malicious, participants=participants)


def _local_train(model, x, y, indices, steps, batch_size, learning_rate, seed):
    """SGD for E mini-batches, cycling shuffled indices to fill each batch."""
    rng = np.random.default_rng(seed)
    total_needed = steps * batch_size
    chunks = []
    while total_needed > 0:
        perm = rng.permutation(indices)
        take = min(total_needed, len(perm))
        chunks.append(perm[:take])
        total_needed -= take
    all_batches = torch.as_tensor(np.concatenate(chunks), dtype=torch.long, device=x.device).view(steps, batch_size)
    loss_sum = x.new_zeros(())
    model.train()
    for step_idx in range(steps):
        batch = all_batches[step_idx]
        model.zero_grad(set_to_none=True)
        loss = F.cross_entropy(model(x[batch]), y[batch])
        loss.backward()
        with torch.no_grad():
            for parameter in model.parameters():
                parameter.add_(parameter.grad, alpha=-learning_rate)
        loss_sum = loss_sum + loss.detach()
    return float(loss_sum) * batch_size, steps * batch_size


def run_experiment(config, data=None, model_factory=TwoLayerCNN):
    """Run FL; injected data/model allow small, download-free integration tests.

    Updates are v_i=w_i-w_t, and the server uses w_{t+1}=w_t+eta_s*agg.
    Clean runs still retain their designated malicious IDs for paired metrics;
    an f=0 clean run treats all clients as honest.
    """
    seed_everything(derived_seed(config.seed, 0))
    if data is None:
        data = load_fashion_mnist(config.data_dir, config.device, derived_seed(config.seed, 1))
    data = {name: value.to(config.device) for name, value in data.items()}
    x, y = data["train_x"], data["train_y"]
    partition_seed = derived_seed(config.seed, 2)
    if config.partition_type == "iid":
        clients = partition_iid(y, config.num_clients, partition_seed)
    else:
        clients = partition_dirichlet(y, config.num_clients, config.alpha, partition_seed)
    if any(len(indices) == 0 for indices in clients):
        raise ValueError("Each client needs at least one training example.")
    schedule = make_schedule(config)
    malicious = set(schedule["malicious_ids"])
    honest_ids = [i for i in range(config.num_clients) if i not in malicious]
    seed_everything(derived_seed(config.seed, 6))
    model = model_factory().to(config.device)
    local_model = copy.deepcopy(model)
    initial = get_flat_params(model)
    pairing = dict(schedule=schedule, initial_params_sha256=hashlib.sha256(initial.cpu().numpy().tobytes()).hexdigest(),
                   partition_sha256=hashlib.sha256(np.concatenate(clients).astype("<i8").tobytes()).hexdigest(),
                   minibatch_seed_stream=7)
    history, cumulative = [], 0
    diverged, diverged_round = False, None
    val = evaluate_model(model, data["val_x"], data["val_y"])
    test = evaluate_model(model, data["test_x"], data["test_y"])
    for round_index, active in enumerate(schedule["participants"], start=1):
        global_vector = get_flat_params(model)
        updates, losses, samples = [], 0.0, 0
        steps = [schedule["local_steps"][i] for i in active]
        for client, count in zip(active, steps):
            set_flat_params(local_model, global_vector)
            loss, seen = _local_train(local_model, x, y, clients[client], count,
                                      config.batch_size, config.eta_l,
                                      derived_seed(config.seed, 7, round_index, client))
            updates.append(get_flat_params(local_model) - global_vector)
            losses += loss
            samples += seen
        raw = torch.stack(updates)
        mask = torch.tensor([i in malicious for i in active], device=x.device)
        attacked, target = apply_attack(config.attack, raw, steps, mask, config.step_norm, config.e_ref)
        inputs = step_normalize(attacked, steps, config.e_ref) if config.step_norm else attacked
        if not torch.isfinite(inputs).all():
            diverged, diverged_round = True, round_index
        else:
            agg_vec, elapsed = aggregate(config.aggregator, inputs, config.byzantine_bound)
            next_vector = global_vector + config.eta_s * agg_vec
            if not torch.isfinite(next_vector).all():
                diverged, diverged_round = True, round_index
        if diverged:
            # Model parameters overflowed (NaN/Inf) under attack: record collapse cleanly.
            collapsed = dict(loss=None, acc=0.10, per_class_recall=[1.0] + [0.0] * 9,
                             min_class_recall=0.0, macro_f1=2.0 / 110.0)
            val, test = collapsed, collapsed
            cumulative += samples
            history.append(dict(round=round_index, train_loss=None, val_acc=0.10, test_acc=0.10,
                                agg_error_e=None, honest_update_disp=None, agg_time_ms=None,
                                cum_samples=cumulative, active_malicious_frac=float(mask.float().mean()),
                                num_participants=len(active),
                                attack_target_client=None if target is None else active[target],
                                diverged=True))
            break
        error, dispersion = compute_aggregation_error(agg_vec, inputs[~mask])
        set_flat_params(model, next_vector)
        val = evaluate_model(model, data["val_x"], data["val_y"])
        test = evaluate_model(model, data["test_x"], data["test_y"])
        if not (np.isfinite(losses) and np.isfinite(error) and np.isfinite(dispersion)
                and np.isfinite(val["loss"]) and np.isfinite(test["loss"])):
            diverged, diverged_round = True, round_index
            collapsed = dict(loss=None, acc=0.10, per_class_recall=[1.0] + [0.0] * 9,
                             min_class_recall=0.0, macro_f1=2.0 / 110.0)
            val, test = collapsed, collapsed
            cumulative += samples
            history.append(dict(round=round_index, train_loss=None, val_acc=0.10, test_acc=0.10,
                                agg_error_e=None, honest_update_disp=None, agg_time_ms=elapsed,
                                cum_samples=cumulative, active_malicious_frac=float(mask.float().mean()),
                                num_participants=len(active),
                                attack_target_client=None if target is None else active[target],
                                diverged=True))
            break
        cumulative += samples
        row = dict(round=round_index, train_loss=losses / samples, val_acc=val["acc"], test_acc=test["acc"],
                   agg_error_e=error, honest_update_disp=dispersion, agg_time_ms=elapsed, cum_samples=cumulative,
                   active_malicious_frac=float(mask.float().mean()), num_participants=len(active),
                   attack_target_client=None if target is None else active[target], diverged=False)
        if round_index == 1 or round_index % config.zeta_eval_every == 0 or round_index == config.num_rounds:
            z = compute_gradient_heterogeneity(model, x, y, clients, honest_ids)
            row["zeta2"] = z if np.isfinite(z) else None
        history.append(row)
    e_vals = [r["agg_error_e"] for r in history if r["agg_error_e"] is not None]
    t_vals = [r["agg_time_ms"] for r in history if r["agg_time_ms"] is not None]
    z_vals = [r["zeta2"] for r in history if r.get("zeta2") is not None]
    summary = dict(mean_e_t=float(np.mean(e_vals)) if e_vals else None,
                   mean_agg_time_ms=float(np.mean(t_vals)) if t_vals else None,
                   mean_zeta2=float(np.mean(z_vals)) if z_vals else None,
                   final_acc=test["acc"], final_val_acc=val["acc"], min_class_recall=test["min_class_recall"],
                   macro_f1=test["macro_f1"], cum_samples=cumulative,
                   diverged=diverged, diverged_round=diverged_round)
    return dict(config=asdict(config), final_val=val, final_test=test, history=history, summary=summary,
                pairing=pairing, partition=summarize_partition(clients, y))
