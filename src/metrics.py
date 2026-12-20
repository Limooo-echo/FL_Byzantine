"""Prediction metrics and exact empirical client gradient dissimilarity."""

import torch
from torch.nn import functional as F


def compute_gradient_heterogeneity(model, train_x, train_y, client_indices,
                                   honest_ids, batch_size=512):
    """zeta² = mean_i ||grad F_i - mean_j grad F_j||² over honest clients.

    Every local example contributes once, weighted by 1/n_i. Welford's
    identity avoids retaining one full parameter-sized gradient per client.
    Existing parameter .grad fields are left untouched.
    """
    if len(honest_ids) == 0:
        raise ValueError("At least one honest client is required.")
    was_training = model.training
    model.eval()
    parameters = list(model.parameters())
    mean = torch.zeros(sum(p.numel() for p in parameters), device=train_x.device, dtype=torch.float64)
    m2 = mean.new_zeros(())
    try:
        for count, client in enumerate(honest_ids, start=1):
            indices = torch.as_tensor(client_indices[client], device=train_x.device)
            gradient = torch.zeros_like(mean)
            for batch in indices.split(batch_size):
                loss = F.cross_entropy(model(train_x[batch]), train_y[batch], reduction="sum") / len(indices)
                pieces = torch.autograd.grad(loss, parameters)
                gradient += torch.cat([g.detach().reshape(-1) for g in pieces]).double()
            delta = gradient - mean
            mean += delta / count
            m2 += torch.dot(delta, gradient - mean)
    finally:
        model.train(was_training)
    return max(0.0, float(m2 / len(honest_ids)))


def compute_aggregation_error(agg_vec, honest_inputs):
    """Return relative error e_t and mean squared honest update dispersion."""
    if not len(honest_inputs):
        raise ValueError("At least one honest input is required.")
    mean = honest_inputs.mean(dim=0)
    error = (agg_vec - mean).norm() / (mean.norm() + 1e-8)
    dispersion = (honest_inputs - mean).square().sum(dim=1).mean()
    return float(error), float(dispersion)


@torch.no_grad()
def evaluate_model(model, x, y, batch_size=1024):
    """Mean cross entropy, accuracy, 10 recalls and macro F1 (zero if absent)."""
    if len(y) == 0:
        raise ValueError("Evaluation set must be nonempty.")
    was_training = model.training
    model.eval()
    confusion = torch.zeros((10, 10), dtype=torch.long)
    total_loss = 0.0
    try:
        for start in range(0, len(y), batch_size):
            target = y[start:start + batch_size]
            logits = model(x[start:start + batch_size])
            total_loss += float(F.cross_entropy(logits, target, reduction="sum"))
            predicted = logits.argmax(dim=1)
            idx = (10 * target + predicted).detach().cpu()
            confusion += torch.bincount(idx, minlength=100).reshape(10, 10)
    finally:
        model.train(was_training)
    confusion = confusion.double()
    true_positive = confusion.diag()
    recall = true_positive / confusion.sum(dim=1).clamp_min(1)
    f1 = 2 * true_positive / (confusion.sum(dim=0) + confusion.sum(dim=1)).clamp_min(1)
    return dict(loss=total_loss / len(y), acc=float(true_positive.sum() / len(y)),
                per_class_recall=recall.tolist(), min_class_recall=float(recall.min()),
                macro_f1=float(f1.mean()))
