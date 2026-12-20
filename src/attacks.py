"""Attacks act on raw uploaded changes, before server step normalization."""

import torch
from .aggregators import step_normalize


def apply_attack(name, updates, local_steps, malicious_mask, step_norm, e_ref=5.0):
    """Return attacked raw uploads and the targeted honest row (or None).

    copy_norm selects the farthest honest vector in aggregator input space.
    Its raw upload is (E_i/E_ref) u_target if normalization is enabled.
    copy_raw selects and copies in raw space, ignoring unequal local steps.
    """
    result = updates.clone()
    mask = torch.as_tensor(malicious_mask, dtype=torch.bool, device=updates.device)
    if mask.shape != (len(updates),):
        raise ValueError("Need one malicious flag per participating client.")
    if name not in {"none", "sign_flip", "whitebox_copy_norm", "whitebox_copy_raw"}:
        raise ValueError(f"Unknown attack: {name}")
    if name == "none" or not mask.any():
        return result, None
    if name == "sign_flip":
        result[mask] *= -5.0
        return result, None
    honest_rows = torch.where(~mask)[0]
    if not len(honest_rows):
        raise ValueError("White-box copying requires an honest participant.")
    inputs = updates
    if name == "whitebox_copy_norm" and step_norm:
        inputs = step_normalize(updates, local_steps, e_ref)
    honest = inputs[honest_rows]
    farthest = (honest - honest.mean(dim=0)).square().sum(dim=1).argmax()
    target = int(honest_rows[farthest])
    malicious_rows = torch.where(mask)[0].tolist()
    if name == "whitebox_copy_norm" and step_norm:
        for row_idx in malicious_rows:
            result[row_idx].copy_(inputs[target] * (float(local_steps[row_idx]) / e_ref))
    else:
        for row_idx in malicious_rows:
            result[row_idx].copy_(updates[target])
    return result, target
