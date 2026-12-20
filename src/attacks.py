"""Attacks act on raw uploaded changes, before server step normalization."""

import torch
from .aggregators import step_normalize


def apply_attack(name, updates, local_steps, malicious_mask, step_norm, e_ref=5.0, *, norm_cap=None):
    """Return attacked raw uploads and the targeted honest row (or None).

    copy_norm selects the farthest honest vector in aggregator input space.
    Its raw upload undoes the attacker's server-side scale, including a cap.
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
        inputs = step_normalize(updates, local_steps, e_ref, cap=norm_cap)
    honest = inputs[honest_rows]
    farthest = (honest - honest.mean(dim=0)).square().sum(dim=1).argmax()
    target = int(honest_rows[farthest])
    malicious_rows = torch.where(mask)[0].tolist()
    if name == "whitebox_copy_norm" and step_norm:
        for row_idx in malicious_rows:
            inverse_scale = float(local_steps[row_idx]) / e_ref
            if norm_cap is not None:
                inverse_scale = max(inverse_scale, 1.0 / norm_cap)
            result[row_idx].copy_(inputs[target] * inverse_scale)
    else:
        for row_idx in malicious_rows:
            result[row_idx].copy_(updates[target])
    return result, target
