"""Fashion-MNIST tensors and exactly balanced client sample capacities.

IDX files are read directly, so torchvision and DataLoaders are unnecessary.
Downloads occur only when load_fashion_mnist is explicitly called.
"""

import gzip
import struct
import urllib.request
from pathlib import Path

import numpy as np
import torch
from scipy.optimize import linear_sum_assignment


def _read_idx(path):
    with gzip.open(path, "rb") as stream:
        _, kind, dimensions = struct.unpack(">HBB", stream.read(4))
        if kind != 8:
            raise ValueError("Expected unsigned-byte IDX data.")
        shape = struct.unpack(">" + "I" * dimensions, stream.read(4 * dimensions))
        return np.frombuffer(stream.read(), dtype=np.uint8).reshape(shape).copy()


def stratified_split(targets, seed, val_per_class=600):
    """Separate validation before partitioning; no validation examples train."""
    rng = np.random.default_rng(seed)
    train, val = [], []
    for label in range(10):
        indices = rng.permutation(np.flatnonzero(np.asarray(targets) == label))
        if len(indices) <= val_per_class:
            raise ValueError("Each class must contain training and validation examples.")
        val.extend(indices[:val_per_class])
        train.extend(indices[val_per_class:])
    return rng.permutation(train), rng.permutation(val)


def load_fashion_mnist(data_dir, device="cpu", seed=42):
    """Load 54k train / 6k validation / 10k test, preloaded on device."""
    root = Path(data_dir)
    root.mkdir(parents=True, exist_ok=True)
    arrays = []
    base = "https://raw.githubusercontent.com/zalandoresearch/fashion-mnist/master/data/fashion/"
    for filename in ("train-images-idx3-ubyte.gz", "train-labels-idx1-ubyte.gz",
                     "t10k-images-idx3-ubyte.gz", "t10k-labels-idx1-ubyte.gz"):
        tv_path = root / "FashionMNIST" / "raw" / filename
        path = tv_path if tv_path.exists() else root / filename
        if not path.exists():
            temporary = path.with_suffix(".part")
            urllib.request.urlretrieve(base + filename, temporary)
            temporary.replace(path)
        arrays.append(_read_idx(path))
    images, labels, test_images, test_labels = arrays
    train, val = stratified_split(labels, seed)

    def tensors(x, y):
        x = torch.as_tensor(x, device=device).unsqueeze(1).float().div_(255)
        x.sub_(0.2860).div_(0.3530)
        return x, torch.as_tensor(y, dtype=torch.long, device=device)

    train_x, train_y = tensors(images[train], labels[train])
    val_x, val_y = tensors(images[val], labels[val])
    test_x, test_y = tensors(test_images, test_labels)
    return dict(train_x=train_x, train_y=train_y, val_x=val_x, val_y=val_y,
                test_x=test_x, test_y=test_y)


def _targets_numpy(targets):
    if isinstance(targets, torch.Tensor):
        return targets.detach().cpu().numpy()
    return np.asarray(targets)


def partition_iid(targets, num_clients=30, seed=42):
    """Uniform random partition with exactly equal sample counts."""
    targets = _targets_numpy(targets)
    if len(targets) % num_clients:
        raise ValueError("Sample count must be divisible by num_clients.")
    return list(np.split(np.random.default_rng(seed).permutation(len(targets)), num_clients))


def _integer_allocation(weights, row_totals, col_totals):
    """IPF matches real margins; residual assignment matches integer margins.

    Flooring leaves at most (clients * classes) unassigned samples. A small
    assignment problem fills these slots, minimizing deviation from fractions.
    Each repeated row/column slot represents one remaining unit of capacity.
    """
    table = np.maximum(weights.astype(float), 1e-12)
    for _ in range(10000):
        table *= (row_totals / table.sum(axis=1))[:, None]
        table *= (col_totals / table.sum(axis=0))[None, :]
        if np.max(np.abs(table.sum(axis=1) - row_totals)) < 1e-8:
            break
    else:
        raise RuntimeError("Capacity scaling did not converge.")
    counts = np.floor(table).astype(int)
    rows = np.repeat(np.arange(len(row_totals)), row_totals - counts.sum(axis=1))
    cols = np.repeat(np.arange(len(col_totals)), col_totals - counts.sum(axis=0))
    fractions = table - counts
    r, c = linear_sum_assignment(-fractions[rows[:, None], cols[None, :]])
    np.add.at(counts, (rows[r], cols[c]), 1)
    assert np.array_equal(counts.sum(axis=1), row_totals)
    assert np.array_equal(counts.sum(axis=0), col_totals)
    return counts


def partition_dirichlet(targets, num_clients=30, alpha=0.5, seed=42):
    """Draw client Dirichlet preferences, then enforce both capacity margins.

    The constrained proportions are no longer independent Dirichlet draws.
    Sample counts remain equal even under strongly skewed label preferences.
    """
    targets = _targets_numpy(targets)
    if alpha <= 0 or len(targets) % num_clients:
        raise ValueError("Need alpha > 0 and equally divisible sample count.")
    labels, capacities = np.unique(targets, return_counts=True)
    rng = np.random.default_rng(seed)
    preferences = rng.dirichlet(np.full(len(labels), alpha), size=num_clients)
    counts = _integer_allocation(preferences, np.full(num_clients, len(targets) // num_clients), capacities)
    clients = [[] for _ in range(num_clients)]
    for column, label in enumerate(labels):
        indices = rng.permutation(np.flatnonzero(targets == label))
        offset = 0
        for i in range(num_clients):
            count = counts[i, column]
            clients[i].extend(indices[offset:offset + count])
            offset += count
    return [rng.permutation(indices).astype(np.int64) for indices in clients]


def summarize_partition(client_indices, targets):
    """Report label counts, dominant fractions, and KL(p_i || uniform)."""
    targets = _targets_numpy(targets)
    counts = np.array([np.bincount(targets[idx], minlength=10) for idx in client_indices])
    proportions = counts / counts.sum(axis=1, keepdims=True)
    dominant = proportions.max(axis=1)
    kl = (proportions * np.log(np.maximum(proportions, 1e-30) * 10)).sum(axis=1)
    return dict(label_counts=counts.tolist(), dominant_fraction_mean=float(dominant.mean()),
                dominant_fraction_std=float(dominant.std()), kl_mean=float(kl.mean()),
                kl_std=float(kl.std()))
