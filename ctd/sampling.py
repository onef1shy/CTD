from fractions import Fraction

import numpy as np


def _allocate_counts(capacities, weights, n_samples, rng):
    counts = dict.fromkeys(capacities, 0)
    active = {label: Fraction(str(weights[label])) for label in capacities}
    remaining = int(n_samples)
    while remaining:
        total = sum(active.values())
        if not total:
            active = dict.fromkeys(active, Fraction(1))
            total = len(active)
        quotas = {label: remaining * weight / total for label, weight in active.items()}
        full = [label for label, quota in quotas.items() if quota >= capacities[label]]
        if full:
            for label in full:
                counts[label] = capacities[label]
                remaining -= counts[label]
                del active[label]
            continue

        carry = Fraction(float(rng.random())) if any(q.denominator != 1 for q in quotas.values()) else 0
        for label, quota in quotas.items():
            counts[label], carry = divmod(quota + carry, 1)
        break
    return counts


def matched_indices(Y_ref, Y_w, label_list, partition_prior, n_samples, replacement=False, rng=None):
    rng = rng if rng is not None else np.random
    Y_w = np.asarray(Y_w).reshape(-1)
    Y_ref = np.asarray(Y_ref).reshape(-1)
    if n_samples <= 0:
        raise ValueError("n_samples must be positive.")

    labels = [str(label) for label in label_list]
    capacities = {}
    weights = {}
    for label in labels:
        n_w = int(np.sum(Y_w == int(label)))
        n_r = int(np.sum(Y_ref == int(label)))
        if n_w and n_r:
            capacities[label] = min(n_w, n_r)
            weights[label] = max(0.0, float(partition_prior.get(label, 0.0)))

    if not capacities:
        raise ValueError("No predicted classes in common between the window and reference.")

    capacity = sum(capacities.values())
    if n_samples > capacity:
        raise ValueError(f"Requested {n_samples} matched pairs, but only {capacity} are available.")
    counts = _allocate_counts(capacities, weights, n_samples, rng)

    ref_indices, win_indices = [], []
    for label, count in counts.items():
        if count <= 0:
            continue
        label_int = int(label)
        ref_pool = np.flatnonzero(Y_ref == label_int)
        win_pool = np.flatnonzero(Y_w == label_int)
        ref_indices.extend(rng.choice(ref_pool, count, replace=replacement).tolist())
        win_indices.extend(rng.choice(win_pool, count, replace=replacement).tolist())

    return np.asarray(ref_indices, dtype=int), np.asarray(win_indices, dtype=int), counts
