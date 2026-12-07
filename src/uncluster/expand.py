"""Expand normalized cluster coordinates into physical cell lower-left coordinates."""

import numpy as np


def expand(design, mapping, coarse_xy, seed=7):
    movable = ~design.is_fixed
    extent = design.upper - design.lower
    centers = design.lower + (coarse_xy + 1) * extent / 2
    cluster_area = np.bincount(mapping[movable], weights=design.size[movable].prod(axis=1),
                               minlength=len(coarse_xy))
    scale = np.sqrt(cluster_area[mapping[movable]])[:, None]
    rng = np.random.default_rng(seed)
    jitter = rng.uniform(-0.50, 0.50, size=(movable.sum(), 2)) * scale
    ll = design.xy_ll.copy()
    proposed = centers[mapping[movable]] + jitter - design.size[movable] / 2
    ll[movable] = np.clip(proposed, design.lower, np.maximum(design.lower, design.upper - design.size[movable]))
    return ll
