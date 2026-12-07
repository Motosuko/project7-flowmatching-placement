"""Small PEKO-style grid hypergraphs with known optimal local-net HPWL."""

import numpy as np
import torch

from src.bookshelf.cluster import graph_tensors


def sample_graph(rng, hybrid=False):
    width, height = rng.integers(9, 15, size=2)
    yy, xx = np.indices((height, width))
    lattice = np.column_stack((xx.ravel(), yy.ravel()))
    active = rng.random(len(lattice)) > rng.uniform(0.05, 0.25)
    left = (xx[:, :-1] + width * yy[:, :-1]).ravel()
    down = np.arange(width * (height - 1))
    neighbors = np.concatenate((np.column_stack((left, left + 1)), np.column_stack((down, down + width))))
    neighbors = neighbors[active[neighbors].all(axis=1)]
    neighbors = neighbors[rng.random(len(neighbors)) > 0.12]
    nodes = rng.permutation(np.flatnonzero(active))
    inverse = np.full(len(lattice), -1)
    inverse[nodes] = np.arange(len(nodes))
    local = inverse[neighbors]
    fixed = rng.random(len(nodes)) < rng.uniform(0.10, 0.25)
    fixed[0] = True
    fixed[-1] = False
    extent = np.array([width, height])
    x1 = 2 * (lattice[nodes] + 0.5) / extent - 1
    edges = local
    if hybrid:
        # Split the connectivity RNG from the layout RNG so both dataset variants
        # use the very same placements, masks, and short-net backbone.
        long_rng = np.random.default_rng(rng.integers(2**32))
        extra = long_rng.integers(len(nodes), size=(len(local) * 2, 2))
        distance = np.abs(lattice[nodes[extra[:, 0]]] - lattice[nodes[extra[:, 1]]]).sum(axis=1)
        extra = np.sort(extra[distance >= 3], axis=1)
        extra = np.unique(extra, axis=0)
        long_rng.shuffle(extra)
        extra = extra[:len(local) // 4]
        edges = np.unique(np.sort(np.concatenate((edges, extra)), axis=1), axis=0)
    width_feature = np.full(len(nodes), 1 / width)
    height_feature = np.full(len(nodes), 1 / height)
    features = np.column_stack((width_feature, height_feature, width_feature * height_feature,
                                ~fixed, np.zeros(len(nodes))))
    graph = graph_tensors(features, np.where(fixed[:, None], x1, 0),
                          edges.ravel(), np.arange(len(edges) + 1) * 2, np.ones(len(edges)))
    graph["x1"] = torch.tensor(x1, dtype=torch.float32)
    graph["reference_hpwl"] = float(np.abs(lattice[nodes[edges[:, 0]]] - lattice[nodes[edges[:, 1]]]).sum())
    graph["optimum_known"] = not hybrid
    return graph


def generate(train_count=128, validation_count=16, seed=7, hybrid=False):
    rng = np.random.default_rng(seed)
    sub_seeds = rng.integers(2**32, size=train_count + validation_count)
    samples = [sample_graph(np.random.default_rng(sub_seed), hybrid=hybrid) for sub_seed in sub_seeds]
    return {
        "train": samples[:train_count],
        "validation": samples[train_count:],
    }
