"""Construct a small netlist-conditioned graph without using movable coordinates."""

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import reverse_cuthill_mckee
import torch


def graph_tensors(features, fixed_xy, pin_node, ptr, weights):
    return {
        "node_feat": torch.as_tensor(features, dtype=torch.float32),
        "movable_mask": torch.as_tensor(features[:, 3] != 0),
        "fixed_xy": torch.as_tensor(fixed_xy, dtype=torch.float32),
        "pin_node": torch.as_tensor(pin_node, dtype=torch.long),
        "pin_net": torch.as_tensor(np.repeat(np.arange(len(weights)), np.diff(ptr)), dtype=torch.long),
        "net_degree": torch.as_tensor(np.diff(ptr), dtype=torch.float32),
        "net_weight": torch.as_tensor(weights, dtype=torch.float32),
    }


def affinity_groups(indices, area, pin_node, net_id, counts, target):
    """Order objects along sparse net connectivity and cut contiguous area-balanced groups."""
    if len(indices) <= target:
        return np.arange(len(indices), dtype=np.int32)
    local = np.full(len(area), -1, dtype=np.int32)
    local[indices] = np.arange(len(indices), dtype=np.int32)
    owners = local[pin_node]
    keep = (owners >= 0) & (counts[net_id] <= 32)
    related_net = net_id[keep]
    owners = owners[keep]
    roots = np.full(len(counts), len(indices), dtype=np.int32)
    np.minimum.at(roots, related_net, owners)
    src = roots[related_net]
    adjacency = coo_matrix((np.ones(len(src), dtype=np.int32), (src, owners)),
                           shape=(len(indices), len(indices))).tocsr()
    adjacency = adjacency + adjacency.T
    order = reverse_cuthill_mckee(adjacency, symmetric_mode=True)
    ordered_area = np.maximum(area[indices[order]], 1.0)
    cut = (np.cumsum(ordered_area) - ordered_area / 2) * target / ordered_area.sum()
    _, groups = np.unique(cut.astype(np.int32), return_inverse=True)
    result = np.empty(len(order), dtype=np.int32)
    result[order] = groups
    return result


def coarse_nets(mapping, pin_node, net_id, node_count, weights, maximum=4096):
    """Merge identical coarse hyperedges and retain the strongest unique ones."""
    mapped = mapping[pin_node]
    signatures = np.zeros((len(weights), (node_count + 63) // 64), dtype=np.uint64)
    shifts = (mapped % 64).astype(np.uint64)
    np.bitwise_or.at(signatures, (net_id, mapped // 64), np.uint64(1) << shifts)
    unique, inverse = np.unique(signatures, axis=0, return_inverse=True)
    grouped = np.bincount(inverse, weights=weights).astype(np.float32)
    # Little-endian bit order matches the node number used to build the signatures.
    incidence = np.unpackbits(unique.astype("<u8", copy=False).view(np.uint8), axis=1, bitorder="little")
    incidence = incidence[:, :node_count]
    candidates = np.flatnonzero(incidence.sum(axis=1) > 1)
    selected = candidates[np.argsort(-grouped[candidates], kind="stable")[:maximum]]
    degree = incidence[selected].sum(axis=1, dtype=np.int32)
    pin_node = np.nonzero(incidence[selected])[1]
    return pin_node, np.r_[0, np.cumsum(degree)], np.log1p(grouped[selected])


def cluster_design(design, standard_clusters=128):
    if standard_clusters < 1:
        raise ValueError("At least one standard-cell cluster is required")
    # At most 128 movable macro groups and 96 fixed groups supplement the standard clusters.
    standard_clusters = min(standard_clusters, 1056)
    width, height = design.size.T
    area = width * height
    movable = ~design.is_fixed
    macro = height > design.row_height
    counts = np.diff(design.net_ptr)
    net_id = np.repeat(np.arange(len(counts), dtype=np.int32), counts)
    mapping = np.empty(len(area), dtype=np.int32)
    next_group = 0
    for mask, count in ((movable & ~macro, standard_clusters), (movable & macro, 128)):
        indices = np.flatnonzero(mask)
        if len(indices):
            groups = affinity_groups(indices, area, design.pin_node, net_id, counts, count)
            mapping[indices] = next_group + groups
            next_group += int(groups.max()) + 1

    movable_groups = next_group
    fixed = np.flatnonzero(design.is_fixed)
    extent = design.upper - design.lower
    fixed_center = design.xy_ll[fixed] + design.size[fixed] / 2
    standalone = fixed[macro[fixed]]
    standalone = standalone[np.argsort(-area[standalone], kind="stable")[:32]]
    mapping[standalone] = np.arange(next_group, next_group + len(standalone))
    next_group += len(standalone)
    grouped = ~np.isin(fixed, standalone)
    grid = np.clip(((fixed_center[grouped] - design.lower) / extent * 8).astype(int), 0, 7)
    _, ids = np.unique(grid[:, 0] * 8 + grid[:, 1], return_inverse=True)
    mapping[fixed[grouped]] = next_group + ids
    node_count = next_group + len(np.unique(ids))
    if not movable_groups:
        raise ValueError("The netlist has no movable objects")

    cluster_area = np.bincount(mapping, weights=area, minlength=node_count)
    macro_flag = np.bincount(mapping, weights=macro, minlength=node_count) > 0
    sides = np.sqrt(cluster_area)
    features = np.column_stack((sides / extent[0], sides / extent[1],
                                cluster_area / extent.prod(), np.arange(node_count) < movable_groups, macro_flag))
    fixed_xy = np.zeros((node_count, 2))
    fixed_groups = mapping[fixed]
    center_weight = np.maximum(area[fixed], 1)
    mass = np.bincount(fixed_groups, weights=center_weight, minlength=node_count)[movable_groups:]
    for dim in range(2):
        weighted = np.bincount(fixed_groups, weights=center_weight * fixed_center[:, dim], minlength=node_count)
        centers = weighted[movable_groups:] / mass
        fixed_xy[movable_groups:, dim] = 2 * (centers - design.lower[dim]) / extent[dim] - 1

    pin_node, ptr, weight = coarse_nets(mapping, design.pin_node, net_id, node_count, design.net_weight)
    return graph_tensors(features, fixed_xy, pin_node, ptr, weight), mapping
