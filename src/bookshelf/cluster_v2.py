"""Versioned, geometry-aware coarse graphs with a bounded node budget."""

import heapq

import numpy as np
from scipy.sparse import coo_matrix

from src.bookshelf.cluster import affinity_groups, graph_tensors


def partition(mtk, initializer, indices, area, design, net_id, count, seed):
    owners = np.full(len(area), -1, dtype=np.int32)
    owners[indices] = np.arange(len(indices), dtype=np.int32)
    pins = owners[design.pin_node]
    keep = pins >= 0
    # CSR deduplicates repeated pins of the same node on a hyperedge.
    projection = coo_matrix((np.ones(int(keep.sum()), dtype=bool), (net_id[keep], pins[keep])),
                            shape=(len(design.net_weight), len(indices))).tocsr()
    ptr = projection.indptr
    edges = np.flatnonzero(np.diff(ptr) > 1)
    if not len(edges):
        return None
    weights = np.maximum(np.rint(area[indices] / area[indices].sum() * 100_000_000), 1).astype(int)
    if weights.max() > 1.05 * np.ceil(weights.sum() / count):
        return None
    hyperedges = [projection.indices[ptr[edge]:ptr[edge + 1]].tolist() for edge in edges]
    edge_weights = np.maximum(np.rint(design.net_weight[edges]), 1).astype(int).tolist()
    context = initializer.context_from_preset(mtk.PresetType.DETERMINISTIC)
    context.set_partitioning_parameters(count, 0.05, mtk.Objective.KM1)
    mtk.set_seed(seed)
    graph = initializer.create_hypergraph(context, len(indices), len(edges), hyperedges,
                                          weights.tolist(), edge_weights)
    return np.asarray(graph.partition(context).get_partition(), dtype=np.int32)


def coarse_nets_v2(design, mapping, node_count, maximum=4096, block=16384):
    """Merge exact projected nets with a bounded packing workspace."""
    words = (node_count + 63) // 64
    weights = {}
    for first in range(0, len(design.net_weight), block):
        stop = min(first + block, len(design.net_weight))
        pointer = design.net_ptr[first:stop + 1]
        owners = mapping[design.pin_node[pointer[0]:pointer[-1]]]
        edges = np.repeat(np.arange(stop - first), np.diff(pointer))
        signatures = np.zeros((stop - first, words), dtype="<u8")
        np.bitwise_or.at(signatures, (edges, owners // 64), np.uint64(1) << (owners % 64).astype(np.uint64))
        unique, inverse = np.unique(signatures, axis=0, return_inverse=True)
        totals = np.bincount(inverse, weights=design.net_weight[first:stop])
        for row, weight in zip(unique, totals):
            # Python's integer popcount avoids expanding every candidate to a dense row.
            key = int.from_bytes(row.tobytes(), "little")
            if key.bit_count() > 1:
                weights[key] = weights.get(key, 0.0) + weight
    selected = heapq.nsmallest(maximum, weights, key=lambda key: (-weights[key], key))
    packed = b"".join(key.to_bytes(words * 8, "little") for key in selected)
    incidence = np.unpackbits(np.frombuffer(packed, dtype=np.uint8).reshape(len(selected), words * 8),
                              axis=1, bitorder="little")
    return (np.nonzero(incidence)[1], np.r_[0, np.cumsum(incidence.sum(axis=1, dtype=np.int64))],
            np.log1p([weights[key] for key in selected]))


def cluster_design_v2(design, groups=512, max_nodes=1024, backend="auto", seed=7, threads=2):
    if not 1 <= groups or groups + 512 > max_nodes:
        raise ValueError("Set max_nodes to at least groups + 512")
    if backend not in {"auto", "rcm", "mtkahypar"}:
        raise ValueError("Unknown partition backend")
    mtk = initializer = None
    if backend != "rcm":
        try:
            import mtkahypar as mtk
        except ImportError:
            if backend == "mtkahypar":
                raise
        else:
            initializer = mtk.initialize(threads)

    area = design.size.prod(axis=1)
    movable = ~design.is_fixed
    macro = design.size[:, 1] > design.row_height
    counts = np.diff(design.net_ptr)
    net_id = np.repeat(np.arange(len(counts), dtype=np.int32), counts)
    mapping = np.empty(len(area), dtype=np.int32)
    cursor = 0
    methods = {}
    for label, mask, count in (("standard", movable & ~macro, groups), ("macro", movable & macro, 128)):
        indices = np.flatnonzero(mask)
        if not len(indices):
            continue
        if len(indices) <= count:
            ids, method = np.arange(len(indices)), "identity"
        else:
            ids = partition(mtk, initializer, indices, area, design, net_id, count, seed) if mtk else None
            method = "mtkahypar" if ids is not None else "rcm"
            if ids is None:
                ids = affinity_groups(indices, area, design.pin_node, net_id, counts, count)
        _, compact = np.unique(ids, return_inverse=True)
        mapping[indices] = cursor + compact
        cursor += int(compact.max()) + 1
        methods[label] = method
    movable_groups = cursor
    if not movable_groups:
        raise ValueError("Expected movable objects")
    fixed = np.flatnonzero(~movable)
    centers = design.xy_ll[fixed] + design.size[fixed] / 2
    extent = design.upper - design.lower
    standalone = fixed[macro[fixed]]
    standalone = standalone[np.argsort(-area[standalone], kind="stable")[:128]]
    mapping[standalone] = cursor + np.arange(len(standalone))
    cursor += len(standalone)
    grouped = ~np.isin(fixed, standalone)
    bins = np.clip(((centers[grouped] - design.lower) / extent * 16).astype(int), 0, 15)
    unique_bins, compact = np.unique(16 * bins[:, 0] + bins[:, 1], return_inverse=True)
    mapping[fixed[grouped]] = cursor + compact
    n = cursor + len(unique_bins)
    grouped_area = np.bincount(mapping, weights=area, minlength=n)
    sizes = np.repeat(np.sqrt(grouped_area)[:, None], 2, axis=1)
    sizes[mapping[standalone]] = design.size[standalone]
    features = np.column_stack((sizes / extent, grouped_area / extent.prod(),
                                np.arange(n) < movable_groups,
                                np.bincount(mapping, weights=macro, minlength=n) > 0))
    normalized = 2 * (centers - design.lower) / extent - 1
    anchors = np.zeros((n, 2))
    mass = np.maximum(area[fixed], 1)
    denominator = np.bincount(mapping[fixed], weights=mass, minlength=n)[movable_groups:]
    for dim in range(2):
        weighted = np.bincount(mapping[fixed], weights=mass * normalized[:, dim], minlength=n)
        anchors[movable_groups:, dim] = weighted[movable_groups:] / denominator
    coarse_pins, pointer, weights = coarse_nets_v2(design, mapping, n)
    if n > max_nodes:
        raise RuntimeError("Partition exceeded the configured node budget")
    return graph_tensors(features, anchors, coarse_pins, pointer, weights), mapping, methods
