"""Seeded multi-pin PEKO, PEKU and mixed-size placement graphs."""

import numpy as np
import torch

from src.bookshelf.cluster import graph_tensors


FAMILIES = ("peko", "peku", "hybrid")


def minimum_span(pins):
    """Minimum Manhattan half-perimeter for distinct unit-grid sites."""
    return min(width + (pins + width - 1) // width - 2 for width in range(1, pins + 1))


def local_edges(grid, rng):
    # Each accepted rectangle is full and has the minimum perimeter for its pins.
    edges = []
    width, height = grid.shape
    for w, h in ((2, 1), (1, 2), (2, 2), (3, 2), (2, 3), (3, 3)):
        if w + h - 2 != minimum_span(w * h):
            continue
        blocks = np.lib.stride_tricks.sliding_window_view(grid, (w, h)).reshape(-1, w * h)
        valid = blocks[(blocks >= 0).all(axis=1)]
        rate = {2: 0.19, 4: 0.28}.get(w * h, 0.06)
        count = min(len(valid), int(width * height * rate))
        edges.extend(valid[rng.choice(len(valid), count, replace=False)])
    return edges


def distant_edges(rng, centers, core, count, kind, anchors=()):
    edges = []
    degree = np.arange(2, 21)
    weight = 0.70 ** (degree - 2)
    weight /= weight.sum()
    for _ in range(count):
        start = int(rng.choice(anchors)) if kind == "anchor" else int(rng.integers(len(centers)))
        distance = np.abs(centers - centers[start]).sum(axis=1) / core.sum()
        if kind in {"anchor", "long"}:
            eligible = np.flatnonzero(distance >= 0.23)
            if len(eligible):
                second = int(rng.choice(eligible))
                others = np.delete(np.arange(len(centers)), (start, second))
                size = int(rng.choice(degree, p=weight))
                edges.append(np.r_[start, second, rng.choice(others, size - 2, replace=False)])
        else:
            length = np.exp(rng.uniform(np.log(0.05), np.log(1.5)))
            probabilities = np.exp(-distance / length)
            probabilities[start] = 0
            size = int(rng.choice(degree, p=weight))
            edges.append(np.r_[start, rng.choice(len(centers), size - 1, replace=False,
                                                 p=probabilities / probabilities.sum())])
    return edges


def grid_layout(rng, mixed):
    while True:
        core = rng.integers(18, 37, size=2)
        width, height = core
        occupied = np.zeros(tuple(core), dtype=bool)
        positions, sizes = [], []
        if mixed:
            macro_w = max(2, int(width * rng.uniform(0.25, 0.66)))
            macro_h = max(2, int(height * rng.uniform(0.23, 0.72)))
            x, y = rng.integers(0, core - (macro_w, macro_h) + 1)
            occupied[x:x + macro_w, y:y + macro_h] = True
            positions.append((x + macro_w / 2, y + macro_h / 2))
            sizes.append((macro_w, macro_h))
        reserved = occupied.copy()
        free = np.argwhere(~occupied)
        whitespace = rng.uniform(0.15, 0.45)
        for x, y in free[rng.choice(len(free), int(whitespace * len(free)), replace=False)]:
            occupied[x, y] = True
        grid = np.full(tuple(core), -1, dtype=np.int64)
        for x, y in np.argwhere(~occupied):
            if occupied[x, y]:
                continue
            cell_w = int(rng.choice((1, 2, 3, 4), p=(0.74, 0.16, 0.07, 0.03))) if mixed else 1
            while cell_w > 1 and (x + cell_w > width or occupied[x:x + cell_w, y].any()):
                cell_w -= 1
            occupied[x:x + cell_w, y] = True
            grid[x:x + cell_w, y] = len(positions)
            positions.append((x + cell_w / 2, y + 0.5))
            sizes.append((cell_w, 1))
        if 256 <= len(positions) <= 1024:
            break
    centers = np.asarray(positions)
    sizes = np.asarray(sizes)
    macro = sizes[:, 1] > 1
    anchors = np.flatnonzero(~macro)
    count = max(1, round(len(anchors) * rng.uniform(0.05, 0.15)))
    perimeter = rng.random() < 0.5
    if perimeter:
        distance = np.minimum(centers, core - centers).min(axis=1)
        anchors = anchors[np.argsort(distance[anchors], kind="stable")[:max(count, len(anchors) // 4)]]
    fixed = macro.copy()
    fixed[rng.choice(anchors, count, replace=False)] = True
    return core, grid, centers, sizes, fixed, macro, perimeter, int(reserved.sum())


def sample_graph(seed, family, long_fraction=0.30):
    rng = np.random.default_rng(seed)
    mixed = family == "hybrid"
    core, grid, centers, size, fixed, macro, perimeter, macro_area = grid_layout(rng, mixed)
    # Separate streams keep the PEKO and PEKU local netlists identical.
    edges = local_edges(grid, rng)
    if mixed:
        edges = [edge for edge in edges if len(set(edge)) == len(edge)]
    local_count = len(edges)
    permutation = rng.permutation(len(centers))
    if family == "peku":
        edges.extend(distant_edges(rng, centers, core, round(local_count * long_fraction), "long"))
    elif mixed:
        edges.extend(distant_edges(rng, centers, core, round(local_count * 1.25), "multiscale"))
        edges.extend(distant_edges(rng, centers, core, round(local_count * 0.25), "anchor", np.flatnonzero(fixed)))
    inverse = np.argsort(permutation)
    # Canonical edge order removes accidental duplicates while preserving local membership.
    edges = list(dict.fromkeys(tuple(sorted(inverse[edge])) for edge in edges))
    coordinates = 2 * centers[permutation] / core - 1
    normalized_size = size[permutation] / core
    fixed = fixed[permutation]
    area = normalized_size.prod(axis=1)
    features = np.column_stack((normalized_size, area, ~fixed, macro[permutation]))
    pointers = np.r_[0, np.cumsum([len(edge) for edge in edges])]
    graph = graph_tensors(features, np.where(fixed[:, None], coordinates, 0),
                          np.concatenate(edges), pointers, np.ones(len(edges)))
    physical = centers[permutation]
    hpwl = sum(float(np.ptp(physical[list(edge)], axis=0).sum()) for edge in edges)
    if family == "peko":
        assert hpwl == sum(minimum_span(len(edge)) for edge in edges)
    graph["x1"] = torch.as_tensor(coordinates, dtype=torch.float32)
    graph["core"] = torch.as_tensor(core, dtype=torch.int32)
    graph["site_xy"] = torch.as_tensor(physical - size[permutation] / 2, dtype=torch.int32)
    graph["site_size"] = torch.as_tensor(size[permutation], dtype=torch.int32)
    graph["reference_hpwl"] = hpwl
    graph["reference_kind"] = "proven_optimal" if family == "peko" else "feasible_upper_bound"
    graph["layout_seed"] = int(seed)
    graph["perimeter_io"] = perimeter
    graph["macro_area_fraction"] = macro_area / int(core.prod())
    graph["local_net_count"] = local_count
    return graph


def generate(family, train_count, validation_count, seed, long_fraction=0.30):
    if family not in FAMILIES or not 0 <= long_fraction <= 1:
        raise ValueError("Unknown corpus or invalid nonlocal edge fraction")
    splits = np.random.SeedSequence(seed).spawn(2)
    return {
        name: [sample_graph(s.generate_state(1)[0], family, long_fraction) for s in split.spawn(count)]
        for name, split, count in zip(("train", "validation"), splits, (train_count, validation_count))
    }
