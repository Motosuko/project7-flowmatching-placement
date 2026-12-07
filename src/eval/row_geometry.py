"""Validate row-based placements with the actual Bookshelf site geometry."""

import numpy as np


def validate_rows(design, xy):
    """Return a diagnostic when a movable box violates the placement geometry."""
    if not np.array_equal(xy[design.is_fixed], design.xy_ll[design.is_fixed]):
        return "fixed coordinate changed"
    if not np.isfinite(xy).all():
        return "non-finite coordinate"
    y, row_ids = np.unique(design.rows[:, 0], return_inverse=True)
    height = design.row_height
    if np.any(design.rows[:, 1] != height) or np.any(np.diff(y) < height):
        return "unsupported nonuniform or intersecting placement rows"

    bottom = xy[:, 1]
    top = bottom + design.size[:, 1]
    left = xy[:, 0]
    right = left + design.size[:, 0]
    movable = np.flatnonzero(~design.is_fixed)
    if np.any(design.size[movable] <= 0):
        return "movable object has a nonpositive dimension"
    first = np.searchsorted(y, bottom[movable])
    if np.any(first == len(y)) or np.any(y[first] != bottom[movable]):
        return "movable bottom edge is off-row"
    stop = np.searchsorted(y, top[movable])
    if np.any(y[stop - 1] + height < top[movable]):
        return "movable top edge extends beyond the rows"
    gaps = np.r_[0, np.cumsum(np.diff(y) != height)]
    if np.any(gaps[stop - 1] != gaps[first]):
        return "a movable object spans a gap between rows"

    order = np.argsort(first, kind="stable")
    borders = np.searchsorted(first[order], np.arange(len(y) + 1))
    tall = stop > first + 1
    tall_nodes = movable[tall]
    tall_first, tall_stop = first[tall], stop[tall]
    fixed = np.flatnonzero(design.is_fixed & (design.size > 0).all(axis=1))
    fixed_start = np.searchsorted(y, bottom[fixed] - height, side="right")
    fixed_stop = np.searchsorted(y, top[fixed])
    for i in range(len(y)):
        same_row = movable[order[borders[i]:borders[i + 1]]]
        crossing = tall_nodes[(tall_first < i) & (i < tall_stop)]
        active = np.concatenate((same_row, crossing))
        if not len(active):
            continue
        inside = np.zeros(len(active), dtype=bool)
        for _, _, origin, site_width, spacing, count in design.rows[row_ids == i]:
            sites = (left[active] - origin) / spacing
            aligned = np.isclose(sites, np.round(sites), rtol=0, atol=1e-8)
            inside |= (left[active] >= origin) & (right[active] <= origin + (count - 1) * spacing + site_width) & aligned
        if not inside.all():
            return "movable object is outside a subrow or off-site"
        active = active[np.argsort(left[active], kind="stable")]
        if np.any(left[active[1:]] < right[active[:-1]]):
            return "movable objects overlap"
        blockers = fixed[(fixed_start <= i) & (i < fixed_stop)]
        for node in blockers:
            overlap = ((left[active] < right[node]) & (right[active] > left[node])
                       & (bottom[active] < top[node]) & (top[active] > bottom[node]))
            if overlap.any():
                return "movable object overlaps a fixed object"
    return ""
