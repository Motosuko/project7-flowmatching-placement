"""CPU legalization constrained by the supplied candidate placement and Bookshelf rows."""

from dataclasses import dataclass, field
import math

import numpy as np


@dataclass
class Slot:
    left: float
    right: float
    origin: float
    spacing: float
    cells: list = field(default_factory=list)
    used: float = 0

    def start_at(self, x):
        return self.origin + self.spacing * math.ceil((x - self.origin) / self.spacing - 1e-9)

    def start_before(self, x):
        return self.origin + self.spacing * math.floor((x - self.origin) / self.spacing + 1e-9)

    @property
    def remaining(self):
        return self.right - self.left - self.used

    @property
    def reservable(self):
        return self.spacing * math.floor((self.right - self.left) / self.spacing + 1e-9) - self.used


def subtract(slots, left, right):
    result = []
    for slot in slots:
        if slot.right <= left or slot.left >= right:
            result.append(slot)
            continue
        if slot.left < left:
            result.append(Slot(slot.left, left, slot.origin, slot.spacing))
        start = slot.start_at(right)
        if start < slot.right:
            result.append(Slot(start, slot.right, slot.origin, slot.spacing))
    return result


def common_slots(first, second):
    intersections = []
    for a in first:
        for b in second:
            right = min(a.right, b.right)
            left = max(a.left, b.left)
            if left >= right:
                continue
            # The ISPD 2005 rows share a site grid at each overlap.
            if a.spacing != b.spacing or abs((a.origin - b.origin) / a.spacing -
                                              round((a.origin - b.origin) / a.spacing)) > 1e-8:
                raise ValueError("Multi-row legalization requires compatible site grids")
            left = a.start_at(left)
            if left < right:
                intersections.append(Slot(left, right, a.origin, a.spacing))
    return intersections


def fixed_subrows(design):
    """Remove immutable obstacles from the site-aligned row segments."""
    row_y, inverse = np.unique(design.rows[:, 0], return_inverse=True)
    row_height = design.row_height
    if not np.all(design.rows[:, 1] == row_height):
        raise ValueError("The CPU legalizer requires uniform row heights")
    slots = [[] for _ in row_y]
    for index, (_, _, origin, site_width, spacing, sites) in zip(inverse, design.rows):
        if spacing <= 0 or sites <= 0:
            raise ValueError("Invalid site spacing or count")
        slots[index].append(Slot(origin, origin + (sites - 1) * spacing + site_width, origin, spacing))

    size, fixed = design.size, design.is_fixed
    output = design.xy_ll.copy()
    for cell in np.flatnonzero(fixed):
        x, y = output[cell]
        width, height = size[cell]
        if width <= 0 or height <= 0:
            continue
        start = np.searchsorted(row_y, y - row_height, side="right")
        stop = np.searchsorted(row_y, y + height, side="left")
        for row in range(start, stop):
            slots[row] = subtract(slots[row], x, x + width)

    return row_y, slots


def reserve_macros(design, candidate):
    """Reserve fixed and movable multi-row rectangles and return open subrows."""
    row_y, slots = fixed_subrows(design)
    row_height = design.row_height
    size, fixed = design.size, design.is_fixed
    output = design.xy_ll.copy()
    tall = np.flatnonzero(~fixed & (size[:, 1] > row_height))
    for cell in tall[np.argsort(-size[tall].prod(axis=1), kind="stable")]:
        proposed_x, proposed_y = candidate[cell]
        width, height = size[cell]
        depth = math.ceil(height / row_height)
        for row in np.argsort(np.abs(row_y - proposed_y), kind="stable"):
            last = row + depth - 1
            if last >= len(row_y) or row_y[last] != row_y[row] + (depth - 1) * row_height:
                continue
            fits = [slot for slot in slots[row] if slot.remaining >= width]
            for covered in range(row + 1, last + 1):
                if not fits:
                    break
                fits = [slot for slot in common_slots(fits, slots[covered]) if slot.remaining >= width]
            if fits:
                best = min(fits, key=lambda s: abs(np.clip(proposed_x, s.left, s.right - width) - proposed_x))
                x = min(max(best.start_at(proposed_x), best.left), best.start_before(best.right - width))
                output[cell] = (x, row_y[row])
                for covered in range(row, last + 1):
                    slots[covered] = subtract(slots[covered], x, x + width)
                break
        else:
            raise RuntimeError(f"No legal assignment for movable macro {cell}")

    return row_y, slots, output


def legalize(design, candidate):
    row_y, slots, output = reserve_macros(design, candidate)
    row_height = design.row_height
    size, fixed = design.size, design.is_fixed
    standard = np.flatnonzero(~fixed & (size[:, 1] <= row_height))
    if np.any(size[standard, 1] != row_height):
        raise ValueError("A standard cell must have the Bookshelf row height")
    widths = size[:, 0]
    capacity = np.asarray([max((slot.reservable for slot in row), default=0) for row in slots])
    target_y = candidate[standard, 1]
    right = np.searchsorted(row_y, target_y).clip(0, len(row_y) - 1)
    left = np.maximum(right - 1, 0)
    nearest = np.where(np.abs(row_y[left] - target_y) <= np.abs(row_y[right] - target_y), left, right)
    # Reserve space for the widest cells first, retaining the candidate Y as a stable tie-breaker.
    order = np.lexsort((target_y, -widths[standard]))
    for position in order:
        cell = standard[position]
        width = widths[cell]
        x, y = candidate[cell]
        row = nearest[position]
        if capacity[row] < width:
            feasible = np.flatnonzero(capacity >= width)
            if not len(feasible):
                raise RuntimeError(f"No free row segment for cell {cell} of width {width:g}")
            index = np.searchsorted(feasible, row)
            left = feasible[max(index - 1, 0)]
            right = feasible[min(index, len(feasible) - 1)]
            row = left if abs(row_y[left] - y) <= abs(row_y[right] - y) else right
        best = min((slot for slot in slots[row] if slot.reservable >= width),
                   key=lambda s: max(s.left - x, x + width - s.right, 0))
        best.cells.append(cell)
        best.used += best.spacing * math.ceil(width / best.spacing - 1e-9)
        capacity[row] = max(slot.reservable for slot in slots[row])

    for y, row in zip(row_y, slots):
        for slot in row:
            right = slot.right
            # Pack right-to-left by target X in the reserved site-aligned span.
            # The lower bound leaves room for all earlier cells in the same segment.
            cells = sorted(slot.cells, key=lambda cell: candidate[cell, 0], reverse=True)
            remaining = slot.used
            for cell in cells:
                width = widths[cell]
                remaining -= slot.spacing * math.ceil(width / slot.spacing - 1e-9)
                low = slot.left + remaining
                high = slot.start_before(right - width)
                if low > high + 1e-8:
                    raise RuntimeError(f"Reserved span is too short for cell {cell}")
                x = min(max(slot.start_at(candidate[cell, 0]), low), high)
                output[cell] = (x, y)
                right = x
    return output
