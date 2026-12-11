"""XDP-inspired mixed-size legalization and strictly local detailed placement."""

import ctypes
import hashlib
from pathlib import Path
import shutil
import subprocess
from tempfile import TemporaryDirectory

import numpy as np
from scipy.optimize import linprog
from scipy.sparse import coo_matrix

from src.eval.legalize import fixed_subrows, legalize, reserve_macros, subtract


def compile_xdp(folder):
    """Build the C++17 kernels next to the experiment cache."""
    source = Path(__file__).with_name("xdp_kernels.cpp")
    compiler = shutil.which("g++")
    if compiler is None:
        raise RuntimeError("The XDP backend requires g++ with C++17 support")
    suffix = ".dll" if __import__("os").name == "nt" else ".so"
    key = hashlib.sha256(source.read_bytes()).hexdigest()[:16]
    folder.mkdir(parents=True, exist_ok=True)
    output = (folder / f"xdp-{key}{suffix}").resolve()
    if not output.is_file():
        with TemporaryDirectory(dir=folder) as staged:
            temp = Path(staged) / output.name
            subprocess.run([compiler, "-O3", "-std=c++17", "-shared", "-fPIC",
                            str(source), "-o", str(temp)], check=True)
            temp.replace(output)
    library = ctypes.CDLL(str(output))
    integer, number = ctypes.c_int, ctypes.c_double
    ints = np.ctypeslib.ndpointer(np.int32, flags="C_CONTIGUOUS")
    nums = np.ctypeslib.ndpointer(np.float64, flags="C_CONTIGUOUS")
    real32 = np.ctypeslib.ndpointer(np.float32, flags="C_CONTIGUOUS")
    mask = np.ctypeslib.ndpointer(np.uint8, flags="C_CONTIGUOUS")
    library.xdp_lg.argtypes = [integer, ints, integer, nums, ints, nums, nums, nums, ints,
                               nums, ints, ints, ints, ints, ints, real32, integer]
    library.xdp_dp.argtypes = [integer, ints, ints, nums, integer, ints, ints, nums, integer, mask, nums,
                               nums, ints, ints, ints, ints, ints, real32,
                               number, number, number, number, number, number, number, integer, ints]
    library.xdp_lg.restype = library.xdp_dp.restype = integer
    return library


def macro_rows(design, row_y, xy, macros):
    first = np.searchsorted(row_y, xy[macros, 1])
    depth = np.ceil(design.size[macros, 1] / design.row_height).astype(int)
    return [range(a, a + b) for a, b in zip(first, depth)]


def blocking_slots(design, xy, macros):
    row_y, slots = fixed_subrows(design)
    for node, occupied in zip(macros, macro_rows(design, row_y, xy, macros)):
        x = xy[node, 0]
        for row in occupied:
            slots[row] = subtract(slots[row], x, x + design.size[node, 0])
    return row_y, slots


def macro_projection(design, candidate, xy, macros):
    """Minimize L1 X displacement in the legal row assignment and macro order."""
    if not len(macros):
        return xy, "no_movable_macros"
    row_y, free = fixed_subrows(design)
    row_grid = design.rows[:, 4]
    spacing = row_grid[0]
    origin = design.rows[0, 2]
    offsets = (design.rows[:, 2] - origin) / spacing
    if np.any(row_grid != spacing) or not np.allclose(offsets, np.round(offsets), rtol=0, atol=1e-8):
        return xy, "greedy_incompatible_site_grids"
    footprint = macro_rows(design, row_y, xy, macros)
    by_row = [[] for _ in row_y]
    bounds = []
    for j, (node, occupied) in enumerate(zip(macros, footprint)):
        x, width = xy[node, 0], design.size[node, 0]
        lo, hi = -np.inf, np.inf
        for i in occupied:
            slot = next((s for s in free[i] if s.left <= x + 1e-8 and x + width <= s.right + 1e-8), None)
            if slot is None:
                return xy, "greedy_no_lp_interval"
            lo = max(lo, slot.start_at(slot.left))
            hi = min(hi, slot.start_before(slot.right - width))
            by_row[i].append(j)
        bounds.append((lo, hi))
    edges = set()
    for objects in by_row:
        objects.sort(key=lambda j: (xy[macros[j], 0], j))
        edges.update(zip(objects[:-1], objects[1:]))
    n = len(macros)
    ids = np.arange(n)
    edge_left, edge_right = np.asarray(sorted(edges), dtype=np.int32).reshape(-1, 2).T
    width_sites = np.ceil(design.size[macros, 0] / spacing - 1e-9).astype(np.int64)
    widths = spacing * width_sites
    variables = np.r_[ids, ids + n, ids, ids + n, edge_left, edge_right]
    rows = np.r_[ids, ids, ids + n, ids + n, 2 * n + np.arange(len(edges)),
                 2 * n + np.arange(len(edges))]
    values = np.r_[np.ones(n), -np.ones(2 * n), -np.ones(n), np.ones(len(edges)), -np.ones(len(edges))]
    matrix = coo_matrix((values, (rows, variables)), shape=(2 * n + len(edges), 2 * n)).tocsr()
    x_target = candidate[macros, 0]
    result = linprog(np.r_[np.zeros(n), np.ones(n)], A_ub=matrix,
                     b_ub=np.r_[x_target, -x_target, -widths[edge_left]],
                     bounds=bounds + [(0, None)] * n, method="highs", options={"time_limit": 12})
    if not result.success:
        return xy, f"greedy_lp_status_{result.status}"
    limits = np.rint((np.asarray(bounds) - origin) / spacing).astype(np.int64)
    lower, upper = limits[:, 0], limits[:, 1].copy()
    successors = [[] for _ in range(n)]
    for left, right in zip(edge_left, edge_right):
        successors[left].append(right)
    order = np.argsort(xy[macros, 0], kind="stable")
    # Tighten the latest start sites before repairing rounded separations forward.
    # Independent rounding can make a pair at half sites overlap by one site.
    for left in order[::-1]:
        for right in successors[left]:
            upper[left] = min(upper[left], upper[right] - width_sites[left])
    if np.any(lower > upper):
        return xy, "greedy_site_validation"
    sites = np.floor((result.x[:n] - origin) / spacing + 0.5).astype(np.int64)
    sites = sites.clip(lower, upper)
    for left in order:
        for right in successors[left]:
            sites[right] = max(sites[right], sites[left] + width_sites[left])
    if np.any(sites > upper) or np.any(sites[edge_left] + width_sites[edge_left] > sites[edge_right]):
        return xy, "greedy_site_validation"
    projected = xy.copy()
    projected[macros, 0] = origin + spacing * sites
    return projected, "x_linear_program"


class XDP:
    def __init__(self, design, folder):
        self.design = design
        self.library = compile_xdp(folder)
        self.macros = np.flatnonzero(~design.is_fixed & (design.size[:, 1] > design.row_height))
        self.standard = np.flatnonzero(~design.is_fixed & (design.size[:, 1] == design.row_height))
        if len(self.standard) + len(self.macros) != (~design.is_fixed).sum():
            raise ValueError("XDP requires a supported row height for each movable cell")
        owners = design.pin_node.astype(np.int32, copy=False)
        pointers = design.net_ptr.astype(np.int32, copy=False)
        pin_net = np.repeat(np.arange(len(pointers) - 1, dtype=np.int32), np.diff(pointers))
        cell_ptr = np.r_[0, np.cumsum(np.bincount(owners, minlength=len(design.size)))].astype(np.int32)
        cell_pins = np.argsort(owners, kind="stable").astype(np.int32)
        self.nets = (pointers, owners, pin_net, cell_ptr, cell_pins, design.pin_offset)

    def legalize(self, proposed, radius=4):
        design = self.design
        _, _, base = reserve_macros(design, proposed)
        output, macro_status = macro_projection(design, proposed, base, self.macros)
        row_y, slots = blocking_slots(design, output, self.macros)
        row_ptr = np.r_[0, np.cumsum([len(row) for row in slots])].astype(np.int32)
        space = np.array([(s.start_at(s.left), s.right, s.origin, s.spacing) for row in slots for s in row],
                         dtype=np.float64).reshape(-1, 4)
        candidate = np.ascontiguousarray(proposed, dtype=np.float64).copy()
        candidate[design.is_fixed] = design.xy_ll[design.is_fixed]
        candidate[self.macros] = output[self.macros]
        standard = self.standard[np.lexsort((candidate[self.standard, 1], -design.size[self.standard, 0]))]
        order = standard.astype(np.int32)
        assignment = np.full(len(design.size), -2, dtype=np.int32)
        assignment[order] = -1
        status = self.library.xdp_lg(len(order), order, len(row_y), row_y, row_ptr, space, candidate,
                                     output, assignment, design.size, *self.nets, radius)
        if status:
            output = legalize(design, proposed)
            row_y, slots = blocking_slots(design, output, self.macros)
            row_ptr = np.r_[0, np.cumsum([len(row) for row in slots])].astype(np.int32)
            space = np.array([(s.start_at(s.left), s.right, s.origin, s.spacing) for row in slots for s in row],
                             dtype=np.float64).reshape(-1, 4)
            row_ids = np.searchsorted(row_y, output[standard, 1])
            by_row = np.argsort(row_ids, kind="stable")
            limits = np.searchsorted(row_ids[by_row], np.arange(len(row_y) + 1))
            for i in range(len(row_y)):
                nodes = standard[by_row[limits[i]:limits[i + 1]]]
                assignment[nodes] = -1
                for j in range(row_ptr[i], row_ptr[i + 1]):
                    left, right = space[j, :2]
                    selected = nodes[(output[nodes, 0] >= left - 1e-8)
                                     & (output[nodes, 0] + design.size[nodes, 0] <= right + 1e-8)]
                    assignment[selected] = j
            macro_status += "_v1_fallback"
        if np.any(assignment[standard] < 0):
            raise RuntimeError("Missing standard-cell subrow assignment")
        return output, (row_y, row_ptr, space, assignment), macro_status

    def detail(self, xy, layout, passes=2, density_weight=0.15, target=0.60):
        if passes < 1 or density_weight < 0 or not 0 < target <= 1:
            raise ValueError("Invalid XDP refinement settings")
        row_y, row_ptr, space, assignment = layout
        design = self.design
        spacings = np.ascontiguousarray(space[:, 3])
        cells = self.standard[np.argsort(assignment[self.standard], kind="stable")].astype(np.int32)
        ptr = np.r_[0, np.cumsum(np.bincount(assignment[cells], minlength=len(space)))].astype(np.int32)
        result = np.ascontiguousarray(xy).copy()
        stats = np.zeros(4, dtype=np.int32)
        row_group = np.arange(len(space), dtype=np.int32)
        self.library.xdp_dp(len(space), ptr, cells, spacings, len(row_y), row_ptr, row_group, row_y,
                            len(design.size), design.is_fixed.astype(np.uint8), design.size, result,
                            *self.nets, *design.lower, *design.upper, 10 * design.row_height, target,
                            density_weight, passes, stats)
        if not np.array_equal(result[design.is_fixed], design.xy_ll[design.is_fixed]):
            raise RuntimeError("Fixed objects changed in XDP")
        return result, dict(zip(("windows", "window_changes", "cross_row_trials", "cross_row_changes"),
                                map(int, stats)))
