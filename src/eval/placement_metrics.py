"""Full-net HPWL and rectangle-bin density for Phase 4 diagnostics."""

import ctypes

import numpy as np


class PlacementMetrics:
    def __init__(self, design, mapping, library, target, perl_geometry=False):
        self.design = design
        self.mapping = mapping
        self.target = target
        self.perl_geometry = perl_geometry
        self.library = library
        integer, real = ctypes.c_int, ctypes.c_double
        doubles = np.ctypeslib.ndpointer(np.float64, flags="C_CONTIGUOUS")
        integers = np.ctypeslib.ndpointer(np.int32, flags="C_CONTIGUOUS")
        floats = np.ctypeslib.ndpointer(np.float32, flags="C_CONTIGUOUS")
        library.placement_bin_areas.argtypes = [integer, doubles, doubles, real, real, real, real,
                                                   real, integer, integer, doubles]
        library.placement_net_hpwl.argtypes = [integer, integers, integers, doubles, floats,
                                                  integer, doubles]
        library.placement_bin_areas.restype = library.placement_net_hpwl.restype = None
        y, height, origin, site_width, spacing, sites = design.rows.T
        row_width = sites if perl_geometry else site_width + (sites - 1) * spacing
        self.lower = np.array([origin.min(), y.min()])
        self.upper = np.array([(origin + row_width).max(), (y + height).max()])
        self.bin = 10 * design.row_height
        self.shape = np.ceil((self.upper - self.lower) / self.bin).astype(int)
        capacity = self.bin_areas(np.column_stack((origin, y)), np.column_stack((row_width, height)))
        fixed = design.is_fixed
        fixed_area = self.bin_areas(design.xy_ll[fixed], design.size[fixed])
        self.free = np.maximum(capacity - fixed_area, 0)
        self.movable = ~fixed
        self.movable_size = np.ascontiguousarray(design.size[self.movable])
        self.movable_area = self.movable_size.prod(axis=1).sum()
        self.pointers = np.ascontiguousarray(design.net_ptr, dtype=np.int32)
        self.owners = np.ascontiguousarray(design.pin_node, dtype=np.int32)
        self.offsets = np.ascontiguousarray(design.pin_offset, dtype=np.float32)
        self.half_size = design.size / 2
        degrees = np.diff(self.pointers)
        self.nonempty = np.flatnonzero(degrees > 0)
        projected = mapping[self.owners]
        starts = self.pointers[self.nonempty]
        internal = np.ones(len(degrees), dtype=bool)
        internal[self.nonempty] = (np.minimum.reduceat(projected, starts) ==
                                   np.maximum.reduceat(projected, starts))
        self.net_category = 2 * (degrees > 64).astype(int) + ~internal

    def bin_areas(self, lower, size):
        result = np.zeros(int(self.shape.prod()), dtype=np.float64)
        self.library.placement_bin_areas(len(lower), np.ascontiguousarray(lower, dtype=np.float64),
                                            np.ascontiguousarray(size, dtype=np.float64), *self.lower,
                                            *(self.upper - self.lower), self.bin, *self.shape, result)
        return result

    def hpwl(self, coords):
        values = np.empty(len(self.pointers) - 1, dtype=np.float64)
        coords = np.ascontiguousarray(coords + self.half_size, dtype=np.float64)
        self.library.placement_net_hpwl(len(values), self.pointers, self.owners, coords,
                                           self.offsets, int(self.perl_geometry), values)
        parts = np.bincount(self.net_category, weights=values, minlength=4)
        return dict(hpwl=float(parts.sum()), hpwl_internal=float(parts[0] + parts[2]),
                    hpwl_external=float(parts[1] + parts[3]), hpwl_high_fanout=float(parts[2] + parts[3]))

    def project(self, xy):
        centers = self.design.lower + (xy + 1) * (self.design.upper - self.design.lower) / 2
        projected = centers[self.mapping] - self.half_size
        projected[~self.movable] = self.design.xy_ll[~self.movable]
        return projected

    def measure(self, coords):
        stats = self.hpwl(coords)
        occupied = self.bin_areas(coords[self.movable], self.movable_size)
        overflow = np.maximum(occupied - self.target * self.free, 0).sum() / self.movable_area
        # Normalize the 12-unit ISPD reference formula when site units change.
        scaled = (36 * self.target * overflow) ** 2
        stats.update(overflow_fraction=float(overflow), density_overflow=float(scaled),
                     density_adjusted_hpwl=float(stats["hpwl"] * (1 + scaled / 100)))
        return stats
