"""Linear-incidence, three-pass expansion of coarse placement coordinates."""

import numpy as np
import torch


class WeightedExpansion:
    """Prepare the original pin incidence once for all candidates on one design."""

    def __init__(self, design, mapping, device):
        degree = np.diff(design.net_ptr)
        active = (degree >= 2) & (degree <= 64) & (design.net_weight > 0)
        kept_pins = np.repeat(active, degree)
        owners = design.pin_node[kept_pins]
        edge = np.repeat(np.arange(active.sum()), degree[active])
        weight = design.net_weight[active] / (degree[active] - 1)
        area = design.size.prod(axis=1)
        self.device = torch.device(device)

        def tensor(values, dtype=torch.float32):
            return torch.as_tensor(values, dtype=dtype, device=self.device)

        self.size = tensor(design.size)
        self.original = tensor(design.xy_ll)
        self.original_exact = design.xy_ll
        self.movable_host = ~design.is_fixed
        self.lower, self.upper = tensor(design.lower), tensor(design.upper)
        self.mapping = tensor(mapping, torch.long)
        self.movable = tensor(~design.is_fixed, torch.bool)
        self.pins, self.edge = tensor(owners, torch.long), tensor(edge, torch.long)
        self.offset = tensor(design.pin_offset[kept_pins])
        self.weights = tensor(weight)
        self.degree = tensor(degree[active])
        self.net_count = int(active.sum())
        # A leave-one-pin-out mean weights each neighbour by w(e)/(degree-1).
        self.pin_weight = self.weights[self.edge]
        self.cell_weight = self.size.new_zeros(len(area)).index_add_(
            0, self.pins, self.pin_weight * (self.degree[self.edge] - 1))
        movable_ids = np.flatnonzero(~design.is_fixed)
        groups = mapping[movable_ids]
        group_area = np.bincount(groups, weights=area[movable_ids], minlength=int(mapping.max()) + 1)
        self.radius = tensor(np.sqrt(group_area[mapping]))
        connectivity = np.bincount(owners, weights=design.net_weight[active][edge], minlength=len(area))
        order = np.lexsort((movable_ids, -connectivity[movable_ids], groups))
        ordered = groups[order]
        counts = np.bincount(ordered, minlength=len(group_area))
        rank = np.arange(len(ordered)) - (counts.cumsum() - counts)[ordered]
        core = np.zeros(len(area), dtype=bool)
        core[movable_ids[order[rank < np.ceil(0.10 * counts[ordered])]]] = True
        self.free = self.movable & ~tensor(core, torch.bool)

    @torch.no_grad()
    def expand(self, xy, seed=7, iterations=3, alpha=0.6, anchor=0.35):
        if iterations < 1 or not 0 < alpha <= 1 or anchor <= 0:
            raise ValueError("Invalid weighted expansion parameters")
        xy = torch.as_tensor(xy, dtype=torch.float32, device=self.device)
        cluster_xy = self.lower + (xy + 1) * (self.upper - self.lower) / 2
        centers = cluster_xy[self.mapping]
        rng = torch.Generator(device=self.device).manual_seed(seed)
        jitter = (torch.rand(centers.shape, device=self.device, generator=rng) - 0.5) * (0.10 * self.radius[:, None])
        proposed = centers + torch.where(self.free[:, None], 0.0, jitter)
        fixed_centers = self.original + self.size / 2
        low = self.lower + self.size / 2
        high = torch.maximum(low, self.upper - self.size / 2)
        initial = torch.where(self.movable[:, None], proposed.clamp(low, high), fixed_centers)
        state = initial
        degree = self.degree[self.edge, None] - 1
        anchor_mass = self.cell_weight.clamp_min(1)[:, None] * anchor
        for _ in range(iterations):
            physical_pins = state[self.pins] + self.offset
            totals = state.new_zeros((self.net_count, 2)).index_add_(0, self.edge, physical_pins)
            pin_target = totals[self.edge] - physical_pins - degree * self.offset
            attraction = torch.zeros_like(state).index_add_(0, self.pins, self.pin_weight[:, None] * pin_target)
            target = (attraction + anchor_mass * centers) / (self.cell_weight[:, None] + anchor_mass)
            update = state.lerp(target, alpha)
            delta = update - centers
            factor = (1.2 * self.radius / delta.norm(dim=1).clamp_min(1e-8)).clamp_max(1)
            step = (centers + delta * factor[:, None]).clamp(low, high)
            state = torch.where(self.free[:, None], step, initial)
        emitted = self.original_exact.copy()
        emitted[self.movable_host] = (state - self.size / 2)[self.movable].cpu().numpy()
        return emitted
