"""Pack independent placement graphs and sample them with coarse physical guidance."""

import torch
from torch.nn import functional as F

from src.models.flow_matching import initial_positions, lock_fixed


def pack_graphs(graphs):
    nodes = torch.tensor([len(g["node_feat"]) for g in graphs])
    nets = torch.tensor([len(g["net_degree"]) for g in graphs])
    batch_size = len(graphs)
    width = int(nodes.max())
    valid = torch.arange(width)[None, :] < nodes[:, None]
    node_ptr = F.pad(nodes.cumsum(0), (1, 0))
    net_ptr = F.pad(nets.cumsum(0), (1, 0))
    graph = {key: torch.cat([g[key] for g in graphs]) for key in
             ("node_feat", "movable_mask", "fixed_xy", "net_degree", "net_weight")}
    for key, pointers in (("pin_node", node_ptr), ("pin_net", net_ptr)):
        graph[key] = torch.cat([g[key] + offset for g, offset in zip(graphs, pointers)])
    graph["node_ptr"] = node_ptr
    graph["net_ptr"] = net_ptr
    graph["valid_nodes"] = valid
    graph["padded_index"] = valid.flatten().nonzero().flatten()
    graph["node_graph"] = torch.repeat_interleave(torch.arange(batch_size), nodes)
    graph["net_graph"] = torch.repeat_interleave(torch.arange(batch_size), nets)
    graph["movable_per_graph"] = torch.zeros(batch_size, dtype=torch.long).index_add_(
        0, graph["node_graph"], graph["movable_mask"].long())
    if all("x1" in g for g in graphs):
        graph["x1"] = torch.cat([g["x1"] for g in graphs])
    return graph


def batch_loss(model, graph, generator):
    x0 = initial_positions(graph, generator)
    time = torch.rand(len(graph["valid_nodes"]), device=x0.device, generator=generator)
    target = graph["x1"] - x0
    xy = lock_fixed(graph, x0 + time[graph["node_graph"], None] * target)
    per_node = (model(graph, xy, time).float() - target).square().mean(1)
    per_graph = time.new_zeros(len(time)).index_add_(0, graph["node_graph"], per_node * graph["movable_mask"])
    return (per_graph / graph["movable_per_graph"].clamp_min(1)).mean()


def placement_energy(graph, xy, density_weight):
    """Weighted-average HPWL and size-aware soft overlap for each input graph."""
    owners, nets = graph["pin_node"], graph["pin_net"]
    weight = graph["net_weight"]
    pins = xy[owners]
    wire = torch.zeros_like(weight)
    for sign in (1, -1):
        coordinates = sign * pins
        indices = nets[:, None].expand(-1, 2)
        maximum = xy.new_full((len(weight), 2), -torch.inf)
        maximum.scatter_reduce_(0, indices, coordinates.detach(), reduce="amax")
        kernel = ((coordinates - maximum[nets]) / 0.10).exp()
        denominator = xy.new_zeros((len(weight), 2)).index_add_(0, nets, kernel)
        numerator = xy.new_zeros((len(weight), 2)).index_add_(0, nets, kernel * coordinates)
        wire = wire + (numerator / denominator.clamp_min(1e-8)).sum(dim=1)
    valid = graph["valid_nodes"]
    num_graphs, width = valid.shape
    net_graph = graph["net_graph"]
    wire_total = xy.new_zeros(num_graphs).index_add_(0, net_graph, wire * weight)
    wire_total = wire_total / xy.new_zeros(num_graphs).index_add_(0, net_graph, weight).clamp_min(1)
    index = graph["padded_index"]
    padded = xy.new_zeros((valid.numel(), 2)).index_copy(0, index, xy).reshape(num_graphs, width, 2)
    sizes = xy.new_zeros((valid.numel(), 2)).index_copy(0, index, graph["node_feat"][:, :2])
    sizes = sizes.reshape(num_graphs, width, 2)
    movable = valid.new_zeros(valid.numel()).index_copy(0, index, graph["movable_mask"]).reshape_as(valid)
    delta = (padded[:, :, None] - padded[:, None, :]).abs()
    overlap = F.softplus((sizes[:, :, None] + sizes[:, None, :] - delta) / 0.02) * 0.02
    pairs = (movable[:, :, None] | movable[:, None, :]) & valid[:, :, None] & valid[:, None, :]
    density = (overlap.prod(dim=-1) * pairs.triu(diagonal=1)).sum(dim=(1, 2))
    return wire_total + density_weight * density / graph["movable_per_graph"].clamp_min(1)


@torch.no_grad()
def sample_candidates(model, graph, generator, steps=24, integrator="euler", guidance=0.0, density_weight=5.0):
    """Sample one candidate per packed graph, rank them by their coarse energy."""
    if steps < 1 or integrator not in {"euler", "heun"} or min(guidance, density_weight) < 0:
        raise ValueError("Invalid sampling protocol")
    xy = initial_positions(graph, generator)
    batch_size = len(graph["valid_nodes"])
    node_graph = graph["node_graph"]

    def velocity(position, time):
        field = model(graph, position, xy.new_full((batch_size,), time)).float()
        if guidance and time < 1:
            with torch.enable_grad():
                endpoint = lock_fixed(graph, position + (1 - time) * field).detach().requires_grad_(True)
                gradient, = torch.autograd.grad(placement_energy(graph, endpoint, density_weight).sum(), endpoint)
            gradient = gradient * graph["movable_mask"][:, None]
            rms = xy.new_zeros(batch_size).index_add_(0, node_graph, gradient.square().mean(dim=1))
            rms = (rms / graph["movable_per_graph"].clamp_min(1)).sqrt().clamp_min(1e-6)
            field = field - guidance * (1 - time) * (gradient / rms[node_graph, None]).clamp(-3, 3)
        return field

    for k in range(steps):
        field = velocity(xy, k / steps)
        proposed = lock_fixed(graph, xy + field / steps)
        if integrator == "heun":
            field = (field + velocity(proposed, (k + 1) / steps)) / 2
            proposed = lock_fixed(graph, xy + field / steps)
        xy = proposed
    xy = lock_fixed(graph, xy.clamp(-1, 1))
    return xy, placement_energy(graph, xy, density_weight)
