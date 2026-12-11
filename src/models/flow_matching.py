"""Masked conditional flow matching and a small graph-conditioned velocity field."""

import math

import torch
from torch import nn
from torch.nn import functional as F


def graph_attention(projection, graph, count, heads):
    qkv = projection.reshape(count, 3, heads, -1)
    if "padded_index" not in graph:
        q, k, v = qkv.permute(1, 2, 0, 3).unsqueeze(1).unbind()
        context = F.scaled_dot_product_attention(q, k, v).squeeze(0).transpose(0, 1)
        return context.reshape(count, -1)
    valid = graph["valid_nodes"]
    index = graph["padded_index"]
    padded = qkv.new_zeros((valid.numel(), *qkv.shape[1:])).index_copy(0, index, qkv)
    q, k, v = padded.reshape(*valid.shape, *qkv.shape[1:]).permute(2, 0, 3, 1, 4).unbind()
    context = F.scaled_dot_product_attention(q, k, v, attn_mask=valid[:, None, None, :])
    return context.transpose(1, 2).reshape(valid.numel(), -1)[index]


class HypergraphAttention(nn.Module):
    """Attend over the incident nets of each cell or coarse cluster."""

    def __init__(self, width, heads, use_attention):
        super().__init__()
        self.heads = heads
        self.value = nn.Linear(width, width)
        self.score = nn.Parameter(torch.empty(heads, width // heads))
        nn.init.xavier_uniform_(self.score)
        self.local_out = nn.Linear(width, width)
        self.norm = nn.LayerNorm(width)
        self.qkv = nn.Linear(width, width * 3) if use_attention else None
        self.global_out = nn.Linear(width, width) if use_attention else None

    def forward(self, graph, hidden):
        owners, nets = graph["pin_node"], graph["pin_net"]
        degree, weight = graph["net_degree"], graph["net_weight"]
        count, width = hidden.shape
        values = self.value(self.norm(hidden)).float().reshape(count, self.heads, width // self.heads)
        net_values = values.new_zeros((len(degree), *values.shape[1:]))
        net_values.index_add_(0, nets, values[owners])
        net_values = net_values / degree[:, None, None].clamp_min(1)
        per_pin = net_values[nets]
        logits = (F.leaky_relu(values[owners] + per_pin, 0.2) * self.score).sum(-1)
        logits = logits + weight[nets, None].clamp_min(1e-6).log()
        destinations = owners[:, None].expand(-1, self.heads)
        maxima = values.new_full((count, self.heads), -torch.inf)
        maxima.scatter_reduce_(0, destinations, logits.detach(), reduce="amax", include_self=True)
        probabilities = (logits - maxima[owners]).exp()
        scales = values.new_zeros((count, self.heads))
        scales.index_add_(0, owners, probabilities)
        messages = torch.zeros_like(values)
        messages.index_add_(0, owners, per_pin * (probabilities / scales[owners].clamp_min(1e-6))[:, :, None])
        hidden = hidden + F.silu(self.local_out(messages.reshape(count, width)))
        if self.qkv is not None:
            hidden = hidden + self.global_out(graph_attention(self.qkv(hidden), graph, count, self.heads))
        return hidden


class PlacementFlow(nn.Module):
    def __init__(self, width=32, heads=4, use_attention=True, blocks=0):
        super().__init__()
        self.heads = heads
        self.use_attention = use_attention
        self.node_in = nn.Linear(15, width)
        self.time_in = nn.Sequential(nn.Linear(8, width), nn.SiLU(), nn.Linear(width, width * 2))
        self.blocks = nn.ModuleList(HypergraphAttention(width, heads, use_attention) for _ in range(blocks))
        if not blocks:
            self.local = nn.Linear(width * 2, width)
        if not blocks and use_attention:
            self.norm = nn.LayerNorm(width)
            self.qkv = nn.Linear(width, 3 * width)
            self.attn_out = nn.Linear(width, width)
        self.velocity = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, width), nn.SiLU(), nn.Linear(width, 2))
        self.register_buffer("frequencies", torch.arange(1, 5) * math.pi, persistent=False)

    def forward(self, graph, xy, time):
        phase = xy[:, :, None] * self.frequencies[:2]
        spatial = torch.cat((phase.sin().flatten(1), phase.cos().flatten(1)), dim=-1)
        encoded = self.node_in(torch.cat((graph["node_feat"], xy, spatial), dim=-1))
        angles = time[..., None] * self.frequencies
        scale, shift = self.time_in(torch.cat((angles.sin(), angles.cos()), dim=-1)).chunk(2, dim=-1)
        if "node_graph" in graph:
            scale, shift = scale[graph["node_graph"]], shift[graph["node_graph"]]
        encoded = encoded * (1 + scale) + shift
        if self.blocks:
            for block in self.blocks:
                encoded = block(graph, encoded)
            return self.velocity(encoded)

        owners, nets = graph["pin_node"], graph["pin_net"]
        degree, weight = graph["net_degree"], graph["net_weight"]
        # Accumulate in FP32 to keep high-degree nets stable under mixed precision.
        features = encoded.float()
        aggregated = features.new_zeros((len(degree), features.shape[1]))
        aggregated.index_add_(0, nets, features[owners])
        aggregated /= degree[:, None].clamp_min(1)
        messages = torch.zeros_like(features)
        messages.index_add_(0, owners, aggregated[nets] * weight[nets, None])
        normalization = features.new_zeros(len(features))
        normalization.index_add_(0, owners, weight[nets])
        messages = messages / normalization[:, None].clamp_min(1)
        hidden = encoded + F.silu(self.local(torch.cat((features, messages), dim=-1)))
        if not self.use_attention:
            return self.velocity(hidden)

        global_context = graph_attention(self.qkv(self.norm(hidden)), graph, len(hidden), self.heads)
        return self.velocity(hidden + self.attn_out(global_context))


def lock_fixed(graph, xy):
    return torch.where(graph["movable_mask"][:, None], xy, graph["fixed_xy"])


def initial_positions(graph, generator):
    shape = graph["fixed_xy"].shape
    noise = torch.rand(shape, dtype=torch.float32, device=graph["fixed_xy"].device, generator=generator)
    return lock_fixed(graph, 2 * noise - 1)


def flow_loss(model, graph, generator):
    x0 = initial_positions(graph, generator)
    x1 = graph["x1"]
    time = torch.rand((), device=x0.device, generator=generator)
    xt = lock_fixed(graph, torch.lerp(x0, x1, time))
    mask = graph["movable_mask"]
    return F.mse_loss(model(graph, xt, time)[mask].float(), (x1 - x0)[mask])


@torch.no_grad()
def sample(model, graph, generator, steps=10, snapshot_steps=(), guidance=0.0):
    if steps < 1:
        raise ValueError("Euler steps must be positive")
    xy = initial_positions(graph, generator)
    snapshots = {0: xy} if 0 in snapshot_steps else {}
    for index in range(steps):
        time = index / steps
        velocity = model(graph, xy, xy.new_tensor(time)).float()
        if guidance:
            velocity = velocity - guidance * (1 - time) * placement_gradient(graph, xy + (1 - time) * velocity)
        xy = lock_fixed(graph, xy + velocity / steps)
        if index + 1 in snapshot_steps and index + 1 < steps:
            snapshots[index + 1] = xy
    xy = lock_fixed(graph, xy.clamp(-1, 1))
    if steps in snapshot_steps:
        snapshots[steps] = xy
    return (xy, snapshots) if snapshot_steps else xy


def placement_gradient(graph, endpoint):
    """Smooth coarse wirelength and rectangle-overlap guidance."""
    with torch.enable_grad():
        xy = lock_fixed(graph, endpoint.detach()).requires_grad_(True)
        owner, net = graph["pin_node"], graph["pin_net"]
        weight = graph["net_weight"]
        pins = xy[owner]
        wire = xy.new_zeros(())
        for sign in (1, -1):
            signed = sign * pins
            peak = xy.new_full((len(weight), 2), -torch.inf)
            peak.scatter_reduce_(0, net[:, None].expand(-1, 2), signed.detach(), reduce="amax")
            scale = ((signed - peak[net]) / 0.12).exp()
            denom = torch.zeros_like(peak).index_add_(0, net, scale).clamp_min(1e-8)
            mean = torch.zeros_like(peak).index_add_(0, net, scale * signed) / denom
            wire = wire + (mean.sum(1) * weight).sum() / weight.sum().clamp_min(1)
        delta = (xy[:, None, :] - xy[None, :, :]).abs()
        sizes = graph["node_feat"][:, :2]
        overlap = F.softplus((sizes[:, None, :] + sizes[None, :, :] - delta) / 0.05) * 0.05
        movable = graph["movable_mask"]
        pairs = torch.triu(movable[:, None] | movable[None, :], diagonal=1)
        density = overlap.prod(-1)[pairs].sum()
        grad = torch.autograd.grad(wire + 0.2 * density, xy)[0]
        grad = torch.where(movable[:, None], grad, 0)
        return (grad / grad.square().mean().sqrt().clamp_min(1e-6)).clamp(-3, 3)


def graph_to(graph, device):
    return {key: value.to(device) for key, value in graph.items() if isinstance(value, torch.Tensor)}
