import torch
from torch import nn
from .geometry import symmetric_components


def mlp(inputs, hidden, outputs):
    return nn.Sequential(nn.Linear(inputs, hidden), nn.SiLU(), nn.Linear(hidden, outputs))


def projected_features(graph, conditioning):
    a = graph.lattice
    node = graph.node_batch
    metric = symmetric_components(a.mT @ a)
    force = torch.zeros_like(graph.forces)
    phi = graph.phi.new_zeros((len(graph.phi), 9))
    if conditioning in ("forces", "full"):
        force = (a[node].mT @ graph.forces.unsqueeze(-1)).squeeze(-1)
    if conditioning == "full":
        edge_cell = a[node[graph.edge_index[0]]]
        phi = (edge_cell.mT @ graph.phi @ edge_cell).flatten(1)
    return metric, force, phi


class MessageLayer(nn.Module):
    """Image-edge gates modulate neighbor messages before aggregation at the center."""
    def __init__(self, width):
        super().__init__()
        self.neighbor = nn.Linear(width, width)
        self.update = mlp(2 * width, width, width)
        self.norm = nn.LayerNorm(width)

    def forward(self, nodes, graph, gate, edge_bias, inverse_degree):
        i, j = graph.edge_index
        messages = self.neighbor(nodes)[j] * gate + edge_bias
        summed = torch.zeros_like(nodes).index_add_(0, i, messages)
        update = self.update(torch.cat((nodes, summed * inverse_degree), dim=1))
        return self.norm(nodes + update)
