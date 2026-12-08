import torch


def frac_after_field(graph, field):
    delta = torch.linalg.solve(graph.lattice[graph.node_batch].float(), field.float().unsqueeze(-1)).squeeze(-1)
    return (graph.frac + delta).remainder(1.)
