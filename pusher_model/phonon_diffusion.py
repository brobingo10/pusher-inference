from dataclasses import dataclass
import math
import numpy as np
import torch
from torch import nn
from .data import GraphBatch, collate_parents
from .geometry import cell_frame, group_mean
from .instability import CRYSTAL_FEATURES, SITE_FEATURES
from .model import MessageLayer, mlp, projected_features


@dataclass(frozen=True)
class AdapterConfig:
    width: int = 96
    cutoff: float = 5.0
    max_time: int = 200
    use_spectrum: bool = True

    def __post_init__(self):
        if self.width < 1 or self.max_time < 1 or not math.isfinite(self.cutoff) or self.cutoff <= 0:
            raise ValueError("width, max_time and cutoff must be positive")


@dataclass
class PhononBatch:
    parent: GraphBatch
    crystal: torch.Tensor
    site: torch.Tensor
    field_cartesian: torch.Tensor | None = None

    def to(self, device):
        return PhononBatch(self.parent.to(device), self.crystal.to(device), self.site.to(device),
                           self.field_cartesian.to(device) if self.field_cartesian is not None else None)


def condition_batch(parents, spectra):
    if len(parents) != len(spectra) or any(len(p.frac) != len(s.site) for p, s in zip(parents, spectra)):
        raise ValueError("Each graph needs spectral features in the parent site order")
    return PhononBatch(collate_parents(parents), torch.from_numpy(np.stack([s.crystal for s in spectra])).float(),
                       torch.from_numpy(np.concatenate([s.site for s in spectra])).float())


class ParentEncoder(nn.Module):
    """Encode an image-indexed phonon graph into mapped site and crystal features."""
    def __init__(self, config, backbone_width):
        super().__init__()
        self.config = config
        w = config.width
        self.chemical = nn.Linear(backbone_width, w)
        self.cell = mlp(6 + len(CRYSTAL_FEATURES), w, w)
        self.site = mlp(3 + 3 + len(SITE_FEATURES), w, w)
        self.edge = mlp(3 + 1 + 9 + 1, w, 2 * w)
        self.message = MessageLayer(w)
        self.pool = mlp(2 * w, w, w)

    def encode(self, batch, species_embeddings):
        graph = batch.parent
        b = graph.node_batch
        metric, force, phi = projected_features(graph, "full")
        crystal, site = batch.crystal, batch.site
        if not self.config.use_spectrum:
            crystal, site = torch.zeros_like(crystal), torch.zeros_like(site)
        cell = self.cell(torch.cat((torch.asinh(metric / 25.), torch.asinh(crystal)), 1))
        q, _ = cell_frame(graph.lattice)
        step = (q[b].mT.to(graph.frac) @ graph.harmonic_step.unsqueeze(-1)).squeeze(-1)
        site = self.site(torch.cat((torch.asinh(force / 5.), torch.asinh(step / 0.1), site), 1))
        nodes = self.chemical(species_embeddings) + site + cell[b]
        i, j = graph.edge_index
        d = graph.frac[j] + graph.image.to(graph.frac) - graph.frac[i]
        dr = (graph.lattice[b[i]] @ d.unsqueeze(-1)).squeeze(-1)
        length = dr.norm(dim=1, keepdim=True) / self.config.cutoff
        edge = torch.cat((d, length, torch.asinh(phi / 25.), graph.phi_mask[:, None].to(d)), 1)
        gate, bias = self.edge(edge).chunk(2, dim=1)
        inv_degree = torch.bincount(i, minlength=len(nodes)).clamp_min(1).to(d).reciprocal()[:, None]
        nodes = self.message(nodes, graph, gate.sigmoid(), bias, inv_degree)
        pooled = self.pool(torch.cat((group_mean(nodes, b, len(cell)), cell), 1))
        return nodes, pooled
