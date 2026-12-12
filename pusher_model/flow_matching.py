from dataclasses import dataclass
import math
import numpy as np
import torch
from torch import nn
from .data import GraphBatch, make_parent
from .geometry import cell_frame, group_mean
from .model import mlp
from .mode_projection import project_mode_displacements
from .one_pass import _residual_subspace
from .phonon_diffusion import AdapterConfig, ParentEncoder, TACEAdapter, condition_batch
from .saddle_generator import frac_after_field
from .tace_encoder import TACEEncoder


FLOW_MODULES = ("backbone", "adapter", "velocity")


FLOW_SETTINGS = dict(solver="euler", steps=8, path="linear-internal-cartesian",
                     source_mode_rms_angstrom=0.05, source_isotropic_rms_angstrom=0.01,
                     velocity_scale_angstrom=0.10)


@dataclass
class FlowContext:
    graph: GraphBatch
    nodes: torch.Tensor
    pooled: torch.Tensor
    site_axes: torch.Tensor
    parent_edge_body: torch.Tensor
    mode_factors: list[tuple[torch.Tensor, torch.Tensor]]
    site_masses: torch.Tensor
    total_masses: torch.Tensor
    site_counts: list[int]

    def centered(self, vectors):
        """Remove only the rigid translation, independently for each crystal."""
        groups = self.graph.node_batch
        weighted = vectors.new_zeros((len(self.total_masses), 3))
        weighted.index_add_(0, groups, self.site_masses[:, None] * vectors)
        return vectors - (weighted / self.total_masses[:, None])[groups]


class CrystalVelocity(nn.Module):
    """An atom-wise Cartesian vector field with current periodic edge geometry."""

    def __init__(self, width, cutoff):
        super().__init__()
        self.cutoff = cutoff
        self.site = mlp(2 * width + 6 + 5, width, width)
        self.message = mlp(width + 4, width, width)
        self.output = mlp(2 * width, width, 3)

    def forward(self, context, positions, time):
        # positions are UNWRAPPED Cartesian displacements in Å from the mapped parent.
        # Following the same periodic image on an edge keeps it continuous at a cell face.
        groups = context.graph.node_batch
        center, neighbor = context.graph.edge_index
        scale = FLOW_SETTINGS["velocity_scale_angstrom"]
        with torch.autocast(device_type=positions.device.type, enabled=False):
            axes = context.site_axes
            body = (axes.mT @ positions.unsqueeze(-1)).squeeze(-1)
            parallel = project_mode_displacements(positions, context.mode_factors, context.site_counts)
            mode_body = (axes.mT @ parallel.unsqueeze(-1)).squeeze(-1)
            edges = context.parent_edge_body + body[neighbor] - body[center]
            edges = torch.cat((edges, edges.norm(dim=1, keepdim=True)), dim=1) / self.cutoff
            phase = math.pi * time
            clock = torch.stack((time, phase.sin(), phase.cos(), (2*phase).sin(), (2*phase).cos()), dim=1)
        site_inputs = torch.cat((context.nodes, context.pooled[groups], torch.asinh(body / scale),
                                 torch.asinh(mode_body / scale), clock[groups]), dim=1)
        sites = self.site(site_inputs)
        messages = self.message(torch.cat((sites[neighbor], edges), dim=1))
        surroundings = group_mean(messages.float(), center, len(sites))
        body_velocity = self.output(torch.cat((sites, surroundings), dim=1))
        with torch.autocast(device_type=positions.device.type, enabled=False):
            velocity = (axes @ (scale * body_velocity.float()).unsqueeze(-1)).squeeze(-1)
            return context.centered(velocity)


class FlowMatchingGenerator(nn.Module):
    """Encode the parent once and transport random internal displacements to daughters."""

    @classmethod
    def from_tace(cls, checkpoint, config=AdapterConfig(), *, trainable=False):
        """Initialize a new flow with pretrained TACE-OAM-L and fresh Pusher layers."""
        return cls(TACEEncoder(checkpoint, trainable=trainable), config)

    def __init__(self, embedding, config):
        super().__init__()
        self.config = config
        self.backbone = embedding
        if isinstance(embedding, TACEEncoder):
            self.adapter = TACEAdapter(config, embedding.output_dim)
        else:
            self.backbone.requires_grad_(False)
            self.adapter = ParentEncoder(config, embedding.embedding_dim)
        self.velocity = CrystalVelocity(config.width, config.cutoff)

    def prepare_batch(self, cells):
        """Build both graphs in the same mapped site order, with independent cutoffs."""
        batch = condition_batch([make_parent(cell.conditioning, self.config.cutoff) for cell in cells],
                                [cell.spectrum for cell in cells])
        if isinstance(self.backbone, TACEEncoder):
            batch.tace_graph = self.backbone.prepare(cell.conditioning["geometry"] for cell in cells)
        return batch

    def encode(self, batch, cells):
        graph = batch.parent
        if isinstance(self.backbone, TACEEncoder):
            if batch.tace_graph is None:
                raise ValueError("Use model.prepare_batch(cells) to build the TACE-OAM-L neighborhood")
            descriptors = self.backbone(batch.tace_graph)
        else:
            descriptors = self.backbone(graph.species - 1)
        nodes, pooled = self.adapter.encode(batch, descriptors)
        with torch.autocast(device_type=nodes.device.type, enabled=False):
            axes = cell_frame(graph.lattice)[0].float()[graph.node_batch]
            center = graph.edge_index[0]
            parent_delta = graph.fractional_edges()
            parent_edge = (graph.lattice[graph.node_batch[center]] @ parent_delta.unsqueeze(-1))
            parent_edge_body = (axes[center].mT @ parent_edge).squeeze(-1)
            masses, mode_factors = [], []
            for cell in cells:
                root_mass, basis = _residual_subspace(cell, nodes)
                root = root_mass.repeat_interleave(3)
                # Keep the mass-weighted basis and mass factors, not a dense projector.
                mode_factors.append((root, basis))
                masses.append(root_mass.square())
            return FlowContext(graph, nodes, pooled, axes, parent_edge_body, mode_factors,
                               torch.cat(masses), torch.stack([mass.sum() for mass in masses]),
                               [len(mass) for mass in masses])

    def sample_source(self, context, cells, generator, mode_rng):
        """Give the selected unstable subspaces most variance and every internal direction support."""
        parts, amplitudes = [], []
        for cell in cells:
            directions = cell.draw_fields(mode_rng)  # one unit-RMS real standing wave per eigenspace
            signed = mode_rng.normal(size=len(directions)) * FLOW_SETTINGS["source_mode_rms_angstrom"] / math.sqrt(len(directions))
            parts.append(np.einsum("k,kni->ni", signed, directions))
            amplitudes.append(signed)
        mode_displacement = torch.as_tensor(np.concatenate(parts), device=context.nodes.device, dtype=torch.float32)
        body_noise = torch.randn(mode_displacement.shape, generator=generator, device=mode_displacement.device)
        with torch.autocast(device_type=body_noise.device.type, enabled=False):
            isotropic = (context.site_axes @ body_noise.float().unsqueeze(-1)).squeeze(-1)
            isotropic = isotropic * (FLOW_SETTINGS["source_isotropic_rms_angstrom"] / math.sqrt(3))
            return context.centered(mode_displacement + isotropic), amplitudes

    def integrate(self, context, start, *, work=None):
        """Eight explicit Euler velocity evaluations; share the encoder across all updates."""
        state = start
        steps = FLOW_SETTINGS["steps"]
        for step in range(steps):
            time = state.new_full((len(context.total_masses),), step / steps)
            if work is not None:
                work["network_evaluations"] += 1
            velocity = self.velocity(context, state, time)
            state = context.centered(state + velocity / steps)
        return state

    def forward(self, batch, cells, *, generator, mode_rng, work=None):
        if work is not None:
            work["parent_encoder_evaluations"] = work.get("parent_encoder_evaluations", 0) + 1
        context = self.encode(batch, cells)
        start, amplitudes = self.sample_source(context, cells, generator, mode_rng)
        end = self.integrate(context, start, work=work)
        return self.fractional(context, end), start, amplitudes

    @staticmethod
    def fractional(context, state):
        with torch.autocast(device_type=state.device.type, enabled=False):
            # A float32 coordinate just below one can round to one on wrapping.
            return frac_after_field(context.graph, state).remainder(1)


@torch.no_grad()
def generate_flow(model, cell, rng, *, work=None):
    """Return a parent-only draw with its actual neural work and frozen cell/site map."""
    if work is None:
        work = {}
    work.setdefault("network_evaluations", 0)
    work.setdefault("calculator_geometry_updates", 0)
    device = next(model.velocity.parameters()).device
    batch = model.prepare_batch([cell]).to(device)
    generator = torch.Generator(device=device).manual_seed(int(rng.integers(2**63 - 1)))
    frac, source, amplitudes = model(batch, [cell], generator=generator, mode_rng=rng, work=work)
    if not torch.isfinite(frac).all():
        raise FloatingPointError("Nonfinite coordinates in flow-matching emission")
    coords = frac.cpu().numpy()
    parent = cell.conditioning["geometry"]
    geometry = dict(species=parent["species"], lattice_columns_angstrom=parent["lattice_columns_angstrom"],
                    fractional_coordinates=coords.tolist())
    resolved = cell.fit_daughter(coords)
    return dict(geometry=geometry, seed_cartesian_angstrom=source.tolist(),
                signed_amplitudes_angstrom=amplitudes[0].tolist(),
                final_mode_rms_angstrom=np.sqrt(np.square(resolved).sum(-1).mean(1)).tolist(),
                selection=cell.selection, daughter_phonon_status="unassessed",
                flow_solver=FLOW_SETTINGS["solver"], flow_steps=FLOW_SETTINGS["steps"], **work)
