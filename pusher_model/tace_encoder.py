"""The pretrained TACE-OAM-L representation for periodic parent structures."""
import hashlib
from pathlib import Path

from ase import Atoms
import torch
from torch import nn

from .data import _geometry


TACE_SHA256 = "448ff14c92d0fe29b8f038e98ffad02bccfc77012d85cc29cc2e7a7a8b1e4a5a"


def _load_oam_l(checkpoint):
    # Check the configuration as well as the tensors before TACE resolves model classes.
    with Path(checkpoint).open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != TACE_SHA256:
            raise ValueError("Expected the pinned TACE-OAM-L.pt checkpoint (SHA-256 mismatch)")
        stream.seek(0)
        state = torch.load(stream, map_location="cpu", weights_only=True)

    # Keep the released v1 flow usable without the optional TACE dependencies.
    from tace.lightning import create_model
    from tace.utils.utils import torch_default_dtype

    weights = state.pop("state_dict")
    with torch.random.fork_rng(devices=[]), torch_default_dtype(torch.float32):
        model = create_model(**state)
    model.load_state_dict(weights, strict=True)
    # Use upstream graph preparation without enabling position or strain derivatives.
    model.reset_target_property([])
    return model.requires_grad_(False)


class TACEEncoder(nn.Module):
    """Return TACE's final scalar descriptors, in the input site order, before readout."""

    def __init__(self, checkpoint, *, trainable=False):
        super().__init__()
        self.model = _load_oam_l(checkpoint)
        self.element = self.model.get_torch_element()
        self.cutoff = self.model.get_cutoff()
        self.trainable = trainable
        self.representation.requires_grad_(trainable)
        self.train(self.training)

    @property
    def representation(self):
        return self.model.readout_fn.representation

    @property
    def output_dim(self):
        return self.representation.irreps_out.dim

    def train(self, mode=True):
        return super().train(mode and self.trainable)

    def prepare(self, geometries):
        """Build the native 6 Å graph from unrounded mapped parents on the CPU."""
        from tace.dataset.graph import from_atoms
        from tace.dataset.quantity import KeySpecification
        from torch_geometric.data import Batch

        keys = KeySpecification.from_defaults()
        graphs = []
        for geometry in geometries:
            numbers, lattice, frac = _geometry(geometry)
            unsupported = set(numbers.tolist()).difference(self.element.zs)
            if unsupported:
                raise ValueError(f"TACE-OAM-L does not support atomic numbers {sorted(unsupported)}")
            # Pusher stores column lattices. ASE and TACE store lattice vectors as rows.
            atoms = Atoms(numbers=numbers, cell=lattice.T, scaled_positions=frac, pbc=True)
            graphs.append(from_atoms(
                self.element, atoms, self.cutoff, max_neighbors=self.model.get_max_neighbors(),
                keyspec=keys, target_property=[], embedding_property=[], training=False,
                neighborlist_backend="matscipy",
            ))
        if not graphs:
            raise ValueError("Cannot encode an empty parent collection")
        return Batch.from_data_list(graphs)

    def forward(self, data):
        # The first four layers carry higher-order irreps. Only the last is purely 64x0e.
        with torch.autocast(device_type=data.positions.device.type, enabled=False):
            graph = self.model.prepare_graph(data)
            return self.representation(data, graph)["descriptors"][-1]
