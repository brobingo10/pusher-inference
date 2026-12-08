import numpy as np
import torch


def _tensor(values, like):
    return torch.tensor(values, device=like.device, dtype=torch.float32)


def _residual_subspace(cell, like):
    # Use the actual translation-free Cartesian standing waves, including degenerate modes.
    root_mass = _tensor(cell.root_masses, like)
    columns = [v.reshape(3 * len(root_mass), -1) for v in cell.cartesian_bases]
    basis = _tensor(np.concatenate(columns, axis=1), like)
    q, _ = torch.linalg.qr(root_mass.repeat_interleave(3)[:, None] * basis, mode="reduced")
    return root_mass, q
