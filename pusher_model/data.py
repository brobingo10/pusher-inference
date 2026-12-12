from collections.abc import Mapping, Sequence
from dataclasses import dataclass, fields
import numpy as np
import torch
from ase.data import atomic_numbers
from ase.neighborlist import primitive_neighbor_list
from scipy.linalg import solve
from torch import Tensor


@dataclass
class ParentGraph:
    """Column lattice in Å, Cartesian forces and Hessians, integer neighbor images."""

    species: Tensor
    lattice: Tensor
    frac: Tensor
    forces: Tensor
    edge_index: Tensor
    image: Tensor
    phi: Tensor
    phi_mask: Tensor
    harmonic_step: Tensor

    def fractional_edges(self) -> Tensor:
        """Displacements to the indexed periodic images, including on-site blocks."""
        center, neighbor = self.edge_index
        return self.frac[neighbor] + self.image.to(self.frac) - self.frac[center]


@dataclass
class GraphBatch(ParentGraph):
    """Disjoint union of parent graphs. `node_batch` indexes the stacked lattices."""

    node_batch: Tensor

    def to(self, device: torch.device | str) -> "GraphBatch":
        return GraphBatch(**{f.name: getattr(self, f.name).to(device) for f in fields(self)})


def _geometry(geometry: Mapping) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    symbols = geometry["species"]
    try:
        species = np.asarray([atomic_numbers[s] for s in symbols], dtype=np.int64)
    except (KeyError, TypeError) as exc:
        raise ValueError("Expected one chemical element symbol per site") from exc
    if not len(species) or np.any(species < 1):
        raise ValueError("A crystal must contain atoms with positive atomic numbers")
    lattice = np.asarray(geometry["lattice_columns_angstrom"], dtype=np.float64)
    frac = np.asarray(geometry["fractional_coordinates"], dtype=np.float64)
    if lattice.shape != (3, 3) or not np.isfinite(lattice).all() or np.linalg.det(lattice) <= 0:
        raise ValueError("Expected a finite right-handed 3 x 3 column lattice")
    if frac.shape != (len(species), 3) or not ((frac >= 0) & (frac < 1)).all():
        raise ValueError("Expected one wrapped fractional position in [0,1) per site")
    return species, lattice, frac


def _fractional_tensor(frac: np.ndarray) -> Tensor:
    # Some archived coordinates lie within one float64 ulp of 1. Keep the same image at float32.
    high = np.nextafter(np.float32(1), np.float32(0))
    return torch.from_numpy(np.minimum(frac.astype(np.float32), high))


def _ifc_arrays(graph: Mapping, sites: int) -> tuple[np.ndarray, np.ndarray]:
    if not graph:
        return np.empty((0, 5), dtype=np.int64), np.empty((0, 3, 3), dtype=np.float64)
    center, neighbor, image = (np.asarray(graph[key]) for key in ("center", "neighbor", "image"))
    blocks = np.asarray(graph["phi_eV_per_angstrom2"], dtype=np.float64)
    if center.ndim != 1 or neighbor.shape != center.shape:
        raise ValueError("IFC endpoints must be equally sized vectors")
    if len(center) == 0 and image.size == 0 and blocks.size == 0:
        return np.empty((0, 5), dtype=np.int64), np.empty((0, 3, 3), dtype=np.float64)
    if (image.shape != (len(center), 3) or blocks.shape != (len(center), 3, 3)
            or not all(np.issubdtype(a.dtype, np.integer) for a in (center, neighbor, image))
            or not np.isfinite(blocks).all()):
        raise ValueError("IFCs need integer atom/image keys and one finite Cartesian 3 x 3 block per key")
    if np.any(center < 0) or np.any(center >= sites) or np.any(neighbor < 0) or np.any(neighbor >= sites):
        raise ValueError("An IFC endpoint is outside the parent cell")
    return np.column_stack((center, neighbor, image)).astype(np.int64, copy=False), blocks


def _harmonic_step(keys: np.ndarray, blocks: np.ndarray, forces: np.ndarray) -> np.ndarray:
    """Damped Cartesian Newton displacement for a cell-periodic distortion at fixed lattice."""
    n = len(forces)
    if not len(keys) or n == 1:
        return np.zeros_like(forces)
    site_blocks = np.zeros((n, n, 3, 3), dtype=np.float64)
    np.add.at(site_blocks, (keys[:, 0], keys[:, 1]), blocks)
    # Project the acoustic translations out of both indices of the Gamma-point Hessian.
    site_blocks -= site_blocks.mean(axis=0, keepdims=True)
    site_blocks -= site_blocks.mean(axis=1, keepdims=True)
    hessian = site_blocks.transpose(0, 2, 1, 3).reshape(3 * n, 3 * n)
    hessian = (hessian + hessian.T) * 0.5
    relative_force = (forces - forces.mean(axis=0)).ravel()
    # Tikhonov damping with lambda = 1 eV/Å² gives finite steps at soft/negative curvature.
    normal = hessian @ hessian + np.eye(3 * n)
    step = solve(normal, hessian @ relative_force, assume_a="pos").reshape(n, 3)
    return step - step.mean(axis=0)


def make_parent(conditioning: Mapping, cutoff: float, *, mode: str = "full") -> ParentGraph:
    """Build a cutoff graph in the supplied ordinary-recovery cell from parent inputs alone.

    The same edges (including all on-sites) serve all ablations. Absent IFC keys have a
    false mask and a zero block. Deposited blocks already include their image weights.
    The full arm uses every supplied block for its harmonic displacement, including images
    outside the cutoff. The geometry and forces arms read only their own conditioning fields.
    """
    if conditioning["q"] is not None or not np.array_equal(conditioning["generation_matrix"], np.eye(3)):
        raise ValueError("This model supports ordinary recovery with q=null and an identity generation matrix")
    if not np.isfinite(cutoff) or cutoff <= 0:
        raise ValueError("The neighbor cutoff must be positive and finite in Å")
    if mode not in ("geometry", "forces", "full"):
        raise ValueError(f"Unknown conditioning mode {mode!r}")
    species, lattice, frac = _geometry(conditioning["geometry"])
    forces = np.zeros_like(frac)
    if mode != "geometry":
        forces = np.asarray(conditioning.get("site_forces_eV_per_angstrom"), dtype=np.float64)
        if forces.shape != frac.shape or not np.isfinite(forces).all():
            raise ValueError("Expected a finite Cartesian force vector per parent site")

    # ASE uses row lattices and a strict cutoff. Include equal distances within roundoff.
    tolerance = 32 * np.finfo(np.float64).eps * max(1.0, cutoff, np.linalg.norm(lattice))
    i, j, images = primitive_neighbor_list(
        "ijS", (True, True, True), lattice.T, frac, cutoff + tolerance,
        self_interaction=True, use_scaled_positions=True,
    )
    order = np.lexsort((images[:, 2], images[:, 1], images[:, 0], j, i))
    i, j, images = i[order], j[order], images[order]
    phi = np.zeros((len(i), 3, 3), dtype=np.float64)
    mask = np.zeros(len(i), dtype=bool)
    step = np.zeros_like(forces)
    if mode == "full":
        graph = conditioning.get("ifc_graph")
        if not isinstance(graph, Mapping):
            raise ValueError("The full conditioning mode requires a parent IFC graph")
        keys, blocks = _ifc_arrays(graph, len(species))
        step = _harmonic_step(keys, blocks, forces)
        edge_rows = {tuple(key): row for row, key in enumerate(np.column_stack((i, j, images)).tolist())}
        destinations = np.fromiter(
            (edge_rows.get(tuple(key), -1) for key in keys.tolist()), dtype=np.int64, count=len(keys)
        )
        keep = destinations >= 0
        np.add.at(phi, destinations[keep], blocks[keep])
        mask[destinations[keep]] = True
    return ParentGraph(
        species=torch.from_numpy(species), lattice=torch.tensor(lattice, dtype=torch.float32),
        frac=_fractional_tensor(frac), forces=torch.tensor(forces, dtype=torch.float32),
        edge_index=torch.from_numpy(np.stack((i, j)).astype(np.int64, copy=False)),
        image=torch.from_numpy(images.astype(np.int64, copy=False)), phi=torch.tensor(phi, dtype=torch.float32),
        phi_mask=torch.from_numpy(mask), harmonic_step=torch.tensor(step, dtype=torch.float32),
    )


def collate_parents(parents: Sequence[ParentGraph]) -> GraphBatch:
    if not parents:
        raise ValueError("Cannot batch an empty parent collection")
    edge_indices, node_batch = [], []
    offset = 0
    for index, parent in enumerate(parents):
        edge_indices.append(parent.edge_index + offset)
        node_batch.append(torch.full_like(parent.species, index))
        offset += len(parent.species)
    return GraphBatch(
        species=torch.cat([p.species for p in parents]), lattice=torch.stack([p.lattice for p in parents]),
        frac=torch.cat([p.frac for p in parents]), forces=torch.cat([p.forces for p in parents]),
        edge_index=torch.cat(edge_indices, dim=1), image=torch.cat([p.image for p in parents]),
        phi=torch.cat([p.phi for p in parents]), phi_mask=torch.cat([p.phi_mask for p in parents]),
        harmonic_step=torch.cat([p.harmonic_step for p in parents]), node_batch=torch.cat(node_batch),
    )
