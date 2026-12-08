from dataclasses import dataclass
import numpy as np
from ase.data import atomic_numbers


FREQUENCY_FLOOR_THZ = -0.10


DEGENERACY_TOL_THZ = 1e-4


CRYSTAL_FEATURES = (
    "spectrum_known", "minimum_thz", "floor_thz", "is_unstable", "unstable_fraction",
    "log1p_unstable_count", "log_grid_x", "log_grid_y", "log_grid_z",
    "canonical_q_x", "canonical_q_y", "canonical_q_z", "subspace_rank",
)


SITE_FEATURES = ("xx", "yy", "zz", "sqrt2_xy", "sqrt2_xz", "sqrt2_yz")


@dataclass(frozen=True)
class SoftMode:
    """Lowest saved unstable subspace in native Cartesian axes and graph site order.

    q is the exact stored representative in fractional reciprocal coordinates.
    Eigenvector columns have unit mass-weighted norm. A standing wave uses
    Re[(E_i c) exp(2πi q·(R+s_i))] / sqrt(m_i) at graph copy (i, R).
    mesh_grid records the three Γ-centered mesh dimensions.
    """

    q: np.ndarray
    frequency_thz: float
    eigenvectors: np.ndarray
    masses_amu: np.ndarray
    mesh_grid: np.ndarray | None = None


@dataclass(frozen=True)
class ParentInstability:
    """Global features [13], QR body-frame site tensors [N,6], optional native mode."""

    crystal: np.ndarray
    site: np.ndarray
    mode: SoftMode | None = None


def _integers(values, shape, name):
    arr = np.asarray(values)
    if arr.shape != shape or not np.issubdtype(arr.dtype, np.integer):
        raise ValueError(f"{name} must contain integers with shape {shape}")
    return arr.astype(np.int64, copy=False)


def _real(values, shape, name):
    arr = np.asarray(values)
    if arr.shape != shape or arr.dtype.kind not in "iuf" or not np.isfinite(arr).all():
        raise ValueError(f"{name} must contain finite real values with shape {shape}")
    return arr.astype(np.float64, copy=False)


def _native_sites(geometry, arrays, n):
    a = _real(geometry["lattice_columns_angstrom"], (3, 3), "parent lattice")
    lattice_rows = _real(arrays["primitive_lattice_rows_angstrom"], (3, 3), "phonon lattice")
    if np.linalg.det(a) <= 0 or not np.allclose(a.T, lattice_rows, atol=1e-7, rtol=0):
        raise ValueError("Parent and phonon calculation must use the same right-handed supplied cell")
    order = _integers(arrays["graph_to_primitive_site"], (n,), "graph_to_primitive_site")
    if not np.array_equal(np.sort(order), np.arange(n)):
        raise ValueError("The parent phonon site mapping must be a permutation in this cell")
    species = _integers(arrays["primitive_atomic_numbers"], (n,), "primitive_atomic_numbers")[order]
    if not np.array_equal(species, [atomic_numbers[s] for s in geometry["species"]]):
        raise ValueError("Parent species differ from the mapped phonon calculation")
    delta = (_real(geometry["fractional_coordinates"], (n, 3), "parent positions")
             - _real(arrays["primitive_fractional"], (n, 3), "phonon positions")[order])
    if np.max(np.linalg.norm((delta - np.rint(delta)) @ a.T, axis=1)) > 1e-6:
        raise ValueError("Supplied parent positions differ from the phonon calculation")
    masses = _real(arrays["primitive_masses_amu"], (n,), "primitive_masses_amu")[order]
    if (masses <= 0).any():
        raise ValueError("Site masses must be positive in amu")
    return a, order, masses


def _site_features(lattice, eigenvectors):
    """Normalized local blocks of the mass-weighted projector, invariant to phase and conjugation."""
    frame, triangular = np.linalg.qr(lattice)
    frame *= np.sign(np.diag(triangular))[None, :]
    n, rank = len(eigenvectors) // 3, eigenvectors.shape[1]
    v = frame.T @ eigenvectors.reshape(n, 3, rank)
    tensor = (n / rank) * (v @ v.conj().transpose(0, 2, 1)).real
    off = np.column_stack((tensor[:, 0, 1], tensor[:, 0, 2], tensor[:, 1, 2]))
    return np.concatenate((tensor.diagonal(axis1=1, axis2=2), np.sqrt(2.) * off), axis=1).astype(np.float32)
