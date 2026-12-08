from fractions import Fraction
from itertools import product
from math import gcd, lcm
import numpy as np


def _mesh_fraction(q, mesh, max_index):
    q = np.asarray(q, dtype=np.float64)
    if q.shape != (3,) or not np.isfinite(q).all():
        raise ValueError("Expected a finite three-component parent wavevector")
    if mesh is None:
        fractions = [Fraction(float(x)).limit_denominator(max_index) for x in q]
        if any(abs(float(f) - x) > 1e-10 for f, x in zip(fractions, q, strict=True)):
            raise ValueError("Wavevector has no resolved commensurate cell within the site budget")
    else:
        grid = np.asarray(mesh)
        if grid.shape != (3,) or not np.issubdtype(grid.dtype, np.integer) or np.any(grid < 1):
            raise ValueError("Expected a positive integer Gamma-centered mesh")
        indices = np.rint(q * grid)
        if not np.allclose(q * grid, indices, atol=1e-8, rtol=0):
            raise ValueError("Parent wavevector is off its archived Gamma-centered mesh")
        fractions = [Fraction(int(i), int(g)) for i, g in zip(indices, grid, strict=True)]
    denominator = lcm(*(f.denominator for f in fractions))
    numerator = [f.numerator * (denominator // f.denominator) for f in fractions]
    return numerator, denominator


def _modular_solution(a, b, m):
    """Smallest nonnegative x solving a*x = b mod m for this solvable congruence."""
    common = gcd(a, m)
    modulus = m // common
    if modulus == 1:
        return 0
    return ((b // common) * pow(a // common, -1, modulus)) % modulus


def _generation_matrix(p, d):
    """Lower column Hermite basis for the kernel of p dot R mod d, of index d."""
    x, y, z = p
    gz = gcd(d, z)
    gyz = gcd(gz, y)
    nx, ny, nz = gyz, gz // gyz, d // gz
    y1 = _modular_solution(y, -x * nx, gz)
    z1 = _modular_solution(z, -x * nx - y * y1, d)
    z2 = _modular_solution(z, -y * ny, d)
    return np.array([[nx, 0, 0], [y1, ny, 0], [z1, z2, nz]], dtype=np.int64)


def _reduce_images(translations, matrix):
    """R = representative + S @ offset, with componentwise 0 <= rep < diag(S)."""
    remainder = translations.copy()
    offsets = np.empty_like(remainder)
    for axis in range(3):
        offsets[:, axis] = remainder[:, axis] // matrix[axis, axis]
        remainder -= offsets[:, axis, None] * matrix[:, axis]
    return remainder, offsets


def _lift_ifcs(graph, masses, matrix, copies, wraps):
    n = len(masses)
    source, dest, image = [np.asarray(graph[k]) for k in ("center", "neighbor", "image")]
    m = len(source)
    phi = np.asarray(graph["phi_eV_per_angstrom2"])
    if m == 0 and dest.size == image.size == phi.size == 0:
        source = dest = np.empty(0, dtype=np.int64)
        image = np.empty((0, 3), dtype=np.int64)
        phi = np.empty((0, 3, 3), dtype=np.float64)
    if (source.shape != (m,) or dest.shape != (m,) or image.shape != (m, 3)
            or not all(np.issubdtype(a.dtype, np.integer) for a in (source, dest, image))
            or np.any(source < 0) or np.any(dest < 0) or np.any(source >= n) or np.any(dest >= n)):
        raise ValueError("Expected integer force-constant atom and periodic image indices")
    if phi.shape != (m, 3, 3) or not np.isfinite(phi).all():
        raise ValueError("Expected one finite Cartesian 3 x 3 block per force-constant edge")
    if "masses_amu" in graph and (np.shape(graph["masses_amu"]) != masses.shape
                                   or not np.allclose(graph["masses_amu"], masses)):
        raise ValueError("The archived mode and parent graph assign different masses")
    count = len(copies)
    centers, neighbors, images = [], [], []
    diag = tuple(matrix.diagonal())
    for copy, r in enumerate(copies):
        representatives, offset = _reduce_images(image.astype(np.int64, copy=False) + r, matrix)
        jcopy = np.ravel_multi_index(representatives.T, diag)
        i, j = copy * n + source, jcopy * n + dest
        centers.append(i)
        neighbors.append(j)
        images.append(offset + wraps[j] - wraps[i])
    result = {k: v for k, v in graph.items() if np.isscalar(v)}
    result.update(center=np.concatenate(centers), neighbor=np.concatenate(neighbors),
                  image=np.concatenate(images), phi_eV_per_angstrom2=np.tile(phi, (count, 1, 1)),
                  masses_amu=np.tile(masses, count))
    if "multiplicity" in graph:
        mult = np.asarray(graph["multiplicity"])
        if m == 0 and mult.shape == (0,):
            mult = np.empty(0, dtype=np.int64)
        if mult.shape != (m,) or not np.issubdtype(mult.dtype, np.integer) or (mult < 1).any():
            raise ValueError("Invalid shortest-image multiplicities")
        # Each source block already includes 1/m. Copy its weight and its provenance exactly.
        result["multiplicity"] = np.tile(mult, count)
    if "archive_phase_correction_fractional" in graph:
        correction = np.asarray(graph["archive_phase_correction_fractional"])
        if correction.shape != (m, 3) or not np.isfinite(correction).all():
            raise ValueError("Invalid archived IFC phase correction")
        result["archive_phase_correction_fractional"] = np.tile(
            np.linalg.solve(matrix, correction.T).T, (count, 1))
    return result


def _body_frame(lattice):
    axes, r = np.linalg.qr(lattice)
    return axes * np.sign(np.diag(r))


def _lift_parent(conditioning, matrix, masses):
    """Tile parent buffers in POSCAR-within-copy order, retaining their physical images."""
    geom = conditioning["geometry"]
    species = list(geom["species"])
    n = len(species)
    lattice = np.asarray(geom["lattice_columns_angstrom"], dtype=np.float64)
    frac = np.asarray(geom["fractional_coordinates"], dtype=np.float64)
    copies = np.array(list(product(*(range(int(k)) for k in matrix.diagonal()))), dtype=np.int64)
    d = len(copies)
    generated = lattice @ matrix
    raw_base = (copies[:, None, :] + frac).reshape(-1, 3)
    raw = np.linalg.solve(matrix, raw_base.T).T
    wraps = np.floor(raw).astype(np.int64)
    sites = raw - wraps
    # Floating subtraction may round a wrapped negative infinitesimal to exactly one.
    at_one = sites >= 1
    wraps += at_one
    sites[at_one] = 0
    source_site = np.tile(np.arange(n), d)
    expanded = {
        "q": None, "generation_matrix": np.eye(3, dtype=np.int64).tolist(),
        "geometry": {"species": species * d, "lattice_columns_angstrom": generated.tolist(),
                     "fractional_coordinates": sites.tolist()},
    }
    if "site_forces_eV_per_angstrom" in conditioning:
        force = np.asarray(conditioning["site_forces_eV_per_angstrom"])
        if force.shape != (n, 3) or not np.isfinite(force).all():
            raise ValueError("Expected one finite Cartesian parent force per atom")
        expanded["site_forces_eV_per_angstrom"] = force[source_site].copy()
    if conditioning.get("ifc_graph") is not None:
        expanded["ifc_graph"] = _lift_ifcs(conditioning["ifc_graph"], masses, matrix, copies, wraps)
    return expanded, generated, sites, copies, source_site, wraps
