from dataclasses import dataclass
import hashlib
from math import gcd
from pathlib import Path
from ase.geometry import find_mic
import numpy as np
from .instability import DEGENERACY_TOL_THZ, FREQUENCY_FLOOR_THZ, ParentInstability, SoftMode, _integers, _native_sites, _real, _site_features
from .mode_cell import _body_frame, _generation_matrix, _lift_parent, _mesh_fraction


MODE_FEATURES = (
    "frequency_thz", "signed_frequency_squared_thz2", "canonical_q_x", "canonical_q_y",
    "canonical_q_z", "native_rank", "folded_real_rank", "log_period", "self_conjugate",
    "site_participation_ratio",
)


_REPLAY_TOL = 5e-6


@dataclass(frozen=True)
class ModeCatalog:
    """Catalog indices follow ascending frequency, reciprocal address, and branch index."""
    modes: tuple[SoftMode, ...]
    branches: tuple[tuple[int, ...], ...]
    spectrum: ParentInstability
    coverage: dict
    species: tuple[str, ...]
    lattice: np.ndarray
    frac: np.ndarray
    source_q: tuple[tuple[tuple[float, float, float], ...], ...]


def _qkey(point, grid):
    p = _real(point, (3,), "parent q") * grid
    if not np.allclose(p, np.rint(p), rtol=0, atol=1e-8):
        raise ValueError("Parent wavevector is off its Gamma-centered mesh")
    address = np.rint(p).astype(np.int64)
    return min(tuple(map(int, address % grid)), tuple(map(int, (-address) % grid)))


def _points(arrays, prefix, n):
    q = np.asarray(arrays[prefix + "_q_fractional"])
    if q.ndim != 2 or q.shape[1] != 3 or not len(q):
        raise ValueError(f"Expected nonempty {prefix}_q_fractional [Q,3]")
    q = _real(q, (len(q), 3), prefix + "_q_fractional")
    frequencies = _real(arrays[prefix + "_frequencies_thz"], (len(q), 3*n), prefix + "_frequencies_thz")
    if np.any(np.diff(frequencies, axis=1) < -_REPLAY_TOL):
        raise ValueError("Branch frequencies must use ascending Phonopy eigensystem order")
    return q, frequencies


def _parent_eigensystems(arrays, n, grid):
    """Frequency census and all explicitly stored, on-mesh full eigensystems."""
    full = "mesh_0_q_fractional" in arrays
    if full:
        points, frequencies = _points(arrays, "mesh_0", n)
        weights = _integers(arrays["mesh_0_weights"], (len(points),), "mesh_0_weights")
        addresses = [tuple(np.rint(q*grid).astype(np.int64) % grid) for q in points]
        if (len(set(addresses)) != len(points) or np.any(weights <= 0)
                or sum(map(int, weights)) != int(np.prod(grid, dtype=object))
                or (0, 0, 0) not in addresses or weights[addresses.index((0, 0, 0))] != 1):
            raise ValueError("Invalid full mesh weights, repeated addresses, or missing Gamma")
    else:
        points, frequencies = _points(arrays, "mode", n)
        weights = np.ones(len(points), dtype=np.int64)
    table = {}
    for q, freq in zip(points, frequencies, strict=True):
        key = _qkey(q, grid)
        if key in table and not np.allclose(freq, table[key], rtol=0, atol=_REPLAY_TOL):
            raise ValueError("Inconsistent conjugate frequencies in the parent mesh")
        table[key] = freq

    records = []
    for prefix in ("mesh_0", "mode", "probe"):
        ekey = prefix + "_eigenvectors"
        if prefix == "mode" and any(k in arrays for k in ("mode_q_fractional", "mode_frequencies_thz", ekey)):
            if not all(k in arrays for k in ("mode_q_fractional", "mode_frequencies_thz", ekey)):
                raise ValueError("Explicit mode points require q, signed frequencies and eigenvectors")
        if ekey not in arrays:
            continue
        qs, fs = _points(arrays, prefix, n)
        es = np.asarray(arrays[ekey])
        if es.shape != (len(qs), 3*n, 3*n):
            raise ValueError(f"Expected {ekey} [Q,3N,3N]")
        for q, freq, eig in zip(qs, fs, es, strict=True):
            if prefix == "probe" and (
                not np.allclose(q*grid, np.rint(q*grid), atol=1e-8, rtol=0)
                or _qkey(q, grid) not in table
            ):
                # Off-mesh probes (e.g. band paths) do not belong to the mesh census.
                continue
            records.append((q, freq, eig))
    if "lowest_q_eigenvectors" in arrays:
        records.append((_real(arrays["lowest_q_fractional"], (3,), "lowest_q_fractional"),
                        _real(arrays["lowest_q_frequencies_thz"], (3*n,), "lowest_q_frequencies_thz"),
                        arrays["lowest_q_eigenvectors"]))
    for q, freq, _ in records:
        key = _qkey(q, grid)
        if key not in table or not np.allclose(freq, table[key], rtol=0, atol=_REPLAY_TOL):
            raise ValueError("Archived eigenvectors and signed mesh frequencies disagree at their q")
    if not full:
        # A partial catalog counts each measured conjugate pair once; its coverage
        # explicitly identifies these summary statistics as sampled-point values.
        points = np.asarray(list(table), dtype=float) / grid
        frequencies = np.asarray(list(table.values()))
        weights = np.ones(len(points), dtype=np.int64)
    return points, frequencies, weights, records, full


def _graph_vectors(eig, q, key, grid, order, frac):
    n = len(order)
    e = np.asarray(eig)
    if (e.shape != (3*n, 3*n) or e.dtype.kind not in "fc" or not np.isfinite(e).all()
            or not np.allclose(e.conj().T @ e, np.eye(3*n), atol=5e-6, rtol=0)):
        raise ValueError("Expected orthonormal finite mass-weighted Cartesian eigenvectors in columns")
    # Phonopy's C-type phase uses the full physical position R+s_i. Changing
    # the integer representative of s_i relabels R and leaves E_i unchanged.
    # Shifting q by G, on the other hand, requires exp(-2πi G·s_i) on E_i.
    e = e.reshape(n, 3, 3*n)[order]
    canon = np.asarray(key) / grid
    sign = 1 if np.allclose(canon-q, np.rint(canon-q), atol=1e-8, rtol=0) else -1
    reciprocal_shift = np.rint(canon - sign*q)
    phase = np.exp(-2j*np.pi*(frac @ reciprocal_shift))[:, None, None]
    return ((e if sign == 1 else e.conj()) * phase).reshape(3*n, 3*n)


def _translation_basis(masses):
    return (np.sqrt(masses / masses.sum())[:, None, None] * np.eye(3)).reshape(-1, 3)


def _groups(freq, floor, tolerance):
    remaining = list(map(int, np.flatnonzero(freq < floor)))
    while remaining:
        count = sum(float(freq[j] - freq[remaining[0]]) <= tolerance for j in remaining)
        yield tuple(remaining[:count])
        remaining = remaining[count:]


def _gamma_rigid(freq, basis, translations, tol, archived):
    """Identify translation dimensions per degenerate eigenspace via principal overlaps."""
    if basis is None:
        if archived is None:
            raise ValueError("Gamma needs translation branch indices or its eigenvectors")
        return archived
    spans = list(_groups(freq, np.inf, tol))
    overlap = translations.T @ basis
    scores = []
    for j, span in enumerate(spans):
        singular = np.linalg.svd(overlap[:, span], compute_uv=False)
        scores.extend((float(x*x), j) for x in singular)
    leading = sorted(scores, key=lambda pair: -pair[0])[:3]
    ranks = np.bincount([j for _, j in leading], minlength=len(spans))
    if archived is not None:
        counts = [int(np.isin(span, archived).sum()) for span in spans]
        if not np.array_equal(counts, ranks):
            raise ValueError("Archived Gamma translation indices disagree with their eigenspace overlaps")
        return archived
    # Branch indices only label the dimensions removed from the frequency census.
    # _groups later projects the entire Γ span, independent of gauge within it.
    rigid = []
    column_weights = (abs(overlap)**2).sum(0)
    for rank, span in zip(ranks, spans, strict=True):
        rigid.extend(sorted(span, key=lambda k: -column_weights[k])[:rank])
    return np.asarray(rigid, dtype=np.int64)


def catalog_from_arrays(geometry, arrays, *, frequency_floor_thz=FREQUENCY_FLOOR_THZ,
                        degeneracy_tol_thz=DEGENERACY_TOL_THZ):
    """Load full mesh frequencies with dense or partial eigenvector coverage.

    Required site metadata use the Phase 1 primitive geometry, atomic numbers,
    masses, and graph-to-primitive site permutation. A dense archive supplies
    mesh_0_{grid,q_fractional,weights,frequencies_thz,eigenvectors}. A partial
    archive can supply mode_{q_fractional,frequencies_thz,eigenvectors} with
    mesh_0_grid, alone or alongside the full frequency mesh. Native released
    probe_* and lowest_q_* arrays are also supported. Every eigenvector matrix
    is [3N,3N], with sorted signed frequencies. Coverage records the scope and
    measured unstable representatives for which a basis could be constructed.
    """
    floor, tol = float(frequency_floor_thz), float(degeneracy_tol_thz)
    if not np.isfinite([floor, tol]).all() or floor >= 0 or tol < 0:
        raise ValueError("Expected a negative frequency floor and nonnegative degeneracy tolerance")
    species = tuple(geometry["species"])
    n = len(species)
    if not n:
        raise ValueError("Expected a nonempty parent structure")
    lattice, order, masses = _native_sites(geometry, arrays, n)
    frac = np.asarray(geometry["fractional_coordinates"], dtype=float)
    if np.any((frac < 0) | (frac >= 1)):
        raise ValueError("Expected wrapped fractional positions for the supplied parent")
    grid = _integers(arrays["mesh_0_grid"], (3,), "mesh_0_grid")
    if np.any(grid < 1):
        raise ValueError("Expected positive integer dimensions for mesh_0_grid")
    qs, fs, weights, records, full = _parent_eigensystems(arrays, n, grid)
    translations = _translation_basis(masses)
    known = {}
    source_q = {}
    for q, freq, eig in records:
        key = _qkey(q, grid)
        basis = _graph_vectors(eig, q, key, grid, order, frac)
        known.setdefault(key, []).append((freq, basis))
        source_q.setdefault(key, set()).add(tuple(map(float, q)))
    gamma = (0, 0, 0)
    rigid = np.empty(0, dtype=np.int64)
    at_gamma = [j for j, q in enumerate(qs) if _qkey(q, grid) == gamma]
    if at_gamma:
        archived = None
        if "gamma_translation_branches" in arrays:
            archived = _integers(arrays["gamma_translation_branches"], (3,), "gamma_translation_branches")
            if len(set(archived)) != 3 or np.any((archived < 0) | (archived >= 3*n)):
                raise ValueError("Expected three distinct Gamma translation branch indices")
        basis = known[gamma][0][1] if gamma in known else None
        rigid = _gamma_rigid(fs[at_gamma[0]], basis, translations, tol, archived)
    expected = set()
    count, total, minimum = 0, 0, np.inf
    for q, freq, weight in zip(qs, fs, weights, strict=True):
        key = _qkey(q, grid)
        eligible = np.delete(freq, rigid) if key == gamma else freq
        total += len(eligible) * int(weight)
        count += int(np.count_nonzero(eligible < floor)) * int(weight)
        if eligible.size:
            minimum = min(minimum, float(eligible.min()))
            if eligible.min() < floor:
                expected.add(key)
    entries = []
    for key, eigensystems in known.items():
        if key not in expected:
            continue
        q = np.asarray(key) / grid
        freq, _ = eigensystems[0]
        for indices in _groups(freq, floor, tol):
            optical = tuple(j for j in indices if key != gamma or j not in rigid)
            if not optical:
                continue
            previous = None
            for _, basis in eigensystems:
                v = basis[:, indices]
                if key == gamma:
                    v = v - translations @ (translations.T @ v)
                    u, singular, _ = np.linalg.svd(v, full_matrices=False)
                    if singular[len(optical)-1] < 1e-6:
                        raise ValueError("Gamma optical mode has no resolved internal displacement")
                    v = u[:, :len(optical)]
                if previous is not None:
                    # The subspace, rather than individual eigenvector signs or phases,
                    # must agree between q and -q and between redundant archives.
                    if not np.allclose(np.linalg.svd(previous.conj().T @ v, compute_uv=False),
                                       1., atol=3e-5, rtol=0):
                        raise ValueError("Conjugate or repeated eigensystems disagree on a mode subspace")
                else:
                    previous = v
            mode = SoftMode(q.copy(), float(np.mean(freq[list(optical)])), previous, masses.copy(), grid.copy())
            entries.append((mode, optical))
    entries.sort(key=lambda row: (row[0].frequency_thz, tuple(row[0].q), row[1]))
    modes = tuple(mode for mode, _ in entries)
    branches = tuple(b for _, b in entries)
    first = modes[0] if modes else None
    crystal = np.asarray([1, minimum if np.isfinite(minimum) else 0., floor, bool(count),
                          count / total if total else 0., np.log1p(count), *np.log(grid),
                          *(first.q if first is not None else (0, 0, 0)),
                          first.eigenvectors.shape[1] if first is not None else 0], dtype=np.float32)
    site = _site_features(lattice, first.eigenvectors) if first is not None else np.zeros((n, 6), np.float32)
    def list_q(keys):
        return [(np.array(k)/grid).tolist() for k in sorted(keys)]
    coverage = dict(scope="full_frequency_mesh" if full else "explicit_q_points",
                    frequency_q_points=len(qs), archived_eigenvector_q_representatives=len(known),
                    unstable_q_representatives=len(expected), resolved_unstable_q_representatives=len(expected & known.keys()),
                    unresolved_unstable_q_fractional=list_q(expected - known.keys()),
                    frequency_floor_thz=floor, degeneracy_tol_thz=tol)
    return ModeCatalog(modes, branches, ParentInstability(crystal, site, first), coverage, species,
                       lattice.copy(), frac.copy(), tuple(tuple(sorted(source_q[_qkey(m.q, grid)])) for m in modes))


def read_mode_catalog(path, geometry, *, expected_sha256=None,
                      frequency_floor_thz=FREQUENCY_FLOOR_THZ, degeneracy_tol_thz=DEGENERACY_TOL_THZ):
    """Read an NPZ without pickle, optionally checking the complete file digest."""
    with Path(path).open("rb") as stream:
        if expected_sha256 is not None:
            if hashlib.file_digest(stream, "sha256").hexdigest() != expected_sha256:
                raise ValueError("Parent mode catalog SHA-256 disagrees with its calculation receipt")
            stream.seek(0)
        with np.load(stream, allow_pickle=False) as arrays:
            return catalog_from_arrays(geometry, arrays, frequency_floor_thz=frequency_floor_thz,
                                       degeneracy_tol_thz=degeneracy_tol_thz)


def _common_cell(modes, n, max_sites):
    if isinstance(max_sites, (bool, np.bool_)) or not isinstance(max_sites, (int, np.integer)) or max_sites < n:
        raise ValueError("Site budget is smaller than the supplied parent")
    matrix = np.eye(3, dtype=np.int64)
    for mode in modes:
        p, d = _mesh_fraction(mode.q, mode.mesh_grid, max_sites//n)
        transformed = [sum(int(matrix[i, j])*p[i] for i in range(3)) for j in range(3)]
        common = gcd(d, *transformed)
        index = d // common
        # Each added character acts on the previous kernel. Its image order is
        # the index of the new kernel in that lattice, so the final index is minimal.
        sites = n * int(np.prod(matrix.diagonal(), dtype=object)) * index
        if sites > max_sites:
            raise ValueError(f"Common commensurate cell needs at least {sites} sites, exceeding the {max_sites} site budget")
        matrix = matrix @ _generation_matrix([x//common for x in transformed], index)
    # Canonical positive lower column-Hermite basis, independent of request order.
    for j in (1, 0):
        for i in range(j+1, 3):
            matrix[:, j] -= (matrix[i, j] // matrix[i, i]) * matrix[:, i]
    return matrix


def _mode_ids(catalog, mode_indices):
    chosen = tuple(range(len(catalog.modes))) if mode_indices is None else tuple(mode_indices)
    if (not chosen or any(isinstance(i, (bool, np.bool_)) or not isinstance(i, (int, np.integer))
                          or i < 0 or i >= len(catalog.modes) for i in chosen)
            or len(set(chosen)) != len(chosen)):
        raise ValueError("Select at least one distinct valid zero-based mode index")
    return tuple(map(int, chosen))


def generation_matrix(catalog, mode_indices=None, *, max_sites=128):
    """Return the minimum common integer cell without copying any parent geometry or IFCs."""
    chosen = _mode_ids(catalog, mode_indices)
    return _common_cell([catalog.modes[i] for i in chosen], len(catalog.species), max_sites)


def _real_basis(mode, frac, copies):
    n = len(frac)
    phase = np.exp(2j * np.pi * ((copies[:, None, :] + frac) @ mode.q))
    bloch = (phase[:, :, None, None] * mode.eigenvectors.reshape(n, 3, -1)).reshape(3*n*len(copies), -1)
    real = np.concatenate((bloch.real, bloch.imag), axis=1) / np.sqrt(len(copies))
    basis, values, _ = np.linalg.svd(real, full_matrices=False)
    native_rank = mode.eigenvectors.shape[1]
    self_conjugate = np.allclose(2*mode.q, np.rint(2*mode.q), atol=1e-8, rtol=0)
    # A self-conjugate character contributes k real directions. Finite
    # precision in archived IFCs, especially for closely separated branches,
    # can give the native complex projector a small time-reversal residual.
    # Its leading k real principal axes maximize overlap with that projector.
    rank = native_rank if self_conjugate else 2*native_rank
    if len(values) < rank or values[rank-1] < 1e-6:
        raise ValueError("Mode supplies too few resolved real standing waves")
    if self_conjugate and len(values) > rank and values[rank-1] - values[rank] < 1e-6:
        raise ValueError("Self-conjugate mode has an ambiguous real standing-wave subspace")
    return basis[:, :rank], float(np.sum(values[:rank]**2) / np.sum(values**2))


def _internal_cartesian(mass_basis, root_mass):
    """Unmass-weight columns; a pure internal Γ mode has zero center-of-mass translation."""
    cart = mass_basis.reshape(len(root_mass), 3, -1) / root_mass[:, None, None]
    return cart - np.average(cart, axis=0, weights=root_mass**2)


@dataclass(frozen=True)
class SaddleModeCell:
    conditioning: dict
    selection: dict
    spectrum: ParentInstability
    descriptors: np.ndarray
    cartesian_bases: tuple[np.ndarray, ...]
    _mass_bases: tuple[np.ndarray, ...]
    _root_mass: np.ndarray
    _frame: np.ndarray

    @property
    def mass_bases(self):
        """Read-only real orthonormal mass-coordinate columns [3*Ngen,rank] for each mode."""
        return self._mass_bases

    @property
    def root_masses(self):
        """Read-only expanded-site square roots of atomic masses in amu."""
        return self._root_mass

    def draw_fields(self, rng):
        """Draw unit-RMS physical directions by projecting real ambient Gaussian noise."""
        fields = []
        for basis in self._mass_bases:
            noise = (rng.standard_normal((len(self._root_mass), 3)) @ self._frame.T).ravel()
            v = _internal_cartesian(basis @ (basis.T @ noise), self._root_mass)[..., 0]
            rms = np.sqrt(np.mean(np.sum(v*v, axis=1)))
            if rms <= 1e-12:
                raise ValueError("Ambient noise has no resolvable projection onto a standing wave")
            fields.append(v / rms)
        return np.stack(fields)

    def displaced_frac(self, total_cartesian_field):
        """Add an arbitrary mapped Cartesian field to the expanded reference parent."""
        g = self.conditioning["geometry"]
        frac = np.asarray(g["fractional_coordinates"])
        delta = _real(total_cartesian_field, frac.shape, "total Cartesian displacement")
        wrapped = (frac + np.linalg.solve(g["lattice_columns_angstrom"], delta.T).T) % 1
        wrapped[wrapped >= 1] = 0
        return wrapped

    def _internal_displacement(self, candidate_frac):
        g = self.conditioning["geometry"]
        reference = np.asarray(g["fractional_coordinates"])
        lattice = np.asarray(g["lattice_columns_angstrom"])
        ds = _real(candidate_frac, reference.shape, "mapped daughter fractional coordinates") - reference
        mean = np.exp(2j*np.pi*ds).mean(axis=0)
        origin = np.where(abs(mean) > 1e-12, np.angle(mean)/(2*np.pi), ds[0])
        v, _ = find_mic((ds - origin) @ lattice.T, lattice.T, pbc=True)
        return v - np.average(v, axis=0, weights=self._root_mass**2)

    def aligned_daughter_frac(self, candidate_frac):
        """Align a mapped daughter to the expanded parent using the mass-weighted origin gauge."""
        return self.displaced_frac(self._internal_displacement(candidate_frac))

    def fit_daughter(self, candidate_frac):
        """Project mapped daughter displacements jointly onto selected standing waves.

        Both the candidate and parent use the same fractional lattice basis and
        site order. Using the parent lattice removes homogeneous strain. Minimum
        images and the mass-weighted translation gauge give physical Cartesian
        mode components in Å; unselected residual displacements are excluded.
        """
        v = self._internal_displacement(candidate_frac)
        y = (v * self._root_mass[:, None]).ravel()
        all_bases = np.concatenate(self._mass_bases, axis=1)
        coefficients, _, rank, _ = np.linalg.lstsq(all_bases, y, rcond=1e-8)
        if rank != all_bases.shape[1]:
            raise ValueError("Selected real subspaces have linearly dependent directions")
        offset = 0
        fields = []
        for basis, cart in zip(self._mass_bases, self.cartesian_bases, strict=True):
            rank = basis.shape[1]
            fields.append(cart @ coefficients[offset:offset+rank])
            offset += rank
        return np.stack(fields)


def prepare_mode_cell(conditioning, catalog, *, mode_indices=None, max_sites=128):
    """Lift selected subspaces and every parent feature into their minimum common cell.

    Indices are zero-based in the catalog. Output field and descriptor rows follow
    their requested order. Global mesh features retain original parent reciprocal
    axes and the summary of all measured frequencies. The q, rank and local site
    projector describe the lowest selected subspace, with local tensors in the
    generation cell's positive-diagonal QR frame. No expanded phonons are inferred.
    """
    g = conditioning["geometry"]
    if (conditioning["q"] is not None or not np.array_equal(conditioning["generation_matrix"], np.eye(3))
            or tuple(g["species"]) != catalog.species
            or not np.allclose(np.asarray(g["lattice_columns_angstrom"]), catalog.lattice, atol=1e-8, rtol=0)
            or not np.allclose(np.asarray(g["fractional_coordinates"]), catalog.frac, atol=1e-8, rtol=0)):
        raise ValueError("Supply the unexpanded parent geometry that was matched to this mode catalog")
    chosen = _mode_ids(catalog, mode_indices)
    modes = [catalog.modes[i] for i in chosen]
    n = len(catalog.species)
    matrix = _common_cell(modes, n, max_sites)
    masses = modes[0].masses_amu
    expanded, generated, _, copies, source, wraps = _lift_parent(conditioning, matrix, masses)
    root_mass = np.sqrt(masses[source])
    bases, retained = zip(*(_real_basis(mode, catalog.frac, copies) for mode in modes), strict=True)
    root_mass.setflags(write=False)
    for basis in bases:
        basis.setflags(write=False)
    cart = tuple(_internal_cartesian(b, root_mass) for b in bases)
    descriptors, selections = [], []
    for i, mode, basis, power in zip(chosen, modes, bases, retained, strict=True):
        native = mode.eigenvectors.shape[1]
        p, d = _mesh_fraction(mode.q, mode.mesh_grid, max_sites//n)
        participation = np.sum(abs(mode.eigenvectors.reshape(n, 3, native))**2, axis=(1, 2)) / native
        self_conjugate = all((2*x) % d == 0 for x in p)
        descriptors.append([mode.frequency_thz, mode.frequency_thz*abs(mode.frequency_thz), *mode.q,
                            native, basis.shape[1], np.log(d), self_conjugate,
                            1/(n*np.sum(participation**2))])
        selections.append(dict(mode_id=i, branch_indices=list(catalog.branches[i]), frequency_thz=mode.frequency_thz,
                               archived_q_fractional=[list(q) for q in catalog.source_q[i]], real_basis_retained_power=power,
                               q_parent_fractional=mode.q.tolist(), q_numerator=p, q_denominator=d,
                               native_rank=native, folded_real_rank=basis.shape[1], self_conjugate=self_conjugate))
    lowest = catalog.modes[min(chosen)]
    crystal = catalog.spectrum.crystal.copy()
    crystal[9:12], crystal[12] = lowest.q, lowest.eigenvectors.shape[1]
    site = _site_features(generated, lowest.eigenvectors)[source]
    selection = dict(task="multimode_saddle", mode_ids=list(chosen), modes=selections,
                     parent_mesh_grid=None if lowest.mesh_grid is None else lowest.mesh_grid.tolist(),
                     generation_matrix=matrix.tolist(), source_site=source.tolist(),
                     source_image=np.repeat(copies, n, axis=0).tolist(), wrap_shift=wraps.tolist())
    return SaddleModeCell(expanded, selection, ParentInstability(crystal, site), np.asarray(descriptors, np.float32),
                          cart, bases, root_mass, _body_frame(catalog.lattice))
