"""Requalify positive endpoint receipts by Fourier interpolation of the saved force cells."""
import argparse
from contextlib import nullcontext
import fcntl
import hashlib
from importlib import metadata, resources
import inspect
import json
import os
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
from ase.data import chemical_symbols
from tqdm import tqdm

from pusher_model import sevennet_reference as native
from pusher_model.daughter_physics import (
    _converged_minimum, _gamma_translation_branches, _mesh_minimum, _translation_projection,
    geometry_sha256, read_reference,
)


HERE = Path(__file__).resolve().parent
PACKAGED_POLICY = resources.files(__package__) / "dense_mesh_policy.json" if __package__ else HERE / "dense_mesh_policy.json"
DEFAULT_POLICY = PACKAGED_POLICY if PACKAGED_POLICY.is_file() else HERE / "chgnet_saddle_collection/full_pool/dense_mesh/policy.json"
REPLAY_TOL_THZ = 5e-6
BATCH_BYTES = 16 * 1024**2
MODULE_BYTES = __loader__.get_data(__file__) if hasattr(__loader__, "get_data") else Path(__file__).read_bytes()
IMPLEMENTATION_SHA256 = hashlib.sha256(MODULE_BYTES).hexdigest()


def _require(value, message):
    if not value:
        raise ValueError(message)


def _sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _value_sha(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()).hexdigest()


def _load(path):
    return json.loads(path.read_bytes())


def _relative(root, name):
    path = Path(name)
    _require(not path.is_absolute() and ".." not in path.parts and (root/path).resolve().is_relative_to(root.resolve()),
             f"Evidence path escapes the source receipt: {name}")
    return root / path


def _frequencies(squared, factor):
    return np.sign(squared) * np.sqrt(np.abs(squared)) * factor


def _hermitian(matrix):
    return (matrix + matrix.swapaxes(-1, -2).conj()) * 0.5


def decide(cells, policy):
    """Apply the frozen order of mesh, real-space and threshold checks."""
    _require(bool(cells), "A dense decision requires a measured force cell")
    floor, tol = policy["frequency_floor_thz"], policy["soft_convergence_thz"]
    minima = [c["minimum_frequency_thz"] for c in cells]
    below = [f < floor for f in minima]
    if any(below):
        return "refined_instability" if all(below) else "inconclusive_cell_disagreement"
    if any(min(c["original_finest_min_frequency_thz"], new) < 0 and
           not c["original_finest_min_frequency_thz"] - tol <= new <= c["original_finest_min_frequency_thz"] + tol
           for c, new in zip(cells, minima, strict=True)):
        return "inconclusive_mesh_convergence"
    near = any(c["original_borderline"] or floor - tol <= f <= floor + tol for c, f in zip(cells, minima, strict=True))
    if near and len(cells) < 2:
        return "inconclusive_missing_independent"
    if max(minima) > min(minima) + tol:
        return "inconclusive_cell_disagreement"
    return "qualified"


def _periodic_blocks(ph, raw, settings):
    """Reconstruct image-indexed mass-weighted IFCs in the integer-translation gauge."""
    unit, sc = ph.primitive, ph.supercell
    n, nsc = len(unit), len(sc)
    _require(np.array_equal(raw["ifc_supercell_matrix"], ph.supercell_matrix)
             and np.array_equal(raw["displaced_supercell_sites"], unit.p2s_map)
             and np.array_equal(raw["supercell_to_representative"], unit.s2p_map)
             and np.array_equal(raw["primitive_atomic_numbers"], unit.numbers)
             and np.array_equal(raw["primitive_masses_amu"], unit.masses)
             and np.array_equal(raw["supercell_atomic_numbers"], sc.numbers)
             and np.allclose(raw["supercell_fractional"], sc.scaled_positions, rtol=0, atol=1e-9)
             and np.allclose(raw["primitive_fractional"], unit.scaled_positions, rtol=0, atol=1e-9)
             and np.allclose(raw["primitive_lattice_rows_angstrom"], unit.cell, rtol=0, atol=1e-9)
             and np.allclose(raw["supercell_lattice_rows_angstrom"], sc.cell, rtol=0, atol=1e-9),
             "Saved IFC site, lattice or mass convention disagrees with the input geometry")
    signed = raw["signed_forces_ev_a"]
    step = float(raw["displacement_angstrom"])
    _require(signed.shape == (n, 3, 2, nsc, 3) and np.isfinite(signed).all() and np.array_equal(raw["signs"], [-1, 1])
             and step == settings["displacement_angstrom"], "Invalid signed finite-difference forces")
    unconditioned = ((signed[:, :, 0] - signed[:, :, 1]) / (2 * step)).transpose(0, 2, 1, 3)
    _require(np.allclose(unconditioned, raw["compact_fc_raw_ev_a2"], rtol=0, atol=1e-10), "Raw IFCs do not replay")
    ph.force_constants = np.ascontiguousarray(unconditioned)
    ph.symmetrize_force_constants(level=2, show_drift=False)
    fc = raw["compact_fc_conditioned_ev_a2"]
    _require(fc.shape == (n, nsc, 3, 3) and np.allclose(ph.force_constants, fc, rtol=0, atol=1e-10),
             "Conditioned IFCs do not replay")
    vectors, multi = unit.get_smallest_vectors()
    positions, masses = unit.scaled_positions, unit.masses
    dest = [unit.p2p_map[int(p)] for p in unit.s2p_map]
    blocks = {}
    for i in range(n):
        for k, j in enumerate(dest):
            multiplicity, first = multi[k, i]
            shifts = vectors[first:first + multiplicity] + positions[i] - positions[j]
            translations = np.rint(shifts).astype(np.int64)
            _require(multiplicity > 0 and np.allclose(shifts, translations, rtol=0, atol=1e-8),
                     "A shortest IFC image is not a lattice translation")
            block = fc[i, k] / (multiplicity * np.sqrt(masses[i] * masses[j]))
            for t in translations:
                key = tuple(map(int, t))
                if key not in blocks:
                    blocks[key] = np.zeros((3*n, 3*n))
                blocks[key][3*i:3*i+3, 3*j:3*j+3] += block
    keys = sorted(blocks)
    return np.asarray(keys, dtype=int), np.asarray([blocks[t] for t in keys])


def _direct(q, images, blocks):
    # Basis-position phases give a unitary diagonal similarity and only affect eigenvectors away from Gamma.
    phase = np.exp(2j * np.pi * np.asarray(q) @ images.T)
    return _hermitian((phase @ blocks.reshape(len(images), -1)).reshape(len(q), *blocks.shape[1:]))


def _gamma(images, blocks, masses, factor):
    square, vectors = np.linalg.eigh(_direct([[0., 0., 0.]], images, blocks)[0])
    freq = _frequencies(square, factor)
    projection = _translation_projection(dict(masses_amu=masses, gamma_eigenvectors=vectors), len(masses))
    return freq, _gamma_translation_branches(freq, projection)


def _replay_native(ph, ar, images, blocks, factor, gamma, rigid, coarse, fine, max_extra, progress):
    n = len(ph.primitive)
    meshes = []
    chunk = max(1, min(128, BATCH_BYTES // (3 * 16 * (3*n)**2)))
    projection = _translation_projection(ar, n)
    count = sum(key.startswith("mesh_") and key.endswith("_grid") for key in ar.files)
    _require(2 <= count <= 2 + max_extra, "Unexpected archive mesh count")
    for i in range(count):
        grid, original, _, _, native_gamma, native_rigid = _mesh_minimum(ar, i, n, projection)
        _require(np.array_equal(grid, coarse if i == 0 else fine * 2**(i-1)), "Archived grid differs from source protocol")
        _require(len(rigid) == 3 and np.max(np.abs(np.delete(gamma, rigid) - np.delete(native_gamma, native_rigid)),
                                              initial=0.) <= REPLAY_TOL_THZ
                 and np.allclose(gamma[rigid], native_gamma[native_rigid], rtol=0, atol=REPLAY_TOL_THZ),
                 "Independent Gamma spectrum or translation subspace disagrees with the source")
        prefix = f"mesh_{i}_"
        q, stored = ar[prefix+"q_fractional"], ar[prefix+"frequencies_thz"]
        ph.init_mesh(grid, is_gamma_center=True, is_time_reversal=True)
        _require(np.allclose(q, ph.mesh.qpoints, rtol=0, atol=1e-9)
                 and np.array_equal(ar[prefix+"weights"], ph.mesh.weights), "Reference grid coordinates or weights changed")
        error, minimum = 0., np.inf
        for start in tqdm(range(0, len(q), chunk), desc=f"Replay {len(q)} archived q representatives",
                          unit="batch", disable=not progress or len(q) <= chunk):
            points = q[start:start+chunk]
            f = _frequencies(np.linalg.eigvalsh(_direct(points, images, blocks)), factor)
            error = max(error, float(np.max(np.abs(f-stored[start:start+len(points)]))))
            origin = np.all(np.rint(points * grid).astype(int) % grid == 0, axis=1)
            f[np.ix_(origin, rigid)] = np.inf
            minimum = min(minimum, float(f.min()))
        _require(np.isfinite(minimum) and error <= REPLAY_TOL_THZ and abs(minimum-original) <= REPLAY_TOL_THZ,
                 f"Independent Fourier replay disagrees with archived {grid.tolist()} mesh by {error:g} THz")
        meshes.append(dict(grid=grid.tolist(), q_representatives=len(q), source_min_frequency_thz=original,
                           replay_min_frequency_thz=minimum, maximum_branch_error_thz=error))
    return meshes


def _dense_grid(images, blocks, grid, rigid, factor, floor, progress):
    """Transform one x plane and a bounded number of y rows at a time, covering every q and branch."""
    nx, ny, nz = map(int, grid)
    dim = blocks.shape[1]
    yvalues, yi = np.unique(images[:, 1] % ny, return_inverse=True)
    zi = images[:, 2] % nz
    xphase = np.exp((2j*np.pi/nx) * np.outer(np.arange(nx), images[:, 0] % nx))
    yphase = np.exp((2j*np.pi/ny) * np.outer(np.arange(ny), yvalues))
    batch = max(1, min(ny, BATCH_BYTES // (3 * 16 * dim**2 * nz)))
    minimum, argmin = np.inf, None
    negative_modes, unstable_q = 0, 0
    fingerprint = hashlib.sha256()
    with tqdm(total=nx*ny*nz, desc=f"Dense phonons {nx}×{ny}×{nz}", unit="q", disable=not progress) as bar:
        for ix in range(nx):
            yz = np.zeros((len(yvalues), nz, dim, dim), dtype=np.complex128)
            for t, (y, z) in enumerate(zip(yi, zi, strict=True)):
                yz[y, z] += xphase[ix, t] * blocks[t]
            for lo in range(0, ny, batch):
                hi = min(ny, lo+batch)
                ytransformed = (yphase[lo:hi] @ yz.reshape(len(yvalues), -1)).reshape(hi-lo, nz, dim, dim)
                dynamical = _hermitian(np.fft.ifft(ytransformed, axis=1, norm="forward"))
                freq = _frequencies(np.linalg.eigvalsh(dynamical), factor)
                _require(np.isfinite(freq).all(), "Nonfinite dense signed frequency")
                fingerprint.update(np.ascontiguousarray(freq, dtype="<f8").tobytes())
                if ix == 0 and lo == 0:
                    freq[0, 0, rigid] = np.inf
                unstable = freq < floor
                negative_modes += int(unstable.sum())
                unstable_q += int(unstable.any(axis=-1).sum())
                iy, iz, branch = np.unravel_index(np.argmin(freq), freq.shape)
                value = float(freq[iy, iz, branch])
                if value < minimum:
                    minimum, argmin = value, (ix, int(iy+lo), int(iz), int(branch))
                bar.update((hi-lo)*nz)
    _require(argmin is not None and np.isfinite(minimum), "Dense grid has no retained branch")
    address = np.array(argmin[:3])
    q = ((address + grid//2) % grid - grid//2) / grid
    return dict(grid=grid.tolist(), q_points=nx*ny*nz, retained_modes=nx*ny*nz*dim-3,
                gamma_translation_branches=rigid.tolist(), minimum_frequency_thz=minimum,
                minimum_q_address=address.tolist(), minimum_q_fractional=q.tolist(), minimum_branch=argmin[3],
                below_floor_modes=negative_modes, below_floor_q_points=unstable_q, all_signed_frequencies_sha256=fingerprint.hexdigest())


def _cells(receipt, source_dir, primary_matrix, independent_matrix):
    materials = [("primary", receipt["measurements"], primary_matrix)]
    if "independent_supercell" in receipt:
        materials.append(("independent", receipt["independent_supercell"], independent_matrix))
    raw = {x["path"]:x["sha256"] for x in receipt["raw_outputs"]}
    expected = {name+"/raw.npz" for name, _, _ in materials}
    _require(expected == {p for p in raw if p.endswith("/raw.npz")}, "Unpaired force-cell archive in source receipt")
    cells = []
    for name, data, matrix in materials:
        measurement_path = _relative(source_dir, data["path"])
        _require(_sha(measurement_path) == data["sha256"], f"Measurement digest mismatch in {name}")
        with np.load(measurement_path, allow_pickle=False) as ar:
            nmesh = sum(k.startswith("mesh_") and k.endswith("_grid") for k in ar.files)
            finest = ar[f"mesh_{nmesh-1}_grid"].tolist()
        cells.append(dict(name=name, ifc_supercell_matrix=matrix.tolist(), raw_path=name+"/raw.npz", raw_sha256=raw[name+"/raw.npz"],
                          measurements_path=data["path"], measurements_sha256=data["sha256"], original_finest_grid=finest))
    return cells


def check_endpoint(receipt_path, geometry=None, *, expected_sha256=None, expected_stage=None, cache_dir=None,
                   policy_path=DEFAULT_POLICY, expected_policy_sha256=None, progress=True):
    """Numerically assess a verified original positive without making any energy or force call."""
    path = Path(receipt_path).resolve()
    source = _load(path)
    policy_source = policy_path if hasattr(policy_path, "read_bytes") else Path(policy_path)
    policy_bytes = policy_source.read_bytes()
    policy, policy_sha = json.loads(policy_bytes), hashlib.sha256(policy_bytes).hexdigest()
    _require(expected_policy_sha256 is None or expected_policy_sha256 == policy_sha, "Dense-mesh policy digest changed")
    _require(policy["format"] == "pusher-chgnet-dense-q-qualification-v1" and policy["mesh_center"] == "Gamma"
             and policy["offset"] == [0, 0, 0] and policy["threshold_inclusive"] and policy["near_floor_inclusive"],
             "Unsupported dense-mesh policy")
    protocol = source["reference_protocol"]
    _require(protocol == policy["reference_protocol"] and source["checkpoint_sha256"] == policy["checkpoint_sha256"],
             "Endpoint differs from the frozen dense policy calculator or protocol")
    settings = _load(_relative(path.parent, source["settings"]["path"]))
    _require(settings.get("nac") == "none", "This IFC interpolation requires the frozen no-NAC protocol")
    with np.load(path.parent / "baseline.npz", allow_pickle=False) as base:
        baseline_geometry = dict(species=[chemical_symbols[i] for i in base["atomic_numbers"]],
                                 lattice_columns_angstrom=base["lattice_columns_angstrom"].tolist(),
                                 fractional_coordinates=base["fractional_coordinates"].tolist())
        masses = base["masses_amu"].copy()
    if geometry is None:
        geometry = baseline_geometry
    ident = geometry_sha256(geometry)
    _require(ident == geometry_sha256(baseline_geometry)
             and any(x["path"] == "baseline.npz" for x in source["raw_outputs"]), "Source baseline geometry changed")
    label = read_reference(path, geometry, protocol, expected_sha256=expected_sha256, expected_stage=expected_stage)
    _require(label.stable and label.max_force_ev_a <= policy["stationarity_force_max_ev_a"]
             and np.array_equal(masses, label.masses_amu), "Dense positive-endpoint QA requires a verified stable source")
    primary_matrix, independent_matrix, coarse, fine = native._layout(geometry, settings)
    cells = _cells(source, path.parent, primary_matrix, independent_matrix)
    grid = np.maximum(policy["mesh_minimum_per_axis"], policy["mesh_finest_multiplier"] *
                      np.max([c["original_finest_grid"] for c in cells], axis=0)).astype(int)
    identity = dict(source_receipt_sha256=label.receipt_sha256, geometry_sha256=ident, reference_protocol=protocol,
                    reference_engine=label.reference_engine, stage=label.stage, settings_sha256=policy_sha,
                    grid=grid.tolist(), force_cells=cells, implementation_sha256=IMPLEMENTATION_SHA256,
                    reference_helpers_sha256=_value_sha([inspect.getsource(f) for f in (native._phonon, native._layout,
                        _translation_projection, _gamma_translation_branches, _mesh_minimum, _converged_minimum)]),
                    versions={pkg:metadata.version(pkg) for pkg in ("numpy", "phonopy", "spglib")})
    key = _value_sha(identity)
    cache_path = None
    if cache_dir is not None:
        directory = Path(cache_dir).resolve()
        _require(not directory.is_relative_to(path.parent), "Place the independent cache outside the source receipt directory")
        directory.mkdir(parents=True, exist_ok=True)
        cache_path = directory / f"{key}.json"
    lockfile = cache_path.with_suffix(".lock").open("a") if cache_path else nullcontext(None)
    with lockfile as lock:
        if lock is not None:
            fcntl.flock(lock, fcntl.LOCK_EX)
        if cache_path is not None and cache_path.exists():
            saved = _load(cache_path)
            _require(saved.get("identity") == identity and saved.get("cache_key") == key
                     and saved.get("audit_sha256") == _value_sha({k:v for k,v in saved.items() if k != "audit_sha256"}),
                     "Cached dense-qualification evidence changed")
            return saved
        checked = []
        factor = float(settings["unit_frequency_factor_thz"])
        for c in cells:
            ph = native._phonon(geometry, masses, c["ifc_supercell_matrix"], settings)
            with np.load(path.parent/c["raw_path"], allow_pickle=False) as raw:
                images, blocks = _periodic_blocks(ph, raw, settings)
            gamma, rigid = _gamma(images, blocks, ph.primitive.masses, factor)
            with np.load(path.parent/c["measurements_path"], allow_pickle=False) as ar:
                _require(np.array_equal(ar["ifc_supercell_matrix"], c["ifc_supercell_matrix"])
                         and str(ar["geometry_sha256"].item()) == ident and str(ar["reference_protocol"].item()) == protocol
                         and np.array_equal(ar["masses_amu"], masses), "Force-cell measurements differ from the source")
                original, _, _, borderline, _ = _converged_minimum(ar, len(masses))
                replay = _replay_native(ph, ar, images, blocks, factor, gamma, rigid, coarse, fine,
                                        settings["max_extra_refinements"], progress)
            dense = _dense_grid(images, blocks, grid, rigid, factor, policy["frequency_floor_thz"], progress)
            checked.append(dict(c, **dense, original_finest_min_frequency_thz=original, original_borderline=bool(borderline),
                                gamma_frequencies_thz=gamma.tolist(), archived_mesh_replay=replay))
        decision = decide(checked, policy)
        result = dict(format="pusher-dense-endpoint-receipt-v1", identity=identity, cache_key=key,
                      source_receipt_sha256=label.receipt_sha256, reference_sha256=label.receipt_sha256,
                      geometry_sha256=ident, settings_sha256=identity["settings_sha256"], policy_sha256=identity["settings_sha256"],
                      original_max_force_ev_a=label.max_force_ev_a, original_min_frequency_thz=label.min_frequency_thz,
                      minimum_frequency_thz=min(c["minimum_frequency_thz"] for c in checked),
                      frequency_floor_thz=policy["frequency_floor_thz"], cells=checked,
                      decision=decision, status="inconclusive" if decision.startswith("inconclusive_") else decision,
                      reason=decision, qualified=(decision == "qualified"))
        result["audit_sha256"] = _value_sha(result)
        if cache_path is not None:
            with NamedTemporaryFile(dir=cache_path.parent, mode="w", delete=False) as stream:
                try:
                    json.dump(result, stream, sort_keys=True, indent=2, allow_nan=False)
                    stream.write("\n")
                    stream.close()
                    os.replace(stream.name, cache_path)
                finally:
                    Path(stream.name).unlink(missing_ok=True)
        return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("receipt", type=Path)
    parser.add_argument("--geometry", type=Path, help="A geometry JSON or an offline relaxation record")
    parser.add_argument("--cache-dir", type=Path)
    parser.add_argument("--policy", type=Path, default=DEFAULT_POLICY)
    parser.add_argument("--expected-sha256")
    parser.add_argument("--expected-stage")
    args = parser.parse_args()
    geom = _load(args.geometry) if args.geometry is not None else None
    if geom is not None:
        geom = geom.get("geometry", geom)
    result = check_endpoint(args.receipt, geom, expected_sha256=args.expected_sha256, expected_stage=args.expected_stage,
                            cache_dir=args.cache_dir, policy_path=args.policy)
    print(json.dumps(result, indent=2, sort_keys=True, allow_nan=False))
