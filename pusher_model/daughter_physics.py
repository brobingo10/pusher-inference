from collections.abc import Mapping
from dataclasses import dataclass
import hashlib
import json
import math
from pathlib import Path
import numpy as np
from ase.data import atomic_numbers


FORCE_TOL_EV_A = 0.001


FREQ_FLOOR_THZ = -0.10


SOFT_CONVERGENCE_THZ = 0.02


GAMMA_DEGENERACY_THZ = 1e-6


STAGES = {"reference", "as_emitted", "after_relaxation", "intermediate"}


SEVENNET_METHOD = "sevennet_poc"


CHGNET_METHOD = "chgnet_poc"


CHGNET_VERSION = "0.4.2"


CHGNET_MODEL_VERSION = "0.3.0"


CHGNET_CHECKPOINT_SHA256 = "d14ab7c0f093efe64b60a7bcd540bca10e74fb7f46c86108a079af60524659d1"


def chgnet_engine():
    """Identity of the frozen potential for new saddle–daughter collections."""
    return dict(method=CHGNET_METHOD, calculator="CHGNet", model_version=CHGNET_MODEL_VERSION,
                chgnet_version=CHGNET_VERSION, checkpoint_sha256=CHGNET_CHECKPOINT_SHA256)


def reference_engine_from_protocol(settings):
    """Validate the evaluator or reference protocol and return only its engine identity keys."""
    if not isinstance(settings, Mapping):
        raise ValueError("Expected an object describing the reference engine")
    engine = chgnet_engine()
    if any(settings.get(k) != v for k, v in engine.items()) or "sevenn_version" in settings or "modal" in settings:
        raise ValueError("Use the pinned CHGNet 0.3.0 checkpoint and chgnet 0.4.2")
    if "reference_engine" in settings and settings["reference_engine"] != engine:
        raise ValueError("Conflicting reference engine identities in one calculation protocol")
    return engine


def _digest(data):
    return hashlib.sha256(data).hexdigest()


def _canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()


def _sha(s):
    return isinstance(s, str) and len(s) == 64 and all(c in "0123456789abcdef" for c in s)


def geometry_sha256(geometry: Mapping) -> str:
    """Fingerprint the supplied site order, origin, species and column cell using float64 JSON."""
    species = list(geometry["species"])
    a = np.asarray(geometry["lattice_columns_angstrom"], dtype=np.float64)
    s = np.asarray(geometry["fractional_coordinates"], dtype=np.float64)
    if (not species or any(atomic_numbers.get(z, 0) <= 0 for z in species)
            or a.shape != (3, 3) or not np.isfinite(a).all() or np.linalg.det(a) <= 0
            or s.shape != (len(species), 3) or not ((s >= 0.) & (s < 1.)).all()):
        raise ValueError("Expected ordered elemental sites, wrapped fractional positions and a right-handed cell")
    return _digest(_canonical(dict(species=species, lattice_columns_angstrom=a.tolist(),
                                  fractional_coordinates=s.tolist())))


def _artifact(directory, item):
    if not isinstance(item, Mapping) or not _sha(item.get("sha256")) or not isinstance(item.get("path"), str):
        raise ValueError("An evidence artifact requires a path and SHA-256")
    path = directory / item["path"]
    with path.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != item["sha256"]:
            raise ValueError(f"Evidence SHA-256 mismatch for {path}")
    return path


def _receipt_with_engine(path, reference_protocol, expected_sha256):
    blob = path.read_bytes()
    receipt_hash = _digest(blob)
    if expected_sha256 is not None and expected_sha256 != receipt_hash:
        raise ValueError("Reference receipt SHA-256 differs from the manifest")
    receipt = json.loads(blob)
    if (receipt.get("format") != "pusher-daughter-reference-v1" or not _sha(reference_protocol)
            or receipt.get("reference_protocol") != reference_protocol
            or not isinstance(receipt.get("settings"), Mapping) or receipt["settings"].get("sha256") != reference_protocol
            or not isinstance(receipt["settings"].get("path"), str)):
        raise ValueError("Inconsistent receipt format or pinned reference protocol")
    settings = (path.parent / receipt["settings"]["path"]).read_bytes()
    if _digest(settings) != reference_protocol:
        raise ValueError("Reference settings SHA-256 differs from the frozen protocol")
    engine = reference_engine_from_protocol(json.loads(settings))
    identity_keys = ("method", "calculator", "modal", "checkpoint_sha256", "sevenn_version", "chgnet_version", "model_version")
    echoed = {key: receipt[key] for key in identity_keys if key in receipt}
    if (receipt.get("method") != engine["method"] or receipt.get("calculator") != engine["calculator"]
            or reference_engine_from_protocol(engine | echoed) != engine
            or "reference_engine" in receipt and receipt["reference_engine"] != engine):
        raise ValueError("Reference receipt engine differs from the pinned MLIP or DFT protocol")
    runtime = receipt.get("runtime")
    if (engine["method"] == SEVENNET_METHOD and isinstance(runtime, Mapping) and "sevenn" in runtime
            and runtime["sevenn"] != engine["sevenn_version"]):
        raise ValueError("Runtime sevenn_version differs from the pinned SevenNet protocol")
    if engine["method"] == CHGNET_METHOD and (
            any(receipt.get(k) != v for k, v in engine.items())
            or not isinstance(runtime, Mapping) or runtime.get("chgnet") != CHGNET_VERSION):
        raise ValueError("CHGNet receipt requires the full pinned identity and matching runtime version")
    return receipt, receipt_hash, engine


@dataclass(frozen=True)
class ReferenceLabel:
    max_force_ev_a: float
    min_frequency_thz: float
    min_curvature_thz2: float
    min_q_fractional: tuple
    min_branch: int
    gamma_translation_branches: tuple
    target_pressure_gpa: float | None
    stress_tolerance_gpa: float | None
    residual_stress_gpa: float | None
    stationary: bool
    stable: bool
    geometry_sha256: str
    receipt_sha256: str
    reference_protocol: str
    stage: str
    masses_amu: tuple
    reference_engine: dict
    stress_tensile_gpa: tuple | None = None
    residual_stress_tensor_gpa: tuple | None = None
    site_force_norms_ev_a: tuple = ()

    @property
    def method(self):
        return self.reference_engine["method"]

    @property
    def calculator(self):
        return self.reference_engine["calculator"]


def _real(value, shape, name):
    a = np.asarray(value)
    if a.shape != shape or a.dtype.kind not in "fiu" or not np.isfinite(a).all():
        raise ValueError(f"{name} must contain finite real values with shape {shape}")
    return a.astype(np.float64, copy=False)


def _integers(value, shape, name):
    a = np.asarray(value)
    if a.shape != shape or a.dtype.kind not in "iu":
        raise ValueError(f"{name} must contain integers with shape {shape}")
    return a.astype(np.int64, copy=False)


def _translation_projection(arrays, n):
    masses = _real(arrays["masses_amu"], (n,), "masses_amu")
    vec = np.asarray(arrays["gamma_eigenvectors"])
    if (np.any(masses <= 0) or vec.shape != (3*n, 3*n) or vec.dtype.kind not in "fc"
            or not np.isfinite(vec).all() or not np.allclose(vec.conj().T @ vec, np.eye(3*n), atol=1e-5)):
        raise ValueError("Expected positive site masses and orthonormal mass-weighted Γ eigenvectors in columns")
    translations = (np.sqrt(masses / masses.sum())[:, None, None] * np.eye(3)).reshape(3*n, 3)
    return translations.T @ vec


def _gamma_translation_branches(freq, projection):
    """Identify three rigid dimensions even in a multiplet containing an optical zero."""
    near_zero = np.flatnonzero(np.abs(freq) <= abs(FREQ_FLOOR_THZ))
    ordered = near_zero[np.argsort(freq[near_zero], kind="stable")]
    rigid = []
    while len(ordered):
        length = int(np.searchsorted(freq[ordered], freq[ordered[0]] + GAMMA_DEGENERACY_THZ, side="right"))
        group, ordered = ordered[:length], ordered[length:]
        local = projection[:, group]
        power = np.linalg.svd(local, compute_uv=False)**2
        rank = int(np.count_nonzero(power >= 0.90))
        if rank:
            # Equal-frequency columns can rotate arbitrarily. Only the number removed
            # has physical meaning there. Keep representative branch IDs for the receipt.
            weight = np.sum(np.abs(local)**2, axis=0)
            rigid.extend(group[np.argsort(-weight, kind="stable")[:rank]])
    if len(rigid) != 3:
        raise ValueError("Inconclusive Γ translation overlaps or acoustic frequencies")
    return np.sort(np.asarray(rigid, dtype=int))


def _mesh_minimum(arrays, index, n, projection):
    prefix = f"mesh_{index}_"
    grid = _integers(arrays[prefix+"grid"], (3,), "mesh grid")
    q = np.asarray(arrays[prefix+"q_fractional"])
    if q.ndim != 2 or not len(q):
        raise ValueError("Expected a nonempty reciprocal mesh")
    q = _real(q, (len(q), 3), "mesh wavevectors")
    weights = _integers(arrays[prefix+"weights"], (len(q),), "mesh weights")
    if ((grid <= 0).any() or (weights <= 0).any() or int(weights.sum()) != math.prod(map(int, grid))
            or not np.allclose(q*grid, np.rint(q*grid), atol=1e-8, rtol=0)):
        raise ValueError("Expected complete weights on a Γ-centered reciprocal mesh")
    address = np.rint(q*grid).astype(np.int64) % grid
    gamma = np.flatnonzero((address == 0).all(axis=1))
    if len(gamma) != 1 or weights[gamma[0]] != 1 or len(np.unique(address, axis=0)) != len(q):
        raise ValueError("Duplicate or missing reciprocal representative")
    freq = _real(arrays[prefix+"frequencies_thz"], (len(q), 3*n), "signed mesh frequencies")
    rigid = _gamma_translation_branches(freq[gamma[0]], projection)
    spectrum = freq.copy()
    spectrum[gamma[0], rigid] = np.inf
    qi, branch = np.unravel_index(np.argmin(spectrum), spectrum.shape)
    if not np.isfinite(spectrum[qi, branch]):
        raise ValueError("Mesh contains no nontranslational frequency")
    return grid, float(spectrum[qi, branch]), tuple(map(float, q[qi])), int(branch), freq[gamma[0]], rigid


def _stress(arrays, pressure, tolerance):
    if pressure is None:
        if tolerance is not None:
            raise ValueError("A stress tolerance requires a specified target pressure")
        return None, None, None
    if not math.isfinite(pressure) or tolerance is None or not math.isfinite(tolerance) or tolerance <= 0:
        raise ValueError("Free-cell evidence requires a finite target pressure and a positive stress tolerance in GPa")
    factors = {"stress_tensile_gpa": 1., "stress_compression_kbar": -0.1, "stress_tensile_ev_a3": 160.2176634}
    present = [k for k in factors if k in arrays]
    if len(present) != 1:
        raise ValueError("Supply one measured 3×3 stress tensor with explicit units and sign")
    key = present[0]
    sigma = factors[key] * _real(arrays[key], (3, 3), key)
    if not np.allclose(sigma, sigma.T, rtol=1e-5, atol=1e-6):
        raise ValueError("Measured Cauchy stress must be symmetric")
    residual = sigma + pressure*np.eye(3)
    return (float(np.linalg.norm(residual) / np.sqrt(3.)), tuple(map(tuple,sigma.tolist())),
            tuple(map(tuple,residual.tolist())))


def _converged_minimum(ar, n):
    grids = [k for k in ar.files if k.startswith("mesh_") and k.endswith("_grid")]
    if len(grids) < 2 or set(grids) != {f"mesh_{i}_grid" for i in range(len(grids))}:
        raise ValueError("Two successively refined reference phonon meshes are required")
    projection = _translation_projection(ar, n)
    prev, fine = [_mesh_minimum(ar, i, n, projection) for i in (len(grids)-2, len(grids)-1)]
    g0, f0, _, _, gamma0, _ = prev
    grid, freq, q, branch, gamma1, rigid = fine
    if (np.any(grid < g0) or not np.any(grid > g0) or not np.allclose(gamma0, gamma1, rtol=0, atol=5e-5)
            or (f0 < FREQ_FLOOR_THZ) != (freq < FREQ_FLOOR_THZ)):
        raise ValueError("The two finest meshes disagree on refinement, Γ modes or stability")
    if min(f0, freq) < 0 and abs(f0 - freq) > SOFT_CONVERGENCE_THZ:
        raise ValueError("The soft minimum has not converged to 0.02 THz")
    borderline = min(abs(f0-FREQ_FLOOR_THZ), abs(freq-FREQ_FLOOR_THZ)) <= SOFT_CONVERGENCE_THZ
    return freq, q, branch, borderline, rigid


def read_reference(path, geometry, reference_protocol, *, expected_sha256=None, expected_stage=None):
    """Reduce same-geometry engine-specific arrays from a pusher-daughter-reference-v1 receipt.

    Settings pin the CHGNet, SevenNet-Omni or source-matched DFT reference.
    Its SHA-256 is pinned by the experiment. The measurements NPZ binds geometry_sha256 and
    reference_protocol and contains forces_ev_a [N,3], masses_amu, gamma_eigenvectors [3N,3N],
    plus mesh_{i}_grid, _q_fractional, _weights and _frequencies_thz for two or more meshes.
    One of stress_tensile_gpa, stress_compression_kbar or stress_tensile_ev_a3 is required for
    a free cell. All evidence paths are relative to the receipt. A borderline soft mode needs
    an additional hashed independent_supercell NPZ with the same geometry, protocol, masses,
    Γ vectors and two-mesh evidence. Both NPZ files then carry integer ifc_supercell_matrix.
    Unresolved evidence raises ValueError.
    """
    path = Path(path)
    r, receipt_hash, engine = _receipt_with_engine(path, reference_protocol, expected_sha256)
    ident = geometry_sha256(geometry)
    if (r.get("geometry_sha256") != ident or r.get("stage") not in STAGES
            or expected_stage is not None and expected_stage != r["stage"]):
        raise ValueError("Inconsistent reference geometry or measurement stage")
    if not r.get("raw_outputs") or r.get("mesh_converged") is not True:
        raise ValueError("Raw reference outputs and a converged-mesh receipt are required")
    for output in r["raw_outputs"]:
        _artifact(path.parent, output)
    measurements = _artifact(path.parent, r["measurements"])
    n = len(geometry["species"])
    with np.load(measurements, allow_pickle=False) as ar:
        if str(ar["geometry_sha256"].item()) != ident or str(ar["reference_protocol"].item()) != reference_protocol:
            raise ValueError("Measured reference arrays refer to a different geometry or protocol")
        force = _real(ar["forces_ev_a"], (n, 3), "forces_ev_a")
        site_forces = np.linalg.norm(force, axis=1)
        fmax = float(site_forces.max())
        masses = tuple(map(float, _real(ar["masses_amu"], (n,), "masses_amu")))
        freq, q, branch, borderline, rigid = _converged_minimum(ar,n)
        if borderline:
            if not r.get("independent_supercell"):
                raise ValueError("Borderline curvature needs independent force-supercell evidence")
            with np.load(_artifact(path.parent,r["independent_supercell"]),allow_pickle=False) as check:
                volume = abs(round(np.linalg.det(_integers(ar["ifc_supercell_matrix"],(3,3),"force supercell"))))
                larger = abs(round(np.linalg.det(_integers(check["ifc_supercell_matrix"],(3,3),"force supercell"))))
                if (str(check["geometry_sha256"].item()) != ident or str(check["reference_protocol"].item()) != reference_protocol
                        or not 0 < volume < larger or not np.array_equal(check["masses_amu"],ar["masses_amu"])):
                    raise ValueError("Expected the same geometry and protocol in a larger independent force supercell")
                alt, *_ = _converged_minimum(check,n)
                if (alt < FREQ_FLOOR_THZ) != (freq < FREQ_FLOOR_THZ) or abs(alt-freq) > SOFT_CONVERGENCE_THZ:
                    raise ValueError("Independent force supercell disagrees on the borderline soft mode")
        pressure, tolerance = r.get("target_pressure_gpa"), r.get("stress_tolerance_gpa")
        stress, sigma, residual = _stress(ar, pressure, tolerance)
    stationary = fmax <= FORCE_TOL_EV_A and (stress is None or stress <= tolerance)
    return ReferenceLabel(fmax, freq, freq*abs(freq), q, branch, tuple(map(int, rigid)), pressure, tolerance,
                          stress, stationary, stationary and freq >= FREQ_FLOOR_THZ,
                          ident, receipt_hash, reference_protocol, r["stage"], masses, engine, sigma, residual,
                          tuple(map(float, site_forces)))
