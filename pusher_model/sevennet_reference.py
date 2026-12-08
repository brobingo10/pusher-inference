from contextlib import contextmanager
from contextvars import ContextVar
from copy import copy
import fcntl
import hashlib
from importlib import metadata
import json
import math
import os
from pathlib import Path
import tempfile
from threading import get_ident
from ase import Atoms
from ase.calculators.calculator import all_changes
from ase.data import atomic_masses, atomic_numbers
from ase.stress import voigt_6_to_full_3x3_stress
import numpy as np
from tqdm import tqdm
from .daughter_physics import chgnet_engine, CHGNET_METHOD, FREQ_FLOOR_THZ, STAGES, _converged_minimum, geometry_sha256, read_reference, reference_engine_from_protocol


PHONOPY_VERSION = "4.11.0"


COST_KEYS = ("force_calls", "phonon_calls", "relax_steps")


_calculator_templates = ContextVar("pusher_reference_calculator_templates", default=None)


def _sha(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _json_bytes(obj):
    return (json.dumps(obj, ensure_ascii=True, allow_nan=False, sort_keys=True, indent=2)+"\n").encode()


def _serialize(path, writer):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as f:
        name = f.name
        try:
            writer(f)
            f.close()
            os.replace(name, path)
        finally:
            Path(name).unlink(missing_ok=True)


def _json(path, obj):
    _serialize(path, lambda f: f.write(_json_bytes(obj)))


def _save_npz(path, arrays):
    _serialize(path, lambda f: np.savez_compressed(f, **arrays))


def _load_npz(path):
    with np.load(path, allow_pickle=False) as arrays:
        return {k: arrays[k] for k in arrays.files}


@contextmanager
def calculator_session():
    """Reuse converted weights across measurements in the current workflow."""
    if _calculator_templates.get() is not None:
        yield
        return
    token = _calculator_templates.set({})
    try:
        yield
    finally:
        _calculator_templates.reset(token)


def _resident_calculator(checkpoint, device, engine, build):
    """Keep weights on each requested device and give each job its own ASE result cache."""
    import torch

    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.set_float32_matmul_precision("highest")
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    device = torch.device(device)
    if device.type == "cuda" and device.index is None:
        device = torch.device("cuda", torch.cuda.current_device())
    templates = _calculator_templates.get()
    if templates is None:
        return build(checkpoint, device)
    key = (os.getpid(), get_ident(), engine["method"], checkpoint, device)
    if key not in templates:
        templates[key] = build(checkpoint, device)
    # ASE's atoms and cached results must belong to each measurement.
    calc = copy(templates[key])
    calc.reset()
    calc.parameters = copy(templates[key].parameters)
    calc.pusher_reference_engine = dict(engine)
    return calc


def _int_positive(value):
    return not isinstance(value, (bool, np.bool_)) and isinstance(value, (int, np.integer)) and value > 0


def _matrix(value):
    if value is None:
        return None
    s = np.asarray(value)
    if s.dtype.kind not in "iu" or s.shape not in {(3,), (9,), (3, 3)}:
        raise ValueError("A force supercell needs three diagonal integers or nine matrix entries")
    s = np.diag(s) if s.shape == (3,) else s.reshape(3, 3)
    if np.linalg.det(s) < .5:
        raise ValueError("Expected a right-handed nonsingular force supercell")
    return s.tolist()


def _grid(value):
    if value is None:
        return None
    if len(value) != 3 or not all(_int_positive(v) for v in value):
        raise ValueError("A mesh needs three positive integers")
    return list(map(int, value))


def settings(*, supercell=None, independent_supercell=None, mesh=None, fine_mesh=None, step=.01,
             supercell_length=14., independent_length=20., mesh_spacing=.10,
             max_extra_refinements=1, allow_independent=True, engine=None):
    """Construct a geometry-independent protocol, with optional explicit common matrices/grids."""
    nums = [step, supercell_length, independent_length, mesh_spacing]
    if not all(math.isfinite(x) and x > 0 for x in nums) or independent_length <= supercell_length:
        raise ValueError("Expected positive step, mesh spacing and increasing force-supercell lengths")
    if type(allow_independent) is not bool:
        raise ValueError("independent_if_borderline must be a boolean")
    if type(max_extra_refinements) is not int or max_extra_refinements < 0:
        raise ValueError("max_extra_refinements must be a nonnegative integer")
    mat, check = _matrix(supercell), _matrix(independent_supercell)
    if check is not None and not allow_independent:
        raise ValueError("An explicit independent matrix requires enabling the independent calculation")
    if mat is not None and check is not None and round(np.linalg.det(check)) <= round(np.linalg.det(mat)):
        raise ValueError("The independent force supercell must be larger than the primary")
    coarse, fine = _grid(mesh), _grid(fine_mesh)
    if fine is not None and (coarse is None or any(b < a for a, b in zip(coarse, fine)) or coarse == fine):
        raise ValueError("Explicit fine mesh must refine an explicit primary mesh")
    engine = chgnet_engine() if engine is None else reference_engine_from_protocol(engine)
    calculator_options = dict(format="pusher-chgnet-settings-v1", forces="energy_gradient", stress_weight="ASE GPa")
    return dict(**engine, **calculator_options, phonopy_version=PHONOPY_VERSION,
                finite_difference="signed_central_cartesian_all_sites", displacement_angstrom=float(step),
                force_supercell_matrix=mat, independent_supercell_matrix=check, independent_if_borderline=bool(allow_independent),
                min_supercell_face_height_angstrom=float(supercell_length), independent_min_face_height_angstrom=float(independent_length),
                coarse_mesh=coarse, fine_mesh=fine, coarse_max_reciprocal_spacing_inv_angstrom=float(mesh_spacing),
                max_extra_refinements=max_extra_refinements, mesh_center="Gamma", primitive_axes="supplied_cell",
                symmetry="no_point_group", nac="none", fc_symmetrization="phonopy_translation_permutation_level_2",
                unit_frequency_factor_thz=15.633302, default_masses="ASE standard atomic masses; optional supplied isotope masses",
                dtype="float32", allow_tf32=False)


def _read_settings(path):
    p = json.loads(Path(path).read_bytes())
    engine = reference_engine_from_protocol(p)
    check = settings(engine=engine, supercell=p["force_supercell_matrix"], independent_supercell=p["independent_supercell_matrix"],
                     mesh=p["coarse_mesh"], fine_mesh=p["fine_mesh"], step=p["displacement_angstrom"],
                     supercell_length=p["min_supercell_face_height_angstrom"], independent_length=p["independent_min_face_height_angstrom"],
                     mesh_spacing=p["coarse_max_reciprocal_spacing_inv_angstrom"], max_extra_refinements=p["max_extra_refinements"],
                     allow_independent=p["independent_if_borderline"])
    if p != check:
        raise ValueError("Unsupported or inconsistent fields in the reference settings")
    return p


def _layout(geometry, p):
    reciprocal = np.linalg.norm(np.linalg.inv(geometry["lattice_columns_angstrom"]), axis=1)
    def auto_matrix(key, height):
        cfg = p[key]
        return np.asarray(cfg, dtype=int) if cfg is not None else np.diag(np.maximum(
            1, np.ceil(p[height]*reciprocal - 1e-10).astype(int)))
    matrix = auto_matrix("force_supercell_matrix", "min_supercell_face_height_angstrom")
    check = auto_matrix("independent_supercell_matrix", "independent_min_face_height_angstrom")
    if p["independent_if_borderline"] and round(np.linalg.det(check)) <= round(np.linalg.det(matrix)):
        if p["independent_supercell_matrix"] is not None:
            raise ValueError("The independent supercell is no larger than the realized primary supercell")
        check = matrix @ np.diag([2, 2, 2])
    coarse = np.asarray(p["coarse_mesh"], dtype=int) if p["coarse_mesh"] else np.maximum(
        2, np.ceil(2*np.pi*reciprocal/p["coarse_max_reciprocal_spacing_inv_angstrom"] - 1e-10).astype(int))
    fine = np.asarray(p["fine_mesh"], dtype=int) if p["fine_mesh"] else 2*coarse
    return matrix, check, coarse, fine


class _Meter:
    """Write the count before invoking a backend, including calls interrupted by a failed job."""
    def __init__(self, directory, limit):
        self.path = directory / "cost.json"
        self.used = json.loads(self.path.read_text()) if self.path.exists() else dict.fromkeys(COST_KEYS, 0)
        self.limits = dict(limit or {})
        if set(self.limits)-set(COST_KEYS) or any(type(x) is not int or x < 0 for x in self.limits.values()):
            raise ValueError("Calculation budget must contain nonnegative integer counts")

    def check(self, **counts):
        for k, count in counts.items():
            if k in self.limits and self.used[k]+count > self.limits[k]:
                raise ValueError(f"Calculation would exceed the {k} budget")

    def charge(self, key):
        self.check(**{key: 1})
        self.used[key] += 1
        _json(self.path, self.used)


def _atoms(geometry, masses, calc):
    return Atoms(geometry["species"], cell=np.asarray(geometry["lattice_columns_angstrom"]).T,
                 scaled_positions=geometry["fractional_coordinates"], masses=masses, pbc=True, calculator=calc)


def _array(a, shape, label):
    out = np.asarray(a, dtype=np.float64)
    if out.shape != shape or not np.isfinite(out).all():
        raise ValueError(f"Malformed or nonfinite {label}; expected {shape}")
    return out


def _baseline(geometry, masses, calc, file, meter):
    if file.is_file():
        return _load_npz(file)
    atoms = _atoms(geometry, masses, calc)
    meter.charge("force_calls")
    calc.calculate(atoms, properties=["energy", "forces", "stress"], system_changes=all_changes)
    results = calc.results
    stress = np.asarray(results["stress"])
    if stress.shape == (6,):
        stress = voigt_6_to_full_3x3_stress(stress)
    arrays = dict(energy_ev=_array(results["energy"], (), "energy"), forces_ev_a=_array(results["forces"], (len(atoms), 3), "forces"),
                  stress_tensile_ev_a3=_array(stress, (3, 3), "ASE stress"), masses_amu=masses,
                  lattice_columns_angstrom=np.array(geometry["lattice_columns_angstrom"]),
                  fractional_coordinates=np.array(geometry["fractional_coordinates"]), atomic_numbers=atoms.numbers)
    _save_npz(file, arrays)
    return arrays


def _phonon(geometry, masses, matrix, settings):
    from phonopy import Phonopy
    from phonopy.structure.atoms import PhonopyAtoms
    cell = PhonopyAtoms(symbols=geometry["species"], cell=np.asarray(geometry["lattice_columns_angstrom"]).T,
                        masses=masses, scaled_positions=geometry["fractional_coordinates"])
    ph = Phonopy(cell, matrix, primitive_matrix=np.eye(3), is_symmetry=False, symprec=1e-7, lang="C")
    ph.unit_conversion_factor = settings["unit_frequency_factor_thz"]
    return ph


def _site_order(geometry, ph):
    lattice = np.asarray(geometry["lattice_columns_angstrom"])
    g, p = np.asarray(geometry["fractional_coordinates"]), ph.primitive
    species = np.asarray(p.symbols)
    if len(p) != len(g) or not np.allclose(lattice.T, p.cell, atol=1e-8, rtol=0):
        raise ValueError("Phonopy changed the supplied primitive cell")
    order = []
    for s, symbol in zip(g, geometry["species"], strict=True):
        d = s-p.scaled_positions
        match = np.flatnonzero((np.linalg.norm((d-np.rint(d))@lattice.T, axis=1)<1e-7) & (species==symbol))
        if len(match) != 1:
            raise ValueError("Cannot resolve the input sites in the Phonopy primitive")
        order.append(int(match[0]))
    if len(set(order)) != len(g):
        raise ValueError("Input and Phonopy sites do not map bijectively")
    return np.asarray(order)


def _signed_ifcs(ph, calc, directory, step, meter, signed_force_task=None):
    n, nsc = len(ph.primitive), len(ph.supercell)
    directory.mkdir(exist_ok=True)
    raw_file = directory / "raw.npz"
    if raw_file.is_file():
        raw = _load_npz(raw_file)
        ph.force_constants = raw["compact_fc_conditioned_ev_a2"].copy()
        return raw_file
    files = [directory/f"force-{j:05d}.npy" for j in range(6*n)]
    marker = directory/"started.json"
    meter.check(force_calls=sum(not f.is_file() for f in files), phonon_calls=int(not marker.is_file()))
    if not marker.is_file():
        meter.charge("phonon_calls")
        _json(marker, {"force_supercell_sites": nsc})
    signed = np.empty((n, 3, 2, nsc, 3))
    sc = ph.supercell
    completed = sum(path.is_file() for path in files)
    with tqdm(total=len(files), initial=completed, desc=f"IFCs ({nsc} atoms)", unit="force", mininterval=1) as bar:
        for i, axis, s in np.ndindex(n, 3, 2):
            path = files[6*i+2*axis+s]
            if path.is_file():
                array = np.load(path, allow_pickle=False)
            else:
                atoms = Atoms(list(sc.symbols), cell=sc.cell, scaled_positions=sc.scaled_positions,
                              masses=sc.masses, pbc=True, calculator=calc)
                atoms.positions[ph.primitive.p2s_map[i], axis] += (-step, step)[s]
                meter.charge("force_calls")
                if signed_force_task is None:
                    forces = atoms.get_forces()
                else:
                    from .chgnet_reference import displaced_forces
                    forces = displaced_forces(calc, atoms, signed_force_task)
                array = _array(forces, (nsc, 3), "signed supercell forces")
                _serialize(path, lambda f: np.save(f, array, allow_pickle=False))
                bar.update()
            signed[i, axis, s] = _array(array, (nsc, 3), "signed supercell forces")
    raw_fc = ((signed[:,:,0]-signed[:,:,1])/(2*step)).transpose(0,2,1,3).copy()
    ph.force_constants = raw_fc.copy()
    # Finite differences of float32 forces can slightly violate translation and
    # mixed-derivative symmetry. Save both original and symmetrized IFCs for replay.
    ph.symmetrize_force_constants(level=2, show_drift=False)
    _save_npz(raw_file, dict(signed_forces_ev_a=signed, signs=np.array([-1,1]), displacement_angstrom=step,
                             displaced_supercell_sites=ph.primitive.p2s_map, compact_fc_raw_ev_a2=raw_fc,
                             compact_fc_conditioned_ev_a2=ph.force_constants, ifc_supercell_matrix=ph.supercell_matrix,
                             supercell_to_representative=ph.primitive.s2p_map, supercell_lattice_rows_angstrom=sc.cell,
                             supercell_fractional=sc.scaled_positions, supercell_atomic_numbers=sc.numbers,
                             primitive_fractional=ph.primitive.scaled_positions, primitive_masses_amu=ph.primitive.masses,
                             primitive_atomic_numbers=ph.primitive.numbers, primitive_lattice_rows_angstrom=ph.primitive.cell))
    # The committed raw archive now contains these same arrays. Interrupted jobs
    # retain their individual responses up to this point.
    for file in files:
        file.unlink(missing_ok=True)
    return raw_file


def _mesh(ph, grid):
    ph.init_mesh(grid, is_gamma_center=True, is_time_reversal=True, with_eigenvectors=False)
    q = ph.mesh.qpoints.copy()
    weights = ph.mesh.weights.copy()
    dim = 3*len(ph.primitive)
    freq = np.empty((len(q), dim))
    chunk = max(1, min(256, (16*1024**2)//(16*dim*dim)))
    with tqdm(total=len(q), desc=f"Phonons {tuple(map(int,grid))}", unit="q", mininterval=1, disable=len(q)<=chunk) as bar:
        for i in range(0, len(q), chunk):
            points = q[i:i+chunk]
            freq[i:i+len(points)] = _array(ph.run_qpoints(points).frequencies, (len(points),dim), "mesh frequencies")
            bar.update(len(points))
    return {"grid": grid, "q_fractional": q, "weights": weights, "frequencies_thz": freq}


def _measure_meshes(ph, order, baseline, p, coarse, fine, geometry_digest, protocol, file):
    n = len(order)
    at_gamma = ph.run_qpoints([[0,0,0]], with_eigenvectors=True)
    gamma_native = at_gamma.eigenvectors[0]
    gamma = gamma_native.reshape(n,3,3*n)[order].reshape(3*n,3*n)
    arrays = {k: baseline[k] for k in ("energy_ev","forces_ev_a","stress_tensile_ev_a3","masses_amu")}
    arrays.update(geometry_sha256=geometry_digest, reference_protocol=protocol,
                  ifc_supercell_matrix=ph.supercell_matrix, gamma_eigenvectors=gamma)
    grids = [coarse, fine] + [(2**j)*fine for j in range(1,p["max_extra_refinements"]+1)]
    for i, grid in enumerate(grids):
        latest = _mesh(ph, grid)
        arrays.update({"mesh_"+str(i)+"_"+k: v for k,v in latest.items()})
        if i == 0:
            continue
        # Persist even inconclusive numerical evidence. Only a passing independent
        # reducer may lead to a completed reference receipt.
        _save_npz(file, arrays)
        with np.load(file, allow_pickle=False) as ar:
            try:
                _, _, _, borderline, rigid = _converged_minimum(ar,n)
            except ValueError as exc:
                refinable = ("soft minimum", "two finest meshes", "no nontranslational frequency")
                if i+1 == len(grids) or not any(message in str(exc) for message in refinable):
                    raise
            else:
                return latest, borderline, rigid
    raise ValueError("No pair of converged reference meshes")


def _image_graph(ph, geometry, order, masses):
    """Specialize Phase 1 shortest-image expansion to an identity primitive transform."""
    p = ph.primitive
    graph_frac = np.asarray(geometry["fractional_coordinates"])
    inv = np.argsort(order)
    sv, multi = p.get_smallest_vectors()
    dest = np.asarray([p.p2p_map[int(rep)] for rep in p.s2p_map])
    fc = ph.force_constants
    if fc.shape[0] == len(ph.supercell) and len(ph.supercell) != len(p):
        fc = fc[p.p2s_map]
    centers, neighbors, images, blocks, mult = [], [], [], [], []
    for i, src in enumerate(order):
        for k, j in enumerate(dest):
            block = fc[src,k]
            if not block.any():
                continue
            m, first = multi[k,src]
            for vec in sv[first:first+m]:
                neighbor = int(inv[j])
                image = np.rint(vec - graph_frac[neighbor] + graph_frac[i]).astype(int)
                if not np.allclose(graph_frac[neighbor]+image-graph_frac[i],vec,rtol=0,atol=1e-8):
                    raise ValueError("Nonintegral shortest-vector periodic image")
                centers.append(i)
                neighbors.append(neighbor)
                images.append(image.tolist())
                blocks.append((block/m).tolist())
                mult.append(int(m))
    result = dict(center=centers, neighbor=neighbors, image=images, multiplicity=mult, phi_eV_per_angstrom2=blocks,
                  masses_amu=masses.tolist(), already_multiplicity_weighted=True)
    # Independent off-grid comparison catches transpose, image and double-weighting errors.
    test_q = np.array([.173,.219,.071])
    native = ph.run_qpoints([test_q], with_dynamical_matrices=True).dynamical_matrices[0]
    axes = (3*order[:,None]+np.arange(3)).ravel()
    mat = np.zeros((len(p),len(p),3,3), dtype=complex)
    if centers:
        i,j = np.asarray(centers),np.asarray(neighbors)
        v = graph_frac[j]+np.asarray(images)-graph_frac[i]
        weight = np.exp(2j*np.pi*(v @ test_q))/np.sqrt(masses[i]*masses[j])
        np.add.at(mat,(i,j),np.asarray(blocks)*weight[:,None,None])
    reconstructed = mat.transpose(0,2,1,3).reshape(3*len(p),3*len(p))
    if not np.allclose(reconstructed,native[np.ix_(axes,axes)],rtol=1e-6,atol=1e-7):
        raise ValueError("Serialized parent IFCs disagree with the native off-grid dynamical matrix")
    return result


def _parent_outputs(geometry, masses, baseline, ph, order, mesh, rigid, directory, ident, protocol):
    graph = _image_graph(ph, geometry, order, masses)
    raw = dict(geometry=geometry, q=None, generation_matrix=np.eye(3,dtype=int).tolist(),
               site_forces_eV_per_angstrom=baseline["forces_ev_a"].tolist(), ifc_graph=graph)
    p = ph.primitive
    q, freq = mesh["q_fractional"], mesh["frequencies_thz"]
    gamma = np.all(np.isclose(q,np.rint(q),atol=1e-8,rtol=0),axis=1)
    eligible = freq < FREQ_FLOOR_THZ
    eligible[np.ix_(gamma, rigid)] = False
    indices = np.flatnonzero(eligible.any(1) | gamma)
    points = q[indices]
    n = 3*len(order)
    work = directory/"eig-work.npy"
    try:
        eigs = np.lib.format.open_memmap(work,mode="w+",dtype=np.complex128,shape=(len(points),n,n))
        chunk = max(1,min(128,16*1024**2//(16*n*n)))
        with tqdm(total=len(points), desc="Parent eigenvectors", unit="q", mininterval=1, disable=len(points)<=chunk) as bar:
            for i in range(0,len(points),chunk):
                qq = points[i:i+chunk]
                solved = ph.run_qpoints(qq, with_eigenvectors=True)
                if (not np.isfinite(solved.eigenvectors).all()
                        or not np.allclose(solved.frequencies,freq[indices[i:i+len(qq)]],rtol=0,atol=5e-6)):
                    raise ValueError("Parent eigenvectors and complete reported mesh disagree")
                eigs[i:i+len(qq)] = solved.eigenvectors
                bar.update(len(qq))
        _save_npz(directory/"spectrum.npz", dict(
            **{"mesh_0_"+key:value for key,value in mesh.items()}, mode_q_fractional=points,
            mode_frequencies_thz=freq[indices], mode_eigenvectors=eigs, gamma_translation_branches=rigid,
            graph_to_primitive_site=order, primitive_lattice_rows_angstrom=p.cell,
            primitive_fractional=p.scaled_positions, primitive_atomic_numbers=p.numbers, primitive_masses_amu=p.masses,
            geometry_sha256=ident, reference_protocol=protocol))
    finally:
        work.unlink(missing_ok=True)
    _json(directory/"parent.json", raw)


def _entry(directory,path):
    return dict(path=str(path.relative_to(directory)), sha256=_sha(path))


def _run(geometry, settings_path, out, checkpoint, device, stage, parent, pressure, tolerance, budget, masses,
         signed_force_task=None):
    p = _read_settings(settings_path)
    engine = reference_engine_from_protocol(p)
    if signed_force_task is not None:
        from .chgnet_reference import CPU_FIRST_DERIVATIVE
        if engine["method"] != CHGNET_METHOD or signed_force_task not in ("ef", CPU_FIRST_DERIVATIVE):
            raise ValueError("The energy-and-force signed displacement task requires the pinned CHGNet calculator")
        if signed_force_task == CPU_FIRST_DERIVATIVE and str(device) != "cpu":
            raise ValueError("The memory-limited signed force derivative requires the CPU device")
    execution = {} if signed_force_task is None else {"signed_force_task": signed_force_task}
    protocol = _sha(settings_path)
    ident = geometry_sha256(geometry)
    geometry = dict(species=list(geometry["species"]),
                    lattice_columns_angstrom=np.asarray(geometry["lattice_columns_angstrom"],dtype=float).tolist(),
                    fractional_coordinates=np.asarray(geometry["fractional_coordinates"],dtype=float).tolist())
    if stage not in STAGES or parent and stage != "reference":
        raise ValueError("Parent conditioning uses the reference stage; unsupported measurement stage")
    if ((pressure is None) != (tolerance is None) or pressure is not None and
            (not math.isfinite(pressure) or not math.isfinite(tolerance) or tolerance <= 0)):
        raise ValueError("Specify finite target pressure and positive stress tolerance together")
    n = len(geometry["species"])
    if masses is None:
        masses = [atomic_masses[atomic_numbers[s]] for s in geometry["species"]]
    masses = _array(masses,(n,),"graph-order isotope masses")
    if np.any(masses<=0):
        raise ValueError("Expected positive isotope masses")
    request = dict(**execution, geometry_sha256=ident, reference_protocol=protocol, stage=stage, parent=bool(parent),
                   target_pressure_gpa=pressure, stress_tolerance_gpa=tolerance, masses_amu=masses.tolist())
    request_file = out/"request.json"
    if request_file.exists() and json.loads(request_file.read_bytes()) != request:
        raise ValueError("The existing reference job uses another geometry, mass order, protocol, stage or signed force task")
    _json(request_file,request)
    result_file = out/"result.json"
    if result_file.is_file():
        result = json.loads(result_file.read_bytes())
        if result.get("signed_force_task") != signed_force_task:
            raise ValueError("Cached reference status uses a different signed force task")
        if result["status"] == "ok":
            read_reference(out/"receipt.json",geometry,protocol,expected_sha256=result["receipt_sha256"],expected_stage=stage)
            receipt = json.loads((out/"receipt.json").read_bytes())
            if (result["cost"] != receipt["cost"] or result["reference_engine"] != engine
                    or receipt.get("signed_force_task") != signed_force_task):
                raise ValueError("Cached reference status disagrees with the measured receipt")
            if parent:
                for k in ("parent","spectrum"):
                    if _sha(out/(k+(".json" if k=="parent" else ".npz"))) != result[k+"_sha256"]:
                        raise ValueError("Stored parent outputs changed")
                result.update(parent=str(out/"parent.json"),spectrum=str(out/"spectrum.npz"))
            result["receipt"] = str(out/"receipt.json")
        return result
    meter = _Meter(out,budget)
    primary = out/"primary"
    pending = out/".pending-receipt.json"
    try:
        if metadata.version("phonopy") != p["phonopy_version"]:
            raise ValueError("Phonopy runtime version differs from the reference protocol")
        matrix, big, coarse, fine = _layout(geometry,p)
        baseline_file = out/"baseline.npz"
        if not baseline_file.exists() and not (primary/"started.json").exists():
            meter.check(force_calls=1+6*n,phonon_calls=1)
        from .chgnet_reference import make_calculator as calculator_factory
        packages = ("chgnet", "phonopy", "ase", "torch", "numpy", "spglib", "pymatgen")
        spectrum_role = "chgnet_q_eigensystems"
        calc = calculator_factory(checkpoint,device=device)
        if calc.pusher_reference_engine != engine:
            raise ValueError("Loaded calculator differs from the pinned reference settings")
        cfg_local = out/"settings.json"
        cfg_bytes = Path(settings_path).read_bytes()
        if hashlib.sha256(cfg_bytes).hexdigest() != protocol:
            raise ValueError("Settings changed during reference calculation")
        if cfg_local.resolve() != Path(settings_path).resolve():
            _serialize(cfg_local, lambda f:f.write(cfg_bytes))
        baseline = _baseline(geometry,masses,calc,baseline_file,meter)
        raw_paths = [baseline_file]
        def measure_cell(matrix, work, file):
            ph = _phonon(geometry,masses,matrix,p)
            order = _site_order(geometry,ph)
            if not np.allclose(ph.primitive.masses[order],masses,atol=1e-10,rtol=0):
                raise ValueError("Phonopy isotope masses changed")
            raw_paths.append(_signed_ifcs(ph,calc,work,p["displacement_angstrom"],meter,signed_force_task))
            mesh,borderline,rigid = _measure_meshes(ph,order,baseline,p,coarse,fine,ident,protocol,file)
            return ph,order,mesh,borderline,rigid
        measured = out/"measurements.npz"
        ph, order, mesh, borderline, rigid = measure_cell(matrix, primary, measured)
        other = None
        if borderline:
            if not p["independent_if_borderline"]:
                raise ValueError("Borderline spectrum needs a larger independent force supercell")
            alt = out/"independent-measurements.npz"
            measure_cell(big,out/"independent",alt)
            other = _entry(out,alt)
        receipt = dict(format="pusher-daughter-reference-v1",**engine, **execution, geometry_sha256=ident,
                       stage=stage, reference_protocol=protocol, mesh_converged=True, settings=_entry(out,cfg_local),
                       measurements=_entry(out,measured), raw_outputs=[_entry(out,f) for f in raw_paths],
                       target_pressure_gpa=pressure, stress_tolerance_gpa=tolerance, cost=dict(meter.used),
                       runtime={k: metadata.version(k) for k in packages},
                       runtime_device=str(device))
        if other:
            receipt["independent_supercell"] = other
        # Reduce the exact serialized output before publishing a success receipt.
        _json(pending,receipt)
        parent_label = read_reference(pending,geometry,protocol,expected_stage=stage)
        if parent:
            _parent_outputs(geometry,masses,baseline,ph,order,mesh,rigid,out,ident,protocol)
            receipt.update(parent_conditioning=_entry(out,out/"parent.json"), parent_spectrum=_entry(out,out/"spectrum.npz"))
            receipt["raw_outputs"].extend([dict(receipt["parent_conditioning"],role="parent_conditioning"),
                                           dict(receipt["parent_spectrum"],role=spectrum_role)])
            _json(pending, receipt)
        os.replace(pending,out/"receipt.json")
        result = dict(status="ok",stage=stage,geometry_sha256=ident,cost=dict(meter.used),receipt=str(out/"receipt.json"),receipt_sha256=_sha(out/"receipt.json"),
                      reference_protocol=protocol,reference_engine=engine,stationary=bool(parent_label.stationary),
                      stable=bool(parent_label.stable),max_force_ev_a=float(parent_label.max_force_ev_a),
                      min_frequency_thz=float(parent_label.min_frequency_thz),min_q_fractional=list(parent_label.min_q_fractional))
        if parent:
            result.update(parent=str(out/"parent.json"),spectrum=str(out/"spectrum.npz"),
                          parent_sha256=_sha(out/"parent.json"),spectrum_sha256=_sha(out/"spectrum.npz"))
    except Exception as exc:
        result = dict(status="failed",stage=stage,geometry_sha256=ident,reference_protocol=protocol,
                      cost=dict(meter.used),reference_engine=engine,reason=f"{type(exc).__name__}: {exc}")
    finally:
        pending.unlink(missing_ok=True)
    result.update(execution)
    _json(result_file,result)
    return result


def measure_reference(geometry, settings_path, output_dir, *, checkpoint, device="cuda", stage="reference", parent=False,
                      target_pressure_gpa=None, stress_tolerance_gpa=None, budget=None, masses_amu=None,
                      signed_force_task=None):
    """Calculate one geometry, with shared settings and cumulative call counts for this job directory.

    A failed or completed job retains its terminal outcome. An interrupted process
    resumes saved force buffers. The status dictionary includes the consumed budget.
    """
    out = Path(output_dir).resolve()
    out.mkdir(parents=True,exist_ok=True)
    with (out/".reference.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        return _run(geometry,settings_path,out,checkpoint,device,stage,parent,target_pressure_gpa,
                    stress_tolerance_gpa,budget,masses_amu,signed_force_task)
