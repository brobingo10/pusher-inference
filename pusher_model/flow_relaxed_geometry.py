from collections import Counter, defaultdict
import fcntl
import os
from pathlib import Path
from tempfile import NamedTemporaryFile
import ase
from ase.calculators.calculator import all_changes
from ase.calculators.singlepoint import SinglePointCalculator
from ase.optimize import BFGS
import numpy as np
from tqdm import tqdm
from . import chgnet_reference as backend
from . import saddle_experiment as io
from .daughter_physics import FORCE_TOL_EV_A, chgnet_engine, geometry_sha256
from .reference_interruptions import failure_kind
from .release_geometry import _Geometries
from .saddle_data import _mapping
from .saddle_dense_mesh import DEFAULT_POLICY


RELAXATION_POLICY = dict(
    format="pusher-fixed-cell-post-emission-bfgs-v1",
    optimizer="ase.optimize.BFGS",
    ase_version=ase.__version__,
    fmax_ev_a=0.0005,
    max_steps=300,
    max_step_angstrom=0.15,
    alpha_ev_a2=70.0,
    cell="fixed",
    final_stationarity_ev_a=FORCE_TOL_EV_A,
    calculator="CHGNet native efsm",
    energy_units="eV",
    position_units="angstrom",
)


MATCH_POLICY = dict(
    format="pusher-within-parent-relaxed-groups-v1",
    ltol=0.02,
    stol=0.05,
    angle_tol_degrees=1.0,
    primitive_cell=True,
    scale=False,
    attempt_supercell=True,
    isotope_mass_decimals=6,
    representative_order=["max_force_ev_a", "slot", "attempt_id"],
    comparison="direct_to_representative",
    label_scope="exact_representative_only",
)


class _RecoverableBFGS(BFGS):
    """Use ASE's own restart representation, bound atomically to its exact positions and force array."""

    def dump(self, state):
        self.last_restart = state

    def load(self):
        return self.last_restart


def _require(condition, message):
    if not condition:
        raise ValueError(message)


def _atomic_npz(path, arrays):
    with NamedTemporaryFile(dir=path.parent, delete=False) as stream:
        temporary = Path(stream.name)
        try:
            np.savez(stream, **arrays)
            stream.flush()
            os.fsync(stream.fileno())
            os.replace(temporary, path)
            _sync_directory(path.parent)
        finally:
            temporary.unlink(missing_ok=True)


def _sync_directory(directory):
    descriptor = os.open(directory, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


def _make_request(attempt_id, parent_id, slot, geometry, masses, sites, images, matrix, emission, protocol):
    ident = geometry_sha256(geometry)
    count = len(geometry["species"])
    masses = np.asarray(masses, dtype=np.float64)
    _require(
        masses.shape == (count,) and np.isfinite(masses).all() and np.all(masses > 0),
        "Invalid isotope masses",
    )
    matrix, sites, images = (np.asarray(v) for v in (matrix, sites, images))
    _require(matrix.shape == (3, 3) and matrix.dtype.kind in "iu", "Invalid integer generation matrix")
    multip = round(np.linalg.det(matrix))
    _require(
        multip > 0 and count % multip == 0 and sites.shape == (count,) and images.shape == (count, 3),
        "Invalid site/image mapping dimensions",
    )
    keys = _mapping(sites, images, matrix)
    _require(
        len(set(keys)) == count and Counter(sites.tolist()) == {i: multip for i in range(count // multip)},
        "Incomplete or duplicate mapped sites or periodic images",
    )
    types = list(
        zip(geometry["species"], np.round(masses, MATCH_POLICY["isotope_mass_decimals"]), strict=True)
    )
    _require(
        all(len({types[i] for i in np.flatnonzero(sites == j)}) == 1 for j in range(count // multip)),
        "Species or isotope of a mapped source site differs between images",
    )
    _require(
        isinstance(attempt_id, str)
        and attempt_id
        and isinstance(parent_id, str)
        and parent_id
        and type(slot) is int
        and slot >= 0,
        "Invalid source draw identity",
    )
    for pin in (emission, protocol):
        _require(
            isinstance(pin, str) and len(pin) == 64 and all(c in "0123456789abcdef" for c in pin),
            "Missing source SHA-256",
        )
    _require(
        protocol == io._read(DEFAULT_POLICY)["reference_protocol"],
        "Post-relaxation requires the frozen CHGNet protocol",
    )
    return dict(
        format="pusher-flow-postrelax-request-v1",
        attempt_id=attempt_id,
        parent_id=parent_id,
        slot=slot,
        emission_sha256=emission,
        emitted_geometry_sha256=ident,
        emitted_geometry=geometry,
        masses_amu=masses.tolist(),
        source_site=sites.tolist(),
        source_image=images.tolist(),
        generation_matrix=matrix.tolist(),
        reference_engine=chgnet_engine(),
        reference_protocol=protocol,
        relaxation_policy=dict(RELAXATION_POLICY),
    )


def _endpoint_geometry(atoms, request, steps):
    if not steps:
        return request["emitted_geometry"]
    fractional = atoms.get_scaled_positions(wrap=False) % 1.0
    fractional[fractional >= 1.0] = 0.0
    return dict(request["emitted_geometry"], fractional_coordinates=fractional.tolist())


def _restore(atoms, optimizer, snapshot, request_sha):
    if not snapshot.is_file():
        return 0, None, None, None
    with np.load(snapshot, allow_pickle=False) as ar:
        _require(
            str(ar["request_sha256"].item()) == request_sha, "Optimizer snapshot belongs to another emission"
        )
        steps = int(ar["completed_steps"].item())
        _require(0 <= steps <= RELAXATION_POLICY["max_steps"], "Invalid saved BFGS step")
        pos = ar["positions"]
        _require(pos.shape == (len(atoms), 3) and np.isfinite(pos).all(), "Invalid saved BFGS coordinates")
        atoms.set_positions(pos)
        optimizer.nsteps = steps
        if steps:
            n = len(atoms) * 3
            hessian, old_pos, old_forces = (ar[k] for k in ("hessian", "pos0", "forces0"))
            _require(
                hessian.shape == (n, n)
                and old_pos.shape == old_forces.shape == (n,)
                and all(np.isfinite(v).all() for v in (hessian, old_pos, old_forces)),
                "Invalid saved BFGS state",
            )
            optimizer.last_restart = (hessian, old_pos, old_forces, RELAXATION_POLICY["max_step_angstrom"])
            optimizer.read()
        else:
            optimizer.initialize()
        initial = float(ar["initial_max_force"]) if "initial_max_force" in ar else None
        forces = ar["forces_ev_a"] if "forces_ev_a" in ar else None
        energy = float(ar["energy_ev"]) if forces is not None else None
        if forces is not None:
            _require(
                forces.shape == pos.shape and np.isfinite(forces).all() and np.isfinite(energy),
                "Invalid measured force checkpoint",
            )
        return steps, initial, forces, energy


def _save_state(snapshot, atoms, optimizer, request_sha, steps, initial, forces, energy):
    arrays = dict(
        request_sha256=np.asarray(request_sha),
        completed_steps=np.asarray(steps),
        positions=atoms.get_positions(),
    )
    if steps:
        arrays["hessian"], arrays["pos0"], arrays["forces0"], _ = optimizer.last_restart
    if initial is not None:
        arrays["initial_max_force"] = np.asarray(initial)
    if forces is not None:
        arrays.update(forces_ev_a=forces, energy_ev=np.asarray(energy))
    _atomic_npz(snapshot, arrays)


def _record_failure(root, exc, device, steps, cost, geometry_sha, kind):
    directory = root / "failures"
    directory.mkdir(exist_ok=True)
    index = 1 + len(list(directory.glob("*.json")))
    io._write_once(
        directory / f"{index:06d}.json",
        dict(
            device=str(device),
            completed_steps=steps,
            cost=dict(cost),
            geometry_sha256=geometry_sha,
            kind=kind,
            exception_type=type(exc).__name__,
            message=str(exc),
        ),
    )


def _run(root, request, checkpoint, device, progress):
    request_file = root / "request.json"
    io._write_once(request_file, request)
    request_sha = io._file_hash(request_file)
    snapshot, cost_file, result_file = root / "state.npz", root / "cost.json", root / "result.json"
    if result_file.exists():
        result = io._read(result_file)
        config = request["relaxation_policy"]
        atoms = backend.reference._atoms(request["emitted_geometry"], request["masses_amu"], None)
        with _RecoverableBFGS(
            atoms, alpha=config["alpha_ev_a2"], maxstep=config["max_step_angstrom"], logfile=None
        ) as opt:
            steps, initial, forces, energy = _restore(atoms, opt, snapshot, request_sha)
        geometry = _endpoint_geometry(atoms, request, steps)
        fmax = float(np.linalg.norm(forces, axis=1).max()) if forces is not None else None
        eligible = (
            result["status"] in ("converged", "step_limit") and fmax is not None and fmax <= FORCE_TOL_EV_A
        )
        _require(
            result["request_sha256"] == request_sha
            and io._file_hash(snapshot) == result["snapshot_sha256"]
            and io._read(cost_file) == result["cost"]
            and all(result.get(k) == v for k, v in request.items() if k not in ("format", "emitted_geometry"))
            and geometry_sha256(geometry) == result["geometry_sha256"] == geometry_sha256(result["geometry"])
            and result["relaxation_steps"] == steps
            and result["energy_ev"] == energy
            and result["max_force_ev_a"] == fmax
            and result["seed_max_force_ev_a"] == initial
            and result["forces_ev_a"] == (forces.tolist() if forces is not None else None)
            and result["eligible_for_phonons"] == eligible
            and (result["status"] != "converged" or fmax is not None and fmax <= config["fmax_ev_a"])
            and (result["status"] != "step_limit" or steps == config["max_steps"]),
            "Final relaxation result differs from its request, checkpoint, geometry or costs",
        )
        return result
    cost = io._cost(io._read(cost_file)) if cost_file.exists() else io._cost()
    if not cost_file.exists():
        io._save_progress(cost_file, cost)

    def charge(kind):
        cost[kind] += 1
        io._save_progress(cost_file, cost)
        _sync_directory(root)

    atoms = backend.reference._atoms(request["emitted_geometry"], request["masses_amu"], None)
    config = request["relaxation_policy"]
    with _RecoverableBFGS(
        atoms, alpha=config["alpha_ev_a2"], maxstep=config["max_step_angstrom"], logfile=None
    ) as opt:
        steps, initial, forces, energy = _restore(atoms, opt, snapshot, request_sha)
        if not snapshot.is_file():
            _save_state(snapshot, atoms, opt, request_sha, steps, initial, forces, energy)
        fallback = root / "cpu-fallback.json"
        active_device = "cpu" if fallback.exists() else str(device)
        if active_device == "auto":
            import torch

            active_device = "cuda" if torch.cuda.is_available() else "cpu"
        actual_devices = {active_device}
        calc, reason = None, None
        with tqdm(
            total=config["max_steps"],
            initial=steps,
            desc=f"Relax {request['attempt_id']}",
            unit="steps",
            disable=not progress,
            leave=False,
        ) as bar:
            while True:
                geometry = _endpoint_geometry(atoms, request, steps)
                try:
                    if forces is None:
                        if calc is None:
                            calc = backend.make_calculator(checkpoint, active_device)
                        measured_atoms = backend.reference._atoms(geometry, request["masses_amu"], None)
                        charge("force_calls")
                        calc.calculate(
                            measured_atoms, properties=["energy", "forces"], system_changes=all_changes
                        )
                        new_forces = np.asarray(calc.results["forces"], dtype=np.float64)
                        new_energy = float(calc.results["energy"])
                        if new_forces.shape != (len(atoms), 3) or not (
                            np.isfinite(new_forces).all() and np.isfinite(new_energy)
                        ):
                            raise FloatingPointError(
                                "Nonfinite CHGNet force or energy on the current BFGS geometry"
                            )
                        forces, energy = new_forces.copy(), new_energy
                        if initial is None:
                            initial = float(np.linalg.norm(forces, axis=1).max())
                        _save_state(snapshot, atoms, opt, request_sha, steps, initial, forces, energy)
                    if np.linalg.norm(forces, axis=1).max() <= config["fmax_ev_a"]:
                        status = "converged"
                        break
                    if steps == config["max_steps"]:
                        status = "step_limit"
                        break
                    atoms.calc = SinglePointCalculator(atoms, energy=energy, forces=forces)
                    charge("relax_steps")
                    opt.step()
                    if not np.isfinite(atoms.get_positions()).all():
                        raise FloatingPointError("Nonfinite BFGS coordinate update")
                    steps += 1
                    opt.nsteps = steps
                    forces, energy = None, None
                    _save_state(snapshot, atoms, opt, request_sha, steps, initial, forces, energy)
                    bar.update(1)
                except (Exception, KeyboardInterrupt) as exc:
                    kind = failure_kind(exc)
                    if isinstance(exc, (np.linalg.LinAlgError, FloatingPointError)):
                        kind = "numerical"
                    _record_failure(
                        root,
                        exc,
                        active_device,
                        steps,
                        cost,
                        geometry_sha256(geometry),
                        kind or "interruption",
                    )
                    if kind == "resource" and active_device.startswith("cuda") and not fallback.exists():
                        io._write_once(
                            fallback,
                            dict(
                                failed_device=active_device,
                                resume_device="cpu",
                                completed_steps=steps,
                                cost=dict(cost),
                                request_sha256=request_sha,
                            ),
                        )
                        active_device, calc = "cpu", None
                        actual_devices.add("cpu")
                        steps, initial, forces, energy = _restore(atoms, opt, snapshot, request_sha)
                        continue
                    if kind not in ("numerical", "resource"):
                        raise
                    status = "numerical_failure" if kind == "numerical" else "resource_unresolved"
                    reason = f"{type(exc).__name__}: {exc}"
                    steps, initial, forces, energy = _restore(atoms, opt, snapshot, request_sha)
                    break
    geometry = _endpoint_geometry(atoms, request, steps)
    fmax = float(np.linalg.norm(forces, axis=1).max()) if forces is not None else None
    identity = {k: v for k, v in request.items() if k not in ("emitted_geometry", "format")}
    if fallback.exists():
        actual_devices.add(io._read(fallback)["failed_device"])
    result = dict(
        identity,
        format="pusher-flow-postrelax-result-v1",
        request_sha256=request_sha,
        snapshot_sha256=io._file_hash(snapshot),
        status=status,
        reason=reason,
        relaxation_steps=steps,
        seed_max_force_ev_a=initial,
        max_force_ev_a=fmax,
        energy_ev=energy,
        forces_ev_a=forces.tolist() if forces is not None else None,
        geometry=geometry,
        geometry_sha256=geometry_sha256(geometry),
        devices=sorted(actual_devices),
        cost=cost,
        eligible_for_phonons=status in ("converged", "step_limit")
        and fmax is not None
        and fmax <= FORCE_TOL_EV_A,
    )
    io._write_once(result_file, result)
    return result


def relax_emission(
    work_dir,
    *,
    attempt_id,
    parent_id,
    slot,
    geometry,
    masses_amu,
    source_site,
    source_image,
    generation_matrix,
    emission_sha256,
    reference_protocol,
    checkpoint,
    device="cuda",
    progress=True,
):
    """Resume one exact draw. Share an outer chgnet_reference.calculator_session across the full run."""
    request = _make_request(
        attempt_id,
        parent_id,
        slot,
        geometry,
        masses_amu,
        source_site,
        source_image,
        generation_matrix,
        emission_sha256,
        reference_protocol,
    )
    root = Path(work_dir)
    root.mkdir(parents=True, exist_ok=True)
    with (root / ".relax.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        return _run(root, request, checkpoint, device, progress)


class _IsotopeGeometry:
    """Use the release matcher for chemistry and retain isotope sublattices when an element has multiple masses."""

    def __init__(self):
        from pymatgen.analysis.structure_matcher import SpeciesComparator, StructureMatcher

        self.chemistry = _Geometries()
        self.isotopes = StructureMatcher(
            ltol=MATCH_POLICY["ltol"],
            stol=MATCH_POLICY["stol"],
            angle_tol=MATCH_POLICY["angle_tol_degrees"],
            primitive_cell=True,
            scale=False,
            attempt_supercell=True,
            comparator=SpeciesComparator(),
        )

    def match(self, a, masses_a, b, masses_b):
        ka, kb = self.chemistry.add(a), self.chemistry.add(b)
        if not self.chemistry.same(ka, kb):
            return "distinct"
        decimals = MATCH_POLICY["isotope_mass_decimals"]
        labels_a = list(zip(a["species"], np.round(masses_a, decimals), strict=True))
        labels_b = list(zip(b["species"], np.round(masses_b, decimals), strict=True))
        if ka == kb and labels_a == labels_b:
            return "exact"
        tags = sorted(set(labels_a) | set(labels_b))
        if len(tags) > len({element for element, _ in tags}):
            from pymatgen.core import DummySpecies, Structure

            # These site-type tags are used only inside the isotope identity comparison.
            species = {label: DummySpecies(f"Xq{i}") for i, label in enumerate(tags)}

            def tagged(geometry, labels):
                return Structure(
                    np.asarray(geometry["lattice_columns_angstrom"]).T,
                    [species[x] for x in labels],
                    geometry["fractional_coordinates"],
                )

            sa, sb = tagged(a, labels_a), tagged(b, labels_b)
            if not (self.isotopes.fit(sa, sb) or self.isotopes.fit(sb, sa)):
                return "distinct"
        return "symmetry_equivalent"


def _parent_match(matcher, row, parent):
    if parent is None:
        return None
    if "geometry" in parent:
        geometry, masses = parent["geometry"], parent["masses_amu"]
    elif parent["species"] == row["geometry"]["species"]:
        geometry, masses = parent, row["masses_amu"]
    else:
        # A parent cell with a different mapping must supply its own isotope masses.
        return None
    return matcher.match(row["geometry"], row["masses_amu"], geometry, masses)


def group_endpoints(results, *, parent_geometries=None, progress=True):
    """Group independently stationary endpoints within each parent before representative phonon measurements."""
    parent_geometries = parent_geometries or {}
    eligible, excluded, ids = defaultdict(list), [], set()
    for row in results:
        aid = row["attempt_id"]
        _require(aid not in ids, "Duplicate source attempt in relaxed groups")
        ids.add(aid)
        active = (
            row["status"] in ("converged", "step_limit")
            and row.get("max_force_ev_a") is not None
            and row["max_force_ev_a"] <= FORCE_TOL_EV_A
        )
        if not active:
            excluded.append(
                {
                    k: row.get(k)
                    for k in (
                        "attempt_id",
                        "parent_id",
                        "slot",
                        "status",
                        "max_force_ev_a",
                        "geometry_sha256",
                    )
                }
            )
            continue
        geo = row["geometry"]
        forces = np.asarray(row["forces_ev_a"], dtype=np.float64)
        _require(
            geometry_sha256(geo) == row["geometry_sha256"]
            and forces.shape == (len(geo["species"]), 3)
            and np.isfinite(forces).all()
            and np.isclose(
                np.linalg.norm(forces, axis=1).max(), row["max_force_ev_a"], rtol=1.0e-12, atol=1.0e-14
            ),
            "Stationary endpoint is inconsistent with its exact geometry or measured forces",
        )
        eligible[row["parent_id"]].append(row)
    matcher = _IsotopeGeometry()
    groups = []
    for pid, rows in tqdm(
        sorted(eligible.items()),
        desc="Group stationary endpoints",
        unit="parents",
        disable=not progress,
        leave=False,
    ):
        refs = []
        for row in sorted(rows, key=lambda r: (r["max_force_ev_a"], r["slot"], r["attempt_id"])):
            membership = "exact"
            for representative, group in refs:
                membership = matcher.match(
                    row["geometry"],
                    row["masses_amu"],
                    representative["geometry"],
                    representative["masses_amu"],
                )
                if membership != "distinct":
                    break
            else:
                membership = "exact"
                group = dict(
                    group_id=io._fingerprint([pid, row["attempt_id"], row["geometry_sha256"]])[:24],
                    parent_id=pid,
                    representative_id=row["attempt_id"],
                    representative_geometry_sha256=row["geometry_sha256"],
                    representative_max_force_ev_a=row["max_force_ev_a"],
                    member_ids=[],
                    members=[],
                )
                refs.append((row, group))
                groups.append(group)
            aid = row["attempt_id"]
            parent_match = _parent_match(matcher, row, parent_geometries.get(aid))
            group["member_ids"].append(aid)
            group["members"].append(
                dict(
                    attempt_id=aid,
                    slot=row["slot"],
                    geometry_sha256=row["geometry_sha256"],
                    max_force_ev_a=row["max_force_ev_a"],
                    optimizer_status=row["status"],
                    representative_match=membership,
                    parent_match=parent_match,
                )
            )
    return dict(
        format="pusher-flow-postrelax-groups-v1",
        group_policy=dict(MATCH_POLICY),
        groups=groups,
        excluded=sorted(excluded, key=lambda r: (r["parent_id"], r["slot"], r["attempt_id"])),
        eligible_draws=sum(map(len, eligible.values())),
        representative_count=len(groups),
    )
