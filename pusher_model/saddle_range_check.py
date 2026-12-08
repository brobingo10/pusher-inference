"""Compare signed CHGNet IFCs measured at two real-space ranges for one exact endpoint."""
import argparse
from contextlib import nullcontext
from dataclasses import dataclass
import fcntl
import hashlib
from importlib import metadata, resources
import json
import os
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
from ase.data import chemical_symbols

from pusher_model.daughter_physics import chgnet_engine, geometry_sha256, read_reference, reference_engine_from_protocol
if __package__:
    from . import saddle_dense_mesh as dense
else:
    import saddle_dense_mesh as dense


HERE = Path(__file__).resolve().parent
PACKAGED_POLICY = resources.files(__package__) / "range_policy.json" if __package__ else HERE / "range_policy.json"
DEFAULT_POLICY = PACKAGED_POLICY if PACKAGED_POLICY.is_file() else HERE / "chgnet_saddle_collection/full_pool/real_space/policy.json"
MODULE_BYTES = __loader__.get_data(__file__) if hasattr(__loader__, "get_data") else Path(__file__).read_bytes()
IMPLEMENTATION_SHA256 = hashlib.sha256(MODULE_BYTES).hexdigest()
MESH_ONLY_SETTINGS = {"force_supercell_matrix", "independent_supercell_matrix", "independent_if_borderline",
                      "coarse_mesh", "fine_mesh", "max_extra_refinements"}


@dataclass
class Cell:
    directory: Path
    settings: dict
    geometry: dict
    baseline: dict
    evidence: dict
    label: object = None


def _artifact(directory, spec):
    path = dense._relative(directory, spec["path"])
    dense._require(dense._sha(path) == spec["sha256"], f"Range evidence digest mismatch for {path}")
    return path


def _baseline(directory, spec):
    with np.load(_artifact(directory, spec), allow_pickle=False) as archive:
        arrays = {k:archive[k] for k in ("atomic_numbers", "fractional_coordinates", "lattice_columns_angstrom",
                                         "masses_amu", "energy_ev", "forces_ev_a", "stress_tensile_ev_a3")}
    geom = dict(species=[chemical_symbols[int(z)] for z in arrays["atomic_numbers"]],
                fractional_coordinates=arrays["fractional_coordinates"].tolist(),
                lattice_columns_angstrom=arrays["lattice_columns_angstrom"].tolist())
    n = len(geom["species"])
    dense._require(all(np.isfinite(a).all() for a in arrays.values()) and arrays["forces_ev_a"].shape == (n, 3)
                   and arrays["masses_amu"].shape == (n,) and np.all(arrays["masses_amu"] > 0)
                   and arrays["stress_tensile_ev_a3"].shape == (3, 3) and arrays["energy_ev"].shape == (),
                   "Invalid force baseline")
    return geom, arrays


def _load_cells(path, expected_sha, expected_stage, geometry, source_hash=None, role="target", conflict_only=False):
    path = Path(path).resolve()
    content = path.read_bytes()
    sha = hashlib.sha256(content).hexdigest()
    dense._require(expected_sha is None or sha == expected_sha, "Unexpected force-cell receipt digest")
    receipt = json.loads(content)
    directory = path.parent
    protocol = receipt["reference_protocol"]
    settings_path = _artifact(directory, receipt["settings"])
    settings = dense.native._read_settings(settings_path)
    engine = reference_engine_from_protocol(settings)
    dense._require(receipt["settings"]["sha256"] == protocol and engine == chgnet_engine() and settings["nac"] == "none"
                   and (expected_stage is None or receipt["stage"] == expected_stage), "Different geometry stage, engine or settings")
    raw_only = receipt["format"] == "pusher-range-raw-v1"
    if raw_only:
        dense._require(source_hash is not None and receipt["source_receipt_sha256"] == source_hash
                       and receipt["reference_engine"] == engine, "Range-only measurement belongs to a different source")
        baseline = receipt["baseline"]
    else:
        dense._require(receipt["format"] == "pusher-daughter-reference-v1" and all(receipt.get(k) == v for k,v in engine.items())
                       and receipt["runtime"]["chgnet"] == engine["chgnet_version"], "Unsupported physical receipt")
        baselines = [s for s in receipt["raw_outputs"] if s["path"] == "baseline.npz"]
        dense._require(len(baselines) == 1, "Native receipt must bind one force baseline")
        baseline = baselines[0]
    geom, arrays = _baseline(directory, baseline)
    ident = geometry_sha256(geom)
    dense._require(ident == receipt["geometry_sha256"] and (geometry is None or ident == geometry_sha256(geometry)),
                   "Range measurements require identical species, lattice, site order, origin and exact coordinates")
    raw_label = None
    if source_hash is None:
        raw_label = read_reference(path, geom, protocol, expected_sha256=sha, expected_stage=expected_stage)
        correct_role = (raw_label.stationary and raw_label.min_frequency_thz < -0.10 and raw_label.stage == "reference"
                        if role == "parent" else raw_label.stable or conflict_only)
        dense._require(correct_role and raw_label.target_pressure_gpa is None and np.array_equal(arrays["masses_amu"], raw_label.masses_amu),
                       f"Range qualification requires a verified fixed-cell source {role}")
    primary, independent, coarse, fine = dense.native._layout(geom, settings)
    if raw_only:
        unit_cells = [("explicit", receipt["raw"], receipt.get("measurements"))]
    else:
        raw_archives = {x["path"]:x for x in receipt["raw_outputs"] if x["path"].endswith("/raw.npz")}
        unit_cells = [("primary", raw_archives["primary/raw.npz"], receipt["measurements"])]
        if "independent_supercell" in receipt:
            unit_cells.append(("independent", raw_archives["independent/raw.npz"], receipt["independent_supercell"]))
        dense._require(len(raw_archives) == len(unit_cells), "Found an unpaired native force-cell archive")
    cells = []
    for name, raw, measurement in unit_cells:
        with np.load(_artifact(directory, raw), allow_pickle=False) as ar:
            matrix = ar["ifc_supercell_matrix"]
        native_matrix = independent if name == "independent" else primary
        dense._require(np.array_equal(matrix, native_matrix) or raw_only and np.array_equal(matrix, independent),
                       "Force cell is not declared by its SHA-bound settings")
        grids = []
        if measurement is not None:
            with np.load(_artifact(directory, measurement), allow_pickle=False) as ar:
                nmesh = sum(k.startswith("mesh_") and k.endswith("_grid") for k in ar.files)
                dense._require(nmesh > 0 and str(ar["geometry_sha256"].item()) == ident
                               and str(ar["reference_protocol"].item()) == protocol and np.array_equal(ar["masses_amu"], arrays["masses_amu"])
                               and np.array_equal(ar["forces_ev_a"], arrays["forces_ev_a"])
                               and np.array_equal(ar["ifc_supercell_matrix"], matrix), "Mismatched native measurement archive")
                grids = [ar[f"mesh_{i}_grid"].tolist() for i in range(nmesh)]
        evidence = dict(name=name, receipt_sha256=sha, receipt_format=receipt["format"], geometry_sha256=ident,
                        reference_protocol=protocol, reference_engine=engine, stage=receipt["stage"], settings=receipt["settings"],
                        baseline=baseline, raw=raw, measurements=measurement, native_grids=grids,
                        ifc_supercell_matrix=matrix.tolist(), coarse_grid=coarse.tolist(), fine_grid=fine.tolist(),
                        max_force_ev_a=float(np.linalg.norm(arrays["forces_ev_a"], axis=1).max()))
        if raw_only and "range_policy_sha256" in receipt:
            evidence["range_policy_sha256"] = receipt["range_policy_sha256"]
        cells.append(Cell(directory, settings, geom, arrays, evidence, raw_label))
    return cells


def _shared_baseline(source, larger):
    a, b = source.baseline, larger.baseline
    keys = set(source.settings) | set(larger.settings)
    dense._require(all(source.settings.get(k) == larger.settings.get(k) for k in keys - MESH_ONLY_SETTINGS),
                   "Force-cell settings differ beyond real-space and mesh controls")
    dense._require(all(np.array_equal(a[k], b[k]) for k in ("atomic_numbers", "masses_amu", "fractional_coordinates",
                                                            "lattice_columns_angstrom")), "Source and larger cell geometry or masses changed")
    return dict(identical_baseline_bytes=source.evidence["baseline"]["sha256"] == larger.evidence["baseline"]["sha256"],
                site_force_difference_max_ev_a=float(np.linalg.norm(a["forces_ev_a"]-b["forces_ev_a"], axis=1).max()),
                energy_difference_abs_ev_per_atom=float(abs(a["energy_ev"]-b["energy_ev"]) / len(a["masses_amu"])),
                stress_difference_max_ev_a3=float(np.abs(a["stress_tensile_ev_a3"]-b["stress_tensile_ev_a3"]).max()))


def _evaluate(cell, grid, floor, progress):
    info = cell.evidence
    ph = dense.native._phonon(cell.geometry, cell.baseline["masses_amu"], info["ifc_supercell_matrix"], cell.settings)
    with np.load(_artifact(cell.directory, info["raw"]), allow_pickle=False) as raw:
        images, blocks = dense._periodic_blocks(ph, raw, cell.settings)
    factor = float(cell.settings["unit_frequency_factor_thz"])
    gamma, rigid = dense._gamma(images, blocks, ph.primitive.masses, factor)
    replay = []
    if info["measurements"] is not None:
        with np.load(_artifact(cell.directory, info["measurements"]), allow_pickle=False) as ar:
            replay = dense._replay_native(ph, ar, images, blocks, factor, gamma, rigid, np.array(info["coarse_grid"]),
                                          np.array(info["fine_grid"]), cell.settings["max_extra_refinements"], progress)
    half = dense._dense_grid(images, blocks, grid//2, rigid, factor, floor, progress)
    result = dense._dense_grid(images, blocks, grid, rigid, factor, floor, progress)
    return dict(info, **result, half_mesh=half, archived_mesh_replay=replay, gamma_frequencies_thz=gamma.tolist())


def _policy_bytes(path):
    return path.read_bytes() if hasattr(path, "read_bytes") else Path(path).read_bytes()


def _original_dense(source, source_path, evidence, expected_evidence_sha, policy_path):
    from pusher_model.endpoint_qualification import qualified_label

    if evidence is None:
        proof = dense.check_endpoint(source_path, source.geometry, expected_stage=source.evidence["stage"],
                                     expected_sha256=source.evidence["receipt_sha256"], policy_path=policy_path, progress=False)
        file_hash = None
    else:
        data = Path(evidence).read_bytes()
        file_hash = hashlib.sha256(data).hexdigest()
        dense._require(expected_evidence_sha is None or file_hash == expected_evidence_sha, "Original dense proof hash changed")
        proof = json.loads(data)
    policy_bytes = _policy_bytes(policy_path)
    dense._require((expected_evidence_sha is None or file_hash == expected_evidence_sha)
                   and proof["policy_sha256"] == hashlib.sha256(policy_bytes).hexdigest()
                   and proof["audit_sha256"] == dense._value_sha({k:v for k,v in proof.items() if k != "audit_sha256"})
                   and proof["cache_key"] == dense._value_sha(proof["identity"]), "Original dense proof contents changed")
    qualified = qualified_label(source.label, proof, json.loads(policy_bytes))
    return dict(status=proof["status"], reason=proof["reason"], qualified=bool(qualified is not None and qualified.stable),
                minimum_frequency_thz=proof["minimum_frequency_thz"], audit_sha256=proof["audit_sha256"],
                policy_sha256=proof["policy_sha256"], evidence_sha256=file_hash)


def decide(cells, role, policy, original_dense_qualified=True, conflict_only=False):
    """Return the physical decision and its reason in the registered order."""
    dense._require(role in ("parent", "target") and (not conflict_only or role == "target"), "Invalid role for range evaluation")
    ineligible = role == "target" and (conflict_only or not original_dense_qualified)
    exclusion = "conflict_only_observation" if conflict_only else "original_target_not_dense_qualified"
    if len(cells) < 2:
        return ("ineligible", exclusion) if ineligible else ("pending", "missing_larger_force_cell")
    dense._require(len(cells) == 2, "The range study compares exactly two distinct force cells")
    if any(c["max_force_ev_a"] > policy["force_tolerance_ev_a"] for c in cells):
        return ("ineligible" if ineligible else "nonstationary"), "force_above_tolerance"
    floor, tol = policy["frequency_floor_thz"], policy["convergence_tolerance_thz"]
    f3, f4 = (c["minimum_frequency_thz"] for c in cells)
    if (f3 < floor) != (f4 < floor):
        return "real_space_conflict", "real_space_conflict"
    if ineligible:
        return "ineligible", exclusion
    if role == "parent":
        return ("qualified", "stationary_saddle") if f3 < floor else ("no_parent_instability", "no_parent_instability")
    if f3 < floor:
        return "real_space_instability", "real_space_instability"
    for c in cells:
        fine, half = c["minimum_frequency_thz"], c["half_mesh"]["minimum_frequency_thz"]
        if (fine < floor) != (half < floor) or (min(fine, half) < 0 and not half-tol <= fine <= half+tol):
            return "inconclusive", "half_full_mesh_convergence"
    if max(f3, f4) > min(f3, f4) + tol:
        return "inconclusive", "force_cell_minimum_convergence"
    return "qualified", "harmonically_stable_target"


def check_range(source_receipt, larger_receipt=None, geometry=None, *, role="target", expected_sha256=None,
                expected_larger_sha256=None, expected_stage=None, dense_evidence=None, expected_dense_sha256=None,
                policy_path=DEFAULT_POLICY, expected_policy_sha256=None, dense_policy_path=dense.DEFAULT_POLICY,
                conflict_only=False, cache_dir=None, progress=True):
    """Verify an exact target or parent with existing 3³ and 4³ force sets. A missing 4³ result is pending.

    A larger receipt can be a native measurement, an explicit pusher-range-raw-v1 case, or the original
    receipt's embedded independent force cell. The optional dense_evidence is a precomputed target proof.
    A conflict-only target supplies sibling evidence. Its stationary floor crossing can veto a group.
    Such an observation can never qualify the target.
    """
    dense._require(role in ("parent", "target") and (not conflict_only or role == "target"), "Invalid role for range evaluation")
    dense._require(expected_dense_sha256 is None or dense_evidence is not None, "Missing pinned dense proof")
    source_path = Path(source_receipt).resolve()
    policy_bytes = _policy_bytes(policy_path)
    policy, policy_sha = json.loads(policy_bytes), hashlib.sha256(policy_bytes).hexdigest()
    dense._require((expected_policy_sha256 is None or expected_policy_sha256 == policy_sha)
                   and policy["format"] == "pusher-chgnet-range-qualification-v1"
                   and policy["mesh_center"] == "Gamma" and policy["offset"] == [0, 0, 0]
                   and policy["dense_policy_sha256"] == hashlib.sha256(_policy_bytes(dense_policy_path)).hexdigest(),
                   "Different range or dense qualification policy")
    source_cells = _load_cells(source_path, expected_sha256, expected_stage, geometry, role=role, conflict_only=conflict_only)
    source = source_cells[0]
    src = source.evidence
    dense._require(src["reference_protocol"] == policy["reference_protocol"] and src["reference_engine"]["checkpoint_sha256"] == policy["checkpoint_sha256"]
                   and src["ifc_supercell_matrix"] == np.diag(policy["primary_force_cell"]).tolist()
                   and source.settings["displacement_angstrom"] == policy["displacement_angstrom"],
                   "Source is not the registered primary force cell")
    prior = None
    if role == "target" and (not conflict_only or dense_evidence is not None):
        prior = _original_dense(source, source_path, dense_evidence, expected_dense_sha256, dense_policy_path)
    larger_shape = np.diag(policy["larger_force_cell"]).tolist()
    if larger_receipt is None:
        candidates = [c for c in source_cells[1:] if c.evidence["ifc_supercell_matrix"] == larger_shape]
    else:
        supplied = _load_cells(larger_receipt, expected_larger_sha256, src["stage"], source.geometry, src["receipt_sha256"], role=role)
        candidates = [c for c in supplied if c.evidence["ifc_supercell_matrix"] == larger_shape]
        dense._require(len(candidates) == 1, "Supplied larger receipt must identify one registered 4³ force cell")
    larger = candidates[0] if candidates else None
    baseline_comparison = None
    chosen = [source]
    if larger:
        ext = larger.evidence
        dense._require(ext["reference_protocol"] in (policy["reference_protocol"], policy["native_larger_settings_sha256"])
                       and ext.get("range_policy_sha256", policy_sha) == policy_sha
                       and (expected_larger_sha256 is None or expected_larger_sha256 == ext["receipt_sha256"]),
                       "Larger force range must use the frozen source or registered native larger settings")
        baseline_comparison = _shared_baseline(source, larger)
        chosen.append(larger)
    else:
        dense._require(expected_larger_sha256 is None, "The pinned larger-cell measurement is missing")
    original_grids = [c.evidence["native_grids"][-1] for c in chosen if c.evidence["native_grids"]]
    # Base receipts include their original meshes. A fresh raw-only 4³ measurement can have none.
    dense._require(original_grids, "No original finest grid for the measured pair")
    grid = np.maximum(policy["mesh_minimum_per_axis"], policy["mesh_finest_multiplier"] * np.max(original_grids, axis=0)).astype(int)
    dense._require(np.all(grid > 0) and np.all(grid % 2 == 0), "Shared grid must have an integral half-grid")
    identity = dict(role=role, conflict_only=conflict_only, stage=src["stage"], reference_sha256=src["receipt_sha256"], geometry_sha256=src["geometry_sha256"],
                    policy_sha256=policy_sha, implementation_sha256=IMPLEMENTATION_SHA256,
                    dense_checker_sha256=dense.IMPLEMENTATION_SHA256, original_dense=prior,
                    grid=grid.tolist(), force_cells=[c.evidence for c in chosen],
                    versions={n:metadata.version(n) for n in ("numpy", "phonopy", "spglib")})
    key = dense._value_sha(identity)
    cache_path = None
    if cache_dir is not None:
        directory = Path(cache_dir).resolve()
        dense._require(all(not directory.is_relative_to(c.directory) for c in chosen), "Keep the range cache separate from the raw force inputs")
        directory.mkdir(parents=True, exist_ok=True)
        cache_path = directory / (key + ".json")
    lockfile = cache_path.with_suffix(".lock").open("a") if cache_path else nullcontext(None)
    with lockfile as lock:
        if lock is not None:
            fcntl.flock(lock, fcntl.LOCK_EX)
        if cache_path is not None and cache_path.exists():
            result = dense._load(cache_path)
            dense._require(result.get("identity") == identity and result.get("cache_key") == key
                           and result.get("audit_sha256") == dense._value_sha({k:v for k,v in result.items() if k != "audit_sha256"}),
                           "Cached range receipt changed")
            return result
        results = [_evaluate(c, grid, policy["frequency_floor_thz"], progress) for c in chosen] if larger else []
        status, reason = decide(results, role, policy, prior is not None and prior["qualified"], conflict_only)
        result = dict(format="pusher-real-space-qualification-v1", role=role, stage=src["stage"], status=status, reason=reason,
                      decision=status, classification=reason if status == "qualified" else status, qualified=status == "qualified",
                      conflict_only=conflict_only, original_stable=source.label.stable, original_stationary=source.label.stationary,
                      original_min_frequency_thz=source.label.min_frequency_thz, original_max_force_ev_a=source.label.max_force_ev_a,
                      reference_sha256=src["receipt_sha256"], source_receipt_sha256=src["receipt_sha256"],
                      larger_receipt_sha256=larger.evidence["receipt_sha256"] if larger else None,
                      geometry_sha256=src["geometry_sha256"], reference_engine=src["reference_engine"],
                      reference_protocol=src["reference_protocol"], policy_sha256=policy_sha,
                      original_dense=prior, baseline_comparison=baseline_comparison, grid=grid.tolist(),
                      cells=results, minimum_frequency_thz=min((c["minimum_frequency_thz"] for c in results), default=None),
                      identity=identity, cache_key=key)
        result["audit_sha256"] = dense._value_sha(result)
        if cache_path is not None:
            with NamedTemporaryFile(dir=cache_path.parent, mode="w", delete=False) as out:
                try:
                    json.dump(result, out, indent=2, sort_keys=True, allow_nan=False)
                    out.write("\n")
                    out.close()
                    os.replace(out.name, cache_path)
                finally:
                    Path(out.name).unlink(missing_ok=True)
        return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("larger", type=Path, nargs="?")
    parser.add_argument("--role", choices=("parent", "target"), default="target")
    parser.add_argument("--geometry", type=Path)
    parser.add_argument("--dense-evidence", type=Path)
    parser.add_argument("--expected-sha256")
    parser.add_argument("--expected-larger-sha256")
    parser.add_argument("--expected-dense-sha256")
    parser.add_argument("--expected-stage")
    parser.add_argument("--conflict-only", action="store_true")
    parser.add_argument("--policy", type=Path, default=DEFAULT_POLICY)
    parser.add_argument("--expected-policy-sha256")
    parser.add_argument("--cache-dir", type=Path)
    args = parser.parse_args()
    geom = dense._load(args.geometry) if args.geometry else None
    if geom is not None:
        geom = geom.get("geometry", geom)
    output = check_range(args.source, args.larger, geom, role=args.role, expected_sha256=args.expected_sha256,
                         expected_larger_sha256=args.expected_larger_sha256, expected_stage=args.expected_stage,
                         dense_evidence=args.dense_evidence, expected_dense_sha256=args.expected_dense_sha256,
                         policy_path=args.policy, expected_policy_sha256=args.expected_policy_sha256,
                         conflict_only=args.conflict_only, cache_dir=args.cache_dir)
    print(json.dumps(output, sort_keys=True, indent=2, allow_nan=False))
