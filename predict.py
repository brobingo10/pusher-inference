"""Generate and verify fixed-cell flow daughters of an external CIF or POSCAR."""
import argparse
import json
import os
from pathlib import Path
from types import SimpleNamespace

PROJECT = Path(__file__).resolve().parent
# The flow uses deterministic CUDA kernels. Set this before PyTorch initializes cuBLAS.
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import numpy as np
import torch
from ase.io import read
from tqdm import tqdm

from pusher_model import validation
from pusher_model.mapping import _mapped_parent
from pusher_model import chgnet_reference as engine, saddle_experiment as files
from pusher_model.cli import positive_int, runtime
from pusher_model.daughter_physics import FORCE_TOL_EV_A, FREQ_FLOOR_THZ, geometry_sha256, read_reference
from pusher_model.flow_matching import generate_flow
from pusher_model.flow_preference_physics import _forces
from pusher_model.flow_relaxed_phonons import qualify_relaxed_endpoint
from pusher_model.range_measurement import evaluate_range_source
from pusher_model.flow_relaxed_geometry import relax_emission
from pusher_model.saddle_modes import generation_matrix, prepare_mode_cell, read_mode_catalog
from pusher_model.inference import flow_numerics, load_flow, WEIGHTS_SHA256


def read_evidence(root, entry):
    path = root / entry["path"]
    if files._file_hash(path) != entry["sha256"]:
        raise ValueError(f"Saved prediction evidence changed at {path}")
    return files._read(path)


def read_crystal(path):
    fmt = "cif" if ".cif" in [s.lower() for s in path.suffixes] else "vasp"
    frames = read(path, index=":", format=fmt)
    if len(frames) != 1:
        raise ValueError("Supply one periodic structure per input file")
    atoms = frames[0]
    for occupants in atoms.info.get("occupancy", {}).values():
        filled = [v for v in occupants.values() if v > 0]
        if len(filled) != 1 or not np.isclose(filled[0], 1, atol=1e-8, rtol=0):
            raise ValueError("The flow requires an ordered crystal with one fully occupied element per site")
    if not atoms.pbc.all() or atoms.cell.rank != 3:
        raise ValueError("The input needs three periodic lattice vectors")
    if atoms.constraints:
        raise ValueError("This flow moves every site. Supply an unconstrained POSCAR to use that protocol")
    lattice = atoms.cell.array.copy()
    frac = np.remainder(atoms.get_scaled_positions(wrap=False), 1.)
    frac[frac >= 1.] = 0.
    if np.linalg.det(lattice) < 0:
        lattice = lattice[[1, 0, 2]]
        frac = frac[:, [1, 0, 2]]
    geometry = dict(species=atoms.get_chemical_symbols(), lattice_columns_angstrom=lattice.T.tolist(),
                    fractional_coordinates=frac.tolist())
    return geometry, atoms.get_masses()


def screen_parent(work, geometry, masses, settings, weights, device):
    parent_dir = work / "parent"
    parent_dir.mkdir(exist_ok=True)
    baseline = parent_dir / "baseline.npz"
    calc = engine.make_calculator(weights, device)
    engine.reference._baseline(geometry, masses, calc, baseline, engine.reference._Meter(parent_dir, None))
    fmax = float(np.linalg.norm(_forces(baseline, geometry, masses), axis=1).max())
    summary = dict(max_force_ev_a=fmax, geometry_sha256=geometry_sha256(geometry))
    if fmax > FORCE_TOL_EV_A:
        return dict(summary, status="nonstationary_parent"), None
    result = engine.measure_reference(geometry, settings, parent_dir, checkpoint=weights, device=device,
                                      stage="reference", parent=True, masses_amu=masses)
    if result["status"] != "ok":
        raise RuntimeError(f"Parent phonon measurement did not finish successfully: {result.get('reason')}")
    protocol = files._file_hash(settings)
    label = read_reference(parent_dir / "receipt.json", geometry, protocol, expected_stage="reference",
                           expected_sha256=result["receipt_sha256"])
    summary.update(min_frequency_thz=label.min_frequency_thz, reference_sha256=label.receipt_sha256)
    if not label.stationary or label.min_frequency_thz >= FREQ_FLOOR_THZ:
        status = "no_resolved_parent_instability" if label.stationary else "nonstationary_parent"
        return dict(summary, status=status), None

    pid = "external-" + summary["geometry_sha256"][:16]
    receipt = files._read(parent_dir / "receipt.json")
    for key, name in (("parent_conditioning", "parent.json"), ("parent_spectrum", "spectrum.npz")):
        if receipt[key]["sha256"] != files._file_hash(parent_dir / name):
            raise ValueError(f"Parent phonon receipt disagrees with {name}")
    raw = files._read(parent_dir / "parent.json")
    if geometry_sha256(raw["geometry"]) != label.geometry_sha256:
        raise ValueError("Parent conditioning and phonons belong to different structures")
    catalog = read_mode_catalog(parent_dir / "spectrum.npz", geometry, expected_sha256=result["spectrum_sha256"])
    if not catalog.modes:
        raise ValueError("The parent has negative curvature but its unstable eigenspaces are missing")
    parent = SimpleNamespace(parent_id=pid, raw=raw, catalog=catalog, reference=label)
    return dict(summary, status="stationary_saddle", parent_id=pid), parent


def relax_input(work, geometry, masses, input_sha, protocol, weights, device):
    count = len(masses)
    path = work / "input-relaxation"
    result = relax_emission(
        path, attempt_id="input-parent", parent_id="input-parent", slot=0,
        geometry=geometry, masses_amu=masses, source_site=np.arange(count),
        source_image=np.zeros((count, 3), dtype=int), generation_matrix=np.eye(3, dtype=int),
        emission_sha256=input_sha, reference_protocol=protocol, checkpoint=weights, device=device,
    )
    summary = dict(status=result["status"], steps=result["relaxation_steps"],
                   input_max_force_ev_a=result["seed_max_force_ev_a"],
                   final_max_force_ev_a=result["max_force_ev_a"],
                   geometry_sha256=result["geometry_sha256"])
    if result["status"] == "converged":
        validation._save_cif(path / "parent.cif", result["geometry"])
    return summary, result["geometry"]


def select_modes(catalog, cap):
    """Take up to three lowest-frequency eigenspaces that fit one commensurate cell."""
    chosen = []
    for i in range(len(catalog.modes)):
        try:
            generation_matrix(catalog, [*chosen, i], max_sites=cap)
        except ValueError as exc:
            if "site budget" not in str(exc).lower():
                raise
            continue
        chosen.append(i)
        if len(chosen) == 3:
            break
    return chosen


def emit(args, model, parent, cell, protocol, device):
    rows = []
    paths = [args.out / "emitted" / f"draw-{i+1:03d}.json" for i in range(args.samples)]
    with torch.inference_mode(), flow_numerics(device), tqdm(total=len(paths), initial=sum(p.is_file() for p in paths),
                                                            desc="Generate daughters", unit="draw") as bar:
        for i, path in enumerate(paths):
            if not path.exists():
                seed = int(files._fingerprint([args.seed, parent.parent_id, "sample", i])[:15], 16)
                try:
                    sample = generate_flow(model, cell, np.random.default_rng(seed))
                    sample.update(status="ok", seed=seed, geometry_sha256=geometry_sha256(sample["geometry"]),
                                  source_site=cell.selection["source_site"], source_image=cell.selection["source_image"],
                                  generation_matrix=cell.selection["generation_matrix"], masses_amu=np.square(cell.root_masses).tolist())
                except FloatingPointError as exc:
                    sample = dict(status="emission_failed", seed=seed, reason=str(exc))
                files._write_once(path, sample)
                bar.update()
            emission = files._read(path)
            row = dict(attempt_id=path.stem, parent_id=parent.parent_id, slot=i, emission=emission, emission_sha256=files._file_hash(path))
            if emission["status"] == "ok":
                if geometry_sha256(emission["geometry"]) != emission["geometry_sha256"]:
                    raise ValueError(f"Saved emission geometry changed in {path}")
                validation._save_cif(path.with_suffix(".cif"), emission["geometry"])
                row["mapped_parent"] = _mapped_parent(parent.raw, emission)
            rows.append(row)
    return dict(rows=rows, reference_protocol=protocol)


def verify(args, data, parent, settings, weights, device):
    options = SimpleNamespace(work=args.out, engine_checkpoint=weights, device=device, max_new_relaxations=None)
    validation.relax(data, options)
    groups = validation.group(data, args.out)
    decisions = []
    parent_proof = None
    paths = [args.out / "decisions" / (g["group_id"] + ".json") for g in groups["groups"]]
    with tqdm(total=len(paths), initial=sum(p.is_file() for p in paths), desc="Verify distinct daughters", unit="structure") as bar:
        for group, path in zip(groups["groups"], paths, strict=True):
            if not path.is_file():
                relaxed = files._read(args.out / "relaxations" / group["representative_id"] / "result.json")
                result = qualify_relaxed_endpoint(relaxed["geometry"], relaxed["masses_amu"], work=args.out / "phonons" / group["group_id"],
                                                  settings_path=settings, engine_checkpoint=weights, device=device)
                stable = False
                status = result["status"]
                if result["endpoint_qualified"]:
                    if parent_proof is None:
                        parent_proof = evaluate_range_source(args.out / "parent/receipt.json", parent.raw["geometry"], parent.reference,
                                                             args.out / "parent-range", role="parent", checkpoint=weights, device=device)
                    if parent_proof is None:
                        raise RuntimeError("The original parent's larger-cell check is still pending")
                    stable = parent_proof["qualified"]
                    status = "qualified" if stable else "parent_" + parent_proof["status"]
                decision = dict(status=status, stable=stable, member_draws=group["member_ids"], cif=group["cif"],
                                max_force_ev_a=result["max_force_ev_a"], primary_min_frequency_thz=result["primary_min_frequency_thz"],
                                larger_min_frequency_thz=result["larger_min_frequency_thz"], endpoint_evidence=result["endpoint_evidence"])
                if result["endpoint_qualified"]:
                    decision["parent_qualification"] = dict(path="parent-range/qualification.json", sha256=parent_proof["evidence_sha256"])
                files._write_once(path, decision)
                bar.update()
            decision = files._read(path)
            endpoint = read_evidence(args.out / "phonons" / group["group_id"], decision["endpoint_evidence"])
            if endpoint["geometry_sha256"] != group["representative_geometry_sha256"] or decision["cif"] != group["cif"]:
                raise ValueError(f"Decision {path} differs from its relaxed representative")
            confirmed = False
            if endpoint["endpoint_qualified"]:
                proof = read_evidence(args.out, decision["parent_qualification"])
                if proof["source_sha256"] != parent.reference.receipt_sha256:
                    raise ValueError("The larger-cell check belongs to a different parent")
                confirmed = proof["status"] == "qualified"
            if decision["stable"] != confirmed:
                raise ValueError(f"Decision {path} differs from the parent and daughter phonons")
            if decision["stable"]:
                files._write_bytes_once(args.out / "stable" / Path(group["cif"]).name, (args.out / group["cif"]).read_bytes())
            decisions.append(decision)
    return dict(distinct_relaxed=len(decisions), stable_count=sum(d["stable"] for d in decisions),
                representatives=decisions, excluded_draws=groups["excluded"])


def run(args):
    device = runtime(args)
    settings = PROJECT / "pusher_model/settings.json"
    protocol = files._file_hash(settings)
    geometry, masses = read_crystal(args.input)
    if len(masses) > args.max_sites:
        raise ValueError(f"The supplied cell has {len(masses)} sites, above --max-sites {args.max_sites}")
    checkpoint = PROJECT / "models/flow.pt"
    pin = files._file_hash(checkpoint)
    if pin != WEIGHTS_SHA256:
        raise ValueError("The inference checkpoint differs from the released winner")
    args.out = args.out.resolve()
    plan = dict(format="pusher-external-flow-pre-relax-v1", input_sha256=files._file_hash(args.input), geometry_sha256=geometry_sha256(geometry),
                masses_amu=masses.tolist(), checkpoint_sha256=pin, reference_protocol=protocol, seed=args.seed,
                max_sites=args.max_sites, samples=args.samples, device=str(device))
    with files._exclusive(args.out / ".predict.lock"), engine.calculator_session():
        files._write_once(args.out / "plan.json", plan)
        weights = engine.fetch_checkpoint(args.engine_checkpoint)
        pre, relaxed_geometry = relax_input(args.out, geometry, masses, plan["input_sha256"], protocol, weights, str(device))
        report = dict(input_relaxation=pre, flow_checkpoint_sha256=pin)
        if pre["status"] != "converged":
            report.update(status="input_relaxation_" + pre["status"], emitted=0)
            files._write_once(args.out / "report.json", report)
            return report
        summary, parent = screen_parent(args.out, relaxed_geometry, masses, settings, weights, str(device))
        files._write_once(args.out / "parent-status.json", summary)
        report["parent"] = summary
        if parent is None:
            report.update(status=summary["status"], emitted=0)
        else:
            modes = select_modes(parent.catalog, args.max_sites)
            if modes:
                model = load_flow(checkpoint, protocol, device)
                cell = prepare_mode_cell(parent.raw, parent.catalog, mode_indices=modes, max_sites=args.max_sites)
                data = emit(args, model, parent, cell, protocol, device)
                failed_draws = [r["attempt_id"] for r in data["rows"] if r["emission"]["status"] != "ok"]
                report.update(status="emitted", emitted=args.samples-len(failed_draws), failed_draws=failed_draws,
                              mode_ids=modes, generation_matrix=cell.selection["generation_matrix"])
                if args.emit_only:
                    files._write_once(args.out / "emissions-summary.json", report)
                    return report
                report.update(verify(args, data, parent, settings, weights, str(device)), status="complete")
            else:
                report.update(status="no_unstable_mode_within_site_cap", emitted=0)
        files._write_once(args.out / "report.json", report)
        return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path, help="one ordered .cif, POSCAR, CONTCAR, or .vasp file")
    parser.add_argument("--out", type=Path, required=True, help="new prediction directory, or the same directory to resume")
    cache = Path(os.environ.get("XDG_CACHE_HOME", Path.home() / ".cache")) / "pusher"
    parser.add_argument("--engine-checkpoint", type=Path, default=cache / "chgnet_0.3.0.pth.tar",
                        help="cache for the pinned weights included in the CHGNet wheel")
    parser.add_argument("--samples", type=positive_int, default=4)
    parser.add_argument("--max-sites", type=positive_int, default=48)
    parser.add_argument("--seed", type=int, default=13)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--threads", type=positive_int, default=2)
    parser.add_argument("--emit-only", action="store_true", help="save raw predicted CIFs and defer daughter relaxation and phonons")
    args = parser.parse_args()
    report = run(args)
    print(json.dumps({k:v for k,v in report.items() if k not in ("representatives", "excluded_draws")}, indent=2))
    print(f"Output: {args.out}")


if __name__ == "__main__":
    main()
