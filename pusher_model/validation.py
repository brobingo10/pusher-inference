from collections import Counter
from pathlib import Path
import numpy as np
from tqdm import tqdm
from pusher_model import saddle_experiment as files
from pusher_model.daughter_physics import geometry_sha256


def _progress(work, stage, complete, total):
    files._save_progress(work / "progress.json", dict(stage=stage, completed=complete, total=total))


def _read_relaxation(work, row, protocol):
    path = work / "relaxations" / row["attempt_id"] / "result.json"
    if not path.is_file():
        return None
    result = files._read(path)
    if (result["attempt_id"] != row["attempt_id"] or result["parent_id"] != row["parent_id"]
            or result["emission_sha256"] != row["emission_sha256"] or result["reference_protocol"] != protocol):
        raise ValueError(f"Relaxation source changed for {row['attempt_id']}")
    if (files._file_hash(path.parent / "request.json") != result["request_sha256"]
            or files._file_hash(path.parent / "state.npz") != result["snapshot_sha256"]
            or files._read(path.parent / "cost.json") != result["cost"]):
        raise ValueError("The saved optimizer state or physical cost differs from its result")
    if result.get("geometry") is not None and geometry_sha256(result["geometry"]) != result["geometry_sha256"]:
        raise ValueError("Relaxed geometry digest mismatch")
    return result


def relax(data, args):
    from pusher_model.flow_relaxed_geometry import relax_emission
    work = args.work
    rows = [r for r in data["rows"] if r["emission"]["status"] == "ok"]
    protocol = data["reference_protocol"]
    todo = [r for r in rows if _read_relaxation(work, r, protocol) is None]
    done = len(rows) - len(todo)
    _progress(work, "relax", done, len(rows))
    with tqdm(total=len(rows), initial=done, desc="Relax emitted daughters", unit="daughters") as bar:
        for r in todo[:args.max_new_relaxations]:
            e = r["emission"]
            attempt_id = r["attempt_id"]
            relax_emission(work / "relaxations" / attempt_id, attempt_id=attempt_id,
                           parent_id=r["parent_id"], slot=r["slot"], geometry=e["geometry"],
                           masses_amu=e["masses_amu"], source_site=e["source_site"], source_image=e["source_image"],
                           generation_matrix=e["generation_matrix"], emission_sha256=r["emission_sha256"],
                           reference_protocol=protocol, checkpoint=args.engine_checkpoint, device=args.device)
            if _read_relaxation(work, r, protocol) is None:
                raise RuntimeError("Relaxation ended without a committed result")
            done += 1
            bar.update()
            _progress(work, "relax", done, len(rows))
    if done != len(rows):
        return False
    results = {r["attempt_id"]: files._file_hash(work / "relaxations" / r["attempt_id"] / "result.json") for r in rows}
    files._write_once(work / "relaxations.json", dict(plan_sha256=files._file_hash(work / "plan.json"), results=results))
    return True


def _save_cif(path, geometry):
    from pymatgen.core import Structure
    from pymatgen.io.cif import CifWriter
    structure = Structure(np.asarray(geometry["lattice_columns_angstrom"]).T, geometry["species"],
                          geometry["fractional_coordinates"])
    files._write_bytes_once(path, str(CifWriter(structure, significant_figures=12)).encode())


def group(data, work):
    from pusher_model.flow_relaxed_geometry import group_endpoints
    ledger = files._read(work / "relaxations.json")
    if ledger["plan_sha256"] != files._file_hash(work / "plan.json"):
        raise ValueError("Relaxations refer to a different study plan")
    rows = [r for r in data["rows"] if r["emission"]["status"] == "ok"]
    if set(ledger["results"]) != {r["attempt_id"] for r in rows}:
        raise ValueError("Grouping needs one terminal relaxation result per emitted slot")
    results = {}
    for r in tqdm(rows, desc="Load relaxed geometries", unit="daughters", leave=False):
        tag = r["attempt_id"]
        if files._file_hash(work / "relaxations" / tag / "result.json") != ledger["results"][tag]:
            raise ValueError(f"Relaxation receipt changed for {tag}")
        results[tag] = _read_relaxation(work, r, data["reference_protocol"])
    previous = files._load_if(work / "groups.json")
    if previous:
        if (previous["relaxations_sha256"] != files._file_hash(work / "relaxations.json")
                or any(files._file_hash(work / g["cif"]) != g["cif_sha256"] for g in previous["groups"])):
            raise ValueError("A frozen grouping record or its representative CIF changed")
        _progress(work, "group", len(rows), len(rows))
        return previous
    _progress(work, "group", 0, len(rows))
    clustered = group_endpoints(list(results.values()), parent_geometries={r["attempt_id"]: r["mapped_parent"] for r in rows})
    owners = []
    for g in tqdm(clustered["groups"], desc="Save distinct relaxed daughters", unit="groups"):
        rep = results[g["representative_id"]]
        if (g["representative_id"] not in g["member_ids"] or rep["geometry_sha256"] != g["representative_geometry_sha256"]
                or any(results[tag]["parent_id"] != rep["parent_id"] for tag in g["member_ids"])):
            raise ValueError("Invalid representative or cross-family equivalence group")
        owners.extend(g["member_ids"])
        cif = Path("representatives") / (g["group_id"] + ".cif")
        _save_cif(work / cif, rep["geometry"])
        g.update(cif=cif.as_posix(), cif_sha256=files._file_hash(work / cif),
                 representative_sites=len(rep["geometry"]["species"]))
    owners.extend(item["attempt_id"] for item in clustered["excluded"])
    if Counter(owners) != Counter(results.keys()):
        raise ValueError("Every relaxed attempt must have exactly one group or exclusion")
    clustered["relaxations_sha256"] = files._file_hash(work / "relaxations.json")
    files._write_once(work / "groups.json", clustered)
    _progress(work, "group", len(rows), len(rows))
    return clustered
