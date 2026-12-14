"""Check provenance and distinct stable daughters. Run after measure and replay."""
import argparse
from collections import Counter, defaultdict
import csv
import json
from pathlib import Path

from ase.io import write
import numpy as np

from branches import parent_equivalent
from physics import POLICY, PROTOCOL, atoms, ranges
from pusher_model.release_geometry import _Geometries

from .common import inputs, read, sha
from .statistics import paired_difference


def require(ok, path):
    if not ok:
        raise ValueError(f"Failed evidence check at {path}")


def labels(directory, plan, matches):
    require(sha(directory / "manifest.json") == plan["data"]["manifest_sha256"], directory)
    index = directory / "pairs.jsonl"
    require(sha(index) == plan["data"]["index_sha256"], index)
    groups = defaultdict(dict)
    names = {}
    with index.open() as f:
        for r in map(json.loads, f):
            if r["split"] != "validation":
                continue
            pid = r["parent_id"]
            names[pid] = r["formula"]
            verification = directory.resolve().parent.parent / r["parent_dir"] / r["branch"] / "verification.json"
            require(sha(verification) == r["verification_sha256"] and
                    read(verification)["decision"] == "qualified", verification)
            key = matches.add(r["daughter"], r["daughter_sha256"])
            groups[pid][r["branch"]] = key
    ids = {pid for pid, group in groups.items() if plan["cohort"] == "all" or len(group) >= 2}
    if "diagnostic_parent" in plan:
        require(plan["diagnostic_parent"] in ids, index)
        ids = {plan["diagnostic_parent"]}
    require(sorted(ids) == sorted(plan["included"] + plan["no_mode"]), index)
    return groups, names


def check_attempt(loc, draw, attempt, matches):
    start = read(loc / "start.json")
    require(start == dict(geometry=draw["geometry"], protocol=PROTOCOL), loc)
    reference = read(loc / "reference.json")
    require(reference["parent"] == draw["parent"], loc)
    path = loc / "relaxed.json"
    require(sha(path) == attempt["relaxed_sha256"], path)
    rec = read(path)
    tag = matches.add(rec["geometry"], rec["geometry_sha256"])
    require(tag == attempt["geometry_sha256"] and rec["steps"] == attempt["steps"], path)
    force = np.asarray(rec["forces_ev_a"])
    require(force.shape == (attempt["sites"], 3) and
            np.linalg.norm(force, axis=1).max() == rec["fmax_ev_a"], path)
    require(rec["fmax_ev_a"] == attempt["fmax"] and
            rec["converged"] == (rec["fmax_ev_a"] <= POLICY["relax_fmax_ev_a"]), path)
    require(all(rec["geometry"][k] == start["geometry"][k] == draw["parent"][k]
                for k in ("species", "lattice_columns_angstrom")), path)
    delta = (rec["energy_ev"] - reference["energy_ev"]) * 1000 / attempt["sites"]
    require(abs(attempt["relaxed_mev_atom"] - delta) < 1e-8, path)
    with np.load(loc / "trajectory.npz", allow_pickle=False) as tr:
        positions, forces, energies = tr["positions_angstrom"], tr["forces_ev_a"], tr["energy_ev"]
        require(positions.shape == forces.shape == (rec["steps"]+1, attempt["sites"], 3)
                and energies.shape == (rec["steps"]+1,) and rec["steps"] <= POLICY["steps"]
                and all(np.isfinite(v).all() for v in (positions, forces, energies)), path)
        np.testing.assert_allclose(positions[0], atoms(draw["geometry"]).positions, rtol=0, atol=1e-10)
        final = atoms(rec["geometry"])
        wraps = np.linalg.solve(final.cell.array.T, (positions[-1] - final.positions).T)
        np.testing.assert_allclose(wraps, np.rint(wraps), rtol=0, atol=1e-10)
        raw = (energies[0] - reference["energy_ev"]) * 1000 / attempt["sites"]
        require(abs(raw - attempt["raw_mev_atom"]) < 1e-8, path)
    if not rec["converged"]:
        return "nonconverged"
    if parent_equivalent(draw["parent"], rec["geometry"]):
        return "parent_equivalent"
    if delta >= 0:
        return "not_lower"
    return None


def check_group(folder, group, attempts, matches):
    rep = group["rep"]
    loc = folder / str(rep)
    tag = group["geometry_sha256"]
    require(tag == attempts[rep]["geometry_sha256"] and rep in group["members"], loc)
    for i in group["members"]:
        require(matches.same(tag, attempts[i]["geometry_sha256"]) and
                attempts[rep]["fmax"] <= attempts[i]["fmax"] and
                attempts[i]["status"] == group["decision"], loc)
    verification = loc / "verification.json"
    evidence = read(verification)
    replay = read(loc / "replay.json")
    require(sha(verification) == group["verification_sha256"] == replay["verification_sha256"], loc)
    require(replay["relaxed_sha256"] == attempts[rep]["relaxed_sha256"], loc)
    require(group["decision"] == evidence["decision"] == replay["decision"], loc)
    require(group["reason"] == evidence["reason"], loc)
    if evidence["cells"]:
        require([c["force_cell"] for c in evidence["cells"]] == POLICY["force_cells"], loc)
        require(ranges.decide(evidence["cells"], "target", POLICY) ==
                (group["decision"], group["reason"]), loc)
    for cell in evidence["cells"]:
        sub = loc / f"fc{cell['force_cell']}"
        require(read(sub / "identity.json") == dict(geometry_sha256=tag, protocol=PROTOCOL,
                                                    force_cell=cell["force_cell"]), sub)
        require(cell["grid"] == [32]*3 and cell["half_mesh"]["grid"] == [16]*3, sub)
        require(sha(sub / "raw.npz") == cell["ifc_sha256"] and
                sha(sub / "baseline.npz") == cell["baseline_sha256"], sub)
    if group["decision"] != "qualified":
        return None
    minima = [m["minimum_frequency_thz"] for c in evidence["cells"] for m in (c["half_mesh"], c)]
    require(len(minima) == 4 and min(minima) >= POLICY["frequency_floor_thz"] and replay["full_grid"], loc)
    write(loc / "qualified.cif", atoms(matches.values[tag]))
    return dict(rep=rep, geometry_sha256=tag, members=group["members"], minima_thz=minima,
                strict=min(minima) >= 0, max_replay_error_thz=replay["max_error_thz"],
                relaxed_mev_atom=attempts[rep]["relaxed_mev_atom"],
                cif=str((loc / "qualified.cif").relative_to(folder.parents[1])))


def family(folder, draws, matches, targets):
    ident = read(folder / "input.json")
    require(ident == dict(parent=folder.name, receipt_sha256=sha(folder.parent / "receipt.json"),
                          protocol=PROTOCOL), folder)
    report = read(folder / "summary.json")
    require(report["protocol"] == PROTOCOL, folder)
    attempts = report["attempts"]
    candidates = []
    for i, (draw, attempt) in enumerate(zip(draws, attempts, strict=True)):
        require(attempt["draw"] == i and attempt["sites"] == len(draw["parent"]["species"]), folder)
        status = check_attempt(folder / str(i), draw, attempt, matches)
        if status is None:
            candidates.append(i)
        else:
            require(status == attempt["status"], folder)
    groups = report["groups"]
    require(sorted(i for g in groups for i in g["members"]) == candidates, folder)
    qualified = []
    for j, group in enumerate(groups):
        require(all(not matches.same(group["geometry_sha256"], g["geometry_sha256"]) for g in groups[:j]), folder)
        rep = check_group(folder, group, attempts, matches)
        if rep:
            rep["archive"] = [name for name, key in targets.items() if matches.same(rep["geometry_sha256"], key)]
            qualified.append(rep)
    return dict(minima=len(qualified), strict=sum(r["strict"] for r in qualified),
                covered=int(bool(qualified)), multiple=int(len(qualified) >= 2),
                steps=sum(a["steps"] for a in attempts), tested=len(groups),
                qualified_draws=sum(len(r["members"]) for r in qualified),
                archive_matches=sum(bool(r["archive"]) for r in qualified), representatives=qualified,
                counts=dict(Counter(a["status"] for a in attempts)))


def audit(out, directory, methods):
    matches = _Geometries()
    plan, source = inputs(out, "source")
    require(plan["data"]["physics"] == POLICY, out)
    targets, names = labels(directory, plan, matches)
    results, totals = {}, {}
    for method in methods:
        _, data = inputs(out, method)
        per_parent = {}
        for pid, draws in data.items():
            for draw, src in zip(draws, source[pid], strict=True):
                require(all(draw[k] == src[k] for k in ("parent", "selection", "seed")), pid)
            per_parent[pid] = family(out / method / pid, draws, matches, targets[pid])
        results[method] = per_parent
        totals[method] = {k: sum(r[k] for r in per_parent.values()) for k in next(iter(per_parent.values()))
                          if k not in ("counts", "representatives")}
        counts = Counter()
        for r in per_parent.values():
            counts.update(r["counts"])
        totals[method]["counts"] = dict(counts)
        print(method, totals[method], flush=True)
    for method, families in results.items():
        for pid, row in families.items():
            for r in row["representatives"]:
                r["also_found_by"] = [name for name, others in results.items() if name != method and
                                      any(matches.same(s["geometry_sha256"], r["geometry_sha256"])
                                          for s in others[pid]["representatives"])]
    paired = {}
    for a in methods:
        for b in methods:
            if a == b:
                continue
            paired[f"{a}-{b}"] = {k: paired_difference([results[a][p][k] for p in plan["included"]],
                                                       [results[b][p][k] for p in plan["included"]])
                                   for k in ("minima", "strict", "qualified_draws", "steps")}
    return dict(plan=plan, formulas={p: names[p] for p in plan["included"]},
                totals=totals, results=results, comparisons=paired)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("--snapshot", type=Path, required=True)
    parser.add_argument("--methods", nargs="+", required=True)
    args = parser.parse_args()
    result = audit(args.out, args.snapshot, args.methods)
    (args.out / "verified.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    with (args.out / "families.csv").open("w") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        keys = ["minima", "strict", "qualified_draws", "tested", "archive_matches", "steps"]
        writer.writerow(["method", "parent", "formula", *keys])
        for method, families in result["results"].items():
            for pid, row in families.items():
                writer.writerow([method, pid, result["formulas"][pid], *(row[k] for k in keys)])
