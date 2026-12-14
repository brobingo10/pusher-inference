"""Relax and verify each method independently under the dataset's fixed-cell protocol."""
import argparse
import fcntl
from pathlib import Path

import numpy as np
import torch

from branches import parent_equivalent
from physics import POLICY, PROTOCOL, atoms, calculator, qualify, relax
from pusher_model.release_geometry import _Geometries

from .common import bind, inputs, read, sha


def relax_one(loc, draw, i, calc, matches):
    parent, g = draw["parent"], draw["geometry"]
    if any(parent[k] != g[k] for k in ("lattice_columns_angstrom", "species")):
        raise ValueError(f"Cell or site order changed at {loc}")
    # Store the reference in the same expanded cell for reproducible resumes.
    reference = loc / "reference.json"
    if not reference.exists():
        bind(reference, dict(parent=parent, energy_ev=float(atoms(parent, calc).get_potential_energy())))
    ref = read(reference)
    if ref["parent"] != parent:
        raise ValueError(f"Changed parent in {loc}")
    result = relax(g, calc, loc)
    key = matches.add(result["geometry"], result["geometry_sha256"])
    scale = 1000 / len(g["species"])
    delta = (result["energy_ev"] - ref["energy_ev"]) * scale
    with np.load(loc / "trajectory.npz", allow_pickle=False) as trajectory:
        raw = (float(trajectory["energy_ev"][0]) - ref["energy_ev"]) * scale
    if not result["converged"]:
        status = "nonconverged"
    elif parent_equivalent(parent, result["geometry"]):
        status = "parent_equivalent"
    elif delta >= 0:
        status = "not_lower"
    else:
        status = "candidate"
    return dict(draw=i, geometry_sha256=key, relaxed_sha256=sha(loc / "relaxed.json"),
                sites=len(g["species"]), raw_mev_atom=raw, relaxed_mev_atom=delta,
                fmax=result["fmax_ev_a"], steps=result["steps"], status=status)


def measure(folder, draws, calc):
    matches = _Geometries()
    attempts, groups = [], []
    for i, draw in enumerate(draws):
        loc = folder / str(i)
        attempt = relax_one(loc, draw, i, calc, matches)
        attempts.append(attempt)
        print(folder, i, attempt["status"], attempt["steps"], round(attempt["relaxed_mev_atom"], 4), flush=True)

    # One representative per method, parent and distinct minimum, chosen before phonons.
    for a in sorted(attempts, key=lambda t: t["fmax"]):
        if a["status"] != "candidate":
            continue
        key = a["geometry_sha256"]
        group = next((g for g in groups if matches.same(key, g["geometry_sha256"])), None)
        if group is None:
            loc = folder / str(a["draw"])
            path = loc / "verification.json"
            if not path.exists():
                bind(path, qualify(read(loc / "relaxed.json"), calc, loc, "target"))
            evidence = read(path)
            group = dict(rep=a["draw"], geometry_sha256=key, verification_sha256=sha(path),
                         decision=evidence["decision"], reason=evidence["reason"], members=[])
            groups.append(group)
            print(folder, a["draw"], group["decision"], group["reason"], flush=True)
        group["members"].append(a["draw"])
        a["status"] = group["decision"]
    bind(folder / "summary.json", dict(protocol=PROTOCOL, attempts=attempts, groups=groups))


def main(out, methods):
    calc = None
    for name in methods:
        plan, records = inputs(out, name)
        if plan["data"]["physics"] != POLICY:
            raise ValueError("Calculator protocol differs from the training snapshot")
        for pid, draws in records.items():
            folder = out / name / pid
            folder.mkdir(exist_ok=True)
            with (folder / "lock").open("a") as lock:
                try:
                    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                except BlockingIOError:
                    continue
                bind(folder / "input.json", dict(receipt_sha256=sha(folder.parent / "receipt.json"),
                                                  parent=pid, protocol=PROTOCOL))
                if (folder / "summary.json").exists():
                    continue
                if calc is None:
                    calc = calculator()
                measure(folder, draws, calc)
                # Release the previous force supercell's cached allocations while
                # other jobs use this card during the next small-cell relaxation.
                torch.cuda.empty_cache()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("methods", nargs="+")
    args = parser.parse_args()
    main(args.out, args.methods)
