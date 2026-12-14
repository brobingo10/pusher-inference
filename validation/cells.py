"""Count archived validation daughters compatible with the sampled site counts."""
import argparse
from collections import defaultdict
from pathlib import Path

import spglib
from physics import atoms

from .audit import labels
from .common import bind, inputs
from pusher_model.release_geometry import _Geometries


def inspect(snapshot, run):
    plan, families = inputs(run, "source")
    matches = _Geometries()
    groups, formula = labels(snapshot, plan, matches)
    result = {}
    for pid, targets in groups.items():
        counts = [len(r["parent"]["species"]) for r in families.get(pid, [])]
        primitive_sites = {}
        for branch, key in targets.items():
            a = atoms(matches.values[key])
            lattice = (a.cell.array, a.get_scaled_positions(), a.numbers)
            primitive_sites[branch] = len(spglib.find_primitive(lattice, symprec=.01)[2])
        # Divisibility is necessary for exact periodic replication. It does not
        # establish lattice compatibility or predict a relaxed structure match.
        compatible = [b for b, n in primitive_sites.items() if any(k % n == 0 for k in counts)]
        result[pid] = dict(formula=formula[pid], sites=counts, primitive_sites=primitive_sites,
                           count_compatible=compatible)
    bind(run / "cell-sizes.json", result)
    reported = [r for r in result.values() if r["sites"] and len(r["primitive_sites"]) > 1]
    print(run.name, len(reported), "multi-daughter parents with draws,",
          sum(len(r["count_compatible"]) for r in reported), "of",
          sum(len(r["primitive_sites"]) for r in reported), "targets compatible by site count,",
          sum(len(r["count_compatible"]) >= 2 for r in reported), "parents with two or more")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--snapshot", type=Path, required=True)
    parser.add_argument("runs", nargs="+", type=Path)
    args = parser.parse_args()
    for run in args.runs:
        inspect(args.snapshot, run)
