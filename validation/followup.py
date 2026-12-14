"""Post hoc relaxation of selected large cells. No new phonon classifications."""
import argparse
from pathlib import Path

from physics import POLICY, PROTOCOL, calculator
from pusher_model.release_geometry import _Geometries

from .audit import check_attempt, labels, require
from .common import bind, inputs, sha
from .measure import relax_one


def followup(args):
    matches = _Geometries()
    calc = None
    rows = []
    original = None
    for seed in args.seeds:
        run = args.root / str(seed)
        plan, source = inputs(run, "source")
        require(plan["seed"] == seed and plan["data"]["physics"] == POLICY, run)
        if original is None:
            original = plan
            targets, formulas = labels(args.snapshot, plan, matches)
        require(dict(plan, seed=original["seed"]) == original, run)
        for pid in args.parents:
            for method in args.methods:
                _, records = inputs(run, method)
                folder = args.root / "followup" / str(seed) / method / pid
                bind(folder / "input.json", dict(receipt_sha256=sha(run / method / "receipt.json"),
                                                  parent=pid, protocol=PROTOCOL))
                for i, draw in enumerate(records[pid]):
                    loc = folder / str(i)
                    require(all(draw[k] == source[pid][i][k] for k in ("parent", "selection", "seed")), loc)
                    if calc is None and not (loc / "relaxed.json").exists():
                        calc = calculator()
                    row = relax_one(loc, draw, i, calc, matches)
                    status = check_attempt(loc, draw, row, matches) or "candidate"
                    require(status == row["status"], loc)
                    archive = [k for k, t in targets[pid].items() if status == "candidate" and
                               matches.same(row["geometry_sha256"], t)]
                    rows.append(dict(row, seed=seed, parent=pid, formula=formulas[pid],
                                     method=method, archive=archive))
                    print(seed, method, pid, i, status, row["steps"], archive, flush=True)
    if not args.partial:
        bind(args.root / "followup" / "relaxations.json", rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--snapshot", required=True, type=Path)
    parser.add_argument("--seeds", nargs="+", type=int, required=True)
    parser.add_argument("--methods", nargs="+", required=True)
    parser.add_argument("--parents", nargs="+", required=True)
    parser.add_argument("--partial", action="store_true", help="Resume a subset without writing the total")
    followup(parser.parse_args())
