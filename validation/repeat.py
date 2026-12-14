"""Repeat a specific relaxation from its exact saved start to diagnose sensitivity."""
import argparse
from pathlib import Path

from physics import POLICY, calculator, qualify, relax
from pusher_model.release_geometry import _Geometries

from .common import bind, inputs, read, sha
from .replay import verify_one


def main(args):
    matches = _Geometries()
    calc = calculator()
    for method in args.methods:
        plan, rows = inputs(args.out, method)
        if plan["data"]["physics"] != POLICY:
            raise ValueError("Different relaxation protocol")
        start = rows[args.parent][args.draw]["geometry"]
        first = args.out / method / args.parent / str(args.draw)
        if read(first / "start.json")["geometry"] != start:
            raise ValueError("Changed coordinates")
        original = read(first / "relaxed.json")
        key = matches.add(original["geometry"], original["geometry_sha256"])
        ref = read(first / "reference.json")["energy_ev"]
        dest = args.out / "repeats" / method / args.parent / str(args.draw)
        bind(dest / "input.json", dict(start_sha256=sha(first / "start.json"),
                                       relaxed_sha256=sha(first / "relaxed.json")))
        for n in range(args.count):
            loc = dest / str(n)
            result = relax(start, calc, loc)
            tag = matches.add(result["geometry"], result["geometry_sha256"])
            same = bool(result["converged"] and original["converged"] and matches.same(key, tag))
            print(method, args.parent, args.draw, n, result["steps"], result["converged"],
                  result["fmax_ev_a"], (result["energy_ev"] - ref) * 1000 / len(start["species"]),
                  same, flush=True)
            if args.phonons and result["converged"]:
                path = loc / "verification.json"
                if not path.exists():
                    bind(path, qualify(result, calc, loc, "target"))
                replay = verify_one(loc)
                bind(loc / "replay.json", replay)
                print("Phonons", replay["decision"], [c["minimum_frequency_thz"]
                      for c in read(path)["cells"]], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("--methods", nargs="+", required=True)
    parser.add_argument("--parent", required=True)
    parser.add_argument("--draw", type=int, required=True, help="Zero-based draw number")
    parser.add_argument("--count", type=int, default=3)
    parser.add_argument("--phonons", action="store_true", help="Check and replay converged endpoints")
    args = parser.parse_args()
    if args.phonons and not __debug__:
        parser.error("The numerical verifier needs assertions enabled")
    if args.draw < 0 or args.count <= 0:
        parser.error("Expected a nonnegative draw index and positive repetition count")
    main(args)
