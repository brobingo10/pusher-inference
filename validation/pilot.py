"""Cross-check the separate eight-parent fixed-mode comparison without changing its files."""
import argparse
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
import csv
from pathlib import Path

from physics import POLICY, PROTOCOL
from pusher_model.release_geometry import _Geometries

from .audit import labels, require
from .common import bind, inputs, read, sha
from .replay import verify_one


def check(args):
    matches = _Geometries()
    pilot = args.pilot
    table = pilot / "extended/draws.csv"
    with table.open() as stream:
        rows = list(csv.DictReader(stream))
    plan, sources = inputs(args.joint, "source")
    require(plan["data"]["physics"] == POLICY and plan["seed"] == 13 and plan["joint"], args.joint)
    targets, _ = labels(args.snapshot, plan, matches)
    parents = {p for p, r in sources.items() if len(r[0]["parent"]["species"]) <= 24}
    require(len(parents) == 8, table)
    cases, qualified, stats = {}, defaultdict(dict), {}
    for method in ("radial", "released"):
        _, data = inputs(args.joint, method)
        items = [r for r in rows if r["method"] == method]
        expected = {(pid, i) for pid in parents for i in range(plan["draws"])}
        require(len(items) == len(expected), table)
        for r in items:
            pid, i = r["parent_id"], int(r["draw"])
            expected.remove((pid, i))
            folder = pilot / method / pid
            if not folder.exists():
                folder = pilot / "extended" / method / pid
            loc = folder / str(i)
            require(read(loc / "start.json") == dict(geometry=data[pid][i]["geometry"], protocol=PROTOCOL), loc)
            obs = read(loc / "relaxed.json")
            key = matches.add(obs["geometry"], r["geometry_sha256"])
            require(obs["steps"] == int(r["steps"]) and str(obs["converged"]) == r["converged"], loc)
            if not r["group_representative"]:
                require(r["status"] != "qualified", loc)
                continue
            rep = folder / r["group_representative"]
            evidence = read(rep / "verification.json")
            tag = matches.add(read(rep / "relaxed.json")["geometry"])
            require(matches.same(key, tag) and r["status"] == evidence["decision"], loc)
            cases[rep] = evidence["decision"]
            if r["status"] == "qualified":
                require(any(matches.same(tag, v) for v in targets[pid].values()), rep)
                require(qualified[method].setdefault(pid, tag) == tag, rep)
        stats[method] = dict(draws=len(items), steps=sum(int(r["steps"]) for r in items),
                             qualifying_draws=sum(r["status"] == "qualified" for r in items),
                             qualifying_structures=len(qualified[method]))
    require(set(qualified["released"]) == set(qualified["radial"]), table)
    for pid, tag in qualified["radial"].items():
        require(matches.same(qualified["released"][pid], tag), pid)
    with ProcessPoolExecutor(args.jobs) as pool:
        replay = list(pool.map(verify_one, sorted(cases)))
    return dict(source_sha256=sha(table), totals=stats, replay=replay)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pilot", type=Path)
    parser.add_argument("joint", type=Path)
    parser.add_argument("--snapshot", type=Path, required=True)
    parser.add_argument("--jobs", type=int, default=6)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if not __debug__:
        parser.error("The numerical verifier needs assertions enabled")
    result = check(args)
    bind(args.out, result)
    print(result["totals"], "representatives", len(result["replay"]))
