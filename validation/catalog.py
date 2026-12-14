"""Deduplicate accepted representatives across generators within each parent."""
import argparse
from pathlib import Path
from shutil import copyfile

from pusher_model.release_geometry import _Geometries

from .common import read
from .export import table


def catalog(run, dest):
    data = read(run / "verified.json")
    matcher = _Geometries()
    for pid, formula in data["formulas"].items():
        groups = []
        for name, rows in data["results"].items():
            for rep in rows[pid]["representatives"]:
                src = run / rep["cif"]
                obs = read(src.with_name("relaxed.json"))
                tag = matcher.add(obs["geometry"], rep["geometry_sha256"])
                same = [g for g in groups if any(matcher.same(tag, item[0]) for item in g)]
                if len(same) > 1 or (same and not all(matcher.same(tag, item[0]) for item in same[0])):
                    raise ValueError(f"Ambiguous structure matches at {pid}")
                if not same:
                    groups.append([])
                group = same[0] if same else groups[-1]
                group.append((tag, name, rep, obs))
        for i, group in enumerate(groups, start=1):
            # Keep the same classification for every member, then use the lowest residual force.
            if len({item[2]["strict"] for item in group}) != 1:
                raise ValueError(f"Mixed strict classifications at {pid}")
            tag, name, rep, obs = min(group, key=lambda v: v[3]["fmax_ev_a"])
            filename = f"{pid}-{formula}-{i}.cif"
            copyfile(run / rep["cif"], dest / filename)
            yield dict(parent=pid, formula=formula, strict=rep["strict"], symmetry=(obs["symmetry"] or {}).get("symbol"),
                       archive=" ".join(sorted({b for _, _, r, _ in group for b in r["archive"]})),
                       methods=" ".join(sorted(item[1] for item in group)), representative_method=name,
                       minimum_thz=min(rep["minima_thz"]), relaxed_mev_atom=rep["relaxed_mev_atom"],
                       geometry_sha256=tag, cif=filename)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("dest", type=Path)
    args = parser.parse_args()
    args.dest.mkdir(parents=True, exist_ok=True)
    table(args.dest / "minima.csv", catalog(args.run, args.dest))
