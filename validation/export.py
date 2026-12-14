"""Export small tables from the audited comparisons, keeping the two cohorts separate."""
import argparse
import csv
from pathlib import Path

import numpy as np

from .common import inputs, read, sha
from .statistics import compare


def table(path, records):
    rows = list(records)
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    print(path, len(rows))


def displacement(draw):
    g, p = draw["geometry"], draw["parent"]
    delta = np.subtract(g["fractional_coordinates"], p["fractional_coordinates"])
    return (delta - np.rint(delta)) @ np.array(p["lattice_columns_angstrom"]).T


def proposals(runs, names, cells):
    for name in names:
        samples = [inputs(r, name)[1] for r in runs]
        scores = [read(r / name / "raw.json")["values"] for r in runs]
        for pid in sorted(samples[0]):
            dx = [displacement(d) for sample in samples for d in sample[pid]]
            rms = [np.sqrt((v**2).sum(1).mean()) for v in dx]
            raw = [v for score in scores for v in score[pid]]
            e = np.array([v["delta_mev_atom"] for v in raw])
            yield dict(method=name, parent=pid, formula=cells[pid]["formula"], sites=len(dx[0]),
                       draws=len(e), lower=sum(e < 0), lower_by_one=sum(e < -1),
                       median_mev_atom=np.median(e), median_displacement_a=np.median(rms),
                       median_fmax_ev_a=np.median([v["fmax_ev_a"] for v in raw]))


def frequencies(loc):
    v = read(loc / "verification.json")
    replay = read(loc / "replay.json")
    if replay["verification_sha256"] != sha(loc / "verification.json"):
        raise ValueError(f"Verification changed at {loc}")
    keys = ("fc3_16_thz", "fc3_32_thz", "fc4_16_thz", "fc4_32_thz")
    freq = [x["minimum_frequency_thz"] for c in v["cells"] for x in (c["half_mesh"], c)]
    return dict(zip(keys, freq or [None]*4, strict=True), decision=v["decision"], reason=v["reason"],
                max_replay_error_thz=replay["max_error_thz"])


def phonons(root, audited):
    for method, parents in audited["results"].items():
        for pid, row in parents.items():
            folder = root / method / pid
            summary = read(folder / "summary.json")
            passes = {r["rep"]: r for r in row["representatives"]}
            for group in summary["groups"]:
                i = group["rep"]
                loc = folder / str(i)
                hit = passes.get(i, {})
                a = summary["attempts"][i]
                yield dict(method=method, parent=pid, formula=audited["formulas"][pid],
                           representative=i, members=" ".join(map(str, sorted(group["members"]))),
                           sites=a["sites"], fmax_ev_a=a["fmax"], relaxed_mev_atom=a["relaxed_mev_atom"],
                           **frequencies(loc), strict=hit.get("strict", False),
                           archive=" ".join(hit.get("archive", [])),
                           also_qualified_by=" ".join(hit.get("also_found_by", [])),
                           cif=hit.get("cif", ""), geometry_sha256=group["geometry_sha256"])


def sensitivity(root):
    for path in sorted((root / "repeats").glob("*/mp-*/*/*/relaxed.json")):
        method, pid, draw, repeat = path.parts[-5:-1]
        loc = path.parent
        first = root / method / pid / draw
        if read(loc / "start.json") != read(first / "start.json"):
            raise ValueError(f"Changed starting geometry {loc}")
        obs = read(path)
        ref = read(first / "reference.json")["energy_ev"]
        freq = None
        if (loc / "verification.json").exists():
            stats = frequencies(loc)
            freq = min(v for k, v in stats.items() if k.startswith("fc"))
        yield dict(method=method, parent=pid, draw=draw, repeat=repeat, steps=obs["steps"],
                   converged=obs["converged"], fmax_ev_a=obs["fmax_ev_a"],
                   relaxed_mev_atom=(obs["energy_ev"] - ref) * 1000 / len(obs["geometry"]["species"]),
                   minimum_thz=freq, geometry_sha256=obs["geometry_sha256"])


def export(joint, compact, dest):
    dest.mkdir(parents=True, exist_ok=True)
    audit = read(compact / "verified.json")
    raw = read(joint / "summary.json")
    names = list(audit["results"])
    runs = [joint / str(seed) for seed in raw["seeds"]]
    if compare(runs, names) != raw or compare([compact], names) != read(compact / "raw-summary.json"):
        raise ValueError("Raw summaries disagree with measurements")
    for name in names:
        if read(compact / name / "receipt.json")["checkpoint_sha256"] != raw["methods"][name]["checkpoint_sha256"]:
            raise ValueError(f"Different weights for {name}")
    cells = read(runs[0] / "cell-sizes.json")
    small = read(compact / "cell-sizes.json")
    table(dest / "proposals.csv", proposals(runs, names, cells))
    table(dest / "checkpoints.csv", (dict(method=k, checkpoint_sha256=v["checkpoint_sha256"],
          **{f"lower_seed_{s}": x["lower"] for s, x in v["seeds"].items()}) for k, v in raw["methods"].items()))
    table(dest / "cells.csv", (dict(parent=p, formula=x["formula"], branch=k, primitive_sites=n,
          joint_sites=x["sites"][0], compact_sites=" ".join(map(str, small[p]["sites"])),
          joint_possible=k in x["count_compatible"], compact_possible=k in small[p]["count_compatible"])
          for p, x in cells.items() if len(x["primitive_sites"]) >= 2 for k, n in x["primitive_sites"].items()))
    table(dest / "phonons.csv", phonons(compact, audit))
    with (compact / "families.csv").open() as stream:
        table(dest / "families.csv", csv.DictReader(stream))
    table(dest / "repeats.csv", sensitivity(compact))
    large = read(joint / "followup/relaxations.json")
    table(dest / "large_cells.csv", (dict(r, archive=" ".join(r["archive"])) for r in large))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("joint", type=Path)
    parser.add_argument("compact", type=Path)
    parser.add_argument("destination", type=Path)
    parser.add_argument("--diagnostic", type=Path, help="Optional EuTmO3 follow-up")
    args = parser.parse_args()
    export(args.joint, args.compact, args.destination)
    if args.diagnostic:
        table(args.destination / "eutm_phonons.csv",
              phonons(args.diagnostic, read(args.diagnostic / "verified.json")))
