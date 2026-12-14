"""Summarize identically paired parents and draws. The resampling unit is the parent."""
import argparse
from pathlib import Path

import numpy as np

from .common import bind, inputs, read, sha


def paired_difference(a, b):
    """Compare means, keeping all draws of each parent together."""
    if np.shape(a) != np.shape(b):
        raise ValueError("Inconsistent parent counts")
    delta = np.asarray(a, dtype=float) - np.asarray(b, dtype=float)
    if delta.ndim != 1 or not len(delta) or not np.isfinite(delta).all():
        raise ValueError("Expected one finite difference per parent")
    indices = np.random.default_rng(29).integers(len(delta), size=(20000, len(delta)))
    interval = np.quantile(delta[indices].mean(axis=1), [.025, .975])
    return dict(difference=float(delta.mean()), ci95=interval.tolist(),
                positive=int((delta > 0).sum()), negative=int((delta < 0).sum()))


def by_parent(values, ids, count):
    if sorted(values) != ids or any(len(values[k]) != count for k in ids):
        raise ValueError("Missing or extra observations")
    result = np.array([[[r["delta_mev_atom"], r["fmax_ev_a"]] for r in values[k]] for k in ids])
    if not np.isfinite(result).all() or (result[:, :, 1] < 0).any():
        raise ValueError("Invalid raw observations")
    return result


def summary(values, tolerance):
    energies, forces = values[..., 0], values[..., 1]
    return dict(draws=int(energies.size), lower=int((energies < 0).sum()),
                lower_by_one=int((energies < -1).sum()), near_zero=int((abs(energies) <= .005).sum()),
                median_mev_atom=float(np.median(energies)), median_fmax_ev_a=float(np.median(forces)),
                force_pass=int((forces <= tolerance).sum()), parents_lower=int((energies.min(1) < 0).sum()))


def compare(runs, methods):
    plan = read(runs[0] / "plan.json")
    seeds = []
    records = {name: [] for name in methods}
    digests = {}
    settings = set()
    for out in runs:
        ref, sources = inputs(out, "source")
        if dict(plan, seed=ref["seed"]) != ref or ref["seed"] in seeds:
            raise ValueError("Expected distinct seeds under one validation protocol")
        seeds.append(ref["seed"])
        for name in methods:
            _, rows = inputs(out, name)
            for pid in rows:
                for draw, src in zip(rows[pid], sources[pid], strict=True):
                    if any(draw[k] != src[k] for k in ("parent", "selection", "seed")):
                        raise ValueError(f"Changed input for {pid}")
            raw = read(out / name / "raw.json")
            receipt = out / name / "receipt.json"
            if raw["receipt_sha256"] != sha(receipt) or raw["tace_sha256"] != ref["data"]["physics"]["checkpoint_sha256"]:
                raise ValueError(f"Unbound raw results for {name}")
            digest = read(receipt)["checkpoint_sha256"]
            if digests.setdefault(name, digest) != digest:
                raise ValueError("Weights differ across sampling seeds")
            settings.add((raw["batch_size"], raw.get("oeq", False)))
            records[name].append(by_parent(raw["values"], ref["included"], ref["draws"]))
    if len(settings) != 1:
        raise ValueError("Raw calculations must use the same backend and batch size")
    scores, pairs = {}, {}
    combined = {k: np.concatenate(v, axis=1) for k, v in records.items()}
    for name, values in combined.items():
        tolerance = plan["data"]["physics"]["force_tolerance_ev_a"]
        scores[name] = dict(summary(values, tolerance), checkpoint_sha256=digests[name],
                            seeds={str(s): summary(v, tolerance) for s, v in zip(seeds, records[name], strict=True)})
        for other, baseline in combined.items():
            if other == name:
                continue
            a, b = values[..., 0], baseline[..., 0]
            pairs[f"{name}-{other}"] = dict(
                lower_pp=paired_difference(100 * (a < 0).mean(1), 100 * (b < 0).mean(1)),
                lower_by_one_pp=paired_difference(100 * (a < -1).mean(1), 100 * (b < -1).mean(1)),
                paired_median_mev_atom=float(np.median(a-b)), wins=int((a < b-.005).sum()),
                losses=int((a > b+.005).sum()))
    batch_size, oeq = settings.pop()
    return dict(seeds=seeds, parents=len(plan["included"]), snapshot=plan["data"]["snapshot"],
                batch_size=batch_size, oeq=oeq, methods=scores, comparisons=pairs)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", type=Path, nargs="+")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--methods", nargs="+", required=True)
    args = parser.parse_args()
    result = compare(args.runs, args.methods)
    bind(args.out, result)
    for method, row in result["methods"].items():
        print(f"{method:20s} {row['lower']:4d} {row['lower_by_one']:4d} {row['median_mev_atom']:8.3f} "
              f"{row['median_fmax_ev_a']:7.4f} {row['force_pass']:4d}")
