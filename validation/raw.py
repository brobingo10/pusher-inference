"""Score the unrelaxed draws on the frozen TACE potential, without energy feedback."""
import argparse
from itertools import batched
import os
from pathlib import Path

import numpy as np
import torch

from pusher_model.cli import positive_int, runtime
from pusher_model.daughter_physics import geometry_sha256
from pusher_model.tace_encoder import TACEEncoder, TACE_SHA256

from .common import bind, inputs, read, sha


def observations(model, geometries, device, batch_size):
    """Differentiate the same native energy readout used by evaluate_tace.py."""
    for group in batched(geometries, batch_size):
        graph = model.prepare(group).to(device)
        graph.positions.requires_grad_(True)
        values = model.model(graph)["energy"].reshape(-1)
        forces = -torch.autograd.grad(values.sum(), graph.positions)[0]
        maxima = [v.norm(dim=-1).max().item() for v in forces.split([len(g["species"]) for g in group])]
        energies = values.detach().tolist()
        if not np.isfinite([maxima, energies]).all():
            raise ValueError("Nonfinite TACE prediction")
        yield from zip(energies, maxima, strict=True)


def score(out, methods, model, device, batch_size):
    cache = {}
    for name in methods:
        plan, rows = inputs(out, name)
        if plan["data"]["physics"]["checkpoint_sha256"] != TACE_SHA256:
            raise ValueError("Mismatched raw scorer")
        path = out / name / "raw.json"
        settings = dict(receipt_sha256=sha(out / name / "receipt.json"), tace_sha256=TACE_SHA256,
                        batch_size=batch_size, oeq=os.getenv("TACE_USE_OEQ") == "1")
        if path.exists():
            old = read(path)
            if any(old.get(k, False) != v for k, v in settings.items()):
                raise ValueError(f"Incompatible cached calculation at {path}")
            continue
        geometries = {geometry_sha256(r[k]): r[k] for family in rows.values() for r in family
                      for k in ("parent", "geometry")}
        new = {k: v for k, v in geometries.items() if k not in cache}
        cache.update(zip(new, observations(model, new.values(), device, batch_size), strict=True))
        values = {}
        for pid, family in rows.items():
            values[pid] = []
            for r in family:
                before, _ = cache[geometry_sha256(r["parent"])]
                after, fmax = cache[geometry_sha256(r["geometry"])]
                delta = 1000 * (after - before) / len(r["parent"]["species"])
                values[pid].append(dict(delta_mev_atom=delta, fmax_ev_a=fmax))
        bind(path, dict(settings, values=values))
        energy = np.array([[d["delta_mev_atom"] for d in row] for row in values.values()])
        print(out.name, name, "below parent", (energy < 0).sum(), "/", energy.size,
              "median", round(float(np.median(energy)), 4), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", type=Path, nargs="+")
    parser.add_argument("--methods", nargs="+", required=True)
    parser.add_argument("--tace", type=Path, default=Path("models/TACE-OAM-L.pt"))
    parser.add_argument("--batch-size", type=positive_int, default=4)
    parser.add_argument("--threads", type=positive_int, default=2)
    parser.add_argument("--device", default="auto")
    args = parser.parse_args()
    device = runtime(args)
    torch.set_float32_matmul_precision("highest")
    scorer = TACEEncoder(args.tace).to(device).eval()
    scorer.model.reset_target_property(["energy"])
    for run in args.runs:
        score(run, args.methods, scorer, device, args.batch_size)
