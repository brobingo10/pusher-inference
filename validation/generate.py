"""Draw paired candidates from parent spectra only, with no relaxation feedback."""
import argparse
from collections import Counter
import json
import os
from pathlib import Path
import re

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import numpy as np
import torch

from pusher_model.cli import positive_int, runtime
from pusher_model.flow_matching import FLOW_SETTINGS
from pusher_model.inference import WEIGHTS_SHA256, flow_numerics, load_flow
from pusher_model.mode_projection import project_mode_displacements
from pusher_model.saddle_experiment import _fingerprint
from pusher_model.saddle_modes import prepare_mode_cell, read_mode_catalog

from .common import bind, read, sha

PROJECT = Path(__file__).resolve().parents[1]
CONTROLS = ("source", "projected", "fixed")


def parents(snapshot, directory, args):
    from pusher_model.mode_schedule import mode_schedule, select_modes
    from pusher_model.training_data import _verified

    counts = Counter(r["parent_id"] for r in snapshot.splits["validation"])
    todo = {p for p, n in counts.items() if args.cohort == "all" or n >= 2}
    if args.parent:
        if args.parent not in todo:
            raise ValueError("Requested diagnostic parent outside validation cohort")
        todo = {args.parent}
    manifest = read(directory / "manifest.json")
    ledger = _verified(directory / "ledger.jsonl", manifest["hashes"]["ledger.jsonl"])
    cells, skipped = {}, []
    for entry in map(json.loads, ledger.splitlines()):
        pid = entry["parent_id"]
        if pid not in todo:
            continue
        todo.remove(pid)
        folder = snapshot.root / "data" / pid
        screen = json.loads(_verified(folder / "screen.json", entry["screen_sha256"]))
        if entry["split"] != "validation" or screen["decision"] != "qualified":
            raise ValueError(f"Invalid validation parent {pid}")
        parent = json.loads(_verified(folder / "parent.json", screen["condition_sha256"]))
        catalog = read_mode_catalog(folder / "spectrum.npz", parent["geometry"],
                                    expected_sha256=screen["spectrum_sha256"])
        if args.joint:
            ids = tuple(select_modes(catalog, args.max_sites))
            schedule = [ids] * args.draws if ids else []
        else:
            schedule = mode_schedule(catalog, args.draws, args.max_sites)
        if not schedule:
            skipped.append(pid)
            continue
        cache = {ids: prepare_mode_cell(parent, catalog, mode_indices=ids, max_sites=args.max_sites)
                 for ids in dict.fromkeys(schedule)}
        cells[pid] = [cache[ids] for ids in schedule]
    if todo or not cells:
        raise ValueError(f"Empty cohort or missing ledger entries {todo}")
    return cells, sorted(skipped)


def controls(ctx, x, settings):
    parallel = project_mode_displacements(x, ctx.mode_factors, ctx.site_counts)
    radius = settings["radius_scale_angstrom"]
    steps = FLOW_SETTINGS["steps"]
    decay = (1 - settings["orthogonal_decay"] / steps) ** steps
    rms = parallel.square().sum(-1).mean().sqrt().clamp_min(1.e-8)
    return dict(source=x, projected=ctx.centered(parallel),
                fixed=ctx.centered(parallel * (radius / rms) + decay * (x - parallel)))


def geometry(model, ctx, field, parent):
    frac = model.fractional(ctx, field)
    if not ((frac >= 0) & (frac < 1)).all():
        raise ValueError("Invalid generated coordinates")
    return dict(parent, fractional_coordinates=frac.tolist())


@torch.inference_mode()
def generate(args, device):
    # Only new sampling requires the training checkout. Scoring saved draws is independent.
    try:
        from pusher_model.inference import load_snapshot_flow
        from pusher_model.soft_mode_flow import MODE_FLOW_SETTINGS
        from pusher_model.training_data import open_snapshot
    except ImportError as exc:
        raise ImportError("Sampling requires the TACE training checkout described in validation/README.md") from exc

    directory = args.snapshot.resolve(strict=True)
    with open_snapshot(directory) as snapshot:
        cells, skipped = parents(snapshot, directory, args)
    plan = dict(data=snapshot.identity, seed=args.seed, draws=args.draws, max_sites=args.max_sites,
                joint=args.joint, cohort=args.cohort, included=sorted(cells), no_mode=skipped,
                flow_settings=FLOW_SETTINGS, control_settings=MODE_FLOW_SETTINGS)
    if args.parent:
        plan["diagnostic_parent"] = args.parent
    bind(args.out / "plan.json", plan)
    models = {"released": PROJECT / "models/flow.pt"}
    for spec in args.model:
        name, _, path = spec.partition("=")
        if not re.fullmatch("[a-z][a-z0-9_-]*", name) or name in models or name in CONTROLS or not path:
            raise ValueError("Use a unique name=checkpoint for each additional model")
        models[name] = Path(path)
    data = {name: {} for name in [*CONTROLS, *models]}
    for name, path in models.items():
        digest = sha(path)
        if name == "released":
            if digest != WEIGHTS_SHA256:
                raise ValueError("Released weights have changed")
            model = load_flow(path, sha(PROJECT / "pusher_model/settings.json"), device)
        else:
            state = torch.load(path, map_location="cpu", weights_only=True)
            if state["plan"]["data"] != snapshot.identity:
                raise ValueError(f"Snapshot mismatch for {name}")
            model = load_snapshot_flow(path, args.tace, device)
        for pid, family in cells.items():
            seed = int(_fingerprint([args.seed, pid, "validation-generation"])[:15], 16)
            gen = torch.Generator(device=device).manual_seed(seed)
            rng = np.random.default_rng(seed)
            contexts = {}
            for i, cell in enumerate(family):
                if id(cell) not in contexts:
                    contexts[id(cell)] = model.encode(model.prepare_batch([cell]).to(device), [cell])
                ctx = contexts[id(cell)]
                x, _ = model.sample_source(ctx, [cell], gen, rng)
                parent = cell.conditioning["geometry"]
                shared = dict(parent=parent, selection=cell.selection, seed=seed)
                if name == "released":
                    for control, field in controls(ctx, x, MODE_FLOW_SETTINGS).items():
                        g = geometry(model, ctx, field, parent)
                        data[control].setdefault(pid, []).append(dict(shared, geometry=g))
                elif dict(shared, geometry=geometry(model, ctx, x, parent)) != data["source"][pid][i]:
                    raise ValueError(f"Unpaired draw for {name} {pid} {i}")
                g = geometry(model, ctx, model.integrate(ctx, x), parent)
                data[name].setdefault(pid, []).append(dict(shared, geometry=g))
        if digest != sha(path):
            raise ValueError(f"Weights changed during inference for {name}")
        for method in ([*CONTROLS, name] if name == "released" else [name]):
            dest = args.out / method
            bind(dest / "draws.json", data[method])
            bind(dest / "receipt.json", dict(method=method, draws_sha256=sha(dest / "draws.json"),
                 checkpoint_sha256=None if method in CONTROLS else digest,
                 plan_sha256=sha(args.out / "plan.json"), torch=str(torch.__version__),
                 device=str(device)))
        print(name, len(cells), "parents,", len(cells) * args.draws, "draws, skipped", skipped, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--snapshot", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--model", action="append", default=[], metavar="NAME=CHECKPOINT")
    parser.add_argument("--tace", type=Path, default=PROJECT / "models/TACE-OAM-L.pt")
    parser.add_argument("--seed", type=int, default=29)
    parser.add_argument("--draws", type=positive_int, default=4)
    parser.add_argument("--cohort", choices=("all", "multiple"), default="multiple")
    parser.add_argument("--parent", help="Restrict a diagnostic run to one validation parent")
    parser.add_argument("--max-sites", type=positive_int, default=12)
    parser.add_argument("--joint", action="store_true", help="Repeat the first selection for all draws")
    parser.add_argument("--threads", type=positive_int, default=2)
    parser.add_argument("--device", default="auto")
    args = parser.parse_args()
    if args.seed < 0:
        parser.error("Use a nonnegative seed")
    device = runtime(args)
    torch.set_float32_matmul_precision("highest")
    with flow_numerics(device):
        generate(args, device)
