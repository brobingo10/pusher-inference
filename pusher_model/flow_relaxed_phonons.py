import argparse
import gc
from hashlib import sha256
import os
from pathlib import Path
import resource
import signal
import subprocess
import sys
import numpy as np
from . import chgnet_reference as backend, saddle_dense_mesh as dense, saddle_experiment as io
from . import saddle_range_check as ranges
from .daughter_physics import _artifact, _converged_minimum, _mesh_minimum, _translation_projection, chgnet_engine, geometry_sha256
from .endpoint_qualification import dense_q_policy
from .flow_preference_physics import _forces
from .force_cell_qualification import _policy, force_cell_policy
from .reference_interruptions import failure_kind
from .sevennet_reference import _Meter


native = backend.reference


physics_session = backend.calculator_session


STAGE = "after_relaxation"


def _pin(root, path):
    return dict(path=str(path.relative_to(root)), sha256=io._file_hash(path))


def _cost(work):
    files = [*work.glob("baseline/*/cost.json"), *work.glob("primary/*/cost.json"), *work.glob("larger/*/cost.json")]
    return io._sum_costs([dict(cost=io._read(p)) for p in files])


def _difference(before, after):
    delta = {k: after[k] - before[k] for k in after}
    if any(v < 0 for v in delta.values()):
        raise ValueError("A cumulative physical charge disappeared")
    return delta


def _resource_failure(error):
    return isinstance(error, MemoryError) or failure_kind(error) == "resource"


def _devices(device):
    return ["cuda", "cpu"] if device == "cuda" else ["cpu"]


def _available_memory():
    """Use Linux host and container headroom to bound an isolated CPU allocator."""
    info = dict(line.split(":", 1) for line in Path("/proc/meminfo").read_text().splitlines())
    result = dict(host_available_bytes=1024 * int(info["MemAvailable"].split()[0]))
    limits = [result["host_available_bytes"]]
    try:
        rel = next(s.split("::", 1)[1] for s in Path("/proc/self/cgroup").read_text().splitlines() if "::" in s)
        group = Path("/sys/fs/cgroup") / rel.lstrip("/")
        if not (group / "memory.max").is_file():
            group = Path("/sys/fs/cgroup")
        for d in [group, *group.parents]:
            if not (d / "memory.max").is_file():
                break
            value = (d / "memory.max").read_text().strip()
            if value != "max":
                used = int((d / "memory.current").read_text())
                limits.append(max(0, int(value) - used))
        events = group / "memory.events"
        if events.is_file():
            result["cgroup_oom_kill"] = int(dict(x.split() for x in events.read_text().splitlines())["oom_kill"])
    except (OSError, KeyError, StopIteration, ValueError):
        pass
    result["available_bytes"] = min(limits)
    return result


def _signed(route, request, settings, checkpoint, device):
    """The native writer charges before each call and resumes retained signed responses."""
    geometry, masses = request["geometry"], np.asarray(request["masses_amu"])
    matrix = settings["force_supercell_matrix"]
    ph = native._phonon(geometry, masses, matrix, settings)
    order = native._site_order(geometry, ph)
    if not np.array_equal(ph.primitive.masses[order], masses):
        raise ValueError("Force-cell expansion changed the mapped isotope masses")
    task = "ef" if device == "cuda" else backend.CPU_FIRST_DERIVATIVE
    calc = None if (route / "raw.npz").is_file() else backend.make_calculator(checkpoint, device=device)
    return native._signed_ifcs(ph, calc, route, settings["displacement_angstrom"],
                               _Meter(route, {"relax_steps": 0}), signed_force_task=task)


def _cpu_child(work, component, checkpoint):
    route = work / component / "cpu"
    mem = _available_memory()
    status = dict(line.split(":", 1) for line in Path("/proc/self/status").read_text().splitlines() if ":" in line)
    virtual = 1024 * int(status["VmSize"].split()[0])
    # Leave memory for the coordinator, CUDA context and OS. The child reports a
    # failed allocation instead of exhausting the host when a large graph cannot fit.
    margin = min(mem["available_bytes"] // 2, 1024**3)
    extra = min(int(.8 * mem["available_bytes"]), mem["available_bytes"] - margin)
    soft, hard = resource.getrlimit(resource.RLIMIT_AS)
    ceiling = min([virtual + extra, *(x for x in (soft, hard) if x != resource.RLIM_INFINITY)])
    io._save_progress(route / "memory-limit.json", dict(**mem, address_space_bytes=ceiling, existing_virtual_bytes=virtual))
    resource.setrlimit(resource.RLIMIT_AS, (ceiling, hard))
    request = io._read(work / "request.json")
    try:
        with physics_session():
            _signed(route, request, native._read_settings(work / component / "settings.json"), checkpoint, "cpu")
    except Exception as exc:
        if not _resource_failure(exc):
            raise
        resource.setrlimit(resource.RLIMIT_AS, (soft, hard))
        io._write_once(route / "resource.json", dict(reason=f"{type(exc).__name__}: {exc}",
                        request_sha256=io._file_hash(work / "request.json"), cost=_Meter(route, {}).used,
                        memory_limit=_pin(work, route / "memory-limit.json")))


def _isolated_cpu(work, component, checkpoint):
    route = work / component / "cpu"
    command = [sys.executable, "-m", "pusher_model.flow_relaxed_phonons", "--cpu-signed", str(work),
               component, str(checkpoint)]
    before = _available_memory()
    with (route / "worker.log").open("ab") as log:
        worker = subprocess.run(command, stdout=log, stderr=subprocess.STDOUT, env=dict(os.environ))
    if worker.returncode:
        after = _available_memory()
        if worker.returncode == -signal.SIGKILL and after.get("cgroup_oom_kill", 0) > before.get("cgroup_oom_kill", 0):
            io._write_once(route / "resource.json", dict(reason="CPU worker received SIGKILL during recorded cgroup OOM",
                           request_sha256=io._file_hash(work / "request.json"), cost=_Meter(route, {}).used,
                           before=before, after=after))
        else:
            raise RuntimeError(f"Interrupted CPU signed-force worker ({worker.returncode}); see {route/'worker.log'}")
    if not any((route / name).is_file() for name in ("raw.npz", "resource.json")):
        raise RuntimeError("CPU worker ended without force arrays or a measured memory failure")


def _acquire(work, name, request, settings, checkpoint, device):
    folder = work / name
    io._write_bytes_once(folder / "settings.json", native._json_bytes(settings))
    devices = _devices(device)
    if len(devices) > 1:
        devices.sort(key=lambda name: -sum(1 for _ in (folder / name).glob("force-*.npy")))
    for prior in ("cuda", "cpu"):
        if (folder / prior / "raw.npz").is_file():
            devices = [prior]
            break
    count = len(request["masses_amu"]) * round(np.linalg.det(settings["force_supercell_matrix"]))
    for route_device in devices:
        route = folder / route_device
        route.mkdir(parents=True, exist_ok=True)
        task = "ef" if route_device == "cuda" else backend.CPU_FIRST_DERIVATIVE
        io._write_once(route / "execution.json", dict(device=route_device, task=task,
                       request_sha256=io._file_hash(work / "request.json"), settings_sha256=io._file_hash(folder / "settings.json")))
        if (route / "raw.npz").is_file():
            paid = _Meter(route, {}).used
            if not (route / "started.json").is_file() or paid["phonon_calls"] < 1 or paid["force_calls"] < 6*len(request["masses_amu"]):
                raise ValueError("Completed force array lacks its signed-force acquisitions and measured meter")
            return route / "raw.npz"
        if (route / "resource.json").is_file():
            continue
        try:
            if route_device == "cpu" and (device == "cuda" or count >= 512):
                _isolated_cpu(work, name, checkpoint)
            else:
                _signed(route, request, settings, checkpoint, route_device)
        except Exception as exc:
            if not _resource_failure(exc):
                raise
            io._write_once(route / "resource.json", dict(reason=f"{type(exc).__name__}: {exc}",
                           request_sha256=io._file_hash(work / "request.json"), cost=_Meter(route, {}).used))
        if (route / "raw.npz").is_file():
            return route / "raw.npz"
        if route_device == "cuda":
            import torch
            gc.collect()
            torch.cuda.empty_cache()
    return None


def _baseline(work, geometry, masses, weights, device):
    devices = _devices(device)
    for previous in ("cuda", "cpu"):
        file = work / "baseline" / previous / "baseline.npz"
        if file.is_file():
            if _Meter(file.parent, {}).used["force_calls"] < 1:
                raise ValueError("Fresh endpoint-force evidence requires a measured baseline call")
            _forces(file, geometry, masses)
            return file
    for name in devices:
        folder = work / "baseline" / name
        folder.mkdir(parents=True, exist_ok=True)
        if (folder / "resource.json").exists():
            continue
        try:
            calc = backend.make_calculator(weights, device=name)
            file = folder / "baseline.npz"
            native._baseline(geometry, np.asarray(masses), calc, file, _Meter(folder, {}))
            _forces(file, geometry, masses)
            return file
        except Exception as exc:
            if not _resource_failure(exc):
                raise
            io._write_once(folder / "resource.json", dict(reason=f"{type(exc).__name__}: {exc}", cost=_Meter(folder, {}).used,
                           request_sha256=io._file_hash(work / "request.json")))
    return None


def _native_mesh(work, name, request, settings, raw, baseline):
    directory = work / name
    geometry, masses = request["geometry"], request["masses_amu"]
    protocol = io._file_hash(directory / "settings.json")
    matrix, _, coarse, fine = native._layout(geometry, settings)
    output, proof_file = directory / "measurements.npz", directory / "native.json"
    if proof_file.is_file():
        proof = io._read(proof_file)
        if (proof["raw"] != _pin(work, raw) or proof["baseline"] != _pin(work, baseline)
                or proof["measurements"] != _pin(work, output) or proof["settings_sha256"] != protocol):
            raise ValueError("A native mesh archive or its measured input has changed")
        return proof
    ph = native._phonon(geometry, np.asarray(masses), matrix, settings)
    with np.load(raw, allow_pickle=False) as ar:
        if not np.array_equal(ar["ifc_supercell_matrix"], matrix):
            raise ValueError("Signed archive has the wrong physical force-cell dimensions")
        ph.force_constants = ar["compact_fc_conditioned_ev_a2"].copy()
    reason = None
    try:
        native._measure_meshes(ph, native._site_order(geometry, ph), native._load_npz(baseline), settings, coarse, fine,
                               request["geometry_sha256"], protocol, output)
    except ValueError as exc:
        if not output.exists() or failure_kind(exc) != "numerical":
            raise
        reason = str(exc)
    with np.load(output, allow_pickle=False) as ar:
        projection = _translation_projection(ar, len(masses))
        count = sum(k.startswith("mesh_") and k.endswith("_grid") for k in ar.files)
        minima = []
        for i in range(count):
            grid, f, q, branch, *_ = _mesh_minimum(ar, i, len(masses), projection)
            minima.append(dict(grid=grid.tolist(), minimum_frequency_thz=f, q=list(q), branch=branch))
        try:
            _, _, _, borderline, _ = _converged_minimum(ar, len(masses))
        except ValueError as exc:
            if failure_kind(exc) != "numerical":
                raise
            reason, borderline = str(exc), None
    proof = dict(raw=_pin(work, raw), measurements=_pin(work, output), baseline=_pin(work, baseline),
                 settings_sha256=protocol, matrix=matrix.tolist(), coarse_grid=coarse.tolist(), fine_grid=fine.tolist(),
                 meshes=minima, converged=reason is None, borderline=borderline, reason=reason)
    io._write_once(proof_file, proof)
    return proof


def _dense_cell(work, name, request, settings, baseline, native_proof, grid, progress):
    output = work / name / ("dense-" + "x".join(map(str,grid)) + ".json")
    identity = dict(request=_pin(work, work / "request.json"), native=_pin(work, work / name / "native.json"),
                    grid=grid.tolist(), checker_sha256=ranges.IMPLEMENTATION_SHA256,
                    fourier_sha256=dense.IMPLEMENTATION_SHA256)
    if output.is_file():
        measured = io._read(output)
        if (measured["identity"] != identity or measured["audit_sha256"] != io._fingerprint(measured["cell"])):
            raise ValueError("Archived relaxed-endpoint spectrum differs from its signed inputs")
        return measured["cell"], _pin(work, output)
    arrays = native._load_npz(baseline)
    info = {k:native_proof[k] for k in ("raw", "measurements", "coarse_grid", "fine_grid")}
    info.update(name=name, ifc_supercell_matrix=native_proof["matrix"],
                max_force_ev_a=float(np.linalg.norm(arrays["forces_ev_a"], axis=1).max()))
    cell = ranges.Cell(work,settings,request["geometry"],arrays,info)
    result = ranges._evaluate(cell, grid, _policy()["frequency_floor_thz"], progress)
    result.update(original_finest_min_frequency_thz=native_proof["meshes"][-1]["minimum_frequency_thz"],
                  original_borderline=native_proof["borderline"], native_converged=native_proof["converged"],
                  native_minima=[item["minimum_frequency_thz"] for item in native_proof["meshes"]])
    io._write_once(output, dict(identity=identity, cell=result, audit_sha256=io._fingerprint(result)))
    return result, _pin(work, output)


def _endpoint_decision(cells, fmax, policy):
    floor = policy["frequency_floor_thz"]
    if fmax is not None and fmax > policy["force_tolerance_ev_a"]:
        return "nonstationary", "fresh_endpoint_force_above_tolerance"
    if len(cells) < 2:
        return "resource_unresolved", "one_or_both_force_cells_unavailable"
    values = [cell["minimum_frequency_thz"] for cell in cells]
    if (values[0] < floor) != (values[1] < floor):
        return "real_space_conflict", "force_cells_on_opposite_sides_of_floor"
    if min(values) < floor:
        return "residual_instability", "both_dense_force_cells_have_below_floor_modes"
    if not all(cell["native_converged"] for cell in cells):
        return "inconclusive", "native_mesh_convergence"
    if any(min(cell["native_minima"]) < floor for cell in cells):
        return "inconclusive", "native_grid_below_floor"
    dense_verdict = dense.decide(cells, io._read(dense.PACKAGED_POLICY))
    if dense_verdict != "qualified":
        return "inconclusive", dense_verdict
    status, reason = ranges.decide(cells, "target", policy)
    return status, reason


def _record_cell_failure(work, name, phase, error):
    """Keep signed work and its registered numerical or allocator failure."""
    kind = "resource" if _resource_failure(error) else failure_kind(error)
    if kind not in ("numerical", "resource"):
        raise error
    directory = work / name
    files = [*sorted(directory.glob("*/raw.npz")), *sorted(directory.glob("*/force-*.npy"))]
    if (directory / "measurements.npz").exists():
        files.append(directory / "measurements.npz")
    record = dict(request_sha256=io._file_hash(work / "request.json"), phase=phase,
                  reason=f"{type(error).__name__}: {error}", measured=[_pin(work, f) for f in files])
    io._write_once(directory / (kind + ".json"),record)


def _existing_cell_failure(work, name):
    for kind in ("numerical", "resource"):
        path = work / name / (kind + ".json")
        if path.is_file():
            record = io._read(path)
            if record["request_sha256"] != io._file_hash(work / "request.json") or failure_kind(record["reason"]) != kind:
                raise ValueError("The force-cell failure differs from its acquisition")
            for item in record["measured"]:
                _artifact(work, item)
            return True
    return False


def _large_settings(policy):
    settings = backend.settings(supercell=policy["larger_force_cell"], mesh=[8]*3, fine_mesh=[16]*3,
                                allow_independent=False, step=policy["displacement_angstrom"])
    if sha256(native._json_bytes(settings)).hexdigest() != policy["native_larger_settings_sha256"]:
        raise ValueError("Independent geometry settings do not reproduce the registered 4³ protocol")
    return settings


def qualify_relaxed_endpoint(geometry, masses_amu, *, work, settings_path, engine_checkpoint, device="cuda", progress=True):
    """Verify the exact relaxed geometry on both force cells and the common dense mesh."""
    if device not in ("cpu","cuda"):
        raise ValueError("Choose cpu or cuda for pinned CHGNet qualification")
    work, settings_path, weights = Path(work).resolve(), Path(settings_path).resolve(), Path(engine_checkpoint).resolve()
    protocol, policy = io._file_hash(settings_path), _policy()
    pins = dict(dense_q_qualification=dense_q_policy(chgnet_engine(),protocol),
                force_cell_qualification=force_cell_policy(chgnet_engine(),protocol))
    if protocol != policy["reference_protocol"] or io._file_hash(weights) != policy["checkpoint_sha256"] or not all(pins.values()):
        raise ValueError("The relaxed study requires the frozen CHGNet weights, protocol and qualification policies")
    geom = dict(species=list(geometry["species"]), fractional_coordinates=np.asarray(geometry["fractional_coordinates"],float).tolist(),
                lattice_columns_angstrom=np.asarray(geometry["lattice_columns_angstrom"],float).tolist())
    masses = native._array(masses_amu,(len(geom["species"]),),"mapped isotope masses").tolist()
    if not all(v > 0 for v in masses):
        raise ValueError("Expected positive mapped isotope masses")
    request = dict(geometry=geom, geometry_sha256=geometry_sha256(geom), masses_amu=masses, stage=STAGE,
                   reference_engine=chgnet_engine(), reference_protocol=protocol, **pins)
    with physics_session(), io._exclusive(work / ".endpoint.lock"):
        before = _cost(work)
        if not (work / "request.json").exists() and any((work / s).exists() for s in ("primary","larger","baseline")):
            raise ValueError("Existing relaxed-endpoint force work lacks its original frozen geometry request")
        io._write_once(work / "request.json", request)
        baseline = _baseline(work,geom,masses,weights,device)
        configs = {"primary":native._read_settings(settings_path), "larger":_large_settings(policy)}
        fmax, native_proofs, cells, evidence = None, {}, {}, {}
        if baseline:
            fmax = float(np.linalg.norm(_forces(baseline,geom,masses),axis=1).max())
            for name, settings in configs.items():
                if _existing_cell_failure(work,name):
                    if (work / name / "native.json").is_file():
                        native_proofs[name] = io._read(work / name / "native.json")
                    continue
                try:
                    raw = _acquire(work,name,request,settings,weights,device)
                    if raw:
                        native_proofs[name] = _native_mesh(work,name,request,settings,raw,baseline)
                except Exception as exc:
                    _record_cell_failure(work,name,"force_or_native_mesh",exc)
            finest = [np.array(pr["meshes"][-1]["grid"],dtype=int) for pr in native_proofs.values()]
            if finest:
                grid = np.maximum(policy["mesh_minimum_per_axis"],policy["mesh_finest_multiplier"]*np.max(finest,axis=0))
                for name, native_proof in native_proofs.items():
                    if _existing_cell_failure(work,name):
                        continue
                    try:
                        cells[name], evidence[name] = _dense_cell(work,name,request,configs[name],baseline,native_proof,grid,progress)
                    except Exception as exc:
                        _record_cell_failure(work,name,"dense_mesh",exc)
        status, reason = _endpoint_decision(list(cells.values()),fmax,policy)
        numerical_evidence = [_pin(work,p) for p in sorted(work.glob("*/numerical.json"))]
        if status == "resource_unresolved" and numerical_evidence:
            status, reason = "inconclusive", "numerical_force_cell_failure"
        def minimum(name):
            return cells[name]["minimum_frequency_thz"] if name in cells else None
        witnesses = {name:bool(min([c["minimum_frequency_thz"],c["half_mesh"]["minimum_frequency_thz"],
                                    *c["native_minima"]]) < policy["frequency_floor_thz"]) for name,c in cells.items()}
        for name, pr in native_proofs.items():
            if name not in witnesses and any(m["minimum_frequency_thz"] < policy["frequency_floor_thz"] for m in pr["meshes"]):
                witnesses[name] = True
        endpoint = dict(format="pusher-relaxed-phonon-qualification-v1", stage=STAGE, geometry_sha256=request["geometry_sha256"],
                        reference_protocol=protocol, reference_engine=chgnet_engine(), **pins, request=_pin(work,work/"request.json"),
                        endpoint_qualified=status=="qualified", status=status, reason=reason, max_force_ev_a=fmax,
                        stationary=fmax is not None and fmax<=policy["force_tolerance_ev_a"], primary_min_frequency_thz=minimum("primary"),
                        larger_min_frequency_thz=minimum("larger"), min_frequency_thz=min((c["minimum_frequency_thz"] for c in cells.values()), default=None),
                        primary_below_floor_witness=witnesses.get("primary"), larger_below_floor_witness=witnesses.get("larger"),
                        spectral_evidence=evidence, force_baseline=_pin(work,baseline) if baseline else None, cost=_cost(work),
                        resource_evidence=[_pin(work,p) for p in sorted([*work.glob("*/*/resource.json"),*work.glob("*/resource.json")])])
        if len(cells) < 2:
            endpoint["unavailable_force_cells"] = [name for name in configs if name not in cells]
        if numerical_evidence:
            endpoint["numerical_evidence"] = numerical_evidence
        io._write_once(work / "endpoint.json", endpoint)
        return dict(endpoint, endpoint_evidence=_pin(work, work / "endpoint.json"),
                    incremental_cost=_difference(before, endpoint["cost"]))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run the isolated, memory-limited exact CPU force derivative")
    parser.add_argument("--cpu-signed", required=True, nargs=3, metavar=("WORK", "COMPONENT", "CHECKPOINT"))
    work, component, checkpoint = parser.parse_args().cpu_signed
    if component not in ("primary","larger"):
        parser.error("Expected a primary or larger force-cell acquisition")
    _cpu_child(Path(work),component,Path(checkpoint))
