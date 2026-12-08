import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
import numpy as np
from . import chgnet_reference, sevennet_reference as native
from .daughter_physics import _artifact, geometry_sha256
from .reference_interruptions import CLASSIFIER_SHA256, RETRY_POLICY, failure_kind, software_interruption, terminal_failure_problem


def _cost(values):
    from .saddle_experiment import COSTS, _cost as counters
    if isinstance(values, dict) and set(values) == set(COSTS):
        cost = counters(values)
    elif isinstance(values, dict) and "by_runtime" in values:
        jobs = [_cost(c) for c in values["by_runtime"].values()]
        cost = {k: sum(c[k] for c in jobs) for k in COSTS}
        if (values["charged_force_calls"], values["charged_phonon_calls"]) != (cost["force_calls"], cost["phonon_calls"]):
            raise ValueError("Larger-cell runtime and aggregate costs disagree")
    else:
        raise ValueError("Larger-cell measurement requires actual force, phonon and relaxation counts")
    if cost["relax_steps"]:
        raise ValueError("A larger-force-cell measurement must use the exact frozen geometry")
    return cost


def _job_cost(work):
    ledger = work / "cost.json"
    return _cost(json.loads(ledger.read_bytes())) if ledger.is_file() else dict(force_calls=0, phonon_calls=0, relax_steps=0)


def _lifetime_cost(work):
    cost = _job_cost(work / "measurement")
    imported = work / "imported-larger.json"
    if imported.is_file():
        saved = json.loads(imported.read_bytes())
        receipt = _artifact(work, saved["receipt"])
        if saved["role"] == "target":
            paid = _cost(json.loads(receipt.read_bytes())["cost"])
            cost = {k: v + paid[k] for k, v in cost.items()}
    return cost


def _values_sha(values):
    return hashlib.sha256(np.ascontiguousarray(values, dtype="<f8").tobytes()).hexdigest()


def _history(work):
    """Read and verify the immutable failure chain, including usable signs from interrupted jobs."""
    from .saddle_experiment import _read
    items, archived = [], {}
    for number, path in enumerate(sorted((work / "interruptions").glob("*.json")), start=1):
        event = _read(path)
        previous = items[-1]["sha256"] if items else None
        if (path.name != f"{number:06d}.json" or event["sequence"] != number or event["previous_sha256"] != previous
                or event["reference_failure_policy"] != RETRY_POLICY or event["reference_failure_policy_sha256"] != CLASSIFIER_SHA256):
            raise ValueError("The independent force-cell interruption history changed")
        _artifact(work, event["request"])
        for sign in event["completed_signs"]:
            source = work / sign["path"]
            if source.is_file():
                _artifact(work, sign)
                continue
            # Completed acquisitions compact the individual .npy responses into their signed array.
            raw = source.parent / "raw.npz"
            if raw not in archived:
                with np.load(raw, allow_pickle=False) as data:
                    values = data["signed_forces_ev_a"]
                    archived[raw] = values.reshape(-1, *values.shape[-2:])
            index = int(source.stem.removeprefix("force-"))
            if _values_sha(archived[raw][index]) != sign["values_sha256"]:
                raise ValueError("A previously measured signed force differs in the completed force archive")
        items.append(native._entry(work, path))
    return items


def pending_repair(work):
    """Read any unresolved software interruption and lifetime costs without measuring or writing."""
    work = Path(work)
    if not (work / "interruptions").is_dir() or any((work / n).is_file() for n in ("qualification.json", "parent.json")):
        return None
    history = _history(work)
    if not history:
        return None
    latest = json.loads((work / history[-1]["path"]).read_bytes())
    cost = _lifetime_cost(work)
    if any(cost[k] < value for k, value in latest["cost"].items()):
        raise ValueError("The lifetime force-cell ledger lost charged work")
    return dict(status="pending_repair", reason=latest["reason"], phase=latest["phase"], qualified=False,
                conclusive=False, cost=cost, interruption_history=history, retry_blocked=latest.get("retry_blocked"),
                **({"evidence_problem": latest["evidence_problem"]} if "evidence_problem" in latest else {}))


def record_interruption(work, request_path, error, *, phase, runtime=None, retry_blocked=None, evidence_problem=None):
    """Append a failure under the caller's acquisition lock. Preserve its exact input and partial work."""
    from .saddle_experiment import _write_once
    work = Path(work)
    history = _history(work)
    reason = f"{type(error).__name__}: {error}"
    if retry_blocked and history:
        last = json.loads((work / history[-1]["path"]).read_bytes())
        if (last.get("retry_blocked"), last["reason"], last["cost"]) == (retry_blocked, reason, _lifetime_cost(work)):
            return pending_repair(work)
    signs = [dict(native._entry(work, p), values_sha256=_values_sha(np.load(p, allow_pickle=False)))
             for p in sorted((work / "measurement").glob("*/force-*.npy"))]
    number = len(history) + 1
    event = dict(format="pusher-range-interruption-v1", reference_failure_policy=RETRY_POLICY,
                 reference_failure_policy_sha256=CLASSIFIER_SHA256, sequence=number,
                 previous_sha256=history[-1]["sha256"] if history else None,
                 timestamp_utc=datetime.now(timezone.utc).isoformat(), request=native._entry(work, Path(request_path)),
                 phase=phase, runtime=runtime, reason=reason, cost=_lifetime_cost(work), completed_signs=signs)
    if retry_blocked:
        event["retry_blocked"] = retry_blocked
    if evidence_problem:
        event["evidence_problem"] = evidence_problem
    _write_once(work / "interruptions" / f"{number:06d}.json", event)
    return pending_repair(work)


def _resource_routes(work, request_sha, cost):
    """Verify each route's exhausted execution, initial/final cumulative counters and request binding."""
    from .saddle_experiment import _read
    evidence = []
    for path in sorted(work.glob("*/resource-failure.json")):
        record = _read(path)
        start = _read(_artifact(work, record["route_start"]))
        start_cost, end_cost = _cost(start["cost"]), _cost(record["end_cost"])
        runtime = {k: record[k] for k in ("device", "signed_force_task")}
        if (record["request_sha256"] != request_sha or start["request_sha256"] != request_sha
                or start["runtime"] != runtime or _read(path.parent / "execution.json") != runtime
                or failure_kind(record["reason"]) != "resource" or record["start_cost"] != start_cost
                or any(not start_cost[k] <= end_cost[k] <= cost[k] for k in cost)):
            raise ValueError("A resource-limited larger-force-cell route differs from its frozen runtime or lifetime charges")
        evidence.append(native._entry(work, path))
    return evidence


def _verify_job_routes(work, job):
    checked = _resource_routes(work, job["request_sha256"], job["cost"])
    if job.get("resource_route_evidence") != checked:
        raise ValueError("The larger-force-cell result identifies different resource-limited routes")
    if job["status"] == "resource_unresolved":
        routes = [json.loads((work / e["path"]).read_bytes()) for e in checked]
        keys = ("device", "signed_force_task")
        if {tuple(r[k] for k in keys) for r in routes} != {tuple(r[k] for k in keys) for r in job["applicable_runtimes"]}:
            raise ValueError("The independent measurement has no recorded resource limit for an applicable runtime")


def _acquire(reference, geometry, label, work, checkpoint, device, budget, policy, retry_software=False):
    """Reuse the measured baseline and resume individual signed displacements under one cumulative meter."""
    from .saddle_experiment import _file_hash, _read, _write_bytes_once, _write_once
    n = len(geometry["species"])
    work.mkdir(parents=True, exist_ok=True)
    src = _read(reference)
    base = next(item for item in src["raw_outputs"] if item["path"] == "baseline.npz")
    baseline_path = _artifact(reference.parent, base)
    masses = np.asarray(label.masses_amu)
    settings = chgnet_reference.settings(supercell=policy["larger_force_cell"], mesh=[8,8,8], fine_mesh=[16,16,16],
                                          allow_independent=False, step=policy["displacement_angstrom"])
    request = dict(stage=label.stage, geometry_sha256=label.geometry_sha256, masses_amu=masses.tolist(),
                   source_receipt_sha256=label.receipt_sha256, reference_protocol=policy["native_larger_settings_sha256"],
                   reference_engine=label.reference_engine, baseline_sha256=base["sha256"])
    if retry_software:
        request.update(reference_failure_policy=RETRY_POLICY, reference_failure_policy_sha256=CLASSIFIER_SHA256)
    _write_once(work / "request.json", request)
    _write_bytes_once(work / "settings.json", native._json_bytes(settings))
    if _file_hash(work / "settings.json") != request["reference_protocol"]:
        raise ValueError("Independent force-cell settings differ from the registered extension protocol")
    _write_bytes_once(work / "baseline.npz", baseline_path.read_bytes())
    result_path = work / "result.json"
    if result_path.is_file():
        result = _read(result_path)
        if (result["request_sha256"] != _file_hash(work / "request.json") or result["cost"] != _job_cost(work)
                or result["status"] not in ("complete", "resource_unresolved", "budget_exhausted", "calculation_failed")):
            raise ValueError("Stored force-cell outcome differs from its exact request or calculator ledger")
        if result["status"] == "complete":
            _artifact(work, result["receipt"])
        if retry_software:
            _verify_job_routes(work, result)
        return result
    if checkpoint is None:
        return None
    if _file_hash(checkpoint) != label.reference_engine["checkpoint_sha256"]:
        raise ValueError("The larger-cell job requires the original CHGNet checkpoint")
    meter = native._Meter(work, budget)
    matrix = np.diag(policy["larger_force_cell"])
    ph = native._phonon(geometry, masses, matrix, settings)
    order = native._site_order(geometry, ph)
    if not np.array_equal(ph.primitive.masses[order], masses):
        raise ValueError("The independent force cell changed site masses")
    devices = [str(device), "cpu"] if str(device).startswith("cuda") else [str(device)]
    runtimes = [(name, task) for name in devices for task in (None, "ef")]
    if "cpu" in devices:
        runtimes.append(("cpu", chgnet_reference.CPU_FIRST_DERIVATIVE))
    def directory(runtime):
        name, task = runtime
        return work / (f"{name}-{task}" if task else name)
    # A committed force archive is device-independent. Recover it first after an interruption.
    for path in sorted(work.glob("*/raw.npz")):
        execution = _read(path.parent / "execution.json")
        runtime = (execution["device"], execution["signed_force_task"])
        if directory(runtime) != path.parent:
            raise ValueError("Signed force archive differs from its recorded runtime directory")
        if runtime not in runtimes:
            runtimes.append(runtime)
    runtimes.sort(key=lambda runtime: not (directory(runtime) / "raw.npz").is_file())
    errors = []
    request_sha = _file_hash(work / "request.json")
    if retry_software:
        _resource_routes(work, request_sha, meter.used)
    for backend_device, task in runtimes:
        # Never mix signs across execution modes. EF omits stress only on the displaced structures.
        runtime = dict(device=backend_device, signed_force_task=task)
        signed = directory((backend_device, task))
        signed.mkdir(exist_ok=True)
        _write_once(signed / "execution.json", runtime)
        route_start = signed / "route-start.json"
        if retry_software:
            if not route_start.is_file():
                _write_once(route_start, dict(request_sha256=request_sha, runtime=runtime, cost=dict(meter.used)))
            origin = _read(route_start)
            if origin["request_sha256"] != request_sha or origin["runtime"] != runtime:
                raise ValueError("The larger-force-cell route started on another request or runtime")
        exhausted = signed / "resource-failure.json"
        if exhausted.is_file():
            status = "resource_unresolved"
            continue
        try:
            calc = None
            if not (signed / "raw.npz").is_file():
                done = sum((signed / f"force-{i:05d}.npy").is_file() for i in range(6*n))
                meter.check(force_calls=6*n-done, phonon_calls=int(not (signed / "started.json").is_file()))
                calc = chgnet_reference.make_calculator(checkpoint, device=backend_device)
            raw = native._signed_ifcs(ph, calc, signed, settings["displacement_angstrom"], meter, signed_force_task=task)
        except Exception as exc:
            reason = str(exc)
            error = dict(**runtime, reason=reason or type(exc).__name__)
            if retry_software:
                error["reason"] = f"{type(exc).__name__}: {exc}"
                if software_interruption(exc):
                    return record_interruption(work.parent, work / "request.json", exc, phase="larger_force_measurement", runtime=runtime)
                kind = failure_kind(exc)
                if kind == "numerical":
                    problem = terminal_failure_problem(dict(status="failed", reason=error["reason"], cost=dict(meter.used)), work / "result.json")
                    if problem:
                        return record_interruption(work.parent, work / "request.json", exc, phase="larger_force_measurement",
                                                   runtime=runtime, evidence_problem=problem)
            elif isinstance(exc, ValueError) and "budget" in reason:
                kind = "budget"
            elif isinstance(exc, (MemoryError, RuntimeError)):
                kind = "resource" if isinstance(exc, MemoryError) or any(s in reason.lower() for s in (
                    "out of memory", "cannot allocate memory", "can't allocate memory", "bad_alloc", "defaultcpuallocator")) else "numerical"
            else:
                raise
            if kind == "budget":
                if retry_software and _history(work.parent):
                    return record_interruption(work.parent, work / "request.json", exc, phase="larger_force_measurement",
                                               runtime=runtime, retry_blocked="budget_exhausted")
                errors.append(error)
                status = "budget_exhausted"
                break
            if kind == "resource":
                if retry_software:
                    error.update(request_sha256=request_sha, start_cost=origin["cost"], end_cost=dict(meter.used),
                                 route_start=native._entry(work, route_start))
                _write_once(exhausted, error)
                status = "resource_unresolved"
                continue
            errors.append(error)
            status = "calculation_failed"
            break
        receipt = dict(format="pusher-range-raw-v1", **request, range_policy_sha256=_policy_sha(),
                       baseline=native._entry(work, work/"baseline.npz"), settings=native._entry(work, work/"settings.json"),
                       raw=native._entry(work, raw), force_supercell_matrix=matrix.tolist(),
                       displacement_angstrom=settings["displacement_angstrom"], signed_positions=6*n,
                       execution=runtime, cost=dict(meter.used), request_sha256=_file_hash(work/"request.json"))
        _write_once(work/"receipt.json", receipt)
        status = "complete"
        break
    prior_errors = [_read(p) for p in sorted(work.glob("*/resource-failure.json"))]
    result = dict(status=status, cost=dict(meter.used), attempts=prior_errors + errors, request_sha256=_file_hash(work/"request.json"))
    if retry_software:
        result["applicable_runtimes"] = [dict(device=name, signed_force_task=task) for name, task in runtimes]
        result["resource_route_evidence"] = _resource_routes(work, request_sha, result["cost"])
        _verify_job_routes(work, result)
    if status == "complete":
        result["receipt"] = native._entry(work, work/"receipt.json")
    _write_once(result_path, result)
    return result


def _policy_sha():
    from .force_cell_qualification import POLICY_SHA256
    return POLICY_SHA256


def evaluate_range_source(reference, geometry, label, work, *, role, dense_evidence=None, donor=None, donor_sha256=None,
                          checkpoint=None, device="cpu", budget=None, evidence=None, expected_sha256=None, retry_software=False):
    """Return an exact decision, a pending_repair record or None for work still to be requested."""
    from contextlib import nullcontext
    from .saddle_experiment import _exclusive
    lock = nullcontext() if expected_sha256 is not None else _exclusive(Path(work) / "range.lock")
    with lock:
        return _evaluate(reference, geometry, label, work, role, dense_evidence, donor, donor_sha256, checkpoint,
                         device, budget, evidence, expected_sha256, retry_software)


def _evaluate(reference, geometry, label, work, role, dense_evidence, donor, donor_sha256, checkpoint, device,
              budget, evidence, expected_sha256, retry_software):
    from . import saddle_range_check as checker
    from .force_cell_qualification import _policy, read_published_proof, verify_force_cell_artifacts
    from .saddle_experiment import _file_hash, _read, _write_once
    work, reference = Path(work).resolve(), Path(reference).resolve()
    replay = expected_sha256 is not None
    if not replay:
        work.mkdir(parents=True, exist_ok=True)
    policy = _policy()
    if (_file_hash(reference) != label.receipt_sha256 or geometry_sha256(geometry) != label.geometry_sha256
            or label.reference_protocol != policy["reference_protocol"]
            or role == "parent" and label.stage != "reference" or role == "target" and label.stage != "as_emitted"):
        raise ValueError("The larger-cell study source differs from its pinned role, stage or geometry")
    proof_path = work / "qualification.json"
    previous = None
    if replay and (evidence is None or Path(evidence).resolve() != proof_path):
        raise ValueError("Read-only replay requires the pinned decision for this source and attempt")
    if evidence is not None or proof_path.is_file():
        imported = Path(evidence).resolve() if evidence is not None else proof_path
        if expected_sha256 is not None and _file_hash(imported) != expected_sha256:
            raise ValueError("Stored larger-cell study evidence changed")
        header = _read(imported)
        if header["format"] == "pusher-study-force-cell-v1":
            if imported != proof_path:
                raise ValueError("Import the larger-cell measurement receipt to create an attempt-local decision")
            previous = header
            for key in ("numeric", "measurement_result"):
                if header.get(key) is not None:
                    _artifact(work, header[key])
            if header["acquisition"] == "external" and header["larger"] is not None:
                donor, donor_sha256 = header["larger"]["path"], header["larger"]["sha256"]
        elif header["format"] in ("pusher-range-raw-v1", "pusher-daughter-reference-v1"):
            donor, donor_sha256 = imported, _file_hash(imported)
        else:
            raise ValueError("Expected an exact larger-force-cell measurement or a saved study decision")
    request = dict(role=role, stage=label.stage, geometry_sha256=label.geometry_sha256, source_sha256=label.receipt_sha256,
                   source=str(reference), policy_sha256=_policy_sha(), dense_sha256=_file_hash(dense_evidence) if dense_evidence else None)
    request_path = work / "qualification-request.json"
    if retry_software:
        frozen = dict(request, reference_failure_policy=RETRY_POLICY, reference_failure_policy_sha256=CLASSIFIER_SHA256,
                      reference_engine=label.reference_engine, reference_protocol=label.reference_protocol, masses_amu=list(label.masses_amu))
        if replay:
            if _read(request_path) != frozen:
                raise ValueError("The interrupted-force-cell request differs from its exact geometry or rules")
        else:
            _write_once(request_path, frozen)
        _history(work)
        imported = work / "imported-larger.json"
        if imported.is_file():
            receipt = _read(imported)["receipt"]
            if donor is not None and (Path(donor).resolve() != Path(receipt["path"]) or donor_sha256 != receipt["sha256"]):
                raise ValueError("Cannot change the larger force archive used by a previously requested measurement")
            donor, donor_sha256 = _artifact(work, receipt), receipt["sha256"]
    # Only an existing 4³ cell bound to this immutable original receipt can make a fresh target's extra cost zero.
    embedded = "independent_supercell" in _read(reference)
    if donor is not None and Path(donor).resolve() == work / "measurement/receipt.json":
        if _file_hash(donor) != donor_sha256:
            raise ValueError("Local independent measurement differs from the requested receipt")
        donor = None
    if embedded and donor is not None and Path(donor).resolve() != reference:
        raise ValueError("The original receipt already binds its larger-force-cell measurement")
    job = None
    cost = dict(force_calls=0, phonon_calls=0, relax_steps=0)
    if embedded and (donor is None or Path(donor).resolve() == reference):
        larger, acquisition = None, "embedded"
    elif donor is None:
        acquisition = "measured"
        if checkpoint is None and not (work / "measurement/result.json").is_file():
            if previous is not None:
                raise ValueError("Missing previously committed force-cell measurement")
            return pending_repair(work) if retry_software else None
        if replay:
            job = _read(_artifact(work, previous["measurement_result"]))
            if (job["cost"] != _job_cost(work / "measurement")
                    or job["request_sha256"] != _file_hash(work / "measurement/request.json")):
                raise ValueError("Independent force-cell request or lifetime cost changed after measurement")
            if retry_software:
                _verify_job_routes(work / "measurement", job)
        else:
            try:
                job = _acquire(reference, geometry, label, work/"measurement", checkpoint, device, budget, policy, retry_software)
            except (ImportError, NameError, AttributeError, TypeError, RuntimeError) as exc:
                if retry_software and software_interruption(exc):
                    return record_interruption(work, request_path, exc, phase="larger_force_setup", runtime=dict(device=str(device)))
                raise
            if job["status"] == "pending_repair":
                return job
        cost = job["cost"]
        larger = _artifact(work/"measurement", job["receipt"]) if job["status"] == "complete" else None
    else:
        acquisition, larger = "external", Path(donor).resolve(strict=True)
        if donor_sha256 is None or _file_hash(larger) != donor_sha256:
            raise ValueError("Independent force-cell receipt differs from its supplied digest")
        source = _read(larger)
        external_cost = _cost(source["cost"])
        cost = _job_cost(work / "measurement")
        if role == "target":
            if external_cost["force_calls"] < 1 or external_cost["phonon_calls"] < 1:
                raise ValueError("A separate as-emitted confirmation requires its actual independent calculator costs")
            cost = {k: v + external_cost[k] for k, v in cost.items()}
        if retry_software and not replay:
            _write_once(work / "imported-larger.json", dict(role=role, receipt=dict(path=str(larger), sha256=donor_sha256)))
    proof = dict(format="pusher-study-force-cell-v1", **request, acquisition=acquisition, cost=cost,
                 larger=dict(path=str(larger), sha256=_file_hash(larger)) if larger is not None else None,
                 measurement_result=native._entry(work, work/"measurement/result.json") if job else None)
    if job and job["status"] != "complete":
        status = "inconclusive" if job["status"] == "calculation_failed" else "resource_unresolved"
        reason = job["status"]
        numeric, minimum = None, None
    else:
        numeric = work / "numeric.json"
        if replay:
            result = read_published_proof(numeric, previous["numeric"]["sha256"], label, role=role, dense_sha256=request["dense_sha256"])
            verify_force_cell_artifacts(reference, larger or reference, label, result)
        else:
            cache = work / "cache"
            if any(cache.resolve().is_relative_to(p.parent) for p in (reference, larger) if p is not None):
                cache = None
            try:
                result = checker.check_range(reference, larger, geometry, role=role, expected_sha256=label.receipt_sha256,
                                             expected_stage=label.stage, expected_larger_sha256=proof["larger"]["sha256"] if larger else None,
                                             dense_evidence=dense_evidence, expected_dense_sha256=request["dense_sha256"],
                                             policy_path=checker.PACKAGED_POLICY, expected_policy_sha256=_policy_sha(), cache_dir=cache)
            except Exception as exc:
                if retry_software and software_interruption(exc):
                    return record_interruption(work, request_path, exc, phase="larger_force_qualification")
                raise
            if result["status"] == "pending":
                return None
            _write_once(numeric, result)
            read_published_proof(numeric, _file_hash(numeric), label, role=role, dense_sha256=request["dense_sha256"])
        status, reason = result["status"], result["reason"]
        minimum = result["minimum_frequency_thz"]
    proof.update(status=status, reason=reason, minimum_frequency_thz=minimum,
                 numeric=native._entry(work, numeric) if numeric else None)
    events = _history(work) if retry_software else []
    if events:
        proof["interruption_history"] = events
    if replay:
        if proof != previous:
            raise ValueError("Stored force-cell decision differs from its exact measurement and cost evidence")
    else:
        _write_once(proof_path, proof)
    measured_larger = (larger or reference) if numeric else None
    return dict(evidence=str(proof_path), evidence_sha256=_file_hash(proof_path), status=status, reason=reason,
                outcome=reason if status == "inconclusive" else status, qualified=status == "qualified",
                conclusive=status in ("qualified", "real_space_instability"), minimum_frequency_thz=minimum, cost=cost,
                larger_receipt=str(measured_larger) if measured_larger else None, larger_receipt_sha256=_file_hash(measured_larger) if measured_larger else None,
                numeric_evidence=str(numeric) if numeric else None, numeric_evidence_sha256=proof["numeric"]["sha256"] if numeric else None,
                **({"interruption_history": events} if events else {}))
