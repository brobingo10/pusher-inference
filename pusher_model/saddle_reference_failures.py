"""Distinguish measured numerical or memory limits from incomplete reference execution."""
import hashlib
import json
from pathlib import Path
import re
import zipfile


MESH_FAILURES = {
    "ValueError: The soft minimum has not converged to 0.02 THz",
    "ValueError: The two finest meshes disagree on refinement, Γ modes or stability",
    "ValueError: Independent force supercell disagrees on the borderline soft mode",
    "ValueError: Inconclusive Γ translation overlaps or acoustic frequencies",
    "ValueError: Mesh contains no nontranslational frequency",
    "ValueError: No pair of converged reference meshes",
    "ValueError: Borderline spectrum needs a larger independent force supercell",
    "ValueError: Borderline curvature needs independent force-supercell evidence",
}
LINALG_FAILURES = {"LinAlgError: Eigenvalues did not converge", "LinAlgError: SVD did not converge", "LinAlgError: Singular matrix"}


class ReferenceExecutionError(RuntimeError):
    """A calculation has no terminal physical disposition."""


def checked_oom(event, start, kind, case_id):
    """Bind a systemd OOM verdict to the exact case, worker and bounded cgroup."""
    limits = start["host_limits"]
    if not (event["kind"] == kind and event["case_id"] == start["case_id"] == case_id and event["result"] == "oom-kill"
            and isinstance(event["unit"], str) and event["unit"].endswith(".service")
            and event["unit"] in Path(limits["cgroup"]).parts
            and re.fullmatch("[0-9a-fA-F]{32}", event["invocation_id"])
            and event["invocation_id"] == start["systemd_invocation_id"]
            and type(event["memory_max_bytes"]) is int and 0 < limits["memory_max"] <= event["memory_max_bytes"] < limits["physical"]
            and type(event["memory_swap_max_bytes"]) is int and 0 <= limits["swap_max"] <= event["memory_swap_max_bytes"] <= 1024**3
            and str(event["exec_main_code"]).strip() and str(event["exec_main_status"]).strip()):
        raise ValueError("The systemd OOM event does not match this bounded, exact-case worker invocation")


def terminal_failure_kind(reason):
    if not isinstance(reason, str):
        return None
    if reason in MESH_FAILURES or reason in LINALG_FAILURES:
        return "numerical"
    if re.fullmatch(r"FloatingPointError: (?:overflow|underflow|divide by zero|invalid value) encountered in [a-zA-Z0-9_]+", reason):
        return "numerical"
    if reason == "CUDA out of memory" or reason.startswith(("CUDA out of memory.", "Out of memory during exact reference acquisition: ")):
        return "resource"
    kind, _, message = reason.partition(":")
    if kind in {"MemoryError", "OutOfMemoryError", "_ArrayMemoryError"}:
        return "resource"
    if kind in {"RuntimeError", "OSError"} and any(s in message.lower() for s in (
            "out of memory", "cannot allocate memory", "can't allocate memory", "std::bad_alloc")):
        return "resource"
    return None


def result_problem(result, path):
    if result.get("status") == "ok":
        return None
    reason = result.get("reason")
    kind = terminal_failure_kind(reason)
    if result.get("status") != "failed" or kind is None:
        return f"{path}: {reason or 'missing terminal measurement status'}"
    cost = result.get("cost")
    if not isinstance(cost, dict) or not {"force_calls", "phonon_calls", "relax_steps"} <= cost.keys() or any(
            type(v) is not int or v < 0 for v in cost.values()):
        return f"{path}: missing measured failure costs"
    if reason in MESH_FAILURES:
        signed = {"signed_forces_ev_a.npy", "compact_fc_conditioned_ev_a2.npy", "ifc_supercell_matrix.npy"}
        mesh = {"mesh_0_grid.npy", "mesh_1_grid.npy", "mesh_0_frequencies_thz.npy", "mesh_1_frequencies_thz.npy",
                "geometry_sha256.npy", "reference_protocol.npy"}
        assets = [("primary/raw.npz", signed), ("measurements.npz", mesh)]
        if "Independent force supercell disagrees" in reason:
            assets.extend([("independent/raw.npz", signed), ("independent-measurements.npz", mesh)])
        for name, required in assets:
            try:
                with zipfile.ZipFile(path.parent / name) as archive:
                    if required.issubset(archive.namelist()):
                        continue
            except (FileNotFoundError, zipfile.BadZipFile):
                pass
            return f"{path}: numerical failure lacks measured arrays in {name}"
    return None


def row_problem(root, row):
    """Read active receipt pointers only. Archived execution errors are historical costs."""
    status, reason = row.get("status"), row.get("reason")
    if status is not None and status not in {"pending", "accepted_saddle", "no_resolved_instability", "nonstationary",
                                              "stable", "residual_instability", "inconclusive", "inconclusive_reference",
                                              "relaxation_failed", "inconclusive_cell_budget"}:
        return f"Unrecognized collection status: {status}"
    if status in {"inconclusive", "inconclusive_reference", "relaxation_failed"} and terminal_failure_kind(reason) is None:
        return f"Unrecognized {status} reason: {reason}"
    if status == "inconclusive_cell_budget" and (not isinstance(reason, str) or not reason.startswith("Common cell exceeds ")
                                                or any(k in row for k in ("seed", "relaxation", "reference", "verification_attempts"))):
        return "Cell-budget rejection has inconsistent physical evidence"
    paths = row.get("verification_attempts", row.get("attempts", []))
    last = None
    for name in paths:
        ref = Path(name)
        if ref.is_absolute() or ".." in ref.parts:
            return f"Invalid measurement pointer: {name}"
        path = root / ref
        if not path.is_file():
            return f"Missing measurement result: {name}"
        last = json.loads(path.read_bytes())
        issue = result_problem(last, path)
        if issue:
            return issue
        if status in {"inconclusive", "inconclusive_reference"} and last["status"] != "failed":
            return f"{name}: purported failure has a completed measurement"
    if status in {"inconclusive", "inconclusive_reference"} and (last is None or last.get("reason") != reason):
        return "Inconclusive outcome differs from the last measured failure"
    if status == "inconclusive_reference" and terminal_failure_kind(reason) == "resource" and root.parent.name == "shards":
        evidence = Path(row.get("recovery_evidence", ""))
        if (row.get("failure_class") != "verified_local_resource_exhaustion" or not evidence.parts or evidence.is_absolute()
                or ".." in evidence.parts or not (root/evidence).is_file()
                or hashlib.sha256((root/evidence).read_bytes()).hexdigest() != row.get("recovery_evidence_sha256")):
            return "Expansion endpoint memory failure requires its terminal recovery record"
    if status == "relaxation_failed":
        rel = Path(row.get("relaxation", ""))
        if rel.is_absolute() or ".." in rel.parts or not (root / rel).is_file():
            return "Missing failed relaxation record"
        relaxation = json.loads((root / rel).read_bytes())
        if relaxation.get("status") != "failed" or relaxation.get("reason") != reason:
            return "Failed relaxation differs from its stored result"
    return None


def report_problems(root, audit):
    issues = {}
    for row in (*audit["families"], *audit["attempts"]):
        ident = row.get("attempt_id", row["parent_id"])
        if audit.get("complete") and row.get("status") == "pending":
            issues[ident] = "A complete audit contains a pending calculation"
        elif issue := row_problem(root, row):
            issues[ident] = issue
        elif "attempt_id" in row and row.get("status") != "pending":
            current = root / "branches" / row["parent_id"] / ident / "outcome.json"
            if not current.is_file():
                issues[ident] = "A previously audited active outcome is missing"
                continue
            live = json.loads(current.read_bytes())
            if any(live.get(k) != row.get(k) for k in ("status", "reason", "verification_attempts", "reference_sha256",
                                                        "relaxation_sha256", "recovery_evidence_sha256")):
                issues[ident] = "Active measurement disposition differs from the source audit"
    return issues


def record_execution_error(root, case, exc, *, proposal):
    """Keep error and exact meter/result pins. No terminal outcome or force file is written."""
    from collect_saddle_parents import freeze
    artifacts = []
    for pattern in ("*/cost.json", "*/result.json", "relaxation.json"):
        for path in sorted(case.glob(pattern)):
            data = path.read_bytes()
            entry = dict(path=str(path.relative_to(root)), sha256=hashlib.sha256(data).hexdigest())
            if path.name == "cost.json":
                entry["cost"] = json.loads(data)
            artifacts.append(entry)
    record = dict(format="pusher-reference-execution-error-v1", status="pending", reason=str(exc),
                  error_type=type(exc).__name__, proposal=proposal, artifacts=artifacts)
    key = hashlib.sha256(json.dumps(record, sort_keys=True).encode()).hexdigest()
    freeze(case / "execution-errors" / (key + ".json"), record)
