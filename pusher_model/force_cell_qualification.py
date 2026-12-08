import json
from pathlib import Path
from .daughter_physics import _artifact, _canonical, _digest, chgnet_engine
from .endpoint_qualification import CHECKER_SHA256 as DENSE_CHECKER_SHA256, POLICY_SHA256 as DENSE_POLICY_SHA256


POLICY_SHA256 = "ff4a7bb209dd4a71d3696b6f6fe0f2976d233c52813086607847b3baf98a2576"


CHECKER_SHA256 = "28efcba6938df0fcfbe242ffd42e22699aeb45b494c5743e665a5344bcd6e995"


def _policy():
    from . import saddle_range_check as checker
    data = checker.PACKAGED_POLICY.read_bytes()
    if _digest(data) != POLICY_SHA256 or checker.IMPLEMENTATION_SHA256 != CHECKER_SHA256:
        raise ValueError("Packaged larger-force-cell policy or checker differs from the registered Phase 1 release")
    return json.loads(data)


def force_cell_policy(engine, protocol, previous=None):
    if previous is not None and "force_cell_qualification" not in previous:
        return None
    pin = None
    if engine == chgnet_engine() and protocol == _policy()["reference_protocol"]:
        pin = dict(policy_sha256=POLICY_SHA256, implementation_sha256=CHECKER_SHA256)
    if previous is not None and (pin is None or previous["force_cell_qualification"] != pin):
        raise ValueError("The force-cell qualification differs from the frozen study policy")
    return pin


def read_published_proof(path, sha, label, *, role, dense_sha256=None):
    """Verify Phase 1's signed numerical result against its exact source and preregistered decision."""
    from . import saddle_range_check as checker
    data = Path(path).read_bytes()
    if _digest(data) != sha:
        raise ValueError("Larger-force-cell evidence SHA-256 mismatch")
    result = json.loads(data)
    identity = result["identity"]
    cells = result["cells"]
    prior = result.get("original_dense")
    if role == "target":
        if (not label.stable or not prior or prior.get("qualified") is not True or prior.get("policy_sha256") != DENSE_POLICY_SHA256
                or dense_sha256 is None or prior.get("evidence_sha256") != dense_sha256):
            raise ValueError("Larger-force-cell target proof differs from its exact qualified dense-q evidence")
    elif role != "parent" or not label.stationary or label.stable or label.stage != "reference" or prior is not None:
        raise ValueError("Larger-force-cell parent proof requires its stationary saddle reference")
    policy = _policy()
    status, reason = checker.decide(cells, role, policy)
    common = dict(role=role, stage=label.stage, conflict_only=False, reference_sha256=label.receipt_sha256, geometry_sha256=label.geometry_sha256,
                  policy_sha256=POLICY_SHA256, original_dense=prior)
    matches = dict(**common, format="pusher-real-space-qualification-v1", source_receipt_sha256=label.receipt_sha256,
                   reference_engine=label.reference_engine, reference_protocol=label.reference_protocol, status=status,
                   original_stable=label.stable, original_stationary=label.stationary,
                   original_min_frequency_thz=label.min_frequency_thz, original_max_force_ev_a=label.max_force_ev_a,
                   reason=reason, decision=status, minimum_frequency_thz=min((c["minimum_frequency_thz"] for c in cells), default=None))
    id_fields = dict(**common, implementation_sha256=CHECKER_SHA256, dense_checker_sha256=DENSE_CHECKER_SHA256)
    if (any(result.get(k) != v for k, v in matches.items()) or any(identity.get(k) != v for k, v in id_fields.items())
            or result.get("cache_key") != _digest(_canonical(identity))
            or result.get("audit_sha256") != _digest(_canonical({k:v for k,v in result.items() if k != "audit_sha256"}))
            or result.get("qualified") is not (status == "qualified")
            or label.reference_engine != chgnet_engine() or label.reference_protocol != policy["reference_protocol"]):
        raise ValueError("Larger-force-cell evidence disagrees with the source, numerical checker or registered decision")
    if status != "pending":
        sizes = (policy["primary_force_cell"], policy["larger_force_cell"])
        for actual, declared, dimensions in zip(cells, identity["force_cells"], sizes, strict=True):
            matrix = [[size if i == j else 0 for j, size in enumerate(dimensions)] for i in range(3)]
            if (actual["ifc_supercell_matrix"] != matrix or any(actual.get(k) != v for k,v in declared.items())
                    or actual["geometry_sha256"] != label.geometry_sha256 or actual["stage"] != label.stage):
                raise ValueError("Larger-force-cell proof identifies a different force archive, stage or geometry")
        if cells[0]["receipt_sha256"] != label.receipt_sha256 or cells[1]["receipt_sha256"] != result["larger_receipt_sha256"]:
            raise ValueError("Original or larger receipt digest differs between the paired force cells")
    return result


def verify_force_cell_artifacts(reference, larger, label, proof):
    """Check each measured force cell's settings, baseline, signed force archive and native spectrum."""
    from .saddle_experiment import _file_hash
    sources = {label.receipt_sha256: Path(reference), proof["larger_receipt_sha256"]: Path(larger)}
    for cell in proof["identity"]["force_cells"]:
        path = sources[cell["receipt_sha256"]]
        if _file_hash(path) != cell["receipt_sha256"]:
            raise ValueError("Changed source or larger-force-cell receipt")
        receipt = json.loads(path.read_bytes())
        if (receipt["geometry_sha256"] != label.geometry_sha256 or receipt["stage"] != label.stage
                or receipt["reference_protocol"] != cell["reference_protocol"]
                or receipt["format"] == "pusher-range-raw-v1" and receipt["source_receipt_sha256"] != label.receipt_sha256):
            raise ValueError("Published force-cell evidence belongs to another source, geometry or stage")
        bindings = [receipt.get(k) for k in ("settings", "baseline", "raw", "measurements", "independent_supercell")]
        bindings.extend(receipt.get("raw_outputs", []))
        for key in ("settings", "baseline", "raw", "measurements"):
            item = cell[key]
            if item is None and key == "measurements":
                continue
            if not any(b and all(b.get(k) == item[k] for k in ("path", "sha256")) for b in bindings):
                raise ValueError("Larger-cell evidence names an artifact outside the signed force receipt")
            _artifact(path.parent, item)
