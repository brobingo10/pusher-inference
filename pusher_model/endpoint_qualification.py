from dataclasses import replace
import json
from .daughter_physics import _canonical, _digest, chgnet_engine


POLICY_SHA256 = "a7cb6a5b446714feb889b0dfceb2127135f1dda27ab42b9bd4b1f750c8efaa8f"


CHECKER_SHA256 = "beb6bd6be29786e6fe66ca3c3783a7e9d32e25944a627f5a598dfc410e26d266"


def dense_q_policy(engine, protocol, previous=None):
    """Identify the registered checker for a new study, or keep an existing study's rule."""
    if previous is not None and "dense_q_qualification" not in previous:
        return None
    identity = None
    if engine == chgnet_engine():
        from . import saddle_dense_mesh as dense
        policy_bytes = dense.PACKAGED_POLICY.read_bytes()
        if _digest(policy_bytes) != POLICY_SHA256 or dense.IMPLEMENTATION_SHA256 != CHECKER_SHA256:
            raise ValueError("Packaged dense-q checker or policy differs from the frozen Phase 1 release")
        if protocol == json.loads(policy_bytes)["reference_protocol"]:
            identity = dict(policy_sha256=POLICY_SHA256, implementation_sha256=CHECKER_SHA256)
    if previous is not None and (identity is None or previous["dense_q_qualification"] != identity):
        raise ValueError("Frozen dense-q qualification differs from the study protocol")
    return identity


def qualified_label(raw, proof, policy):
    """Resolve a conclusive frequency label from the measured force cell with the lowest dense minimum."""
    from .saddle_dense_mesh import decide
    identity = proof["identity"]
    decision = decide(proof["cells"], policy)
    cell = min(proof["cells"], key=lambda c: c["minimum_frequency_thz"])
    frequency = cell["minimum_frequency_thz"]
    expected_identity = dict(source_receipt_sha256=raw.receipt_sha256, geometry_sha256=raw.geometry_sha256,
                             reference_protocol=raw.reference_protocol, reference_engine=raw.reference_engine, stage=raw.stage,
                             settings_sha256=POLICY_SHA256, implementation_sha256=CHECKER_SHA256)
    expected = dict(format="pusher-dense-endpoint-receipt-v1", policy_sha256=POLICY_SHA256,
                    reference_sha256=raw.receipt_sha256, source_receipt_sha256=raw.receipt_sha256,
                    geometry_sha256=raw.geometry_sha256, original_max_force_ev_a=raw.max_force_ev_a,
                    original_min_frequency_thz=raw.min_frequency_thz, minimum_frequency_thz=frequency,
                    reason=decision, decision=decision, status="inconclusive" if decision.startswith("inconclusive_") else decision)
    if (not raw.stable or raw.reference_engine != chgnet_engine() or raw.reference_protocol != policy["reference_protocol"]
            or any(identity.get(k) != v for k, v in expected_identity.items())
            or any(proof.get(k) != v for k, v in expected.items())
            or proof.get("cache_key") != _digest(_canonical(identity))
            or proof.get("audit_sha256") != _digest(_canonical({k: v for k, v in proof.items() if k != "audit_sha256"}))
            or proof.get("qualified") is not (decision == "qualified")):
        raise ValueError("Dense-q evidence disagrees with the exact endpoint, force receipt or frozen decision")
    if decision.startswith("inconclusive_"):
        return None
    return replace(raw, stable=decision == "qualified", min_frequency_thz=frequency,
                   min_curvature_thz2=frequency * abs(frequency), min_q_fractional=tuple(cell["minimum_q_fractional"]),
                   min_branch=cell["minimum_branch"], gamma_translation_branches=tuple(cell["gamma_translation_branches"]))
