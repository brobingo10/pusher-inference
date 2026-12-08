from pathlib import Path
import re
from .saddle_reference_failures import result_problem, terminal_failure_kind


RETRY_POLICY = "retry_software_interruptions_v1"


CLASSIFIER_SHA256 = "6ecc73274cce0c46d14681ffac0fc60e6429e0b358cf3c5a77c0c079f79ce8d5"


def failure_kind(error):
    reason = f"{type(error).__name__}: {error}" if isinstance(error, BaseException) else error
    if isinstance(reason, str) and re.fullmatch(
            r"(?:ValueError: )?Calculation would exceed the (?:force_calls|phonon_calls|relax_steps) budget", reason):
        return "budget"
    return terminal_failure_kind(reason)


def software_interruption(error):
    """An unknown failure gives no terminal physical result."""
    return failure_kind(error) is None


def terminal_failure_problem(result, path):
    path = Path(path)
    if result.get("status") == "failed" and failure_kind(result.get("reason")) == "budget":
        cost = result.get("cost")
        if (not isinstance(cost, dict) or set(cost) != {"force_calls", "phonon_calls", "relax_steps"}
                or any(type(v) is not int or v < 0 for v in cost.values())):
            return f"{path}: missing actual study budget counters"
        return None
    return result_problem(result, path)
