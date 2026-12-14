"""Content-bound validation inputs shared by the model and calculator environments."""
import hashlib
import json
from pathlib import Path


def sha(path):
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def read(path):
    return json.loads(Path(path).read_bytes())


def bind(path, data):
    """A completed file can only be reused for exactly the same experiment."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    blob = json.dumps(data, sort_keys=True, allow_nan=False, indent=2) + "\n"
    if path.exists():
        if path.read_text() != blob:
            raise ValueError(f"Incompatible inputs in {path}. Choose another output directory.")
        return
    tmp = path.with_suffix(".tmp")
    tmp.write_text(blob)
    tmp.replace(path)


def inputs(out, name):
    plan = read(out / "plan.json")
    path = out / name / "draws.json"
    receipt = read(path.with_name("receipt.json"))
    if (receipt["method"] != name or receipt["draws_sha256"] != sha(path)
            or receipt["plan_sha256"] != sha(out / "plan.json")):
        raise ValueError(f"Changed inputs for {name}")
    rows = read(path)
    if sorted(rows) != sorted(plan["included"]) or not rows:
        raise ValueError("Validation parent list mismatch")
    for pid, draws in rows.items():
        if len(draws) != plan["draws"]:
            raise ValueError(f"Missing draws for {pid}")
    return plan, rows
