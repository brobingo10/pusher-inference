from collections.abc import Mapping
from contextlib import contextmanager
import fcntl
from hashlib import sha256
import json
import os
from pathlib import Path
from tempfile import NamedTemporaryFile


COSTS = ("force_calls", "phonon_calls", "relax_steps")


def _json(data):
    return json.dumps(data, sort_keys=True, allow_nan=False, separators=(",", ":")).encode()


def _read(path):
    return json.loads(Path(path).read_bytes())


def _fingerprint(value):
    return sha256(_json(value)).hexdigest()


def _file_hash(path):
    with Path(path).open("rb") as source:
        from hashlib import file_digest
        return file_digest(source, "sha256").hexdigest()


def _write_once(path, value):
    _write_bytes_once(path, _json(value) + b"\n")


def _write_bytes_once(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, delete=False) as f:
        tmp = Path(f.name)
        try:
            f.write(data)
            f.flush()
            os.link(tmp, path)
        except FileExistsError:
            if path.read_bytes() != data:
                raise ValueError(f"A different record already exists at {path}") from None
        finally:
            tmp.unlink(missing_ok=True)


def _save_progress(path, value):
    """Replace the current calculator ledger after persisting the cost of the next invocation."""
    with NamedTemporaryFile(dir=path.parent, delete=False) as stream:
        tmp = Path(stream.name)
        try:
            stream.write(_json(value))
            stream.flush()
            os.fsync(stream.fileno())
            os.replace(tmp, path)
        finally:
            tmp.unlink(missing_ok=True)


def _cost(values=None):
    values = {} if values is None else values
    if not isinstance(values, Mapping) or set(values) - set(COSTS):
        raise ValueError(f"Cost counters use {COSTS}")
    result = {key: values.get(key, 0) for key in COSTS}
    if any(type(n) is not int or n < 0 for n in result.values()):
        raise ValueError("Physical costs must be nonnegative integer counts")
    return result


def _sum_costs(records):
    totals = _cost()
    for record in records:
        if record is not None:
            for key in COSTS:
                totals[key] += record["cost"][key]
    return totals


def _load_if(path):
    return _read(path) if path.is_file() else None


@contextmanager
def _exclusive(path):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a") as handle:
        fcntl.flock(handle.fileno(), fcntl.LOCK_EX)
        yield
