"""Independently reconstruct IFCs from signed forces and solve phonon grids in Phonopy."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from verify import replay

from .common import bind, read, sha


def verify_one(folder):
    evidence = read(folder / "verification.json")
    # Re-solve all 32³ q points for accepted representatives. On rejections verify
    # both reported extrema per force cell, including any instability responsible.
    result = replay(folder, full=evidence["decision"] == "qualified")
    for cell in evidence["cells"]:
        baseline = folder / f"fc{cell['force_cell']}" / "baseline.npz"
        if sha(baseline) != cell["baseline_sha256"]:
            raise ValueError(f"Changed baseline at {baseline}")
    return dict(directory=str(folder), verification_sha256=sha(folder / "verification.json"),
                relaxed_sha256=sha(folder / "relaxed.json"), decision=evidence["decision"],
                full_grid=bool(result and result["full_grid"]),
                max_error_thz=result["max_delta_thz"] if result else None)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("--jobs", default=4, type=int)
    parser.add_argument("--methods", nargs="+")
    args = parser.parse_args()
    if not __debug__:
        parser.error("The numerical verifier needs assertions enabled")
    folders = sorted(p.parent for p in args.out.glob("*/mp-*/*/verification.json")
                     if not args.methods or p.parts[-4] in args.methods)
    if not folders:
        parser.error("No completed phonon representatives")
    with ProcessPoolExecutor(args.jobs) as pool:
        for item in pool.map(verify_one, folders):
            bind(Path(item["directory"]) / "replay.json", item)
            print(item["directory"], item["decision"], item["max_error_thz"])
