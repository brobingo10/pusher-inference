# Pusher crystal flow matching

This checkout includes a **TACE-OAM-L parent encoder** for training a new flow. The pretrained weights cover the structure encoder. The phonon adapter and velocity network start from random weights and need training before their predictions can be evaluated for stability. The [released inference workflow](#released-inference-workflow) still uses the original `models/flow.pt`.

The [paired validation report](validation/REPORT.md) compares 13 methods on the TACE snapshot. The [structure catalog](validation/evidence/structures/minima.csv) and [archived results](validation/README.md) include the relaxed crystals and their phonon checks.

## TACE-OAM-L parent encoder

Use a separate Python 3.12 environment for model development. The TACE source revision and checkpoint match the Pusher training dataset. If you already have the checkpoint, use its path in place of the download.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-tace.txt
curl --fail --location --output models/TACE-OAM-L.pt \
  https://huggingface.co/xvzemin/tace-foundations/resolve/aa4a36a9f6a4d68d3090c0b568a7d42b8b4ef7d9/TACE-OAM-L.pt
OMP_NUM_THREADS=2 python -m unittest discover -s tests -v
```

The loader verifies the checkpoint SHA-256 before loading it. For tests with a checkpoint elsewhere, set `TACE_CHECKPOINT` to that file. Without the weights the native integration tests are skipped.

### Encode a parent

The encoder runs all five layers of the [upstream TACE representation](https://github.com/xvzemin/tace/blob/81f65a4c188bd09cec8d1419388f7afdcc1b6fd0/tace/models/_e3nn/representation.py). It returns the final 64 rotation-invariant scalars per site, immediately before the energy readout. No energy, forces or stress are evaluated. The native 6 Å periodic graph uses the checkpoint's element table and preserves the supplied site order.

```python
from ase.io import read
from pusher_model.tace_encoder import TACEEncoder

atoms = read("examples/ZrIr.cif")
geometry = {
    "species": atoms.get_chemical_symbols(),
    "lattice_columns_angstrom": atoms.cell.array.T,
    "fractional_coordinates": atoms.get_scaled_positions(),
}
encoder = TACEEncoder("models/TACE-OAM-L.pt")
features = encoder(encoder.prepare([geometry]))
print(features.shape)  # torch.Size([2, 64])
```

### Use the encoder in the flow

Use the `SaddleModeCell` objects returned by `prepare_mode_cell`. Both graphs use the expanded parent's site order. The adapter projects the TACE descriptors to the flow width and combines them with the lattice metric, site forces, harmonic steps, image-resolved force constants and soft-mode features. The velocity network keeps its 5 Å graph, mass-weighted mode projection and eight Euler updates.

This example reads the first training parent from the local Pusher dataset. Only the parent geometry, phonon data and selected mode indices enter the model.

```python
import json
from pathlib import Path
import torch
from pusher_model.flow_matching import FlowMatchingGenerator
from pusher_model.saddle_modes import prepare_mode_cell, read_mode_catalog

root = Path("../02_dataset_creation")
with (root / "release/pairs.jsonl").open() as pairs:
    row = next(r for r in map(json.loads, pairs) if r["split"] == "train")
parent_dir = root / row["parent_dir"]
parent = json.loads((parent_dir / "parent.json").read_text())
catalog = read_mode_catalog(parent_dir / row.get("spectrum", "spectrum.npz"),
                            parent["geometry"], expected_sha256=row["spectrum_sha256"])
cells = [prepare_mode_cell(parent, catalog, mode_indices=row["selection"]["mode_ids"])]

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = FlowMatchingGenerator.from_tace("models/TACE-OAM-L.pt").to(device)
batch = model.prepare_batch(cells).to(device)
context = model.encode(batch, cells)
print(context.nodes.shape, context.pooled.shape)  # [total sites, 96], [crystals, 96]
```

By default only the adapter and velocity network train. Pass `trainable=True` to `from_tace` to fine-tune the representation as well. For multiple draws from the same parent, reuse `context` across calls to `model.sample_source` and `model.integrate` while model weights are fixed.

## Released inference workflow

Give Pusher an ordered, periodic CIF or POSCAR. It first **relaxes the input with CHGNet at fixed cell**. If the relaxed parent has an unstable phonon, the trained flow generates candidate daughters with the same composition. By default, Pusher also relaxes the daughters, groups equivalent structures, and checks the phonons of each representative.

### Quick start

On Linux with Python 3.12, from a terminal:

```bash
git clone https://github.com/brobingo10/pusher-inference.git
cd pusher-inference
python3.12 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python predict.py examples/ZrIr.cif --samples 1 --out results/zrir
```

Replace `examples/ZrIr.cif` with your own `.cif` or `POSCAR`. The command uses CUDA when available. Pass `--device cpu` for CPU. The flow checkpoint is included. On first use the program caches the verified CHGNet 0.3.0 weights from the installed CHGNet wheel.

### Outputs

- `input-relaxation/parent.cif` contains the converged input. Relaxation uses ASE BFGS with a maximum atomic force of 0.0005 eV/Å and up to 300 steps. A nonconverged input or a relaxed parent without a resolved unstable mode yields zero draws.
- `emitted/` contains the raw, eight-update predictions. The cell can expand to accommodate the unstable modes. The default limit is 48 sites in the generation cell.
- `stable/` contains the distinct relaxed daughters that pass the fixed-cell harmonic checks on CHGNet at 0 K. Qualification requires maximum force ≤0.001 eV/Å and a minimum non-translational frequency ≥−0.10 THz on both 3×3×3 and 4×4×4 force cells, with dense-mesh and force-cell convergence checks. The original relaxed parent must also pass its two-cell saddle check.
- `report.json` records input relaxation, the parent decision, and any daughter results. Repeating the command resumes compatible work. For raw candidates only, add `--emit-only`. This still relaxes and screens the input, then writes `emissions-summary.json` for successful generation. Rerun without that flag in the same directory to finish the daughter checks.

### Checkpoint

The velocity-only flow trained at learning rate 0.0001 (seed 13) ranked first by distinct stable minima on the held-out **validation** families. After daughter relaxation it found **10 distinct minima across 8 of 21 families**, with 27 successful draws out of 84. These numbers describe the validation sweep with one seed. CHGNet supplies the potential for input preparation, relaxation and phonon verification.

The frozen species embedding comes from the DiffCSP MP-20 model. The bundled ZrIr example comes from the project's Materials Project parent set (mp-1017541). You may download and run the Pusher code and checkpoint for crystal inference. The upstream embedding's MIT notice is included. [DiffCSP](https://github.com/jiaor17/DiffCSP) · [CHGNet](https://github.com/CederGroupHub/chgnet) · [Third-party notice](THIRD_PARTY_NOTICES.md)
