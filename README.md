# Pusher crystal inference

Give Pusher an ordered, periodic CIF or POSCAR. It first **relaxes the input with CHGNet at fixed cell**. If the relaxed parent has an unstable phonon, the trained flow generates candidate daughters with the same composition. By default, Pusher also relaxes the daughters, groups equivalent structures, and checks the phonons of each representative.

## Quick start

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

## Outputs

- `input-relaxation/parent.cif` contains the converged input. Relaxation uses ASE BFGS with a maximum atomic force of 0.0005 eV/Å and up to 300 steps. A nonconverged input or a relaxed parent without a resolved unstable mode yields zero draws.
- `emitted/` contains the raw, eight-update predictions. The cell can expand to accommodate the unstable modes. The default limit is 48 sites in the generation cell.
- `stable/` contains the distinct relaxed daughters that pass the fixed-cell harmonic checks on CHGNet at 0 K. Qualification requires maximum force ≤0.001 eV/Å and a minimum non-translational frequency ≥−0.10 THz on both 3×3×3 and 4×4×4 force cells, with dense-mesh and force-cell convergence checks. The original relaxed parent must also pass its two-cell saddle check.
- `report.json` records input relaxation, the parent decision, and any daughter results. Repeating the command resumes compatible work. For raw candidates only, add `--emit-only`. This still relaxes and screens the input, then writes `emissions-summary.json` for successful generation. Rerun without that flag in the same directory to finish the daughter checks.

## Checkpoint

The velocity-only flow trained at learning rate 0.0001 (seed 13) ranked first by distinct stable minima on the held-out **validation** families. After daughter relaxation it found **10 distinct minima across 8 of 21 families**, with 27 successful draws out of 84. These numbers describe the validation sweep with one seed. CHGNet supplies the potential for input preparation, relaxation and phonon verification.

The frozen species embedding comes from the DiffCSP MP-20 model. The bundled ZrIr example comes from the project's Materials Project parent set (mp-1017541). You may download and run the Pusher code and checkpoint for crystal inference. The upstream embedding's MIT notice is included. [DiffCSP](https://github.com/jiaor17/DiffCSP) · [CHGNet](https://github.com/CederGroupHub/chgnet) · [Third-party notice](THIRD_PARTY_NOTICES.md)
