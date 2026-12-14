# Paired Pusher validation

The [validation report](REPORT.md) compares 13 models and controls on snapshot `6345bb63e6f7f31c`. The [structure catalog](evidence/structures/minima.csv) lists 20 distinct qualifying structures and the methods that found each one. The CIFs are in the [same directory](evidence/structures).

## Check the published results

The [data archive](data-6345bb63e6f7f31c.zip) contains 3,584 result files and a checksum manifest. It includes generated geometries, raw scores, relaxation endpoints, phonon decisions, numerical replay records and 130 representative CIFs. It also includes signed forces and trajectories for the focused EuTmO₃ experiment and the relative-loss EuTmO₃ case. The full set of trajectories and force arrays remains in the development workspace.

Run these commands from the repository root with Python 3.12 and NumPy installed. They check both the archive and its contents, then rebuild the comparison tables from the stored results. This step runs on CPU without checkpoints or the training dataset.

```bash
tag=6345bb63e6f7f31c
sha256sum --check "validation/data-$tag.sha256"
work=$(mktemp -d)
python -m zipfile -e "validation/data-$tag.zip" "$work"
(cd "$work" && sha256sum --quiet --check SHA256SUMS)
python -m validation.export "$work/results/paired-$tag-joint" \
  "$work/results/paired-$tag-s29" "$work/tables" \
  --diagnostic "$work/results/paired-$tag-eutm"
for table in "$work"/tables/*.csv; do
  cmp "$table" "validation/evidence/$(basename "$table")"
done
```

## Regenerate predictions and phonons in the development environment

The following commands require the TACE training checkout used for the study, the model weights, snapshot `6345bb63e6f7f31c` and the sibling dataset and calculator checkouts. In particular, generation uses `pusher_model.mode_schedule`, `soft_mode_flow`, `training_data` and `inference.load_snapshot_flow`. These development dependencies and checkpoints are separate from the published results. The [checkpoint table](evidence/checkpoints.csv) identifies the weights by SHA-256. Run from the repository root using fresh output directories.

The three packaged soft-mode weights and six local Cartesian checkpoints use training seed 13. The generator always includes the released flow, initial displacement, projection and fixed-radius controls. For a smaller experiment, omit any additional checkpoint arguments. Use fresh output directories for different settings or weights.

```bash
tag=6345bb63e6f7f31c
snapshot=../02_dataset_creation/releases/$tag
base=results/tace-$tag-s13
joint=results/paired-$tag-joint
compact=results/paired-$tag-s29
models=(
  --model radial=models/pusher-tace-radial.pt
  --model measured=models/pusher-tace-force-measured.pt
  --model masked=models/pusher-tace-force-masked.pt
  --model standard=$base/best.pt
  --model low_lr=$base-lr1e-4/best.pt
  --model relative=$base-relative/best.pt
  --model species=$base-original/best.pt
  --model species_low_lr=$base-original-lr1e-4/best.pt
  --model species_relative=$base-original-relative/best.pt
)
methods=(source projected fixed released radial masked measured
         standard low_lr relative species species_low_lr species_relative)
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export PYTORCH_ALLOC_CONF=expandable_segments:True
export CUDA_VISIBLE_DEVICES=0
for seed in 13 29 47; do
  .venv/bin/python -m validation.generate --snapshot "$snapshot" --out "$joint/$seed" \
    --seed "$seed" --cohort all --joint --max-sites 48 "${models[@]}"
done
.venv/bin/python -m validation.generate --snapshot "$snapshot" --out "$compact" \
  --seed 29 --cohort multiple --max-sites 12 "${models[@]}"
```

`generate` uses the primary spectrum for each qualified validation parent. It hashes the seed and parent ID independently of iteration order. The sampler gets no daughter coordinates, target mode IDs, energies or verification labels. The matched force-probe model evaluates the frozen potential at two signed displacements along its sampled direction. The code checks that the same initial coordinates are reproduced by each checkpoint, and pins the weights and draw files in each receipt. The archived targets enter only when defining the cohort and matching results.

```bash
TACE_USE_OEQ=1 validation/run raw "$joint/13" "$joint/29" "$joint/47" \
  --batch-size 2 --methods "${methods[@]}"
.venv/bin/python -m validation.raw "$compact" --batch-size 4 --methods "${methods[@]}"
.venv/bin/python -m validation.statistics "$joint/13" "$joint/29" "$joint/47" \
  --out "$joint/summary.json" --methods "${methods[@]}"
.venv/bin/python -m validation.statistics "$compact" \
  --out "$compact/raw-summary.json" --methods "${methods[@]}"
validation/run cells --snapshot "$snapshot" "$compact" "$joint/13"
```

The first raw calculation uses OpenEquivariance to keep the memory footprint down on the 48-site cells. The second uses the native TACE implementation. For each input the energy reference is the undisplaced parent in the same expanded cell. `raw.json` records the energy change in meV/atom and maximum atomic force in eV/Å for every draw. The two cohorts have different mode choices and are analyzed separately.

## Relaxations and phonons

`validation/run` selects the dataset runtime. Override its locations with `PUSHER_DATASET` and `PUSHER_ENV` if needed. On one GPU use the first command below. On multiple GPUs start a copy of that command on each GPU with the corresponding `CUDA_VISIBLE_DEVICES`. Workers lock individual method and parent directories. Run the last two commands after all workers finish.

```bash
validation/run measure "$compact" "${methods[@]}"
validation/run replay "$compact" --jobs 6
validation/run audit "$compact" --snapshot "$snapshot" --methods "${methods[@]}"
```

- Repeat the same measurement command to resume. The input files bind each calculation to a method, generated geometry, snapshot and calculator protocol. A CUDA failure leaves work pending. The audit requires a complete cohort for every named method.
- Check `families.csv` for per-parent counts. `verified.json` gives representatives, grouped draws, frequency minima, matches to the archive and other methods, and paired comparisons. Each `qualified.cif` has a sibling `relaxed.json` with the precision used for verification.
- Replaying reconstructs symmetrized force constants from the signed displacements with the dataset verifier. For qualifying representatives it independently solves all q points and checks minima and counts on both meshes for each force cell. Other classifications are checked at the recorded extrema. Replay verifies the stored numerical evidence. A fresh TACE relaxation can follow a different trajectory.
- `cells` compares sampled atom counts with the primitive counts computed by spglib at 0.01 Å. Divisibility is necessary for exact periodic replication. It does not check lattice shape, atom positions or harmonic stability.

## Diagnostic runs and tables

These post hoc checks are excluded from both main comparisons. Indices start at zero. For each method, `repeat` restarts the optimizer at the exact saved input. The Boolean in its last column indicates whether both the original and repeat converged to matching endpoints. The EuTmO₃ repetitions include fresh signed forces and full numerical replay. The Eu₂HCl₂ repetitions only check relaxation.

```bash
validation/run repeat "$compact" --parent mp-1206586 --draw 3 --count 4 --methods radial masked
validation/run repeat "$compact" --parent mp-1184353 --draw 0 --count 3 --methods relative --phonons
validation/run followup "$joint" --snapshot "$snapshot" --seeds 13 29 47 \
  --methods masked measured --parents mp-1105617 mp-632417
```

`followup` relaxes the original large-cell draws for the two parents contributing the most to the difference in raw energy success counts. It checks geometric matches to the archive. A candidate is a converged, lower-energy structure distinct from its parent. These extra geometries have no new phonon decision. The CSVs in `evidence` summarize both experiments. CIF paths in `phonons.csv` are relative to the compact run directory.

The separate EuTmO₃ experiment uses 16 new source draws with the same mode selection as the first compact draw. The parent was selected after observing an unarchived structure in the compact experiment. Keep these results separate from the main comparison.

```bash
eu=results/paired-$tag-eutm
.venv/bin/python -m validation.generate --snapshot "$snapshot" --out "$eu" --seed 47 \
  --cohort multiple --parent mp-1184353 --joint --max-sites 12 --draws 16 \
  --model relative="$base"-relative/best.pt --model measured=models/pusher-tace-force-measured.pt \
  --model masked=models/pusher-tace-force-masked.pt
validation/run measure "$eu" source relative masked measured
validation/run replay "$eu" --jobs 6
validation/run audit "$eu" --snapshot "$snapshot" --methods source relative masked measured
.venv/bin/python -m validation.export "$joint" "$compact" validation/evidence --diagnostic "$eu"
validation/run catalog "$compact" validation/evidence/structures
cp "$compact/relative/mp-1184353/0/qualified.cif" validation/evidence/eutm-ima2.cif
```

The independent eight-parent study is an optional cross-check. It needs that study's data and force archives in the original layout. The command checks its starts against the seed-13 joint draws, matches converged groups, and replays the signed forces without modifying the original study.

```bash
validation/run pilot "results/validation-$tag" "$joint/13" --snapshot "$snapshot" \
  --jobs 8 --out validation/evidence/pilot.json
```

Run the regression tests with `.venv/bin/python -m unittest discover -s tests -v`. The numerical replay needs Python assertions enabled.
