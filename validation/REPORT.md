# Pusher validation on snapshot `6345bb63e6f7f31c`

**Measured force probes lowered initial TACE energy most often, on 397 of 408 draws. They did not increase the number of distinct stable structures recovered in the paired relaxation study.** When measured and masked models were relaxed on the same 11 parents, each recovered the same ten qualifying structures, nine with no negative frequencies on the tested grids. The fixed 0.10 Å radius control and the unmodified source recovered those same nine strictly nonnegative structures.

**Retain different sampling strategies when searching for additional structures.** The TACE Cartesian models with relative loss and with a lower learning rate both reached [an Ima2 structure of EuTmO₃](evidence/eutm-ima2.cif) absent from this parent’s snapshot labels. The minimum checked frequency stayed positive in three fresh calculations. This finding is specific to the fixed-cell TACE potential. External DFT relaxation and phonons would be needed to assess it independently.

[Reproduction commands](README.md) · [Checkpoint hashes and seeds](evidence/checkpoints.csv) · [Per-parent energy scores](evidence/proposals.csv) · [Relaxations by parent](evidence/families.csv) · [All phonon decisions](evidence/phonons.csv)

## Distinct structures after relaxation

All 13 methods received the same four initial displacements per parent, using sampling seed 29. I chose the 13 validation parents with multiple verified daughters to test diversity. The 12-site cap allowed 11 parents, or 44 proposals per method. The mode schedule changed commensurate cells or branches across draws when possible. The table counts distinct structures **within each parent and method**. A draw counts when its relaxed geometry matches that method’s qualifying representative. A single representative receives the phonon calculation for each group.

| Method | Qualifying minima | Strict minima | Parents / 11 | Parents with ≥2 | Draws / 44 | Matches to archive | BFGS steps |
|---|---:|---:|---:|---:|---:|---:|---:|
| Measured force probes | 10 | 9 | 9 | 1 | 22 | 10 | 3,317 |
| Masked force probes | 10 | 9 | 9 | 1 | 22 | 10 | 3,460 |
| Radial | 11 | 9 | 9 | 2 | 23 | 10 | 3,535 |
| Fixed 0.10 Å | 11 | 9 | 10 | 1 | 23 | 10 | 3,330 |
| Projection only | 10 | 8 | 10 | 0 | 20 | 10 | 3,300 |
| Initial displacement | 9 | 9 | 8 | 1 | 21 | 9 | 3,697 |
| Released flow | 10 | 9 | 9 | 1 | 21 | 9 | 3,556 |
| TACE Cartesian, relative loss | 9 | 8 | 8 | 1 | 20 | 7 | 3,578 |
| TACE Cartesian, standard | 8 | 6 | 8 | 0 | 16 | 6 | 4,592 |
| TACE Cartesian, lower rate | 9 | 8 | 8 | 1 | 20 | 7 | 3,712 |
| Species, relative loss | 9 | 8 | 8 | 1 | 20 | 8 | 3,606 |
| Species, standard | 7 | 6 | 7 | 0 | 18 | 6 | 3,575 |
| Species, lower rate | 9 | 8 | 8 | 1 | 20 | 8 | 3,538 |

“Qualifying” permits small negative frequencies down to −0.10 THz under the dataset convergence checks. “Strict” also requires a nonnegative minimum on **each** of four cell and mesh combinations. The parent counts and matching columns use the qualifying criterion. Steps include unsuccessful relaxations.

- The measured and masked models each reached the same 10 archived daughters and tied on draw counts for **every** parent. Their paired mean difference in BFGS steps per parent was −13, with a 95% interval of −41.3 to +11.9. Measured probes used two additional force evaluations per draw, or 88 total. No runtime saving is established.
- Radial and fixed radius each gave 11 qualifying structures and 23 successful draws. Their paired difference in minima per parent was 0.00, with a 95% interval of −0.27 to +0.27. Fixed radius covered one more parent. Radial yielded an extra second structure for Eu₂HCl₂ that was sensitive to convergence.
- MgCrPbO₃ (`mp-2240153`) supplied two strictly nonnegative structures to the measured, masked, radial, fixed and source methods. Both were already in the archive. Across all 13 methods, [20 distinct structures](evidence/structures/minima.csv) qualified. Ten were strictly nonnegative. Nine of the 20 were absent from the corresponding parent’s archive, and only Ima2 EuTmO₃ was both unarchived and strictly nonnegative. The linked catalog keeps the representative with the lowest residual force for each geometry.

### How much diversity was possible?

Only **14 of 28** archived daughters for the 11 sampled parents had primitive site counts dividing any of the four scheduled cell sizes. Just four parents had two or more daughters meeting that condition. Both LiHO₂ daughters require 16 primitive sites, whereas all its scheduled cells had eight. TcB₄ and B had no eligible mode under the cap. With the 48-site joint selection used below, 29 of 32 labels across the 13 multi-daughter parents pass the count check, and 12 parents have at least two such labels. Divisibility is necessary for exact periodic replication. The [cell counts](evidence/cells.csv) alone cannot establish lattice compatibility, structural equivalence or stability.

**For the next comparison**, use the same larger, parent-only mode schedule for both arms, keep the fixed radius and source controls, and score distinct strict minima per parent at matched computational cost. Keep coverage and the fraction of parents with two or more minima visible. Small cells constrain what can be recovered even with an ideal amplitude predictor.

## Checks on individual structures

**EuTmO₃, `mp-1184353`.** The relative-loss TACE model’s first draw yielded a 10-atom structure with space group Ima2 at a 0.01 Å symmetry tolerance. Its energy fell by 293.67 meV/atom from the parent. The R3c structure recovered by the source was 53.8 meV/atom lower. Neither archived daughter nor any of the 12 original branch relaxations for this parent matched Ima2. That comparison establishes absence from these records only.

The fine-mesh minima were +0.14054 and +0.15096 THz for the two force cells. Three extra runs from the exact generated coordinates each took 91 steps to reach the same geometry. Fresh force constants in each run gave minima of +0.14018 to +0.14067 THz across the four checks. The lower-rate Cartesian model recovered the same structure on the first compact draw, with a lowest checked frequency of +0.14585 THz.

I then generated **16 fresh paired draws** at seed 47 with the same 10-site cell and three eigenspaces as the original relative-loss draw. [All eight representatives](evidence/eutm_phonons.csv) had nonnegative frequencies on all checks.

| Generator | R3c | R−3 | Ima2 | Did not converge | BFGS steps |
|---|---:|---:|---:|---:|---:|
| Initial displacement | 14 | 1 | 0 | 1 | 1,404 |
| TACE Cartesian, relative loss | 15 | 0 | 1 | 0 | 883 |
| Masked force probes | 14 | 0 | 2 | 0 | 877 |
| Measured force probes | 14 | 0 | 2 | 0 | 847 |

The two probe models found Ima2 on the **same** draws, indices 0 and 13. The relative-loss model found it on draw 13. Among these draws, only the source recovered the archived R−3 structure on draw 5. Each method reached two distinct minima while the combination reached three. Searching across different input displacements and generators merits testing on a larger group of parents at a fixed total number of draws.

**Eu₂HCl₂, `mp-1206586`.** The fourth radial draw converged in 276 steps to a group with a −0.01600 THz minimum. The corresponding masked draw reached the 300-step limit. Their starting positions differ by at most 4.41 × 10⁻⁷ Å after periodic wrapping. Across all 44 paired radial and masked starts the largest difference was 9.47 × 10⁻⁷ Å. In [four extra relaxations of each exact input](evidence/repeats.csv), two radial and one masked repeat converged. All three matched the original radial endpoint. No new phonon decisions were assigned to those Eu₂HCl₂ repetitions. The apparent one-structure advantage is unreliable.

## Energy and force before relaxation

Here the cohort is **all 34 validation parents** with at least one qualifying target, spanning 53 archive pairs. The sampler jointly selected up to three unstable eigenspaces fitting a 48-site cell per parent. Four draws per parent at each of seeds 13, 29 and 47 gave 408 matched draws per method and 5,304 total. This experiment uses a different schedule from the relaxation comparison.

| Method | Below parent / 408 | Below −1 meV/atom / 408 | Median ΔE, meV/atom | Median max force, eV/Å |
|---|---:|---:|---:|---:|
| Measured force probes | 397 | 305 | −4.214 | 0.219 |
| Masked force probes | 376 | 285 | −3.399 | 0.190 |
| Radial | 376 | 286 | −3.399 | 0.190 |
| Fixed 0.10 Å | 344 | 297 | −3.652 | 0.246 |
| Projection only | 380 | 172 | −0.728 | 0.092 |
| Initial displacement | 281 | 134 | −0.439 | 0.269 |
| Released flow | 43 | 41 | 74.173 | 3.337 |
| TACE Cartesian, relative loss | 65 | 63 | 28.749 | 2.190 |
| TACE Cartesian, standard | 6 | 6 | 804.018 | 24.635 |
| TACE Cartesian, lower rate | 28 | 28 | 296.534 | 8.727 |
| Species, relative loss | 68 | 66 | 32.927 | 2.153 |
| Species, standard | 13 | 13 | 467.243 | 12.061 |
| Species, lower rate | 20 | 20 | 268.851 | 9.008 |

ΔE is relative to the undisplaced parent in the same periodic cell. **None of the learned models had a single draw meeting the 0.001 eV/Å force tolerance.** Projection alone met it 12 times. Low force can also occur at a saddle point.

- Measured probes lowered energy on 132, 133 and 132 of 136 draws by sampling seed, covering every parent in each run. Their gain over the masked model was **5.15 percentage points** (95% interval +0.74 to +11.76). At a 1 meV/atom margin the difference was +4.90 points (−1.23 to +12.50). Measured won 213 paired energy comparisons, lost 178 and tied 17 within 0.005 meV/atom. The paired median change was −0.042 meV/atom.
- Compared with fixed radius, measured gained 12.99 points (+4.41 to +23.04) below the parent and 1.96 points (−3.92 to +8.33) below −1 meV/atom. Projection alone lowered energy on more draws than the radial model. Radial produced more large drops.
- The small-cell comparison has its own raw scores. Measured and masked both lowered energy on 43 of 44 draws. A drop greater than 1 meV/atom occurred on 36 measured and 26 masked draws. This improvement did not increase the number of qualifying minima.

### Where probes helped

TcB₄ (`mp-1105617`) accounted for 11 and LiHO₂ (`mp-632417`) for four of the 21 additional below-parent draws. On TcB₄, the median RMS displacement rose from 0.00107 Å with masking to 0.07206 Å with probes. Median ΔE changed from +0.0046 to −22.59 meV/atom. The corresponding median maximum force also rose from 0.030 to 1.320 eV/Å. The masked prediction stays very close to the saddle on this parent.

To examine these two influential cases separately, I [relaxed all 48 original large-cell draws](evidence/large_cells.csv) from the measured and masked models. For TcB₄ (40 sites), 9/12 measured and 11/12 masked draws converged. For LiHO₂ (32 sites), 1/12 measured and 2/12 masked draws converged. No converged endpoint matched either parent’s archived daughters. These post hoc relaxations have no fresh phonon calculations. This leaves the dynamical stability of their unmatched structures open.

## Cross-check of the earlier eight-parent study

I matched all 64 raw starts in the separate radial and released comparison to this study’s seed-13 joint draws. I [replayed all 20 phonon decisions](evidence/pilot.json) from that study’s stored force arrays, including full q-point solves for its 14 qualifying representatives. The same seven archived structures qualified for both methods. The radial model used 2,158 BFGS steps and the released model used 2,715. Their step counts in the compact comparison were much closer (3,535 and 3,556). Different parent sets and cell schedules make the size of the speedup uncertain. I kept the two studies separate.

## Protocol and scope

- The nine local trained checkpoints use training seed 13. The six Cartesian variants pair TACE or species-only inputs with the standard loss, lower learning rate (0.0001) or relative loss. Their best checkpoints used validation loss for selection. The radial and paired force-probe models use the final training epoch. The released CHGNet-trained flow is a transfer comparison under the same TACE conditions. Its original training overlap is unknown. No test examples were scored.
- Parent structures, spectra, sampled mode IDs, random sources, weights and generated geometries are pinned by receipts. Selection is parent-only after the evaluation cohort is set. No known daughter coordinates, mode choices or energy labels enter generation. The source control retains the full sampled displacement. Projection keeps its soft-mode component. Fixed radius sets that component to 0.10 Å RMS and uses the radial model’s transverse damping.
- Fixed-cell ASE BFGS takes at most 300 steps with TACE-OAM-L in FP32. The residual maximum force must be at most 0.0005 eV/Å on the rebuilt structure. Nonconverged, parent-equivalent and non-lowering endpoints are ineligible. Pymatgen StructureMatcher uses element identities, primitive reduction, supercell matching, no volume scaling and tolerances of 0.02 in length, 0.05 in site distance and 1° in angle. The representative has the lowest residual force before phonon testing. Near-identical geometries sometimes received different decisions. For example, the fixed-radius and released models passed the checks on one Lu₂I₂O group while the matching source and masked structures had inconclusive results.
- The dataset protocol uses signed ±0.01 Å displacements, 3³ and 4³ force supercells, 16³ and 32³ Γ-centered meshes and no non-analytic correction. Three rigid translations at Γ are excluded. Both supercells must pass the 0.001 eV/Å force check, clear the −0.10 THz floor and agree on the fine-mesh minimum within 0.02 THz. A negative coarse or fine minimum also requires agreement between meshes within 0.02 THz and the same floor classification.
- The audit covered 572 relaxations and 307 phonon representatives, including 122 qualifying representatives across methods. The largest replay difference was 5.6 × 10⁻¹² THz. The replay rebuilds symmetrized force constants from signed forces, directly solves both grids with Phonopy for every accepted representative, and checks reported extrema for rejected representatives. This validates the numerical evidence within one potential. It does not test transfer to DFT, changes in lattice parameters, anharmonic stabilization or finite-temperature behavior.
- Intervals are paired percentile bootstraps with 20,000 resamples of **parents**. Each resample keeps all seeds and draws for that parent together. The intervals are descriptive, exclude training-seed variability and have no adjustment for multiple comparisons. The extra diagnostics were selected after observing results and are excluded from the primary totals.
- Joint raw scoring used OpenEquivariance in batches of two. Compact raw scoring used native TACE in batches of four. Some GPU workers ran out of memory during raw scoring and force calculations. The affected jobs resumed from stored inputs, and the final audit checks completeness. For seed 13, 11 methods reproduced the earlier pilot’s 136 coordinate sets per method. Raw energies differed by at most 0.00334 meV/atom. In one radial case (`mp-1252`) a change from −0.99945 to −1.00009 moved the count from 94 to 95 at the −1 threshold. Treat such boundary differences cautiously.

The snapshot uses transformed [PhononBench-MP40](https://doi.org/10.57760/sciencedb.38735) data by 李文考 and [Materials Project Harmonic Phonon Dataset](https://doi.org/10.5281/zenodo.24510482) data by Hrushikesh Sahasrabuddhe et al., both under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The dataset pipeline relaxed and relabeled the structures using TACE-OAM-L. This study generated new displacements, relaxed structures and phonon calculations.
