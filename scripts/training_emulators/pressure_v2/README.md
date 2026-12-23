# Pressure inputs of the ForestFlow GP: kF, kF + kF_filt, kF + u0

Nested optimization and held-out validation of Gaussian processes that predict the eight Arinyo coefficients of the
MP-Gadget simulations, for the DESI DR1 + HIRES analysis. Run on Perlmutter, 2026-12-22. No cosmological inference and
no mean correction to the Arinyo model.

## Result

- **Add a pressure input.** Both second inputs roughly halve the DR1 + HIRES covariance-weighted error of a typical
  held-out box. kF_filt lowers the P1D error at k > 3/Mpc from 1.77 to 1.27% (95% interval of the change -0.76 to
  -0.25); u0 lowers it to 1.48% (-0.56 to +0.03). Averaged over all k the gain is not significant for either.
- **kF_filt and u0 are statistically tied** in every band. kF_filt is better at small scales, u0 on the hard boxes and
  in the weighted mpg_reio score.
- **Keep the `arinyo_fixp3d` targets.** The joint-redshift fits (targets of `forest_mpg7a`) are not
  significantly better against the simulations in any band, and slightly worse in most.
- **Recommended candidate:** kF + kF_filt entering as ln(kF_filt/kF), Matern-5/2, constant mean, tuned nugget,
  `arinyo_fixp3d` targets. It is what the inner loss selects for the full suite and in 22 of 30 folds. This choice of
  kF_filt over u0 rests on small scales and on kF_filt being available already as a sampled cup1d parameter, not on a
  significant difference.
- **The gain over the `forest_mpg7a` recipe is small:** -0.08% against the simulations (95% -0.26 to +0.10) for the
  selection procedure. With the ratio kernel in every fold it is -0.15% (-0.30 to +0.01), better in 22 of 30 boxes.
- **mpg_reio stays at 1.8%** whatever the pressure input, concentrated at z = 2-3.25 (see below).

## Data and validation

30 hypercube boxes x 11 redshifts x 5 mean-flux rescalings (1650 rows). Each outer fold leaves out one box with all its
rescalings; the hyperparameters and the kernel are chosen from the leave-one-box-out loss of the other 29. mpg_central,
mpg_seed and mpg_reio are predicted by the fit to all 30 boxes and enter no choice. They had been looked at in earlier
work, so they are stress tests, not blind tests. mpg_central is to be added to the training set of the production
emulator; after that neither it nor mpg_seed (same cosmology) is an independent test.

Errors are RMS of P1D emulator/reference - 1 over 64 log-spaced k in 0.1-5.5/Mpc at nominal mean flux. "vs fit" uses the
P1D of the Arinyo fit; "vs simulation" the measured P1D, the only fair reference between the two target sets.

## Held-out accuracy (kernel selected in each fold, `arinyo_fixp3d`)

RMS error vs fit [%]:

| Inputs | k 0.1-1 | 1-3 | 3-5.5 | all | median box | p90 box | worst box | central | seed | reio |
|---|---:|---:|---:|---:|---:|---:|---|---:|---:|---:|
| kF | 0.88 | 0.90 | 1.77 | 1.07 | 0.65 | 1.48 | 3.14 (mpg_22) | 0.62 | 0.57 | 2.35 |
| kF + kF_filt | 0.85 | 0.97 | 1.27 | 0.96 | 0.47 | 1.57 | 2.88 (mpg_13) | 0.19 | 0.38 | 1.84 |
| kF + u0 | 0.77 | 0.86 | 1.48 | 0.94 | 0.57 | 1.47 | 2.42 (mpg_22) | 0.24 | 0.31 | 1.86 |

![Held-out boxes](figures/held_out_boxes.png)

Paired differences of the pooled RMS [%], 95% interval from 5000 bootstraps of the 30 boxes:

| Difference | k 0.1-1 | 1-3 | 3-5.5 | all |
|---|---|---|---|---|
| kF_filt - kF | -0.04 (-0.41, 0.24) | 0.08 (-0.18, 0.32) | **-0.49 (-0.76, -0.25)** | -0.11 (-0.41, 0.11) |
| u0 - kF | -0.11 (-0.34, 0.08) | -0.04 (-0.20, 0.10) | -0.29 (-0.56, 0.03) | -0.14 (-0.29, 0.03) |
| kF_filt - u0 | 0.08 (-0.12, 0.25) | 0.12 (-0.11, 0.30) | -0.20 (-0.49, 0.08) | 0.02 (-0.19, 0.21) |

The folds share training boxes, so the intervals describe the scatter of this suite; they are not exact tests.

DR1 + HIRES covariance-weighted squared error (`DR1hires_A_mpg7a.yaml`, nominal flux, no nuisance refit; beyond 5.5/Mpc
the last residual is held constant):

| Inputs | median box | p90 box | central | seed | reio | median vs simulation | reio vs simulation |
|---|---:|---:|---:|---:|---:|---:|---:|
| kF | 15.3 | 123.9 | 8.4 | 6.0 | 243.0 | 137.7 | 385.1 |
| kF + kF_filt | 8.2 | 70.2 | 1.9 | 10.1 | 303.3 | 125.6 | 462.6 |
| kF + u0 | 8.6 | 52.1 | 3.3 | 6.6 | 216.7 | 125.3 | 363.6 |

Against the simulations the score is dominated by the Arinyo fit and the noise of a single box, not by the emulator.

## Arinyo targets: per-snapshot fits or joint-redshift fits

RMS vs simulation [%]. "Fit alone" is the Arinyo fit without emulator:

| Targets | Inputs | k 0.1-1 | 1-3 | 3-5.5 | all | reio, all k |
|---|---|---:|---:|---:|---:|---:|
| fixp3d | fit alone | 1.02 | 0.55 | 0.69 | 0.87 | |
| joint | fit alone | 1.05 | 0.56 | 0.73 | 0.89 | |
| fixp3d | kF | 1.31 | 1.04 | 1.88 | 1.35 | 2.50 |
| joint | kF | 1.31 | 1.14 | 2.04 | 1.41 | 2.34 |
| fixp3d | kF + kF_filt | 1.31 | 1.11 | 1.45 | 1.29 | 2.06 |
| joint | kF + kF_filt | 1.50 | 1.30 | 1.40 | 1.43 | 2.03 |
| fixp3d | kF + u0 | 1.27 | 1.02 | 1.62 | 1.27 | 2.05 |
| joint | kF + u0 | 1.30 | 1.03 | 1.66 | 1.30 | 2.08 |
| joint | `forest_mpg7a` recipe (stage A) | 1.41 | 1.23 | 1.41 | 1.37 | 2.02 |

![Targets](figures/targets_vs_simulation.png)

The interval of joint - fixp3d excludes zero only for kF at k > 3/Mpc (+0.03 to +0.29) and kF + kF_filt at k < 1/Mpc
(+0.03 to +0.34), both in favor of fixp3d. The smoother redshift dependence of the joint fits does not make them easier
to emulate. The recipe row is `forest_mpg7a` without mpg_central in training and with its nugget fixed at 1e-7.

## Kernels and training loss

Mean losses over the 30 folds [%^2], `arinyo_fixp3d`; "inner" is what the selection sees, "held-out" the same loss on
the box left out:

| Inputs | Kernel | inner | held-out |
|---|---|---:|---:|
| kF | Matern-5/2 | 1.04 | 1.48 |
| kF | Matern-3/2 | 1.16 | 1.32 |
| kF | RBF | 1.11 | 1.82 |
| kF + kF_filt | Matern-5/2 | 0.52 | 1.09 |
| kF + kF_filt | Matern-3/2 | 0.60 | 0.76 |
| kF + kF_filt | RBF | 0.59 | 1.28 |
| kF + kF_filt | Matern-5/2, mixture | 0.60 | 1.23 |
| kF + kF_filt | **Matern-5/2, ratio kF_filt/kF** | **0.49** | 0.86 |
| kF + u0 | Matern-5/2 | 0.55 | 1.00 |
| kF + u0 | Matern-3/2 | 0.72 | 1.28 |
| kF + u0 | RBF | 0.52 | 1.11 |

![Inner against held-out loss](figures/inner_vs_held_out.png)

- **The inner loss is optimistic**, by a factor 1.1-2.2 for these kernels, and up to 3.8 for the joint targets
  (kF + u0 mixture). Quote held-out numbers only.
- **Matern-3/2 generalizes best with kF_filt although the inner loss ranks it last**, for both target
  sets. Choosing it from this table would use the held-out boxes twice, so it is not the recommendation. It deserves a
  test on independent simulations.
- Stages A to E (linear loss without mean; constant mean; exact P1D loss; tuned nugget; equal weight of the three k
  bands) change the held-out error with kF_filt by 0.02% or less overall. With u0 the band-balanced loss of stage E
  helps at k > 3/Mpc (1.69 to 1.26%).

## mpg_reio

![mpg_reio](figures/mpg_reio.png)

- **The Arinyo model is not the limit:** it fits mpg_reio to 0.97 / 0.53 / 0.43% in the three bands, as well as the
  training boxes.
- **He II reionization happens later than in the training set.** All 30 boxes have their maximum T0 at z = 3.5,
  mpg_reio at z = 3.0. At z = 2.25-2.75 its (sigT, gamma, kF) lies beyond about 90% of held-out boxes from the
  center of the suite: hotter, and with less pressure smoothing, than boxes with otherwise similar inputs.
  The emulator error follows that excursion (2-3% with a pressure input, up to 4% with kF alone) and is below about 1%
  at z >= 3.5.
- **Mean flux is not the cause**, although mpg_reio exceeds the training range at fixed redshift for z >= 2.75: the error
  falls below about 1% at z >= 3.5, where mpg_reio is still outside that range.
- Snapshot-level inputs do register the different history, but the suite has few examples of that combination. This is an
  inference from one simulation, which may differ in other aspects of its UV background; the identity of the UVB table
  used for its kF_filt and u0 is unverified.
- With the kF_filt of `forest_mpg7a` (fitted z_rei, 2-6% lower) the error at k > 3/Mpc drops from 2.5 to 1.8%
  (Matern-5/2) and the overall one from 1.88 to 1.84%.

## Convergence

A fit is accepted if the solver succeeded, the projected gradient of log MSE is below 1e-4, at least two independent
starts agree within 0.1% in loss, and no probe around the optimum (coordinates +-0.001 and +-0.01, Hessian eigenvectors
+-0.03) is lower. The last test allows for the measured roundoff of the loss (5 sigma) where 1e-8 is unreachable.

| | `arinyo_fixp3d` | joint |
|---|---:|---:|
| Stage E accepted | 370 / 372 | 372 / 372 |
| Ablations accepted | 372 / 372 (A-D) | 93 / 93 (A) |
| Accepted fits that needed the roundoff allowance | 8 | 6 |
| Largest projected gradient | 1.0e-4 | 9.8e-5 |
| Independent agreeing starts, median (min) | 6 (2) | 6 (2) |

- **Unresolved:** `mpg_14` kF + u0 mixture and `mpg_26` kF + kF_filt RBF, each with a single start at the lowest loss.
  Their losses are 51% and 39% above the best candidate of the fold, so they cannot be selected; they are missing from
  the kernel comparison (the u0 mixture is therefore not in the table).
- Three of four fits have several local minima. In 16 (fixp3d) and 8 (joint) accepted fits, optima tied in loss differ
  in the held-out P1D by more than 0.05%, at most by 9.6% (`mpg_22`, kF + u0, Matern-5/2). Only one of the selected
  fixp3d fits is among them (0.4%).

## Changes to the laptop implementation

- Retries from the same point counted as independent starts: 8 accepted fits depended on it. Starts now carry their
  ancestry.
- The driver continued past failed fits, never used the spare Sobol starts and rejected a fit after a probe without
  repairing it.
- The Sobol box (lengths 0.3-30) excludes the RBF optima (lengths 80-400): wider starts were added.
- L-BFGS-B stalls above the gradient limit when the covariance is nearly singular (condition number 1e11 for RBF):
  Newton steps from the exact gradient finish those fits.
- Checked: gradients against finite differences for every stage and kernel; block formula against explicit deletion
  (1.5e-8 in P1D or better); cached projection against `ArinyoModel.P1D_Mpc` (1e-15); all 127 laptop bundles reload.

## Limits

- 30 boxes; the pooled RMS is dominated by a few boxes near the edge of the suite (mpg_13, mpg_22, mpg_29).
- The hypercube never varies the timing of He II reionization: its errors do not include that effect.
- Every reference has the noise of one simulation box.

## Reproduce

```bash
cd ForestFlow/scripts/training_emulators/pressure_v2 && source environment.sh
FOLDS="$(echo full mpg_{0..29})" sbatch -q debug -N 8 -t 30 run_folds.slurm          # repeat until complete
python joint_targets_cache.py $FEATURES/optimization_v2/training_cache.npz $CAMPAIGN/joint_cache.npz
CACHE=$CAMPAIGN/joint_cache.npz TARGETS=joint STAGES=AE FOLDS="$(echo full mpg_{0..29})" sbatch -q debug -N 8 -t 30 run_folds.slurm
python campaign_status.py $CAMPAIGN/fits --list candidates.txt
python select_folds.py CACHE candidates.txt RESULTS && python summarize.py CACHE RESULTS/selected.txt RESULTS
python make_report.py $CAMPAIGN $CAMPAIGN/results/report --histories mpg_thermal_histories.csv
```

Covariance scores: cup1d `scripts/validation/a_mpg7a/score_pressure_variants.py`. mpg_reio: `diagnose_reio.py`. Cost:
26.9 CPU node-hours for both target sets. Outputs: `$SCRATCH/pressure_campaign` (fits, results, PROGRESS.md).
The figures are not in git: `make_report.py` writes them, and `$SCRATCH/pressure_campaign/README.md` has them beside it.
