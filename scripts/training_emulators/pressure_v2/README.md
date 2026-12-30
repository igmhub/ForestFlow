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
- **No emulator is selected yet.** The best alternatives still have to be compared on the recovery of cosmological
  parameters. **Best candidate so far on P1D accuracy:** kF + kF_filt entering as ln(kF_filt/kF), Matern-5/2, constant mean, tuned nugget,
  `arinyo_fixp3d` targets. It is what the tuning loss selects with all 30
  boxes, and in 22 of the 30 leave-one-out repetitions. This choice of
  kF_filt over u0 rests on small scales and on kF_filt being available already as a sampled cup1d parameter, not on a
  significant difference.
- **The gain over the `forest_mpg7a` recipe is small:** -0.08% against the simulations (95% -0.26 to +0.10) for the
  selection procedure. With the ratio kernel in every fold it is -0.15% (-0.30 to +0.01), better in 22 of 30 boxes.
- **mpg_reio stays at 1.8%** whatever the pressure input, concentrated at z = 2-3.25. This matters: of all the boxes, mpg_reio
  is the one whose temperature history agrees best with observations (see below).

## How to read this page

- **Box:** one simulation. The suite has 30 training boxes with different cosmologies and gas histories (`mpg_0` to
  `mpg_29`), each with 11 redshifts and 5 rescalings of the mean flux. Three more boxes are never used for training:
  `mpg_central` (center of the parameter space), `mpg_seed` (same as central, other random phases) and `mpg_reio`
  (another reionization history).
- **Left-out ("held-out") error:** train the emulator with 29 boxes, predict the 30th, compare. It is repeated 30 times
  so that each box is left out once. Each repetition is a **fold**.
- **Tuning ("inner") loss:** the emulator has free settings, such as the correlation length of each input. In each fold
  they are chosen without looking at the left-out box: the same leave-one-out game is played among the remaining 29
  boxes (leave one out, predict it from 28), and the settings with the smallest mean squared error win. That mean squared
  error is the inner loss. The kernel is also chosen with it.
- **RMS error:** the root of the mean squared relative P1D error, 100 (emulator/reference - 1), in percent.
- **Pooled RMS:** one RMS for the whole suite. All squared errors of the 30 left-out boxes, 11 redshifts and k bins of the
  band are put together, averaged, and the root is taken at the end. It is not the average of the 30 box errors: squaring
  gives large weight to the few worst boxes. The **median box** describes a typical box instead.
- **Kernel:** the function that says how fast the emulated quantity may vary with the inputs. RBF is the smoothest,
  Matern-5/2 is rougher and Matern-3/2 rougher still. "Mixture" is a weighted sum of a kernel that sees the added pressure
  input and one that does not.
- **kF, kF_filt, u0:** kF is the pressure smoothing scale measured in the snapshot. kF_filt is the filtering scale
  calculated from the thermal history up to that redshift, and u0 the heat injected per unit mass up to then.
- **Ratio kF_filt/kF:** the emulator gets ln(kF_filt/kF) as its second pressure input instead of ln(kF_filt); kF itself
  stays as an input. The information is the same, but kF and kF_filt are strongly correlated, so giving both means
  giving nearly the same number twice. The ratio carries only what kF_filt adds to kF, and has its own correlation length.
- **Stages A to E:** successive versions of the training, each changing one ingredient (see "Kernels and training loss").

## Data and validation

30 hypercube boxes x 11 redshifts x 5 mean-flux rescalings (1650 rows). Each outer fold leaves out one box with all its
rescalings; the hyperparameters and the kernel are chosen from the leave-one-box-out loss of the other 29. mpg_central,
mpg_seed and mpg_reio are predicted by the fit to all 30 boxes and enter no choice. They had been looked at in earlier
work, so they are stress tests, not blind tests. mpg_central is in the training set of the production
emulator, forest_mpg_u0 (`production.py`, last section); there neither it nor mpg_seed (same cosmology) is an independent test.

Errors are RMS of P1D emulator/reference - 1 over 64 log-spaced k in 0.1-5.5/Mpc at nominal mean flux. "vs fit" uses the
P1D of the Arinyo fit; "vs simulation" the measured P1D, the only fair reference between the two target sets.

## Accuracy on left-out boxes (kernel selected in each fold, `arinyo_fixp3d`)

RMS error vs fit [%]:

| Inputs | k 0.1-1 | 1-3 | 3-5.5 | all | median box | 90% of boxes below | worst box | central | seed | reio |
|---|---:|---:|---:|---:|---:|---:|---|---:|---:|---:|
| kF | 0.88 | 0.90 | 1.77 | 1.07 | 0.65 | 1.48 | 3.14 (mpg_22) | 0.62 | 0.57 | 2.35 |
| kF + kF_filt | 0.85 | 0.97 | 1.27 | 0.96 | 0.47 | 1.57 | 2.88 (mpg_13) | 0.19 | 0.38 | 1.84 |
| kF + u0 | 0.77 | 0.86 | 1.48 | 0.94 | 0.57 | 1.47 | 2.42 (mpg_22) | 0.24 | 0.31 | 1.86 |

![Held-out boxes](figures/held_out_boxes.png)

**Is one set of inputs really better than another?** Each entry below is the pooled RMS of the first option minus that of
the second, in percent of P1D. Negative means that the first is more accurate. For example, at k = 3-5.5/Mpc kF + kF_filt has
1.27% and kF alone 1.77%, so the difference is -0.49% (from unrounded values). The brackets give the 95% interval; if it
contains zero, the 30 boxes cannot tell the two options apart.

| Difference | k 0.1-1 | 1-3 | 3-5.5 | all |
|---|---|---|---|---|
| kF_filt - kF | -0.04 (-0.41, 0.24) | 0.08 (-0.18, 0.32) | **-0.49 (-0.76, -0.25)** | -0.11 (-0.41, 0.11) |
| u0 - kF | -0.11 (-0.34, 0.08) | -0.04 (-0.20, 0.10) | -0.29 (-0.56, 0.03) | -0.14 (-0.29, 0.03) |
| kF_filt - u0 | 0.08 (-0.12, 0.25) | 0.12 (-0.11, 0.30) | -0.20 (-0.49, 0.08) | 0.02 (-0.19, 0.21) |

**How the interval is obtained (bootstrap):** draw 30 boxes at random from the 30, with repetition, so that some appear
twice and others not at all. Calculate the pooled RMS of both options on that same draw and subtract. Repeat 5000 times
and take the range that contains the central 95% of the differences. Whole boxes are drawn, never single redshifts or
k bins, because errors within a box are strongly correlated. No emulator is retrained. The interval answers: how much would
this difference change with another set of boxes? It is approximate, because the 30 emulators share most of their training
boxes.

**What do these errors mean for the data?** The next table weights the errors with the DR1 + HIRES measurement. For each box,
the emulator error (emulator minus reference P1D) is interpolated to the redshifts and k bins of the measurement, giving a
vector r, and the score is r^T C^-1 r with C the covariance of the data. It is the chi2 that the emulator error alone would
add if the data were that box without noise. Zero is perfect, and errors where the data are precise count more.

- *Nominal flux:* only the original mean flux of each box, not the 5 rescalings.
- *No nuisance refit:* the emulator error enters as it is. In a real fit, the IGM, contaminant and cosmological parameters
  would move and absorb part of it, so the chi2 left over would be smaller. The score does not say whether the absorbed
  part biases the cosmology. Only the recovery test does.
- *Beyond 5.5/Mpc:* the comparison stops there, but some data go further; there the error is kept at its last value.

| Inputs | median box | 90% of boxes below | central | seed | reio | median, vs simulation | reio, vs simulation |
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

How well does each kernel do, and would we have picked it without looking at the left-out boxes? Both columns are mean
squared P1D errors in %^2, with the three k bands weighted equally, averaged over the 30 repetitions (`arinyo_fixp3d`):

- **inner:** error among the 29 boxes available for tuning. It is used to choose the settings and the kernel.
- **held-out:** error on the box left out, never used for any choice. It is the honest estimate of the accuracy.

The kernel is chosen with the first column only; the lowest value there is the ratio kF_filt/kF (0.49):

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

mpg_reio has a later He II reionization than the 30 training boxes, so it tests whether the emulator can extrapolate to a
different thermal history.

![mpg_reio](figures/mpg_reio.png)

- **Left, temperature history.** Gray: training boxes. Black points: Gaikwad+21. Purple: best fit and 95% interval of
  Villasenor+22, a model fitted to the flux power spectrum and He II opacity (read from their Figure 11, because no
  table is given; reading the Gaikwad+21 points from the same figure returns the published values to about 0.1%).
- **Middle, emulator error.** RMS over k of the P1D error of mpg_reio. Blue band: the same error for the left-out training
  boxes with kF + kF_filt, from the median to the 90th percentile. Dashed: error of the Arinyo fit itself.
- **Right, position of the inputs. This is not an error.** It says how far (sigT, gamma, kF) of a box is from the center of
  the training boxes at that redshift, in units of their scatter and taking their correlations into account. The gray
  band is the same for the left-out training boxes.

### Is mpg_reio realistic?

**Yes, more than the training boxes.** Its T0 peaks at z = 3.0, as in both observational results, while all 30 training
boxes peak at z = 3.5. chi2 of T0 against the 10 points of Gaikwad+21, without correlations between redshifts:

| Box | chi2 of T0 | with free overall T0 factor | factor | chi2 of gamma |
|---|---:|---:|---:|---:|
| mpg_reio | 19.9 | 6.6 | 0.90 | 16.8 |
| next best box (mpg_23) | 32.4 | 32.0 | 1.02 | 150.1 |
| mpg_central | 33.3 | 32.8 | 1.02 | 26.0 |

- mpg_reio has the lowest T0 chi2 of the 33 boxes. Most of its chi2 comes from z = 3.4-3.8, where it is 2 to 3 sigma
  too hot. With 10% lower T0 its shape agrees well, and no other shape does (next best 27.5).
- It is 5-12% hotter than Villasenor+22 at all redshifts, at or above the upper edge of their 95% interval, but with the same
  shape.
- This tests T0 and gamma only, not the mean flux or the pressure smoothing.

**So mpg_reio is not an exotic case.** The emulator is least accurate for the thermal history that observations prefer.

### Size and origin of the error

RMS over all k, kF + kF_filt [%]. "Excess" is what must be added in quadrature to the pooled left-out error to
reach the one of mpg_reio:

| z | 2.0 | 2.25 | 2.5 | 2.75 | 3.0 | 3.25 | 3.5 | 3.75 | 4.0 | 4.25 | 4.5 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| mpg_reio | 1.95 | 2.73 | 2.88 | 2.74 | 2.33 | 1.52 | 0.54 | 0.10 | 0.48 | 0.84 | 1.03 |
| left-out boxes, pooled | 1.53 | 1.03 | 0.80 | 0.71 | 0.78 | 0.82 | 0.83 | 0.75 | 0.68 | 0.67 | 1.45 |
| excess | 1.21 | 2.52 | 2.77 | 2.64 | 2.19 | 1.28 | 0 | 0 | 0 | 0.51 | 0 |

- **The excess is large, not slight:** at z = 2.25-3 the error is 2.6 to 3.9 times the pooled left-out error, and at
  z = 2.5-2.75 it is larger than for any training box. From z = 3.5 the error is normal.
- **It is coherent.** With kF + kF_filt the P1D at k < 1/Mpc is predicted 3.2 to 3.6% too low at z = 2.25-2.75; at
  k > 3/Mpc the error changes from +2% at z = 2 to -4.5% at z = 3.
- **The Arinyo model is not the limit:** it fits mpg_reio to 0.97 / 0.53 / 0.43% in the three bands, as well as the
  training boxes.
- **Probable cause:** at z = 2.25-2.75 the gas is hotter, and has less pressure smoothing, than in training boxes with
  otherwise similar inputs (right panel). The snapshot-level inputs do register this, but the suite has few such cases.
  It is an inference from one box, which may differ in other aspects of its UV background; the UVB table used for its
  kF_filt and u0 is unverified.
- **Mean flux is not the cause:** mpg_reio is above the training range for z >= 2.75, but the error is normal at z >= 3.5,
  where it is still above.
- With the kF_filt of `forest_mpg7a` (2-6% lower) the error at k > 3/Mpc drops from 2.5 to 1.8% (Matern-5/2), and over
  all k from 1.88 to 1.84%.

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
- The training boxes never vary the timing of He II reionization, and all have their T0 peak too early (z = 3.5;
  observed 3.0). Their errors do not include that effect.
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

## Production emulator: forest_mpg_u0

The configuration kF + u0, RBF, stage E, trained on the 30 boxes + mpg_central (31 x 55 rows): `production.py` (tasks in its docstring). The extra boxes enter as the
hypercube ones, with the five mean-flux rescalings; the Arinyo fits of rescalings 1-4 come from `scripts/fit_p3d/fit_rescalings.py`
(`data/best_arinyo/cabayol23_fixp3d_rescaled/`; it reproduces the P1D of the stored fits of mpg_0 and mpg_13 to 0.01% rms).

Leave-one-out RMS over the 30 hypercube boxes [%], k 0.1-1 / 1-3 / 3-5.5 per Mpc:

| training set | kernel tuned on the whole set | kernel re-tuned without each box |
|---|---|---|
| 30 boxes (forest_mpg7p_u0) | 0.56 / 0.56 / 0.86 | 0.79 / 0.84 / 1.39 |
| **+ mpg_central (forest_mpg_u0)** | **0.53 / 0.56 / 0.78** | **0.64 / 0.68 / 1.01** |
| + average of central and seed | 0.64 / 0.69 / 0.91 | |
| + central + seed (kernel of + central) | 0.63 / 0.72 / 1.08 | |
| + central + reio | 0.67 / 0.72 / 1.12 | |
| + average + reio | 0.70 / 0.76 / 1.23 | |

mpg_central left out: 0.12 / 0.20 / 0.27. The covariance files use the first column's convention with all 31 boxes. mpg_reio and mpg_seed stay out.

## Control without u0: forest_mpg_kF (2026-12-29)

The recipe and boxes of forest_mpg_u0 with the six inputs of forest_mpg_gp: kF, Matern-5/2 (lowest tuning loss: 0.980; RBF 1.046, Matern-3/2 1.034,
all %^2), stage E, 30 boxes + mpg_central. `EMULATOR=forest_mpg_kF python production.py export C strict`. The tuning loss is the same from four starts.
Leave-one-out RMS over the 30 hypercube boxes [%], k 0.1-1 / 1-3 / 3-5.5 per Mpc:

| emulator | kernel tuned on the whole set | kernel re-tuned without each box |
|---|---|---|
| forest_mpg_kF | 0.61 / 0.63 / 1.44 | 0.79 / 0.81 / 1.72 |
| forest_mpg_u0 | 0.53 / 0.56 / 0.78 | 0.64 / 0.68 / 1.01 |

The stored errors of forest_mpg_gp are 2.74 / 2.96 / 3.68 (a few boxes dominate, mpg_28 14%). The covariance files of forest_mpg_kF use the second
column, those of forest_mpg_u0 the first. It separates the effect of u0 from that of the new training; it does not replace forest_mpg_u0.
