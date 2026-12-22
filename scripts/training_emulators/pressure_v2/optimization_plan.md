# ForestFlow optimization plan for Sol-light

## Decision and scope

Can adding the filtering scale improve prediction on unseen simulations without losing accuracy on large scales? Separate optimizer reliability, loss choice and GP architecture. Keep the existing results intact. Use a new directory named optimization_v2 and append new sections to the [comparison](README.md) only after validation. CPU float64, ForestFlow only, no cosmological recovery, no changes to production labels or covariance.

## 1. Freeze the experiment

- Start from ForestFlow/scripts/training_emulators/nested_pressure.py and plot_nested_pressure.py. Record code revisions, data hashes, target provenance, integration grid, transforms, random seeds, BLAS threads, solver options and candidate definitions in a machine-readable manifest. Cache by manifest hash and split. Never skip a result just because its file exists.
- Keep arinyo_fixp3d, the eight target transforms, the existing common coordinates and the five rescalings. Verify 30 distinct boxes × 11 redshifts × 5 rescalings, unique keys, positive log inputs and matching thermal histories. Build block indices from simulation IDs. Test shuffled rows. The current reshape assumes 55 contiguous rows per box.
- Outer loop holds out one entire simulation. Inner leave-one-simulation-out (L1O) tunes on the other 29 boxes, with 28 training boxes per inner split. Repeat on all 30 for the final fit. Never initialize from a full-data optimum or another outer fold. Keep central, seed and reio entirely outside selection. Their past results are known, so describe them as stress tests.
- Reproduce the historical comparison implementation first, including its outer-training normalization. Its block inverse formula holds the mean and scales fixed across inner deletions. Compare against explicit deletion with identical preprocessing. For the new search use a fitted constant GP mean per target via ordinary kriging. Replace Q = K⁻¹ in the block residual identity by P = Q − (Q1)(Q1)ᵀ/(1ᵀQ1). Use E_g = P_gg⁻¹(Py)_g. Fit the same mean for final prediction and serialization. With shared relative nugget, target scaling cancels after inversion of the transform's affine standardization. Use fixed input units within an outer fold and express lengths in those units for explicit refits. Keep the nonlinear target transform fixed. Test agreement on physical predictions. Treat the mean change as a separate ablation.
- Historical mpg7a used joint-redshift targets. If recovered, repeat only the reference and selected procedure as a separate experiment on matched rows. Never mix target sets in a ranking.

## 2. Establish that minimization works

First reproduce the old objective at saved lengths for all 31 filtering-pair fits. Then run the new solver on that same objective before changing the mean, loss or kernel. Preserve every attempt.

1. Check analytic gradients with central directional differences over several step sizes (10⁻³ to 10⁻⁶ in log parameters), including near candidate optima. Test each kernel, nugget and mean derivative. Check block predictions against explicit Cholesky refits on small fixtures and at least three real inner deletions. Target agreement within 10⁻⁶ in fractional P1D. Investigate discrepancies before scaling up.
2. Optimize log lengths in [log(0.02), log(1000)] in standardized units. Compare fixed relative nugget 10⁻⁷ with a tunable variance in [10⁻⁹, 10⁻³], keeping numerical jitter fixed at 10⁻⁸. Record both. Use Cholesky solves, monitor conditioning and solve residuals, reject nonfinite spectra. Never silently increase jitter during a search.
3. Use eight deterministic starts per candidate per fold. Include lengths 1 and 3, a nearly inactive filtering coordinate, and five scrambled Sobol starts spanning lengths 0.3–30 and the allowed nugget range. Include the matched kF optimum with filtering disabled as an explicit boundary candidate for nested kernels. Fit that control using the same training split. Parameterize filtering relevance with an exact zero option. A worse optimized inner loss than the available nested control signals an implementation or search problem. Outer loss can still worsen.
4. Start with L-BFGS-B, analytic gradients, maxiter 500, maxls 60, ftol 10⁻¹² and gtol 10⁻⁶ on log MSE (MSE in percent squared, floored at 10⁻¹⁶). Log termination message, evaluations, wall time, active bounds, objective and projected gradient. For stationarity use the infinity norm of x minus clip(x − gradient, lower, upper) in optimization coordinates.
5. Require solver success, finite predictions, reproducible objective, projected norm ≤10⁻⁴ and at least two independent successful starts within 0.1% of the best loss. Check feasible coordinate perturbations of 0.001 and 0.01 for improvements above numerical noise. Compare predictions from tied solutions. Record weakly constrained lengths. A length at its ceiling suggests testing removal of that coordinate.
6. On failure check gradients and conditioning first. Retry with bounded trust-constr and a quasi-Newton Hessian. If basins disagree, add eight Sobol starts, then bounded CMA-ES with two fixed seeds and 1500 evaluations each, followed by local polishing. Apply the same acceptance tests. If any failed attempt found a materially lower loss, resolve it before accepting. A failed start may be superseded, never discarded from the log. Require 31/31 accepted fits per reported candidate. Mark unresolved candidates incomplete and withhold a winner. No finite search proves global optimality.
7. Time a smoke run on three predetermined outer boxes (mpg_0, mpg_14, mpg_29). Estimate full CPU cost and memory before parallelizing. Use these runs for numerical checks only. Run folds in separate processes with bounded BLAS threads and checkpoint every start.

## 3. Vary one ingredient at a time

Run these controls on kF and kF + kF_filt. Carry each change forward in order. Keep the old fixed nugget until step D.

| Step | Change | Question |
|---|---|---|
| A | Original shared Matérn 5/2, original linearized loss on 1–5.5, multistart | Did the single start miss a better solution? |
| B | Fit constant mean inside each deletion | Does the fixed inner mean matter? |
| C | Exact nonlinear log P1D loss on the same k grid and band | Does linearization change the optimum? |
| D | Tune nugget jointly | Does regularization stabilize interpolation? |
| E | Exact loss with equal weights for 0.1–1, 1–3 and 3–5.5 Mpc⁻¹ | Does training on large scales recover their accuracy? |

For C–E reconstruct predicted transformed targets as y − E, invert the transforms and project nonlinear Arinyo spectra at the held-out simulation's cosmology. Differentiate through the projection at the predicted targets. Use cached quadrature and JAX vector-Jacobian products. Check against the scalar integrator. Average squared 100 ln(P_pred/P_fit) within each band, then equally across bands, fluxes, redshifts and boxes. Assign shared edges to the upper band. Use the same exact E score to compare candidates even when they train on different losses. Keep measured P1D as a separate diagnostic to avoid rewarding cancellation of Arinyo fit errors.

## 4. Architecture comparison under E

Use the same solver budget, folds, nugget policy and loss. Let x contain the common inputs and kF, and f be log kF_filt. Normalize kernel diagonals to unity. Use independent length scales per coordinate.

| ID | Kernel or representation | Purpose |
|---|---|---|
| K0 | Matérn 5/2 on x | Matched control |
| K1 | Matérn 5/2 on (x,f) | Reference |
| K2 | Matérn 3/2 on (x,f) | Allow rougher dependence |
| K3 | Squared exponential on (x,f) | Test smoother dependence |
| K4 | (1−w) M(x,x′) + w M(x,x′) M(f,f′), shared x lengths, 0 ≤ w ≤ 1, M Matérn 5/2 | Allow a filtering-dependent contribution with exact K0 limit |
| K5 | K1 with f replaced by log(kF_filt/kF), retaining the original kF coordinate | Test whether relative smoothing separates correlated inputs |

Fit a matched kF-only control for K2 and K3. Include w = 0 and 1 explicitly for K4. For K5 check the units of both scales before taking the ratio. Report correlations, length scales and w across folds. If a separate follow-up is warranted, split the GP into bias and nonlinear Arinyo output groups with separate kernels trained jointly on P1D. Defer neural networks and eight independent kernels until the simpler comparison is understood.

## 5. Selection and deliverables

- Inside each outer fold choose by inner E loss alone among the frozen architecture candidates. Within 1% in MSE prefer fewer fitted hyperparameters, then the reference kernel, then fixed ID order. Report both the best filtering-pair procedure and the unrestricted procedure including kF controls. Score the chosen procedures on the untouched outer box. Repeat selection on 30 boxes before evaluating external simulations. Report selection frequency. Per-architecture outer tables are descriptive. Selecting the smallest outer score and quoting it as unbiased would introduce selection bias.
- Report pooled RMS fractional errors as in README, nominal and all flux, large/middle/small scales, per-redshift signed bias, median, 90th percentile and worst box. Show paired differences against K0 and K1 by box. Bootstrap the 30 paired boxes together 5000 times for descriptive intervals. Overlapping training folds limit their interpretation. Flag any >10% relative worsening of large-scale RMS or 90th-percentile box RMS for review. These are proposed review thresholds.
- Retain DR1 + HIRES covariance-weighted squared residuals against fits and against measured spectra separately, with central, seed and reio columns. Plot reio by redshift with matched nominal L1O mean and 16–84% band. Also show fit/simulation to isolate the part no emulator of these targets can remove. Inspect reio's nearest training distances in the pressure plane and full input space by redshift.
- Save manifest, per-start logs, fold winners, out-of-fold predictions, bundle reload tests, tables and plots. Append convergence counts, fallback counts, worst projected gradient, runtime and unresolved issues to README. Require a reproducible single command for smoke, full, summarize and plot modes. No deployment or cosmological fits.
