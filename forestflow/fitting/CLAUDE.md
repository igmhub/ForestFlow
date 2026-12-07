# forestflow/fitting

Fits the 8 Arinyo coefficients to one simulation snapshot's P3D + P1D. These fits (`arinyo_fixp3d`) are the
emulator training targets. Public API: `from forestflow.fitting import ArinyoFitter, FitData, gaussian_p3d_relative_error`.

## Modules
- `arinyo.py`: `ArinyoFitter` (imports matplotlib at module load).
  - `__init__(zlist=MPG_SIM_REDSHIFTS, kmin_3d=0.01, kmax_3d=4.5, kmin_1d=0.01, kmax_1d=7.0, n_k_bins=20,
    n_mu_bins=16, boxsize=67.5, bounds=None)`; `PARAM_NAMES` = Arinyo order; built-in `bounds` in that order:
    bias (-1,-0.01), bias_eta (-0.5,-0.01), q1 (0,5), q2 (-2,2), kvav (0.2,15.5), av (0,2), bv (1,5), kp (4,50).
  - `prepare_simulation(sim, is_mpg=True)`: builds `ArinyoModel`/linear theory (`_build_model`, cached per cosmology),
    cuts P3D/P1D (`_prepare_p3d`, `_prepare_p1d`), errors from `errors._get_err_p3d/_get_err_p1d`, init params from
    `sim["arinyo_fixp3d"]` if present, stores `FitData` on `self.data`. MPG -> hybrid averaging; `is_mpg=False` -> centres + warning.
  - `prepare_simulation_external(...)`: arbitrary measured P3D/P1D (keyword-only).
  - `chi2(params)`, `residuals(params)`, `predict(params)` (model on prepared grid).
  - `fit(x0, bounds, method="L-BFGS-B", maxiter=500, ftol=1e-2)` -> scipy result; sets `result`, `best_params`, `best_chi2`.
  - `fit_iterative(...)` and `fit_nelder_mead(...)` use `self.bounds`.
  - `params_to_dict` / `params_from_dict` (vector <-> dict in `PARAM_NAMES` order).
  - `save_results(filename, *, snapshots, initial_chi2, chi2, success, message, arinyo, simulation_label, postproc)`.
  - `plot_fit`, `plot_residuals`.
- `data.py`: `FitData` container (z, linear, power_model, k1d/p1d/std_p1d, k3d/mu3d/p3d/std_p3d, ini_params);
  std arrays are fractional.
- `errors.py`: `gaussian_p3d_relative_error(mode_counts, count_convention="full", fractional_floor=0.0)`;
  private smooth error templates `_get_err_p1d`, `_get_err_p3d`.

## Call chain
archive snapshot (`GadgetArchive3D.training_data[i]`) -> `ArinyoFitter().prepare_simulation(sim)` -> `fit()` /
`fit_iterative()` -> `save_results(...)`. Batch driver: `scripts/fit_p3d/fit_pflux.py`; notebooks `notebooks/arinyo_fits/`.
Stored fits are read back by `GadgetArchive3D.add_arinyo_fixp3d` from `data/best_arinyo/cabayol23_fixp3d/Arinyo_fit_<sim>.npy`.

## Pitfalls
- `fit()` does NOT use `self.bounds` by default: `bounds=None` -> unconstrained optimiser (L-BFGS-B unbounded).
  Pass `bounds=fitter.bounds` explicitly if bounds are wanted.
- k cuts: kmin inclusive, kmax exclusive, 1/Mpc. Defaults (kmax_3d 4.5, kmax_1d 7.0) differ from GP metadata
  (`kmax_1d_iMpc=6.0`) and from `archive.helpers.get_sim_power` (4/5): check which cuts produced a given fit.
- `_build_model` caches `(linear, ArinyoModel)` by `(sim_label, cosmo_params)` and builds a full CAMB cosmology per
  new key (slow); `zlist` default `MPG_SIM_REDSHIFTS` = 2.0..4.5 step 0.25.
- Parameter vectors are positional; reordering `PARAM_NAMES` breaks saved fits and emulator targets.
- Tests: `tests/test_fitting_api.py`, `tests/test_gaussian_fitting_errors.py`, `tests/test_external_hybrid_geometry.py`.
