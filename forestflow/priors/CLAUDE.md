# forestflow/priors

Two parts: (1) packaged DESI DR1 P1D priors (`core.py`, imported with the package); (2) the CM2026 prior analysis
(`processing`, `loaders`, `importance`, `plots`; used by `notebooks/Figures_CM2026`, not a production inference path).

## core.py (production)
- `get_IGM_priors(z, tag="DESI_DR1_P1D", return_all=False)`: reads `data/priors/priors_cosmo_IGM_from_p1d.npy`
  (via `get_data_path()`); keys `Delta2_p, n_p, mF, gamma, sigT_Mpc, kF_Mpc`.
- `get_arinyo_priors(z, tag="DESI_DR1_P1D", return_all=False)`: reads `data/priors/priors_arinyo_from_p1d.npy`;
  keys `bias, beta, q1, q2, kvav, av, bv, kp`.
- Both: 1000 samples x 12 redshifts `zs = [2.2, 2.33, 2.4, 2.6, ..., 4.2]`; return
  `{"mean","std","percen_5","percen_95"} -> {param: value}` linearly interpolated in z; `return_all=True` also
  returns the raw dict. z outside [2.2, 4.2] raises ValueError. Only tag `"DESI_DR1_P1D"` exists.
- Pitfall: Arinyo priors carry `beta`, NOT `bias_eta` (convert with `utils.parameters.transform_arinyo_params`,
  `bias_eta = bias*beta/f`); `bias` forced negative (`-|bias|`) before statistics.
- Not the same as `GadgetArchive3D.get_input_summary` / `get_arinyo_summary` (training-set ranges).

## Analysis modules (optional deps: `getdist`; `vega`/`astropy` for BAO; `[priors]` extra)
- `processing.py`: `INT_DATA_FOLDER="int_data_figs"` (relative to CWD); `set_map_igm_p3d(lab_sample, pars_chain,
  store_p1d, store_p3d, emulator_label="forest_mpg_gp", ...)` maps P1D posterior samples through the emulator to Arinyo
  (+ optional P1D/P3D); `add_p1d_sys` (bias_delta/beta systematic, `zeff=2.33`), `set_getdist_samples`,
  `set_cmbspa_sig8z`, `set_desifs_sig8z`, `sample_cosmo_dict`, `accel2_k_mu_grid`.
- `loaders.py`: `load_p1d_chain_for_forestflow(lab_sample="desi")` reads `<int_data>/<lab>_priors_cosmo_IGM_from_p1d.npy`
  written by cup1d (`cup1d.postprocessing.forestflow_priors.set_process_p1d_chain`; raises FileNotFoundError with
  that hint); `load_map_igm_p3d(lab_sample, zeff, emu_type="legacy"|"new", ...)` (legacy = paper cINN products in
  `int_data_figs/legacy_emu`, not regenerable; "new" regenerates on cache miss); `load_BAO_data`, `load_bao_weights`,
  `load_p1d_data`, `load_sys_shift`, `SYS_FIXED`.
  External data under `get_lya_data_path()`: `lya_bao/dr1`, `lya_bao/dr2`, `lya_bao/fits_andreu`.
- `importance.py`: Gaussian fit of BAO samples (`fit_gaussian`: `b_delta_sigma8`, `b_eta_f_sigma8`), importance
  reweighting (`combine`, `combine_inplace`, `combine_corr`, `combine_gaussian_corr`), `fit_to_mean_cov`, `gaussian_ellipse`.
- `plots.py`: figure/table functions for CM2026 (`plot_*`, `table_cosmo_igm`, `load_accel2_mcmc_fits`).

## Rules
- Never import cup1d here (cup1d depends on ForestFlow); chain decoding lives in cup1d.
- Imports of getdist/vega/astropy must stay inside functions (`tests/test_import_hygiene.py`).
- Workflow: `notebooks/Tutorials/Tutorial_priors.py`, `notebooks/Figures_CM2026/desi_priors.py`.
