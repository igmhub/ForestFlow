# forestflow/emulator

Maps 6 emulator inputs -> 8 Arinyo coefficients; `p1d.py` turns them into P1D for cup1d.

## Modules
- `loading.py`: `load_emulator(label="forest_mpg_gp", **kw)` single entry point; `load_l1o_emulator(label, idx, sim_label)`;
  `GP_EMULATOR_LABELS` (forest_mpg_gp, forest_mpg7, forest_mpg7a, forest_mpg7b), `EMULATOR_LABELS`, `gp_emulator_path(label)` ->
  `data/gp_emulators/<label>.pkl`; `forest_mpg_u0` (production: kF + u0, 30 boxes + mpg_central), `forest_mpg_kF` (its control without u0) and every `forest_mpg7*` label (trial variants too, e.g. forest_mpg7a_opt) is an `.npz`
  bundle, `forest_mpg7b*` -> `ArinyoGP7bEmulator`, other `forest_mpg7*` -> `ArinyoGP7Emulator`.
- `arinyo_gp7.py`: `ArinyoGP7Emulator` (forest_mpg7: 7 inputs, shared unit-amplitude Matern-5/2, zero mean, `.npz` bundle of
  arrays, `fit`/`evaluate`/`predict_physical(xp)`/`numerical_state`/`save`/`load`), `filtering_inputs(records, z_reion=None)` (training
  kF_filt from each simulation's T0 snapshots; z_reion: common 15, or a mapping such as `simulation_z_reion()` from
  `data/mpg_reionization.csv` for forest_mpg7a, bundle `metadata["filtering"]["z_reion"] = "own"`). Training:
  `train_forest_mpg7.py [--z-reion own] [--name]`. Trained by `scripts/training_emulators/train_forest_mpg7.py` (also writes
  `data/covariance/l1O_cov_forest_mpg7.npy`); targets `data/best_arinyo/joint_k3d4.5_k1d6.0/`.
- `filtering.py`: filtering wavenumber (Gnedin & Hui) from the sigT history: `filtering_quadrature(z, n_nodes=8)` (Gauss-Legendre
  in a between z and `Z_HOLD=4.5`, closed form above, sigT held there up to `Z_REION=15`), `cosmology_factor(Omega_m, H0)`,
  `omega_m_cb`, `filtering_wavenumber(sigT2_nodes, sigT2_hold, q, factor, xp)`, `filtering_wavenumber_from_history`,
  `snapshot_history` (sigT^2 linear in z).
- `arinyo_gp_jax.py`: JAX GP training tools (kernels, means, closed-form grouped LOO); `arinyo_gp_numerics.py`: frozen NumPy/JAX
  mean of both GP bundles (`ArinyoGPNumericalState.log_inputs`: inputs entering as logs).
- `labels.py`: `DEFAULT_EMULATOR_KEY="forest_mpg_cinn"` (torch-free; default key of `P3DEmulator`, NOT of `load_emulator`).
- `arinyo_gp.py`: `ArinyoGPConfig` (Matern nu, nugget `alpha`, `fit_amplitude`), `ArinyoGPTrainingData`,
  `prepare_arinyo_gp_training_data`, `split_groups`/`select_groups` (split by whole simulation, no leakage),
  `train_arinyo_gp`, `ArinyoGPEmulator` (`evaluate`, `predict_transformed(return_std=)`, `save`/`load` pickle),
  `transformed_metrics`.
- `p3d_cinn.py`: `P3DEmulator` (FrEIA cINN, torch). Train (`train=True, training_data, save_path`) or load
  (`key` -> `data/emulator_models/<key>`, or `model_path`+`transf_file`). `evaluate` draws latent samples.
- `training.py`: `get_training_data(list_sims, zmin, zmax, drop_sim, type_fit)` -> `{input_par, other_par, output_par}`;
  `Transf_data` (log transforms + standardization, optional Fisher whitening; saved as `*_transf.npy`).
- `bundle.py`: cINN manifest (`write_manifest`/`load_manifest`, sha256 via LaCE); legacy bundles without manifest load unchecked.
- `network.py`: `init_xavier`, `_training_data_fingerprint` (torch).
- `covariance.py`: `data_for_l10_forest(archive, emulator_label, fit_label, kmax_Mpc)` L1O P1D residuals.
- `p1d.py`: `P1DEmulator` (cup1d/lya_interface adapter).

## Call chains
- GP: `load_emulator()` -> `ArinyoGPEmulator.load` -> `evaluate(dict | list[dict])`
  -> `transform.transf_stand(input)` -> `_posterior_mean` (= `gp.predict` mean, faster) -> inverse `transf_stand(output)`.
- P1D: `P1DEmulator(name_emu)` -> `set_cosmology(dict | LaCE cosmo)` (builds `ArinyoModel`) -> `set_linear_theory(zs)`
  -> `emulate_p1d_Mpc(zs, k_iMpc, emu_pars)` -> `evaluate_arinyo` -> `ArinyoModel.P1D_Mpc` (default `P1DIntegratorKMu`).
  Batched: `k_iMpc` shape `(n_batch, n_z, n_k)` + `cosmology_parameters` or `cosmologies`.

## Labels and inputs
- `forest_mpg_gp`: default, deterministic (`uses_sampling=False`), trained on `arinyo_fixp3d` fits of 30 sims
  `mpg_0..mpg_29`; metadata `model_domain`: `kp_iMpc=0.7`, `kmax_3d_iMpc=4.5`, `kmax_1d_iMpc=6.0`, `zmax=4.6`.
- `forest_mpg7`: 7 inputs (+ `kF_filt_Mpc`), trained on the joint-z fits (cut 4.5/6), hyperparameters by leave-one-out
  ln P1D error; L1O P1D k 3-5.5 0.60/1.11/3.1 % (median/84th/max) vs 1.25/2.96/11.7 for forest_mpg_gp
  (cup1d `scripts/validation/forestflow_gp7/`).
- `forest_mpg_cinn`: cINN for 2025 paper figures; `forest_mpg`: deprecated legacy bundle (FutureWarning),
  domain from `_LEGACY_MODEL_DOMAINS` (kmax 4/4, zmax 4.1).
- Inputs (order = `input_labels`): `Delta2_p`, `n_p` (linear power amplitude/slope at pivot `kp_iMpc=0.7` 1/Mpc),
  `mF` (mean flux), `sigT_Mpc` (thermal broadening, Mpc), `gamma` (T-rho slope), `kF_Mpc` (pressure scale, 1/Mpc).
- GP training input range (physical): Delta2_p 0.135-0.781, n_p -2.348 to -2.252, mF 0.129-0.883,
  sigT_Mpc 0.077-0.155, gamma 1.12-1.82, kF_Mpc 7.9-18.5. No range check on evaluate: extrapolates silently.
- Outputs: `ARINYO_PARAMETER_NAMES` (bias, bias_eta, q1, q2, kvav, av, bv, kp). `kp` here is the Arinyo pressure
  cutoff (~10 1/Mpc), unrelated to pivot `kp_iMpc`/`kp_Mpc`.

## Pitfalls
- `Transf_data.transform`: `bias` stored as `log(-bias)` (bias must be negative), `kvav` and `Delta2_p` as `log`.
  `transf_stand(..., type_stand="input"|"output", direct=True|False)`; GP `predict_transformed` std is in transformed space.
- cINN `evaluate`: `Nrealizations` default 2048, must be even for antithetic samplers; options `sampler`, `statistic`,
  `aggregation_space`, `draw_policy`, `latent_indices`/`latent_group_ids` (mutually exclusive). Warns >250 inputs.
  `P1DEmulator.evaluate_arinyo` forces `latent_indices=0` for every row and `threadpool_limits(1)` (batch-invariant).
- `load_emulator` pops `compile_model` for GP; for cINN it passes kwargs to `P3DEmulator`.
- `load_l1o_emulator`: GP path is `l1O_<sim_label>.pkl` (ignores `emulator_label`); cINN key `l1O/<label>_l1O_<idx>`.
  On-disk `data/emulator_models/l1O/` holds only `forest_mpg_l1O_*` (legacy); GP L1O pickles not in `data/gp_emulators/`.
- `P1DEmulator.set_linear_theory` caches by (cosmology dict, z); `set_cosmology` resets cache. Mock-smoothing props
  (`emu_type`, `kmax_Mpc`, `input_norm`, `norm_imF`, `func_poly`) lazily load LaCE `CH24_mpgcen_gpr`.
- GP bundle is a pickle (sklearn + `Transf_data`): only load trusted files; sklearn version must be compatible.
- Only `P3DEmulator` imports torch (lazy `__getattr__` in `__init__.py`); keep GP path torch-free.
