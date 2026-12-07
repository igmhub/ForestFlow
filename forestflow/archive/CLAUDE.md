# forestflow/archive

MP-Gadget simulation archive with P3D products and Arinyo fits; source of emulator training data.

## Modules
- `gadget_archive.py`:
  - `MPG_SIM_REDSHIFTS = np.arange(2.0, 4.6, 0.25)` (owned here, not from LaCE; also `ArinyoFitter.DEFAULT_ZLIST`).
  - `GadgetArchive3D(base_folder=None, file_errors=None, postproc="Cabayol23_fixp3d", kp_Mpc=None, average="both",
    addcentral=False)`, subclass of LaCE `lace.archive.gadget_archive.GadgetArchive`.
    - `__init__`: loads `data/std_pnd_mpg.npz` (`rel_err_p1d`, `rel_err_p3d`), sets `P3D_binning=MPG_P3D_BINNING`,
      `emu_params` (6 inputs), builds `training_data`; if `average=="both"` attaches `Arinyo_min` and `arinyo_fixp3d`;
      `addcentral=True` appends `mpg_central` snapshots to `training_data`.
    - `get_training_data(simulation_label=None, emu_params=None, **kwargs)`: after init, a plain call returns the
      cached fitted `training_data` (filtered by label); kwargs/emu_params trigger a rebuild from LaCE (no fits attached).
      Legacy positional `get_training_data(emu_params_list)` still accepted.
    - `get_testing_data(sim_label, ind_rescaling=0, kmax_3d=5, kmax_1d=4)`: e.g. `"mpg_central"`, `"mpg_seed"`; attaches fits.
    - `get_central_seed_average()`: averages central+seed in absolute flux power (x `mF**2`), then renormalises;
      returns snapshots labelled `"mpg_central_seed"`.
    - `add_arinyo_fixp3d(archive)`: loads `data/best_arinyo/cabayol23_fixp3d/Arinyo_fit_<sim_label>.npy`, matched by
      identity `(z, ind_snap, ind_phase, ind_axis, ind_rescaling)`; missing file -> UserWarning, no key.
    - `add_Arinyo_minimizer_indiv(archive, sim_label, kmax_3d=5, kmax_1d=4)`: legacy `Arinyo_min` from
      `data/best_arinyo/minimizer/fit_sim_label_<sim>_kmax3d_<k3>_kmax1d_<k1>.npz`.
    - `get_arinyo_summary(zmin, zmax, type_fit="arinyo_fixp3d")`, `get_input_summary(zmin, zmax)`: training-set stats
      (not the DESI priors in `forestflow.priors`).
    - `get_P3D_k_mu_bin_edges(k_max_iMpc=None)`.
- `helpers.py`: `get_sim_power(sim, kmax_1d_Mpc=4, kmax_3d_Mpc=5)` -> `sim_k1d_iMpc`, `sim_P1D_Mpc`, `sim_k3d_iMpc`,
  `sim_P3D_Mpc`, `sim_mu3d` (k cuts inclusive, k>0 for P1D, finite P3D).

## Snapshot dict keys used across the package
`sim_label` (`mpg_0..mpg_29` hypercube, `mpg_central`, `mpg_seed`, ...), `z`, `ind_snap`, `ind_phase`, `ind_axis`,
`ind_rescaling`, `val_scaling`, `cosmo_params` (incl. `As`, `ns`), the 6 emulator inputs, `f_p`, `k_iMpc`/`P1D_Mpc`,
`k3d_iMpc`/`mu3d`/`P3D_Mpc` (2-D, NaN-padded), `arinyo_fixp3d` (current targets), `Arinyo_min` (legacy).

## Pitfalls
- Two fit products: `arinyo_fixp3d` (corrected post-processing, emulator `fit_key`/`type_fit` default) vs legacy
  `Arinyo_min`. `Arinyo_min` is fitted with `beta`; converted here `bias_eta = bias*beta/f_p`, `bias=-|bias|`,
  `q1,q2=|q|`, and assigned by list position (assumes archive order matches file order; mutates loaded dicts in place).
- Construction is slow (LaCE reads all snapshots); reuse one instance and use `get_training_data(label)` to filter.
- `base_folder` defaults to the repo root (dir of `forestflow/`); fits/errors resolved under `<base_folder>/data`.
- Units: k in 1/Mpc comoving, P3D in Mpc^3, P1D in Mpc. `kp_Mpc` forwarded to LaCE sets the `Delta2_p`/`n_p` pivot.
- Uses `== None` checks for `base_folder`/`file_errors` (works, but don't pass arrays).
