# forestflow/statistics

Model-agnostic projections and binning. Functions take a P3D callable plus `linear` (a `LinearTheoryGrid`),
`z` and a parameter dict; all k in 1/Mpc (comoving), powers in Mpc units.

## Modules
- `p1d.py`: P3D -> P1D.
  - `P1DIntegrator(k_perp_min_iMpc=1e-3, k_perp_max_iMpc=100, n_k_perp=99, method="simpson"|"gauss_legendre")`:
    ln(k_perp) rule; callable contract `p3d_kpar_kperp(linear, z, k_par, k_perp, params)`.
  - `P1DIntegratorKMu(k_perp_min_iMpc=1e-4, k_perp_max_iMpc=100, k_split_iMpc=0.4, n_low=32, n_high=32)`:
    split Gauss-Legendre in ln k; contract `p3d_k_mu(linear, z, k, mu, params)`. `k_split_iMpc=None` = single rule.
  - `P1D_Mpc(linear, z, k_par, p3d, params, integrator)`, `P1D_kms(..., dkms_diMpc)` (one Jacobian factor),
    `P1D_Mpc_bin_averaged(linear, z, k_par, p1d_fun, ..., fine_factor=8)` (log-bin average of a P1D callable),
    `p1d_from_p3d(...)` (projection + optional Gaussian finite-volume realisations).
  - Module defaults: `_DEFAULT_P1D_INTEGRATOR = P1DIntegrator()`, `_DEFAULT_P1D_K_MU_INTEGRATOR = P1DIntegratorKMu()`.
  - Both integrators cache geometry per k_par grid (`max_cached_geometries=8`; `clear_geometry_cache()`).
- `p3d.py`: continuous-model bin averages: `P3D_Mpc_k_mu_bin_averaged` (k^3 dln k dmu weight),
  `P3D_Mpc_k_mu_mode_averaged` (exact lattice modes), `P3D_Mpc_k_mu_hybrid_averaged` (MP-Gadget default: lattice modes for
  bins with <= `max_discrete_modes`=256, continuous otherwise), `P3D_Mpc_kpar_kperp_bin_averaged`,
  `announce_binning(kind)` (prints once per session).
- `rebin_p3d.py`: discrete simulation measurements. `MPG_P3D_BINNING` (Lbox 67.5 Mpc, k grid max 20 1/Mpc,
  20 k bins, 16 mu bins), `get_P3D_k_mu_bin_edges`, `get_P3D_k_mu_modes(_from_edges)`, `rebin_P3D_Mpc_mode_weighted`, `p3d_allkmu`.
- `binning.py`: `logarithmic_bin_edges`, `linear_bin_edges` (edges from centres or validated explicit edges).
- `px.py`: `Px_Mpc`, `Px_Mpc_detailed`, `compute_px_from_p3d_kmu_Mpc`; `hankl` (FFTLog) imported lazily (`[px]` extra).
- `fisher.py`: `compute_arinyo_derivatives`, `compute_fisher`, `get_fisher` (used by `Transf_data(compute_fisher=True)`).
- `mock_power.py`: `make_arinyo_mock_power(model_parameters{"z","Arinyo"}, arinyo_model, ...)` synthetic P3D/P1D.
- `covariance.py`: `compute_Gaussian_cov(kpar, kperp, P3D, vol)` diagonal Gaussian std from mode counts.

## Pitfalls
- Two different defaults: `statistics.p1d.P1D_Mpc(...)` with `integrator=None` uses `P1DIntegrator` (ln k_perp,
  k_perp_min 1e-3) and expects a kpar/kperp callable, while `ArinyoModel.P1D_Mpc` (and thus `P1DEmulator`) defaults to
  `P1DIntegratorKMu` (k_perp_min 1e-4). Passing a k-mu callable with the default integrator is wrong.
- Projection = `1/(2 pi) int dln(k_perp) k_perp^2 P3D`; changing integrator nodes/limits changes cup1d chi2
  (see docstring numbers and `notebooks/emulator/convergence_p1d_quadrature.py`).
- `P1DIntegratorKMu.__call__`: scalar z + 1-D k_par -> internal `(1, n_k)` then `P1D_Mpc` strips axis 0;
  vector z + 1-D k_par broadcasts to `(n_z, n_k)`; else `k_par.shape[-2]` must equal len(z).
- `P1D_kms`: k in s/km converted with `dkms_diMpc` (= H/(1+z)); result multiplied once by `dkms_diMpc`.
- `p3d.py` (continuous geometry) vs `rebin_p3d.py` (finite-box mode counts) are different operations; use hybrid for
  MP-Gadget fits, centres only for non-MPG data.
- A RuntimeWarning "invalid value encountered in add" at `p1d.py` in `test_no_split_uses_one_rule_on_every_row`
  is harmless: with `k_split_iMpc=None`, `ln_split=-inf` makes NaNs only in the unselected `np.where` branch.
