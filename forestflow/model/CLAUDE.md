# forestflow/model

Physical model: Arinyo P3D from LaCE linear power; P1D/Px projections delegate to `forestflow/statistics/`.

## Modules
- `arinyo.py`: `ArinyoModel(fiducial_cosmology, default_bias=-0.18, ...)`; holds `self.linear = LinearTheory(...)`
  and `self.default_params`.
  - `P3D_Mpc_k_mu(linear, z, k_iMpc, mu, ari_pp)`: main P3D (Mpc^3); NaN cells in k/mu pass through as NaN.
  - `P3D_Mpc_kpar_kperp(...)`: Cartesian wrapper (k=0 raises).
  - `kernel_terms` -> `(p3d, kaiser, d_nl)`; `nonlinear_correction` (D_NL, bias-free, static); `pressure_leg` (sqrt pressure term).
  - `P1D_Mpc(linear, z, k_par_iMpc, ari_pp, integrator=None)`: default `P1DIntegratorKMu` (uses `P3D_Mpc_k_mu`);
    a `P1DIntegrator` switches to `P3D_Mpc_kpar_kperp`.
  - `P3D_Mpc_kpar_kperp_Gaussian_noise`, `P1D_Mpc_Gaussian_noise`: finite-volume noisy realisations.
  - `Px_Mpc(z, k_par_iMpc, r_perp_Mpc, ari_pp, new_cosmo_params)`: cross power via `statistics.px`; marked
    `# NEEDS TO BE UPDATED!!!` in code — treat as unmaintained.
- `linear.py`: `LinearTheory` (LaCE adapter, no own Boltzmann code), `LinearTheoryGrid` (dataclass: `z`, `cosmology` or
  `cosmologies` tuple; `is_batched`).
  - `get_linear_theory(zs, new_cosmo_params=None, cosmology=None)` scalar adapter; `get_linear_theory_batch(zs, cosmology_parameters | cosmologies)`.
  - `get_linP_Mpc(linear, z, k)`, `get_linP_Mpc_batch(linear, k)` (k shape `(batch, z, ...)`), `get_fz`, `get_fz_batch`.
  - `clear_fiducial_linP_cache()`.

## Formula (k in 1/Mpc, linP in Mpc^3)
- `P3D = linP * (bias + bias_eta*f*mu**2)**2 * D_NL`,
  `D_NL = exp[Delta2*(q1 + q2*Delta2)*(1 - k**av/kvav*|mu|**bv) - (k/kp)**2]`, `Delta2 = k^3 linP/(2 pi^2)`.
- `bias` < 0, `bias_eta` < 0 by convention (defaults -0.18, -0.23). `bias_eta` is NOT beta:
  `utils.parameters.transform_arinyo_params` converts `beta` -> `bias_eta = bias*beta/f`.
- `kvav` is `kv**av` (same function converts `kvav` -> `kv`). Arinyo `kp` (pressure, ~10.5 1/Mpc) != pivot `kp_Mpc` (0.7).

## Pitfalls
- Missing keys in `ari_pp` are silently filled from `default_params` (`self.default_params | ari_pp`): a typo in a
  parameter name gives default values, not an error.
- Shapes: scalar z -> k any shape; vector z -> leading axis of k must be len(z) (or k gets a z axis prepended
  when `k.ndim == z.ndim + 1`); batched adapter -> k `(n_batch, n_z, ...)`. Other combos raise `NotImplementedError`.
- `mu` must be in [0, 1] (abs cosine); negative mu raises.
- `LinearTheory._cosmology_for_parameters`: primordial-only changes (As, ns, nrun...) use LaCE `RescaledCosmology`
  of the fiducial; any background change, or any `nnu`, reruns CAMB with a warning. If THETA parameters are passed,
  `H0` and theta keys are dropped from the fiducial dict before update.
- Fiducial linP cache (`cache_fiducial_linP`) applies only to `RescaledCosmology` whose `fid_cosmo is` the fiducial
  object (identity check): pass the same LaCE object you built the model with (cup1d does).
- `n_k_table=2000`: large k arrays are tabulated + cubic spline in (ln k, ln P); small arrays call LaCE directly.
- LaCE sets the trusted k range (default kmax 200 1/Mpc); no extrapolation guard here.
- Tests: `tests/test_scientific_units.py`, `tests/test_arinyo_nonlinear.py`, `tests/test_linear_cosmology.py`,
  `tests/test_p1d_cosmology_cache.py`.
