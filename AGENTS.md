# AGENTS.md — ForestFlow

## Purpose and active layout

ForestFlow emulates Arinyo flux-power parameters with a Gaussian process (`forest_mpg_gp`, no torch needed; the emulator used by cup1d and lya_interface) or a conditional invertible neural network (`forest_mpg_cinn`, `[cinn]` extra; kept for the 2025 paper figures) and predicts P3D/P1D. LaCE owns cosmology and base archives; cup1d consumes the P1D adapter.

- Emulator/inference: `forestflow/emulator/loading.py` (`load_emulator`), `arinyo_gp.py`, `p3d_cinn.py`, `network.py`, `training.py`, `bundle.py`; downstream P1D adapter: `forestflow/emulator/p1d.py`.
- Physical model and LaCE adapter: `forestflow/model/`; projections/binning/covariances: `forestflow/statistics/`; archive extensions: `forestflow/archive/`; model fitting: `forestflow/fitting/`.
- Scientific contracts: `forestflow/conventions.py`; supported examples: `notebooks/Tutorials/`; GP training and validation: `notebooks/arinyo_gp/`; publication reproductions: `notebooks/Figures_CM2025/` (cINN paper) and `notebooks/Figures_CM2026/`.
- `notebooks/developers/` includes exploratory/legacy work. The priors analysis (`forestflow/priors/`: `processing`, `loaders`, `importance`, `plots`; used by `notebooks/Figures_CM2026`) and plotting modules are not production inference paths. ForestFlow must never import cup1d or lya_interface (they depend on ForestFlow); cup1d-chain decoding lives in `cup1d.postprocessing.forestflow_priors`.
- Data paths: package data through `forestflow.paths.get_data_path()`, external analysis data through `forestflow.paths.get_lya_data_path()` (`LYA_DATA_PATH`); never hard-code user paths. Plotting functions call `forestflow.plots.style.apply_house_style()` (via `@house_style`); never set rcParams at import.

## Working rules

- Inspect `git status`, the current branch, and applicable nested instructions before editing. The maintained branch is `main`; do not switch branches or discard user changes automatically.
- Read the relevant implementation, tests, and `docs/workflow*` before changing a public interface. Follow active imports rather than assuming every notebook defines supported behavior.
- Make focused changes. Preserve scientific defaults, parameter ordering, serialization, and scalar/batch behavior unless the task explicitly changes them. Document intentional numerical changes and their validation.
- Do not edit notebook `old/`, `wip/`, or developer experiments by default. Historical/paper modules are not necessarily deprecated: check callers first. Never copy an obsolete API back into the active package without checking it.
- Do not regenerate simulation archives, model weights, covariance products, chains, or publication outputs as part of a routine code change. Use configured external assets and report missing prerequisites. Never replace a scientific regression reference solely to make a test pass.
- Use Python >=3.12 and editable installs. Install sibling IGMHub repositories explicitly from compatible revisions, rather than relying on the PyPI name `lace`. Record the three commit SHAs for cross-package validation.
- Distinguish fast unit checks from model/data-dependent regression tests. A skipped or unavailable regression is not a pass. Prefer a small test of the failing scientific invariant over a test that merely reproduces the implementation.
- Maintain Jupytext `.py` notebook sources; sync only the affected pair with `jupytext --sync path/to/notebook.py`. Avoid generating every notebook for an unrelated change.
- Versions are derived from Git via setuptools-scm; do not hand-edit generated `_version.py` files. Update API docstrings and relevant documentation when behavior changes.
- Report what changed, commands actually run, missing assets/dependencies, and any numerical or scientific limitations.

## Shared scientific contracts

- Consult each package's `conventions.py`. Canonical public names include `k_iMpc`, `k_ikms`, `P1D_Mpc`, `P1D_kms`, `P3D_Mpc`, and `dkms_diMpc`. Existing serialized data and APIs retain legacy spellings; translate at explicit boundaries rather than silently renaming stored products.
- With `M = H(z)/(1+z)` in km/s/Mpc: `k_iMpc = M * k_ikms`, `P1D_kms = M * P1D_Mpc`, and P1D covariance gains two factors of M. P3D has volume units (Mpc^3); do not apply a P1D Jacobian to it.
- Preserve the distinction between comoving Mpc and Mpc/h, thermal broadening length `sigT_Mpc`, and inverse pressure smoothing scale `kF_Mpc`.
- Linear-power defaults distinguish baryon+CDM (`bc`) from total matter (`bcnu`). Check species, pivot, redshift, primordial running convention, and growth convention before comparing predictions.
- Primordial rescaling is only valid when all transfer-function/background parameters are unchanged. Changes in neutrino mass, effective relativistic species, dark energy, curvature, or densities require an appropriate fresh cosmology calculation.
- Treat scalar, redshift, k, batch, and stochastic-sample axes explicitly. Use unequal axis lengths in tests to expose accidental broadcasting; preserve ragged observational k grids.
- Covariance must preserve data ordering and selected cross-bin correlations. Validate symmetry, finite entries, and positive definiteness; do not hide invalid matrices with absolute determinants or arbitrary regularization.

## ForestFlow-specific safeguards

- Preserve input normalization, output transformations, `ARINYO_PARAMETER_NAMES` ordering, latent sampling/seeding, and model-bundle metadata. Compatible-looking array shapes are insufficient to establish checkpoint compatibility.
- Distinguish variation across latent samples from calibrated emulator prediction error and from simulation sample variance. State which uncertainty a covariance represents.
- Training changes must preserve validation isolation and best-validation-checkpoint selection. Do not retrain bundled scientific models during routine API work.
- Preserve the bias/bias_eta growth convention: the large-scale factor is `(bias + bias_eta*f*mu**2)**2`. Do not interchange beta and bias_eta without the required conversion.
- P1D projection is `integral dln(k_perp) k_perp**2 P3D/(2*pi)`; the default quadrature (`P1DIntegratorKMu`) evaluates it as `1/(2 pi) int k**2 P3D(k, mu=k_par/k) dln k` with split Gauss-Legendre nodes (32 below and 32 above 0.4/Mpc, k_perp in [1e-4, 100]/Mpc); `P1DIntegrator` is the ln(k_perp) rule. cup1d chooses the rule through its `projection` YAML block. Check transverse cutoffs and quadrature convergence against analytic examples and high-resolution integration (`notebooks/emulator/convergence_p1d_quadrature.py`).
- Match bin averaging to the estimator: log-coordinate averages, phase-space weights, and discrete mode averages are different operations. Preserve padded-grid masks and cell-edge conventions.
- Scalar and batched P1D must agree with controlled latent indices. Cosmology caches must key the actually cached cosmology, including an explicit return to fiducial after a perturbed call.
- Keep optional cross-power dependencies lazy; P3D/P1D users should not require `hankl` unless using cross-power features.

## Validation commands

After explicitly installing a compatible LaCE checkout:

```bash
python -m pip install -e ".[test]"
pytest -q
```

The suite is a single reference-value regression, `tests/test_p1d_regression.py`: the `forest_mpg_gp` P1D at fixed cosmology and IGM inputs against stored numbers. Run it for numerical/model changes. Validate the cup1d adapter for interface changes. For documentation changes install `.[docs]` and run `make docs`.

## NERSC terminal rule (NERSC staff request, 2026-12-18)

- Never send commands to the user's Terminal panel (`run_in_terminal`, `open_terminal_tab` with a command): the
  desktop app wraps them in a prefix that switches off shell-history recording, which NERSC flags as potentially
  malicious. For git push/pull and anything else that needs the user's ssh-agent, put the command in a bash block
  and ask the user to type it themselves.
- Never touch shell-history settings or files in any way, and never hide or work around logging or monitoring.
- `~/.claude/settings.json` denies the Terminal-panel tools, and a PreToolUse hook
  (`~/.claude/hooks/block_history_tampering.py`) blocks them and any history-related command: never disable or
  bypass either.
