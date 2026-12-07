@AGENTS.md

# ForestFlow quick map (complements AGENTS.md; do not repeat it here)

Emulates the 8 Arinyo coefficients (`ARINYO_PARAMETER_NAMES` in `forestflow/conventions.py`)
from 6 inputs `Delta2_p, n_p, mF, sigT_Mpc, gamma, kF_Mpc`, then builds P3D/P1D from LaCE
linear theory. cup1d uses `forestflow.emulator.P1DEmulator`.

## Layout
- `forestflow/emulator/` emulators (GP default, cINN), loading, transforms, P1D adapter — own CLAUDE.md
- `forestflow/model/` `ArinyoModel` (P3D/P1D/Px), `LinearTheory` LaCE adapter — own CLAUDE.md
- `forestflow/statistics/` P1D quadratures, P3D bin/mode averaging, Px, Fisher — own CLAUDE.md
- `forestflow/fitting/` `ArinyoFitter` (fits Arinyo to sim P3D+P1D) — own CLAUDE.md
- `forestflow/archive/` `GadgetArchive3D` (LaCE MP-Gadget archive + Arinyo fits) — own CLAUDE.md
- `forestflow/priors/` packaged DESI DR1 priors + CM2026 prior analysis — own CLAUDE.md
- `forestflow/utils/` array/chain/parameter helpers; `forestflow/plots/` paper figures (`style.house_style`)
- `forestflow/paths.py` path helpers; `scripts/` batch fits/training; `notebooks/` jupytext `.py` sources

## Entry points
```python
from forestflow.emulator import load_emulator, P1DEmulator
emu = load_emulator()                     # "forest_mpg_gp" (sklearn GP, no torch)
ari = emu.evaluate({"Delta2_p":..,"n_p":..,"mF":..,"sigT_Mpc":..,"gamma":..,"kF_Mpc":..})
from forestflow.model import ArinyoModel  # P3D/P1D from Arinyo dict
m = ArinyoModel(lace_cosmology); lin = m.linear.get_linear_theory(z)
p3d = m.P3D_Mpc_k_mu(lin, z, k_iMpc, mu, ari); p1d = m.P1D_Mpc(lin, z, kpar_iMpc, ari)
p1 = P1DEmulator(); p1.set_cosmology(c); p1.set_linear_theory(zs); p1.emulate_p1d_Mpc(zs, k, emu_pars)
from forestflow.priors import get_IGM_priors, get_arinyo_priors  # DESI DR1 P1D, z in [2.2, 4.2]
```
- Training: GP `train_arinyo_gp` (`notebooks/arinyo_gp/01_train.py`); cINN `P3DEmulator(train=True, ...)`
  (`scripts/training_emulators/train_emulator.py`). Inputs via `get_training_data` / `GadgetArchive3D`.
- Tutorials: `notebooks/Tutorials/Tutorial_emulator.py`, `Tutorial_Arinyo.py`, `Tutorial_priors.py`.

## Tests (env: lace conda env)
- Fast: `python -m pytest -q -m "not pretrained_model"` (= `make test-unit`; ~70 tests, <1 min, uses the GP
  bundle in `data/`). Regression: `-m pretrained_model` (`tests/test_pretrained_scientific_regression.py`).
- Units/projections: `tests/test_scientific_units.py`; GP: `tests/test_arinyo_gp.py`.

## Data / assets (`data/` is gitignored; assets live on disk, not in git)
- `forestflow.paths.get_data_path()` -> `<repo>/data`; `get_path_repo()`; external analysis data
  via `get_lya_data_path()` (`LYA_DATA_PATH` env, else `<repo>/../../data`).
- `data/gp_emulators/<label>.pkl` (GP), `data/emulator_models/<key>{.pt,_metadata.npy,_transf.npy,_manifest.json}`
  (cINN; `l1O/` leave-one-out), `data/best_arinyo/` Arinyo fits, `data/priors/`, `data/covariance/`,
  `data/std_pnd_mpg.npz` (archive relative errors).
- Some loaders build paths from `forestflow.__path__` directly (`emulator/loading.py`,
  `p3d_cinn.py`, `archive/gadget_archive.py`) — same location as `get_data_path()`.
