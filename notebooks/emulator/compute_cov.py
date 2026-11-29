# ---
# jupyter:
#   jupytext:
#     formats: ipynb,py:percent
#     text_representation:
#       extension: .py
#       format_name: percent
#       format_version: '1.3'
#       jupytext_version: 1.19.5
#   kernelspec:
#     display_name: lace
#     language: python
#     name: python3
# ---

# %% [markdown]
# # Compute the ForestFlow emulator covariance

# %%
# %load_ext autoreload
# %autoreload 2

from pathlib import Path

import numpy as np

import forestflow
from forestflow.archive.gadget_archive import GadgetArchive3D
from forestflow.emulator import load_emulator
from forestflow.emulator.covariance import data_for_l10_forest
from forestflow.plots import plot_l1o_correlation, plot_l1o_errors

# %% [markdown]
# ## Load the emulator and corresponding archive

# %%
# emulator_label = "forest_mpg_cinn"  # or "forest_mpg_gp"
emulator_label = "forest_mpg_gp"

archive = GadgetArchive3D(addcentral=True)
emulator = load_emulator(emulator_label)

# %% [markdown]
# ## Run the leave-one-out calculation

# %%
zz, k_iMpc, P1D_Mpc_orig, P1D_Mpc_sm, P1D_Mpc_emu, mask = data_for_l10_forest(
    archive,
    emulator_label,
    kmax_Mpc=6.0,  # the P1D fitting range, as for the stored forest_mpg_cinn file
)

rel_diff = P1D_Mpc_emu / P1D_Mpc_sm - 1
rel_diff[~mask] = 0
rel_diff[~np.isfinite(rel_diff)] = 0

rel_diff_zk = rel_diff.reshape(rel_diff.shape[0], -1)
rel_diff_k = rel_diff.reshape(-1, rel_diff.shape[-1])
cov_zk = np.cov(rel_diff_zk.T)
cov_k = np.cov(rel_diff_k.T)

# %% [markdown]
# ## Plot the covariance diagnostics

# %%
plot_l1o_correlation(cov_zk)

# %%
plot_l1o_correlation(cov_zk)

# %%
plot_l1o_errors(zz, k_iMpc, rel_diff, cov_zk)

# %%
plot_l1o_errors(zz, k_iMpc, rel_diff, cov_zk)

# %% [markdown]
# ## Optionally store the covariance data

# %%
save_data = True

if save_data:
    output_path = (
        Path(forestflow.__file__).resolve().parents[1]
        / "data"
        / "covariance"
        / f"l1O_cov_{emulator_label}.npy"
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    covariance_data = {
        "emulator_label": emulator_label,
        "zz": zz,
        "k_iMpc": k_iMpc,
        "k_iMpc_k": k_iMpc,
        "zz_zk": np.repeat(zz, len(k_iMpc)),
        "k_iMpc_zk": np.tile(k_iMpc, len(zz)),
        "cov_k": cov_k,
        "cov_zk": cov_zk,
        "P1D_Mpc_orig": P1D_Mpc_orig,
        "P1D_Mpc_sm": P1D_Mpc_sm,
        "P1D_Mpc_emu": P1D_Mpc_emu,
        "rel_diff": rel_diff,
        "mask": mask,
    }
    np.save(output_path, covariance_data)
    print(f"Saved {output_path}")

# %%
