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
# # Tutorial Archive
#
# We show how to load an archive with all the MP-Gadget simulations. It containts:
# - A LH for training the emulator
# - Test simulations
#
# Then, we explain how to evaluate the best-fitting Arinyo model to each simulation, which I already precomputed 

# %%
# %load_ext autoreload
# %autoreload 2

import numpy as np
import matplotlib.pyplot as plt

from forestflow.archive.gadget_archive import GadgetArchive3D
from forestflow.statistics.rebin_p3d import get_P3D_k_mu_modes, rebin_P3D_Mpc_mode_weighted

# %% [markdown]
# ## LOAD P3D ARCHIVE

# %%
# %%time
Archive3D = GadgetArchive3D()
print(len(Archive3D.training_data))


# %% [markdown]
# #### Extract training data
#
# 30 fixed-and-paired simulations with 5 mean-flux rescalings per snapshot each of 11 snapshots between 2 < z < 4.5 

# %%
training_data = Archive3D.training_data

# %% [markdown]
# #### Extract testing data
#
# There are 6 test simulations:
# - central simulations (mpg_central): simulations centered at the training Latin hypercube simulations
# - seed simulations (mpg_seed): simulations centered at the training Latin hypercube simulations with different initial conditions
# - growth simulation (mpg_growth): Simulation with a different growth rate than the training simulations
# - neutrinos simulation (mpg_neutrinos): Simulations with massive neutrinos
# - running simulations (mpg_running): Simulation with a different running of the spectral index.
# - reionization simulations (mpg_reio): Simulation with a different HeII reionization history

# %%
# same way for other simulations

sim = Archive3D.get_testing_data("mpg_central")

# %% [markdown]
# ### Plot P3D and P1D
#
# We plot the statistics for the first simulation of the LH. We will rebin P3D to reduce noise

# %%
n_mu_bins = 4
kmax_3d_plot = 4
kmax_1d_plot = 4

# data from first simulation
sim = Archive3D.training_data[0]
print(sim["z"])

k3d_iMpc = sim['k3d_iMpc']
mu3d = sim['mu3d']
P3D_Mpc = sim['P3D_Mpc']
# get modes in each k-mu bin
k_mu_modes = get_P3D_k_mu_modes(kmax_3d_plot)

mask_3d = k3d_iMpc[:, 0] <= kmax_3d_plot

mask_1d = (sim['k_iMpc'] <= kmax_1d_plot) & (sim['k_iMpc'] > 0)
k1d_iMpc = sim['k_iMpc'][mask_1d]
P1D_Mpc = sim['P1D_Mpc'][mask_1d]

# %%
# apply rebinning
_ = rebin_P3D_Mpc_mode_weighted(k3d_iMpc[mask_3d], mu3d[mask_3d], P3D_Mpc[mask_3d], k_mu_modes, n_mu_bins=n_mu_bins)
knew, munew, rebin_p3d_sim, mu_bins = _

# normalize P1D
p1d_sim = k1d_iMpc/np.pi * P1D_Mpc

# %%
for ii in range(n_mu_bins):
    _ = np.isfinite(rebin_p3d_sim[:, ii])
    plt.plot(knew[_, ii], knew[_, ii]**2*rebin_p3d_sim[_, ii])
plt.xscale('log')
plt.xlabel(r"$k$ [1/Mpc]")
plt.ylabel(r"$k^2 P(k, \mu)$")

# %%
plt.plot(k1d_iMpc, p1d_sim)
plt.xscale('log')
plt.xlabel(r"$k_\parallel$ [1/Mpc]")
plt.ylabel(r"$k_\parallel P_\mathrm{1D}(k_\parallel)$")

# %% [markdown]
# ## Evaluate Arinyo model

# %%
from forestflow.model.arinyo import ArinyoModel

# %% [markdown]
# We continue with the first simulation of the LH

# %%
# data from first simulation at z=3 now
sim = Archive3D.training_data[6]
print(sim["z"])

k3d_iMpc = sim["k3d_iMpc"]
mu3d = sim["mu3d"]
P3D_Mpc = sim["P3D_Mpc"]
# get modes in each k-mu bin
k_mu_modes = get_P3D_k_mu_modes(kmax_3d_plot)

mask_3d = k3d_iMpc[:, 0] <= kmax_3d_plot

mask_1d = (sim["k_iMpc"] <= kmax_1d_plot) & (sim["k_iMpc"] > 0)
k1d_iMpc = sim["k_iMpc"][mask_1d]
P1D_Mpc = sim["P1D_Mpc"][mask_1d]

# apply rebinning
_ = rebin_P3D_Mpc_mode_weighted(
    k3d_iMpc[mask_3d], mu3d[mask_3d], P3D_Mpc[mask_3d], k_mu_modes, n_mu_bins=n_mu_bins
)
knew, munew, rebin_p3d_sim, mu_bins = _

# normalize P1D
p1d_sim = k1d_iMpc / np.pi * P1D_Mpc


# %% [markdown]
# #### Set the Arinyo model
#
# It calls camb (takes time), so better do it once and then it can be evaluated at any redshift
#
# For more info, check out Tutorial_Arinyo

# %%
from lace.cosmo import cosmology

fid_cosmo = cosmology.Cosmology(sim["cosmo_params"])
model_Arinyo = ArinyoModel(fid_cosmo)

# %%
# sim['arinyo_fixp3d'] contains the best-fitting Arinyo parameters to this simulation
# arinyo_fixp3d new ones

linear = model_Arinyo.linear.get_linear_theory(sim["z"])
p3d_model = model_Arinyo.P3D_Mpc_k_mu(linear, sim["z"], k3d_iMpc, mu3d, sim['arinyo_fixp3d']) # get P3D for z, k3D (array), and mu3d(array)
p1d_model = model_Arinyo.P1D_Mpc(linear, sim["z"], k1d_iMpc, sim['arinyo_fixp3d']) # get P1D for z, k1D (array)

# apply rebinning
_ = rebin_P3D_Mpc_mode_weighted(k3d_iMpc[mask_3d], mu3d[mask_3d], p3d_model[mask_3d], k_mu_modes, n_mu_bins=n_mu_bins)
knew, munew, rebin_p3d_model, mu_bins = _

# normalize P1D
p1d_model = k1d_iMpc/np.pi * p1d_model

# %%
for ii in range(n_mu_bins):
    col = "C"+str(ii)
    _ = np.isfinite(rebin_p3d_sim[:, ii])
    plt.plot(knew[_, ii], knew[_, ii]**2 * rebin_p3d_sim[_, ii], col)
    plt.plot(knew[_, ii], knew[_, ii]**2 * rebin_p3d_model[_, ii], col+"--")
plt.xscale('log')
plt.xlabel(r"$k$ [1/Mpc]")
plt.ylabel(r"$k^2 P(k, \mu)$")

# %%
plt.plot(k1d_iMpc, p1d_sim)
plt.plot(k1d_iMpc, p1d_model, "--")
plt.xscale('log')
plt.xlabel(r"$k_\parallel$ [1/Mpc]")
plt.ylabel(r"$k_\parallel P_\mathrm{1D}(k_\parallel)$")

# %%

# %%
