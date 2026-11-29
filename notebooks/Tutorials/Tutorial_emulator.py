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
# # ForestFlow tutorial

# %%
# %load_ext autoreload
# %autoreload 2

import matplotlib.pyplot as plt
import numpy as np

from forestflow.emulator import EMULATOR_LABELS, load_emulator

# %% [markdown]
# ## Load emulator
#
# One function loads either emulator; only the label changes:
#
# - `"forest_mpg_cinn"`: the conditional invertible neural network (cINN), the
#   default. It averages stochastic latent draws, so its cost grows with the
#   number of realizations.
# - `"forest_mpg_gp"`: a Gaussian process trained on the same fitted Arinyo
#   parameters. It is deterministic and much faster.
#
# Both are evaluated in the same way below. Options specific to one emulator
# can be passed as keyword arguments to `load_emulator` when needed (for example
# `Nrealizations` for the cINN).

# %%
print(EMULATOR_LABELS)
emulator_label = "forest_mpg_cinn"  # or "forest_mpg_gp"
emulator = load_emulator(emulator_label)

# %% [markdown]
# ## Evaluate emulator to get Arinyo parameters
#
# The default emulator is evaluated eagerly. This is the most convenient mode
# for one-off predictions and is the historical interface used by ForestFlow.

# %% [markdown]
# #### You can provide multiple inputs at once

# %%
list_input_params = [
    {'Delta2_p': 0.18489945277410613,
      'n_p': -2.331713201486465,
      'mF': 0.23475637218289533,
      'sigT_Mpc': 0.10040737452608385,
      'gamma': 1.2115605945334802,
      'kF_Mpc': 14.191866950067904},
     {'Delta2_p': 0.20276666703485943,
      'n_p': -2.3317132064538915,
      'mF': 0.310236058401032,
      'sigT_Mpc': 0.10751395885731446,
      'gamma': 1.2059890102644482,
      'kF_Mpc': 13.177851268715806},
]

# %%
# %%time
coeffs = emulator.evaluate(emu_params=list_input_params)
coeffs

# %% [markdown]
# #### Compiled evaluation for repeated calls (cINN only)
#
# This section applies to `forest_mpg_cinn`; the GP needs no compilation.
#
# For repeated evaluations with the same input shape (for example, in an
# inference loop), compile the PyTorch network once. Compilation is optional
# and requires PyTorch 2 or newer. Its first call is slower because PyTorch
# builds the graph; later calls reuse it. The numerical interface and returned
# Arinyo parameters are unchanged.
#
# Either compile an existing emulator:

# %%
# %%time
for ii in range(500):
    compiled_coeffs = emulator.evaluate(emu_params=list_input_params)

# %%
if emulator.uses_sampling:  # the cINN
    emulator.compile()
coeffs = emulator.evaluate(emu_params=list_input_params)
coeffs

# %%
# %%time
for ii in range(500):
    compiled_coeffs = emulator.evaluate(emu_params=list_input_params)

# %% [markdown]
# Or request compilation while constructing it:

# %%
emulator_compiled = load_emulator("forest_mpg_cinn", compile_model=True)
compiled_coeffs = emulator_compiled.evaluate(emu_params=list_input_params)

# %%
# %%time
for ii in range(500):
    compiled_coeffs = emulator_compiled.evaluate(emu_params=list_input_params)

# %% [markdown]
# `compiled_coeffs` and `coeffs` should agree up to floating-point precision.
# The compiled path is most useful for long runs with fixed batch sizes; on a
# CPU, measure the full workflow before assuming that compilation is faster.

# %% [markdown]
# ## Get P3D and P1D
#
# See Tutorial_Arinyo for more info about the ArinyoModel class

# %%
from forestflow.model.arinyo import ArinyoModel
from lace.cosmo import cosmology

# %%
# set Arinyo model
fid_cosmo = cosmology.Cosmology()
model_Arinyo = ArinyoModel(fid_cosmo)


# Compute compressed parameters for the target cosmology
z = 4.
kp_Mpc = 0.7
# get Delta2_p and n_p from fiducial cosmology
linP_zs = fid_cosmo.get_linP_Mpc_params(z=z, kp_Mpc=kp_Mpc)
print(linP_zs)

# get Delta2_p and n_p from emulator, random values for the IGM parameters
input_emu = {
    "Delta2_p": linP_zs["Delta2_p"],
    "n_p": linP_zs["n_p"],
    'mF': 0.23,
    'sigT_Mpc': 0.10,
    'gamma': 1.21,
    'kF_Mpc': 14.20
}


# %% [markdown]
# #### Predict Arinyo with emulator

# %%
par_ari = emulator.evaluate(input_emu)
par_ari

# %% [markdown]
# ### Get power

# %%
zs = 3. # redshift

# P3D
nn_k = 200 # number of k bins
nn_mu = 10 # number of mu bins

k_iMpc_min = 0.1
k_iMpc_max = 5
k = np.geomspace(k_iMpc_min, k_iMpc_max, nn_k)
mu = np.linspace(0, 1, nn_mu)
k2d = np.tile(k[:, np.newaxis], nn_mu) # k grid for P3D
mu2d = np.tile(mu[:, np.newaxis], nn_k).T # mu grid for P3D

#P1D
kpar = np.geomspace(k_iMpc_min, 5., nn_k) # kpar for P1D

linear = model_Arinyo.linear.get_linear_theory(zs)
linP_Mpc = model_Arinyo.linear.get_linP_Mpc(linear, zs, k)
p3d = model_Arinyo.P3D_Mpc_k_mu(linear, zs, k2d, mu2d, par_ari) # get P3D at target z
p1d = model_Arinyo.P1D_Mpc(linear, zs, kpar, par_ari)

# %%
for ii in range(p3d.shape[1]):
    col = 'C'+str(ii)
    if ii % 3 == 0:
        lab = r'$<\mu>=$'+str(np.round(mu[ii], 2))
    else:
        lab = None
    plt.loglog(k, p3d[:, ii]/linP_Mpc, col, label=lab)
    plt.plot(k, p3d[0, ii]/linP_Mpc[0]+k[:]*0, col+'--')
plt.xlabel(r'$k$ [1/Mpc]')
plt.ylabel(r'$P/P_{\rm lin}$')
plt.legend(loc='lower left')

# %%
new_cosmo = {
    "H0": 67.66,
    "mnu": 0,
    "omch2": 0.11933,
    "ombh2": 0.02242,
    "omk": 0,
    "As": 2.105e-09 / np.sqrt(1.02),
    "ns": 0.9665,
    "nrun": 0.0,
    "pivot_scalar": 0.05,
    "w": -1.0,
}

linear_2 = model_Arinyo.linear.get_linear_theory(zs, new_cosmo_params=new_cosmo)
p1d_2 = model_Arinyo.P1D_Mpc(linear_2, zs, kpar, par_ari)

# %%
plt.plot(kpar, kpar*p1d/np.pi)
plt.plot(kpar, kpar*p1d_2/np.pi)
plt.xlabel(r'$k$ [1/Mpc]')
plt.ylabel(r'$P_{\rm 1D}(k)$')
plt.xscale('log')

# %%
