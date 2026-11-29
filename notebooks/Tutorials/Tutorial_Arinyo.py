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
# # Tutorial on how to use the Arinyo model

# %% [markdown]
# In this notebook we explain how to compute P3D and P1D from a particular Arinyo model

# %%
# %load_ext autoreload
# %autoreload 2

import numpy as np
import matplotlib.pyplot as plt

from matplotlib import rcParams
rcParams["mathtext.fontset"] = "stix"
rcParams["font.family"] = "STIXGeneral"

from forestflow.model.arinyo import ArinyoModel
from lace.cosmo import cosmology


# %% [markdown]
# ## Call Arinyo model for a particular cosmology
#
# For more details about the Arinyo model see Eq. 4.5 from Givans+22 (https://arxiv.org/abs/2205.00962)

# %%
fid_cosmo = cosmology.Cosmology()
model_Arinyo = ArinyoModel(fid_cosmo)

# %%
fid_cosmo.background_params

# %% [markdown]
# ### Compute P3D & P1D
#
# for the same cosmology

# %%
zs = np.linspace(2.2, 4.2, 5) # redshift

# P3D
nn_k = 200 # number of k bins
nn_mu = 10 # number of mu bins

k_iMpc_min = 0.1
k_iMpc_max = 10
k = np.geomspace(k_iMpc_min, k_iMpc_max, nn_k)
mu = np.linspace(0, 1, nn_mu)
k2d = np.tile(k[:, np.newaxis], nn_mu) # k grid for P3D
mu2d = np.tile(mu[:, np.newaxis], nn_k).T # mu grid for P3D

#P1D
kpar = np.geomspace(k_iMpc_min, 5., nn_k) # kpar for P1D

arinyo_pars = {
    'bias': -0.18,
    'beta': 1.3,
    'q1': 0.4,
    'q2': 0.0,
    'kvav': 0.58,
    'av': 0.29,
    'bv': 1.55,
    'kp': 10.5
}

linear = model_Arinyo.linear.get_linear_theory(zs)
linP_Mpc = model_Arinyo.linear.get_linP_Mpc(linear, zs, k)
p3d = model_Arinyo.P3D_Mpc_k_mu(linear, zs, k2d, mu2d, arinyo_pars) # get P3D at target z
p1d = model_Arinyo.P1D_Mpc(linear, zs, kpar, arinyo_pars)

# %% [markdown]
# #### Plot P3D

# %%
iz = 0
for ii in range(k2d.shape[1]):
    col = "C" + str(ii)
    if ii % 3 == 0:
        lab = r"$<\mu>=$" + str(np.round(mu[ii], 2))
    else:
        lab = None
    plt.loglog(k2d[:, ii], p3d[iz, :, ii] / linP_Mpc[iz], col, label=lab)
    plt.plot(k2d[:, ii], p3d[iz, 0, ii] / linP_Mpc[iz, 0] + k2d[:, ii] * 0, col + "--")
plt.xlabel(r"$k$ [1/Mpc]")
plt.ylabel(r"$P/P_{\rm lin}$")
plt.legend(loc="upper left")

# %% [markdown]
# #### Plot P1D

# %%
for ii in range(zs.shape[0]):
    plt.plot(kpar, kpar * p1d[ii]/np.pi, label=r"$z=$"+str(np.round(zs[ii], 2)))
plt.legend()
plt.xlabel(r'$k$ [1/Mpc]')
plt.ylabel(r'$P_{\rm 1D}(k)$')
plt.xscale('log')

# %% [markdown]
# ## Call same model for a different cosmology
#
# Very useful during inference, much faster than creating more instances of the same model

# %%
new_cosmo_params = {"ns": 0.8665} # only change ns compared to the value for the fiducial cosmology

linear_new = model_Arinyo.linear.get_linear_theory(zs, new_cosmo_params=new_cosmo_params)

linP_Mpc_new = model_Arinyo.linear.get_linP_Mpc(linear_new, zs, k)
p3d_new = model_Arinyo.P3D_Mpc_k_mu(linear_new, zs, k2d, mu2d, arinyo_pars) # get P3D at target z
p1d_new = model_Arinyo.P1D_Mpc(linear_new, zs, kpar, arinyo_pars)

# %%
for ii in range(zs.shape[0]):
    col = "C" + str(ii)
    plt.loglog(k, k**2*linP_Mpc[ii], col+"-")
    plt.loglog(k, k**2*linP_Mpc_new[ii], col+"--")
plt.xlabel(r'$k$ [1/Mpc]')
plt.ylabel(r'$k^2 P(k)$')

# %% [markdown]
# #### Typically, we only change As or ns during fits, and it takes almost the same time

# %% [markdown]
# Time without changing cosmo

# %%
# %%time
for ii in range(1000):
    model_Arinyo.P3D_Mpc_k_mu(linear, zs, k2d, mu2d, arinyo_pars)

# %% [markdown]
# Time after changing cosmo, practically the same

# %%
new_cosmo_params = {"ns": 0.8665}

# %%
# %%time
for ii in range(1000):
    linear_new = model_Arinyo.linear.get_linear_theory(zs, new_cosmo_params=new_cosmo_params)
    model_Arinyo.P3D_Mpc_k_mu(linear_new, zs, k2d, mu2d, arinyo_pars)

# %% [markdown]
# #### Much slower when changing other parameters since we need to call camb every time

# %%
new_cosmo_params = {"H0": 80}

# %% [markdown]
# Note we are calling the function 10 times

# %%
# %%time
for ii in range(10):
    linear_new = model_Arinyo.linear.get_linear_theory(zs, new_cosmo_params=new_cosmo_params)
    model_Arinyo.P3D_Mpc_k_mu(linear_new, zs, k2d, mu2d, arinyo_pars)

# %% [markdown]
# ## Arinyo model from emulator
#
# The emulator predicts the Arinyo parameters as a function of Delta2p, np, mF, sigT, gamma, kF
#
# The Arinyo model requires as input a cosmology (to evaluate the Plin) and some Arinyo parameters
#
# We need the value of Delta2p and np to be consistent with the cosmology provided to the Arinyo model

# %%
from forestflow.emulator import load_emulator

# %%
emulator = load_emulator("forest_mpg_gp")
# emulator = load_emulator("forest_mpg_cinn")

# %%
# get Delta2_p and n_p from fiducial cosmology
kp_Mpc = 0.7
linP_zs = fid_cosmo.get_linP_Mpc_params(z=zs[0], kp_Mpc=kp_Mpc)
print(linP_zs)

# get Delta2_p and n_p from emulator, random values for the IGM parameters
input_emu = {
    "Delta2_p": linP_zs["Delta2_p"],
    "n_p": linP_zs["n_p"],
    # 'mF': 0.23,
    'mF': 0.20,
    'sigT_Mpc': 0.10,
    'gamma': 1.21,
    'kF_Mpc': 14.20
}

# %%
# evaluate emulator to get the Arinyo parameters
par_ari = emulator.evaluate(input_emu)
for key in par_ari.keys():
    print(key, np.round(par_ari[key], 2))

# %%
0.23

bias -0.44
bias_eta -0.35
q1 0.0
q2 0.97
kvav 0.37
av -0.07
bv 1.64
kp 14.68

# %%
0.20

bias -0.45
bias_eta -0.33
q1 0.17
q2 1.4
kvav 0.45
av -0.04
bv 1.66
kp 15.23

# %%
-0.44 * np.log(0.20) / np.log(0.23)

# %%
# get statistics from arinyo model using the parameters from the emulator
p3d_from_emu = model_Arinyo.P3D_Mpc_k_mu(linear, zs, k2d, mu2d, par_ari)
linP_Mpc = model_Arinyo.linear.get_linP_Mpc(linear, zs, k)

# %%
iz = 0
for ii in range(k2d.shape[1]):
    col = "C" + str(ii)
    if ii % 3 == 0:
        lab = r"$<\mu>=$" + str(np.round(mu[ii], 2))
    else:
        lab = None
    plt.loglog(k2d[:, ii], p3d_from_emu[iz, :, ii] / linP_Mpc[iz], col, label=lab)
    plt.plot(k2d[:, ii], p3d_from_emu[iz, 0, ii] / linP_Mpc[iz, 0] + k2d[:, ii] * 0, col + "--")
plt.xlabel(r"$k$ [1/Mpc]")
plt.ylabel(r"$P/P_{\rm lin}$")
plt.legend(loc="upper left")

# %%
