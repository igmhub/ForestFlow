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
# # Leave-one-out precision of the cINN and GP emulators
#
# For each of the 30 hypercube simulations `mpg_i`, we take the cINN
# (`data/emulator_models/l1O/forest_mpg_cinn_l1O_i`) and the GP
# (`data/gp_emulators/l1O_mpg_i.pkl`) trained **without** it, predict the Arinyo
# parameters of its snapshots, and project them to
#
# - P3D, averaged in four mu bins with the mode-weighted rebinning of the fits,
# - P1D,
#
# on the geometry of the Arinyo fits. Both are divided by the projection of the
# best-fitting Arinyo parameters (`arinyo_fixp3d`) of the same snapshot:
# `r = P_emu / P_fit - 1`. Only snapshots without mean-flux rescaling
# (`val_scaling == 1`) and with z <= 4.25 (highest DESI redshift) are used;
# the summary and the figure show 2.25 <= z <= 4.25.
#
# The figure shows, for each redshift, k and mu bin, the standard deviation of
# `r` over the 30 leave-one-out tests, i.e. the square root of the diagonal of
# the leave-one-out covariance (for P1D, this is the `cov_zk` that cup1d adds to
# the likelihood). Left column: GP; right column: cINN.
#
# The input/output transformations of all emulators are the frozen
# `forest_mpg_cinn` ones, whose moments include the held-out simulation; this
# affects both emulators equally.

# %%
from pathlib import Path
import json
import os

import numpy as np
import matplotlib.pyplot as plt

import forestflow
from forestflow.archive.gadget_archive import GadgetArchive3D
from forestflow.emulator.loading import load_l1o_emulator
from forestflow.fitting import ArinyoFitter
from forestflow.plots.style import apply_house_style
from forestflow.statistics.rebin_p3d import rebin_P3D_Mpc_mode_weighted

apply_house_style()

ROOT = Path(forestflow.__file__).resolve().parent.parent
HERE = ROOT / "notebooks" / "Figures_L2027"
FIGS = HERE / "figs"
INT_DATA = HERE / "int_data_figs"
FIGS.mkdir(parents=True, exist_ok=True)
INT_DATA.mkdir(parents=True, exist_ok=True)

# %% [markdown]
# ## Configuration

# %%
Z_MAX = 4.25
Z_MIN_PLOT = 2.25  # the cache keeps z >= 2; summary and figure use z >= Z_MIN_PLOT
FIT_KEY = "arinyo_fixp3d"
N_REALIZATIONS = 2048  # cINN latent draws (P3DEmulator default)
N_MU_BINS = 4
# Fit geometry: the projections are evaluated within the fitted scales.
FIT_SETTINGS = dict(kmin_3d=0.01, kmax_3d=4.5, kmin_1d=0.01, kmax_1d=6.0)
EMULATORS = {"cINN": "forest_mpg_cinn", "GP": "forest_mpg_gp"}
CACHE_FILE = INT_DATA / "l1o_rel_diff_cinn_gp.npz"
RECOMPUTE = False  # True: rerun the leave-one-out predictions

# The cINN runs on torch; leave two cores free.
import torch

torch.set_num_threads(max(1, (os.cpu_count() or 3) - 2))

# %% [markdown]
# ## Held-out snapshots

# %%
archive = GadgetArchive3D(postproc="Cabayol23_fixp3d", addcentral=True)
sim_labels = list(archive.list_sim_cube)  # the 30 hypercube simulations


def heldout_snapshots(sim_label):
    """Unrescaled snapshots of one simulation with z <= Z_MAX, sorted by z."""
    snaps = [
        s
        for s in archive.training_data
        if s["sim_label"] == sim_label
        and s.get("val_scaling", 1.0) == 1.0
        and s["z"] <= Z_MAX + 1e-3
    ]
    assert snaps and all(FIT_KEY in s for s in snaps), sim_label
    return sorted(snaps, key=lambda s: s["z"])


zz = np.array([s["z"] for s in heldout_snapshots(sim_labels[0])])
print(len(sim_labels), "simulations; redshifts:", zz)


# %% [markdown]
# ## Emulator predictions and projections
#
# The cINN uses common latent samples for all snapshots of a simulation
# (`latent_indices = 0`, `seed = 0`), as in `arinyo_gp/04_l1o_validation`.
# The GP prediction is its deterministic posterior mean.

# %%
def emulator_input(snapshot, labels):
    return {name: float(snapshot[name]) for name in labels}


def predict(emulator, snapshots):
    """Physical Arinyo parameters for a list of snapshots."""
    rows = [emulator_input(s, emulator.input_labels) for s in snapshots]
    if emulator.uses_sampling:  # cINN
        pred = emulator.evaluate(
            rows,
            Nrealizations=N_REALIZATIONS,
            seed=0,
            latent_indices=np.zeros(len(rows), dtype=int),
        )
    else:  # GP
        pred = emulator.evaluate(rows)
    return [
        {name: float(np.ravel(pred[name])[i]) for name in emulator.output_labels}
        for i in range(len(snapshots))
    ]


def rebin(fitter, p3d):
    """Mode-weighted average in N_MU_BINS mu bins on the fit geometry."""
    k3d, _, p3d_mu, mu_edges = rebin_P3D_Mpc_mode_weighted(
        fitter.data.k3d,
        fitter.data.mu3d,
        p3d,
        fitter._mpg_k_mu_modes,
        n_mu_bins=N_MU_BINS,
    )
    return k3d, p3d_mu, mu_edges


def relative_differences(snapshot, emulated, fitter):
    """P_emu / P_fit - 1 for each emulator: rebinned P3D and P1D."""
    fitter.prepare_simulation(snapshot, is_mpg=True)
    fit_p3d, fit_p1d = fitter.predict(fitter.params_from_dict(snapshot[FIT_KEY]))
    k3d, fit_p3d, mu_edges = rebin(fitter, fit_p3d)
    out = {"k3d": k3d, "mu_edges": mu_edges, "k1d": fitter.data.k1d.copy()}
    for name, params in emulated.items():
        emu_p3d, emu_p1d = fitter.predict(fitter.params_from_dict(params))
        out[name] = {
            "P3D": rebin(fitter, emu_p3d)[1] / fit_p3d - 1,
            "P1D": emu_p1d / fit_p1d - 1,
        }
    return out


def check_excluded(isim, sim_label, emulators):
    """Confirm that both leave-one-out emulators excluded this simulation."""
    key = f"l1O/forest_mpg_cinn_l1O_{isim}"
    manifest = ROOT / "data" / "emulator_models" / f"{key}_manifest.json"
    if manifest.is_file():
        provenance = json.loads(manifest.read_text())["training_provenance"]
        assert provenance["excluded_simulation"] == sim_label, (key, provenance)
    assert sim_label not in emulators["GP"].metadata["groups"], sim_label


def run_l1o():
    fitter = ArinyoFitter(**FIT_SETTINGS)
    rel = {name: {"P3D": [], "P1D": []} for name in EMULATORS}
    grid = None
    for isim, sim_label in enumerate(sim_labels):
        snaps = heldout_snapshots(sim_label)
        assert np.allclose([s["z"] for s in snaps], zz), sim_label
        emulators = {
            name: load_l1o_emulator(label, isim, sim_label)
            for name, label in EMULATORS.items()
        }
        check_excluded(isim, sim_label, emulators)
        params = {name: predict(emu, snaps) for name, emu in emulators.items()}
        del emulators
        per_z = [
            relative_differences(
                snap, {name: params[name][iz] for name in EMULATORS}, fitter
            )
            for iz, snap in enumerate(snaps)
        ]
        for res in per_z:
            if grid is None:
                grid = {key: res[key] for key in ("k3d", "mu_edges", "k1d")}
            # every snapshot of the suite shares the same fit geometry
            assert np.allclose(res["k3d"], grid["k3d"], equal_nan=True)
            assert np.allclose(res["k1d"], grid["k1d"])
        for name in EMULATORS:
            for kind in ("P3D", "P1D"):
                rel[name][kind].append([res[name][kind] for res in per_z])
        print(sim_label, "done", flush=True)
    data = {key: np.asarray(value) for key, value in grid.items()}
    data.update(zz=zz, sim_labels=np.asarray(sim_labels))
    for name in EMULATORS:
        for kind in ("P3D", "P1D"):
            # shapes: P3D (n_sim, n_z, n_k3d, n_mu), P1D (n_sim, n_z, n_k1d)
            data[f"{name}_{kind}"] = np.asarray(rel[name][kind])
    return data


if RECOMPUTE or not CACHE_FILE.is_file():
    l1o = run_l1o()
    np.savez(CACHE_FILE, **l1o)
    print("Saved", CACHE_FILE)
else:
    l1o = dict(np.load(CACHE_FILE))
    print("Loaded", CACHE_FILE)

k3d, mu_edges, k1d = l1o["k3d"], l1o["mu_edges"], l1o["k1d"]

# keep only z >= Z_MIN_PLOT from here on
keep_z = l1o["zz"] >= Z_MIN_PLOT - 1e-3
zz = l1o["zz"][keep_z]
for name in EMULATORS:
    for kind in ("P3D", "P1D"):
        l1o[f"{name}_{kind}"] = l1o[f"{name}_{kind}"][:, keep_z]
print("redshifts used:", zz)
for name in EMULATORS:
    print(name, "P3D", l1o[f"{name}_P3D"].shape, "P1D", l1o[f"{name}_P1D"].shape)

# %% [markdown]
# ## Square root of the diagonal of the leave-one-out covariance
#
# Standard deviation over the held-out simulations (`ddof=1`, as `np.cov`),
# for each redshift, k and mu bin.

# %%
import warnings

with warnings.catch_warnings():
    # P3D (k, mu) cells without Fourier modes are NaN for every simulation
    warnings.simplefilter("ignore", RuntimeWarning)
    sigma = {
        name: {
            kind: np.nanstd(l1o[f"{name}_{kind}"], axis=0, ddof=1)
            for kind in ("P3D", "P1D")
        }
        for name in EMULATORS
    }

# %% [markdown]
# ### Summary: median over k of sigma, per redshift

# %%
panels = [("P3D", mu) for mu in range(N_MU_BINS)] + [("P1D", None)]


def panel_sigma(name, kind, mu):
    values = sigma[name][kind]
    return values[..., mu] if mu is not None else values


print(f"{'panel':22s} {'emu':5s} " + " ".join(f"{z:6.2f}" for z in zz) + "    all")
for kind, mu in panels:
    title = kind if mu is None else f"P3D mu [{mu_edges[mu]:.2f},{mu_edges[mu + 1]:.2f})"
    for name in EMULATORS:
        values = panel_sigma(name, kind, mu)
        per_z = np.nanmedian(values, axis=-1)
        print(
            f"{title:22s} {name:5s} "
            + " ".join(f"{v:6.4f}" for v in per_z)
            + f"  {np.nanmedian(values):6.4f}"
        )
    ratio = panel_sigma("GP", kind, mu) / panel_sigma("cINN", kind, mu)
    print(
        f"{'':22s} {'GP/c':5s} "
        + " ".join(f"{v:6.2f}" for v in np.nanmedian(ratio, axis=-1))
        + f"  {np.nanmedian(ratio):6.2f}"
    )

# %% [markdown]
# ### Cross-check of P1D with the stored covariances
#
# The stored `l1O_cov_<emulator>.npy` files compute the P1D with
# `ArinyoModel.P1D_Mpc` instead of the fitter projection used here, so small
# differences are expected; large ones would indicate a mismatch of emulators
# or snapshots.

# %%
for name, label in EMULATORS.items():
    path = ROOT / "data" / "covariance" / f"l1O_cov_{label}.npy"
    if not path.is_file():
        print("missing", path)
        continue
    stored = np.load(path, allow_pickle=True).item()
    k_stored = stored["k_Mpc"]
    z_stored = np.asarray(stored["zz"])
    sig_stored = np.sqrt(np.diag(stored["cov_zk"])).reshape(len(z_stored), len(k_stored))
    iz = [int(np.argmin(np.abs(z_stored - z))) for z in zz]
    common = np.isin(np.round(k1d, 6), np.round(k_stored, 6))
    ik = [int(np.argmin(np.abs(k_stored - k))) for k in k1d[common]]
    diff = sigma[name]["P1D"][:, common] - sig_stored[np.ix_(iz, ik)]
    print(f"{name}: max |sigma - stored sigma| = {np.nanmax(np.abs(diff)):.2e} "
          f"(median sigma {np.nanmedian(sigma[name]['P1D']):.4f})")

# %% [markdown]
# ## Figure
#
# Rows: four P3D mu bins (x axis: k) and P1D (x axis: k_parallel).
# Left column: GP; right column: cINN. Colour: redshift. Dashed line: 1% P1D.

# %%
from matplotlib.ticker import FixedLocator, MaxNLocator

FTSIZE = 13
COLUMNS = ["GP", "cINN"]
P1D_TARGET = 0.01  # dashed line: 1% P1D accuracy
P1D_YMAX = 0.05
cmap = plt.get_cmap("rainbow")
z_colors = {z: cmap(1 - (z - zz.min()) / (zz.max() - zz.min())) for z in zz}

# P3D rows nearly touching, a spacer row for the k label, then P1D.
fig = plt.figure(figsize=(10, 10))
grid = fig.add_gridspec(
    len(panels) + 1, len(COLUMNS),
    height_ratios=[1] * N_MU_BINS + [0.32, 1], hspace=0.06, wspace=0.05,
)
rows = list(range(N_MU_BINS)) + [N_MU_BINS + 1]
axes = np.empty((len(panels), len(COLUMNS)), dtype=object)
for i, row in enumerate(rows):
    for j in range(len(COLUMNS)):
        axes[i, j] = fig.add_subplot(
            grid[row, j],
            sharex=axes[0, 0] if (i, j) != (0, 0) else None,
            sharey=axes[i, 0] if j > 0 else None,
        )

for i, (kind, mu) in enumerate(panels):
    for j, name in enumerate(COLUMNS):
        axis = axes[i, j]
        values = panel_sigma(name, kind, mu)
        k = k3d[:, mu] if kind == "P3D" else k1d
        for iz, z in enumerate(zz):
            valid = np.isfinite(k) & np.isfinite(values[iz])
            axis.plot(k[valid], values[iz][valid], color=z_colors[z], lw=1.3)
        axis.set_xscale("log")
        axis.tick_params(labelsize=FTSIZE - 2)
        axis.grid(alpha=0.25)
        if i < N_MU_BINS - 1:
            axis.tick_params(labelbottom=False)
        if j > 0:
            axis.tick_params(labelleft=False)
        if i == 0:
            axis.set_title(name, fontsize=FTSIZE + 1)
        if mu is not None and j == 0:
            axis.text(
                0.03, 0.93,
                rf"${mu_edges[mu]:.2f} \leq \mu < {mu_edges[mu + 1]:.2f}$",
                transform=axis.transAxes, ha="left", va="top", fontsize=FTSIZE - 1,
            )
        if kind == "P1D":
            axis.axhline(P1D_TARGET, color="k", ls="--", lw=1)
    # common y range per row, starting at 0; P1D capped at P1D_YMAX
    if kind == "P1D":
        axes[i, 0].set_ylim(0, P1D_YMAX)
        axes[i, 0].yaxis.set_major_locator(FixedLocator(np.arange(0, P1D_YMAX, 0.01)))
    else:
        top = max(np.nanmax(panel_sigma(name, kind, mu)) for name in COLUMNS)
        axes[i, 0].set_ylim(0, 1.08 * top)
        axes[i, 0].yaxis.set_major_locator(MaxNLocator(nbins=4, prune="upper"))
    power = "3D" if kind == "P3D" else "1D"
    axes[i, 0].set_ylabel(
        rf"$\sigma\left[P_\mathrm{{{power}}}^\mathrm{{emu}}/P_\mathrm{{{power}}}^\mathrm{{fit}}\right]$",
        fontsize=FTSIZE,
    )

# x labels: k for the P3D panels, k_parallel for P1D.
for j in range(len(COLUMNS)):
    axes[N_MU_BINS - 1, j].set_xlabel(r"$k\,[\mathrm{Mpc}^{-1}]$", fontsize=FTSIZE)
    axes[-1, j].set_xlabel(r"$k_\parallel\,[\mathrm{Mpc}^{-1}]$", fontsize=FTSIZE)

# Redshift legend on top, increasing redshift from left to right.
z_handles = [plt.Line2D([], [], color=z_colors[z], lw=2) for z in zz]
fig.legend(
    z_handles, [rf"$z={z:g}$" for z in zz],
    loc="lower center", ncol=len(zz), fontsize=FTSIZE - 2, frameon=False,
    handlelength=1.5, columnspacing=1.0, bbox_to_anchor=(0.5, 0.905),
)
fig.align_ylabels(axes[:, 0])
for ext in ("pdf", "png"):
    fig.savefig(FIGS / f"l1o_sigma_cinn_gp.{ext}", bbox_inches="tight", dpi=200)
plt.show()

# %%
