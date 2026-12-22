"""Show mpg_reio and nested simulation residuals relative to measured P1D."""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import Normalize

MODELS = {
    "kF": r"$k_F$",
    "kF_kFfilt": r"$k_F+k_{F,\mathrm{filt}}$",
    "kF_u0": r"$k_F+u_0$",
    "kF_kFfilt_u0": r"$k_F+k_{F,\mathrm{filt}}+u_0$",
}
p = argparse.ArgumentParser(description=__doc__)
p.add_argument("directory", type=Path)
o = p.parse_args()
fig, axes = plt.subplots(
    2, 2, figsize=(10, 6.8), sharex=True, sharey=True, layout="constrained"
)
norm = Normalize(2, 4.5)
cmap = plt.get_cmap("viridis")
for ax, (name, title) in zip(axes.flat, MODELS.items()):
    with np.load(o.directory / f"{name}.npz") as d:
        k = d["k_iMpc"]
        z = d["labels"][:, 1].astype(float)
        group = d["labels"][:, 0]
        r = 100 * d["sim_residual"]
        is_reio = group == "mpg_reio"
        cube = r[: int(d["n_training"])][
            np.isclose(d["flux_scaling"][: int(d["n_training"])], 1)
        ]
        lo, hi = np.percentile(cube, [16, 84], axis=0)
        ax.fill_between(k, lo, hi, color="#738497", alpha=0.22, label="L1O 16–84%")
        ax.axhline(0, color=".7", lw=0.8)
        ax.plot(k, cube.mean(0), "--", color="#1c2d41", lw=1.6, label="L1O mean")
        for zi, rr in sorted(zip(z[is_reio], r[is_reio])):
            ax.plot(k, rr, color=cmap(norm(zi)), lw=1.25)
        ax.set_title(title)
        ax.set_xscale("log")
        ax.grid(axis="y", alpha=0.15)
axes[0, 0].legend(frameon=False, loc="best")
fig.supxlabel(r"Comoving wavenumber $k$ [Mpc$^{-1}$]")
fig.supylabel(r"$100(P_{\mathrm{emu}}/P_{\mathrm{sim}}-1)$ [%]")
fig.colorbar(
    plt.cm.ScalarMappable(norm=norm, cmap=cmap),
    ax=axes,
    label="mpg_reio redshift",
    shrink=0.86,
)
for ext in ("png", "pdf"):
    fig.savefig(o.directory / f"mpg_reio_residuals.{ext}", dpi=190)
