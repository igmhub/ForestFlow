"""
Archive measurement helpers.
"""
from typing import Any
import numpy as np

def get_sim_power(sim: Any, kmax_1d_Mpc: int | None=4, kmax_3d_Mpc: int | None=5) -> Any:

    """
    Extract finite simulation P1D and P3D samples below k cuts.

    Parameters
    ----------
    sim : mapping
        Simulation snapshot containing P1D/P3D arrays and their native
        wavenumber coordinates.
    kmax_1d_Mpc : float, optional, default: 4
        Maximum retained one-dimensional wavenumber in ``1 / Mpc``.
    kmax_3d_Mpc : float, optional, default: 5
        Maximum retained three-dimensional wavenumber in ``1 / Mpc``.

    Returns
    -------
    dict
        Filtered P1D and P3D coordinates and power arrays.
    """
    data = {}

    mask_1d = (sim["k_iMpc"] <= kmax_1d_Mpc) & (sim["k_iMpc"] > 0)
    k1d_iMpc = sim["k_iMpc"][mask_1d]
    P1D_Mpc = sim["P1D_Mpc"][mask_1d]
    data["sim_k1d_iMpc"] = k1d_iMpc
    data["sim_P1D_Mpc"] = P1D_Mpc

    mask_3d = (sim["k3d_iMpc"] <= kmax_3d_Mpc) & np.isfinite(sim["P3D_Mpc"])
    k3d_iMpc = sim["k3d_iMpc"][mask_3d]
    P3D_Mpc = sim["P3D_Mpc"][mask_3d]
    mu3d = sim["mu3d"][mask_3d]
    data["sim_k3d_iMpc"] = k3d_iMpc
    data["sim_P3D_Mpc"] = P3D_Mpc
    data["sim_mu3d"] = mu3d

    return data
