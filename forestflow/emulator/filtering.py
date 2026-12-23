"""Filtering wavenumber of the gas from its thermal history (Gnedin & Hui 1998).

The seventh input of the ``forest_mpg_gp_kfilt`` emulator. With the thermal
broadening ``sigT`` (km/s; LaCE convention ``T0 = 1e4 K (sigT / 9.1)^2``) the
sound speed is ``c_s^2 = (5/3) k_B T0 / (mu m_p) = C_S2 sigT^2`` and the
comoving filtering wavenumber at scale factor ``a`` is

    k_F^-2(a) = (3/a) int_{a_r}^{a} da' k_J^-2(a') [1 - sqrt(a'/a)],
    k_J^-2(a') = c_s^2(a') a' / (1.5 Omega_m H0^2),

so ``k_F^-2 = cosmology_factor(Omega_m, H0) * sum_j w_j sigT^2(z_j)``: a fixed
quadrature in ``sigT^2`` times one number per cosmology.

Convention (the one the emulator was trained with):

- ``sigT`` is held at its value at ``Z_HOLD = 4.5`` (the highest training
  snapshot) above that redshift, up to ``Z_REION = 15``, the same for every
  simulation and every cosmology; zero before. The part above ``Z_HOLD`` has a
  closed form;
- between ``z`` and ``Z_HOLD`` the history is sampled at Gauss--Legendre nodes
  in ``a`` (any redshift can be evaluated: cup1d's histories are smooth
  functions of ``z``). 8 nodes give a relative error of 1e-12 on ``k_F`` for a
  cubic history in ``ln(1+z)``; a piecewise-linear history (snapshots) needs
  more (``N_NODES_TRAINING``);
- ``Omega_m`` is baryons + CDM, ``(ombh2 + omch2) / h^2``; ``H0`` in km/s/Mpc,
  so ``k_F`` is in 1/Mpc (comoving);
- ``MU = 0.59`` (fully ionized H + He) only rescales every ``k_F`` by the same
  factor, which the emulator's standardization of ``ln k_F`` removes.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

Z_HOLD = 4.5
Z_REION = 15.0
MU = 0.59
N_NODES = 8
N_NODES_TRAINING = 64
_KB, _MP = 1.380649e-23, 1.67262192369e-27
#: ``c_s^2 / sigT^2`` (dimensionless): ``(5 / 3 mu) (k_B 1e4 K / m_p) / (9.1 km/s)^2``
C_S2 = 5.0 / (3.0 * MU) * (_KB * 1.0e4 / _MP / 1.0e6) / 9.1**2


@dataclass(frozen=True)
class FilteringQuadrature:
    """Fixed quadrature of the filtering integral at redshifts ``z``.

    Attributes
    ----------
    z : ndarray (n_z,)
    z_nodes : ndarray (n_z, n_nodes)
        Redshifts where ``sigT`` is evaluated (between ``z`` and ``z_hold``).
    weights : ndarray (n_z, n_nodes)
        Weights of ``sigT^2`` at ``z_nodes`` (include the ``3/a`` factor).
    weight_hold : ndarray (n_z,)
        Weight of ``sigT^2(z_hold)`` (closed-form part above ``z_hold``).
    z_hold, z_reion : float
    """

    z: np.ndarray
    z_nodes: np.ndarray
    weights: np.ndarray
    weight_hold: np.ndarray
    z_hold: float
    z_reion: float


def filtering_quadrature(z, n_nodes=N_NODES, z_hold=Z_HOLD, z_reion=Z_REION):
    """Quadrature nodes and weights of the filtering integral at redshifts ``z`` (all ``<= z_hold``)."""
    z = np.atleast_1d(np.asarray(z, dtype=float))
    if np.any(z > z_hold + 1e-12):
        raise ValueError(f"filtering integral defined for z <= {z_hold}")
    a = 1.0 / (1.0 + z)
    a_hold, a_r = 1.0 / (1.0 + z_hold), 1.0 / (1.0 + z_reion)
    x, w = np.polynomial.legendre.leggauss(n_nodes)
    half = (a - a_hold)[:, None] / 2.0
    u = a_hold + half * (x[None, :] + 1.0)
    weights = 3.0 / a[:, None] * half * w[None, :] * u * (1.0 - np.sqrt(u / a[:, None]))
    def primitive(v):
        return v**2 / 2.0 - v**2.5 / (2.5 * np.sqrt(a))
    weight_hold = 3.0 / a * (primitive(a_hold) - primitive(a_r))
    return FilteringQuadrature(z, 1.0 / u - 1.0, weights, weight_hold, float(z_hold), float(z_reion))


def omega_m_cb(ombh2, omch2, H0):
    """Baryon + CDM density parameter."""
    return (np.asarray(ombh2, dtype=float) + np.asarray(omch2, dtype=float)) / (np.asarray(H0, dtype=float) / 100.0) ** 2


def cosmology_factor(omega_m, H0):
    """``C_S2 / (1.5 Omega_m H0^2)`` in Mpc^2 / (km/s)^2: ``k_F^-2 = factor * integral of sigT^2``."""
    return C_S2 / (1.5 * np.asarray(omega_m, dtype=float) * np.asarray(H0, dtype=float) ** 2)


def filtering_wavenumber(sigT2_nodes, sigT2_hold, quadrature, factor, xp=np):
    """Filtering wavenumber in 1/Mpc, NumPy or JAX, any leading batch axes.

    Parameters
    ----------
    sigT2_nodes : array (..., n_z, n_nodes)
        ``sigT^2`` (km/s)^2 at ``quadrature.z_nodes``.
    sigT2_hold : array (...,)
        ``sigT^2`` at ``quadrature.z_hold``.
    quadrature : FilteringQuadrature
    factor : array (...,) or float
        :func:`cosmology_factor`.

    Returns
    -------
    array (..., n_z)
    """
    integral = xp.sum(xp.asarray(quadrature.weights) * sigT2_nodes, axis=-1)
    integral = integral + xp.asarray(quadrature.weight_hold) * xp.asarray(sigT2_hold)[..., None]
    return (xp.asarray(factor)[..., None] * integral) ** -0.5


def filtering_wavenumber_from_history(z, sigT_kms, omega_m, H0, n_nodes=N_NODES, z_reion=Z_REION):
    """``k_F`` (1/Mpc) at redshifts ``z`` for a callable history ``sigT_kms(z)`` (NumPy); heating from ``z_reion``
    (default: the common convention of forest_mpg7; forest_mpg7a uses each simulation's own z_rei)."""
    q = filtering_quadrature(z, n_nodes, z_reion=z_reion)
    s_nodes = np.asarray(sigT_kms(q.z_nodes.reshape(-1)), dtype=float).reshape(q.z_nodes.shape)
    s_hold = float(np.asarray(sigT_kms(np.array([q.z_hold])), dtype=float).reshape(-1)[0])
    return filtering_wavenumber(s_nodes**2, np.asarray(s_hold**2), q, cosmology_factor(omega_m, H0))


def snapshot_history(z_snap, sigT_snap):
    """History of a simulation from its snapshots: ``sigT^2`` (that is ``T0``) linear in ``z``, constant outside."""
    order = np.argsort(np.asarray(z_snap, dtype=float))
    zs = np.asarray(z_snap, dtype=float)[order]
    s2 = np.asarray(sigT_snap, dtype=float)[order] ** 2
    return lambda z: np.sqrt(np.interp(np.asarray(z, dtype=float), zs, s2))
