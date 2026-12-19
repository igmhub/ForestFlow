"""Arinyo fits of many archive snapshots at once with JAX (exact gradients, batched).

Same model and objective as :class:`forestflow.fitting.ArinyoFitter` (hybrid mode-averaged P3D on the MP-Gadget
bins, P1D from :class:`~forestflow.statistics.p1d.P1DIntegratorKMu`, equal-weight mean squared fractional residuals
with the empirical error templates), but every quantity that does not depend on the Arinyo coefficients is
precomputed once:

- the geometry (P3D evaluation points and their averaging weights per cell, P1D quadrature nodes and weights) is the
  same for every snapshot of one box and scale cut (:class:`FitGeometry`);
- per snapshot only the linear power at those points, the growth rate and the measurement change
  (:class:`SnapshotBatch`).

The model of one snapshot is then elementwise algebra and two weighted sums, and all snapshots are fitted together
by a batched Levenberg--Marquardt (:func:`fit_batch`) in unbounded coordinates mapped to the parameter bounds.

Typical use::

    from forestflow.fitting import ArinyoFitter
    from forestflow.fitting.jax_fitter import FitGeometry, SnapshotBatch, fit_batch
    fitter = ArinyoFitter(kmax_3d=4.5, kmax_1d=7.0)
    geometry = FitGeometry.from_fitter(fitter, snapshots[0])
    batch = SnapshotBatch.from_snapshots(fitter, geometry, snapshots)
    result = fit_batch(geometry, batch, starts=[batch.initial, default_start])

``chi2`` here equals ``ArinyoFitter.chi2`` (tested in ``tests/test_jax_fitter.py``).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from forestflow.conventions import ARINYO_PARAMETER_NAMES
from forestflow.model.arinyo import arinyo_nonlinear_correction, arinyo_p3d_terms

FINE_FACTOR = 4  # P3D_Mpc_k_mu_hybrid_averaged default for the dense (continuous) cells
MAX_DISCRETE_MODES = 256  # ArinyoFitter._max_discrete_modes


def _jnp():
    import jax

    jax.config.update("jax_enable_x64", True)
    import jax.numpy as jnp

    return jax, jnp


@dataclass
class FitGeometry:
    """Snapshot-independent evaluation points and weights of one box and scale cut.

    Attributes
    ----------
    k3, mu3 : ndarray (n_points,)
        P3D evaluation points (exact lattice modes of sparse cells, fine grid of dense cells).
    cell3, w3 : ndarray (n_points,)
        Cell index (row-major over ``(n_k, n_mu)``) and normalized averaging weight of every point.
    n_cells : int
        Number of P3D cells (``n_k * n_mu``).
    cell_valid : ndarray of bool (n_cells,)
        Cells with modes (empty cells are NaN in the NumPy fitter and excluded).
    k1, mu1, w1 : ndarray (n_k1d, n_nodes)
        P1D quadrature nodes and ``ln k`` weights.
    k1d : ndarray (n_k1d,)
        Fitted P1D wavenumbers.
    p3d_shape : tuple
    """

    k3: np.ndarray
    mu3: np.ndarray
    cell3: np.ndarray
    w3: np.ndarray
    n_cells: int
    cell_valid: np.ndarray
    k1: np.ndarray
    mu1: np.ndarray
    w1: np.ndarray
    k1d: np.ndarray
    p3d_shape: tuple

    @classmethod
    def from_fitter(cls, fitter, snapshot):
        """Geometry of ``fitter``'s scale cuts, prepared on one MP-Gadget snapshot."""
        from forestflow.statistics import p1d as p1d_module

        fitter.prepare_simulation(snapshot, is_mpg=True)
        n_k, n_mu = fitter.data.p3d.shape
        k_edges, mu_edges = fitter.k_bin_edges_fit, fitter.mu_bin_edges
        fractions = (np.arange(FINE_FACTOR) + 0.5) / FINE_FACTOR
        k3, mu3, cell3, w3 = [], [], [], []
        valid = np.zeros(n_k * n_mu, bool)
        for i in range(n_k):
            for j in range(n_mu):
                cell = i * n_mu + j
                modes_k = fitter._mpg_k_mu_modes.get(f"{i}_{j}_k")
                if modes_k is None or len(modes_k) == 0:
                    continue
                valid[cell] = True
                if len(modes_k) <= MAX_DISCRETE_MODES:
                    kk = np.asarray(modes_k, float)
                    mm = np.asarray(fitter._mpg_k_mu_modes[f"{i}_{j}_mu"], float)
                    ww = np.full(len(kk), 1.0 / len(kk))
                else:
                    fk = np.exp(np.log(k_edges[i]) + fractions * np.log(k_edges[i + 1] / k_edges[i]))
                    fm = mu_edges[j] + fractions * (mu_edges[j + 1] - mu_edges[j])
                    kk, mm = (a.ravel() for a in np.meshgrid(fk, fm, indexing="ij"))
                    ww = kk**3 / np.sum(kk**3)
                k3.append(kk)
                mu3.append(mm)
                w3.append(ww)
                cell3.append(np.full(len(kk), cell))
        k1d = np.asarray(fitter.data.k1d, float)
        k1, mu1, w1 = p1d_module._DEFAULT_P1D_K_MU_INTEGRATOR.geometry(k1d)
        return cls(np.concatenate(k3), np.concatenate(mu3), np.concatenate(cell3).astype(int), np.concatenate(w3),
                   n_k * n_mu, valid, np.asarray(k1), np.asarray(mu1), np.asarray(w1), k1d, (n_k, n_mu))


@dataclass
class SnapshotBatch:
    """Per-snapshot inputs of a batch (leading axis: snapshot).

    ``linP3`` (n, n_points) and ``linP1`` (n, n_k1d, n_nodes): linear power at the geometry points; ``fz`` (n,);
    ``p3d``, ``std3`` (n, n_cells) and ``p1d``, ``std1`` (n, n_k1d): measurement and fractional errors; ``mask3``,
    ``mask1``: finite data in valid cells; ``initial`` (n, 8): starting coefficients (stored fit or defaults).
    """

    linP3: np.ndarray
    linP1: np.ndarray
    fz: np.ndarray
    p3d: np.ndarray
    std3: np.ndarray
    mask3: np.ndarray
    p1d: np.ndarray
    std1: np.ndarray
    mask1: np.ndarray
    initial: np.ndarray
    labels: list

    @classmethod
    def from_snapshots(cls, fitter, geometry, snapshots, log=None):
        """Linear power, growth rate and data of every snapshot (``fitter`` with the geometry's cuts)."""
        rows = {k: [] for k in ("linP3", "linP1", "fz", "p3d", "std3", "mask3", "p1d", "std1", "mask1", "initial")}
        labels = []
        for n, sim in enumerate(snapshots):
            fitter.prepare_simulation(sim, is_mpg=True)
            d = fitter.data
            if d.p3d.shape != geometry.p3d_shape or not np.array_equal(np.asarray(d.k1d), geometry.k1d):
                raise ValueError(f"snapshot {n} does not share the geometry (box or scale cuts differ)")
            lin = d.power_model.linear
            rows["linP3"].append(np.asarray(lin.get_linP_Mpc(d.linear, d.z, geometry.k3), float))
            rows["linP1"].append(np.asarray(lin.get_linP_Mpc(d.linear, d.z, geometry.k1), float))
            rows["fz"].append(float(np.asarray(lin.get_fz(d.linear, d.z))))
            p3 = np.asarray(d.p3d, float).ravel()
            s3 = np.broadcast_to(np.asarray(d.std_p3d, float), d.p3d.shape).ravel()
            m3 = geometry.cell_valid & np.isfinite(p3) & (p3 != 0)
            rows["p3d"].append(np.where(m3, p3, 1.0))
            rows["std3"].append(np.where(m3, s3, 1.0))
            rows["mask3"].append(m3)
            p1 = np.asarray(d.p1d, float)
            m1 = np.isfinite(p1) & (p1 != 0)
            rows["p1d"].append(np.where(m1, p1, 1.0))
            rows["std1"].append(np.asarray(d.std_p1d, float))
            rows["mask1"].append(m1)
            rows["initial"].append(fitter.params_from_dict(d.ini_params))
            labels.append((sim.get("sim_label"), float(sim["z"]), sim.get("ind_rescaling"), sim.get("ind_phase"),
                           sim.get("ind_axis"), sim.get("ind_snap")))
            if log is not None and n % 100 == 0:
                log(f"prepared {n}/{len(snapshots)}")
        return cls(**{k: np.asarray(v) for k, v in rows.items()}, labels=labels)

    def __len__(self):
        return len(self.fz)

    def select(self, index):
        """Sub-batch of the given snapshot indices."""
        index = np.asarray(index)
        return SnapshotBatch(**{k: getattr(self, k)[index] for k in
                                ("linP3", "linP1", "fz", "p3d", "std3", "mask3", "p1d", "std1", "mask1", "initial")},
                             labels=[self.labels[i] for i in index])


def model_one(geometry, params, linP3, linP1, fz, xp=np):
    """Model P3D per cell (n_cells,) and P1D (n_k1d,) of one snapshot for Arinyo ``params`` (8,)."""
    bias, bias_eta, q1, q2, kvav, av, bv, kp = (params[i] for i in range(8))
    d3 = arinyo_nonlinear_correction(linP3, geometry["k3"], geometry["mu3"], q1, q2, kvav, av, bv, kp, xp=xp)
    p3 = arinyo_p3d_terms(linP3, fz, geometry["mu3"], bias, bias_eta, d3)[0]
    if xp is np:
        cells = np.bincount(geometry["cell3"], weights=p3 * geometry["w3"], minlength=geometry["n_cells"])
    else:
        import jax

        cells = jax.ops.segment_sum(p3 * geometry["w3"], geometry["cell3"], num_segments=geometry["n_cells"])
    d1 = arinyo_nonlinear_correction(linP1, geometry["k1"], geometry["mu1"], q1, q2, kvav, av, bv, kp, xp=xp)
    p1 = arinyo_p3d_terms(linP1, fz, geometry["mu1"], bias, bias_eta, d1)[0]
    from forestflow.statistics.p1d import P1DIntegratorKMu

    p1d = P1DIntegratorKMu.integrate(p1, geometry["k1"], geometry["w1"], xp=xp)
    return cells, p1d


def _as_dict(geometry, xp):
    return {"k3": xp.asarray(geometry.k3), "mu3": xp.asarray(geometry.mu3), "cell3": xp.asarray(geometry.cell3),
            "w3": xp.asarray(geometry.w3), "n_cells": int(geometry.n_cells), "k1": xp.asarray(geometry.k1),
            "mu1": xp.asarray(geometry.mu1), "w1": xp.asarray(geometry.w1)}


def residuals_one(geometry, params, linP3, linP1, fz, p3d, std3, mask3, p1d, std1, mask1, xp=np):
    """Residual vector whose squared sum is ``ArinyoFitter.chi2`` (masked entries are zero)."""
    cells, p1 = model_one(geometry, params, linP3, linP1, fz, xp=xp)
    n3 = xp.maximum(xp.sum(mask3), 1)
    n1 = xp.maximum(xp.sum(mask1), 1)
    r3 = xp.where(mask3, (cells / p3d - 1.0) / std3, 0.0) / xp.sqrt(n3)
    r1 = xp.where(mask1, (p1 / p1d - 1.0) / std1, 0.0) / xp.sqrt(n1)
    return xp.concatenate([r3, r1])


def default_bounds():
    """Parameter bounds of :class:`ArinyoFitter` in :data:`ARINYO_PARAMETER_NAMES` order, shape (8, 2)."""
    from forestflow.fitting import ArinyoFitter

    return np.asarray(ArinyoFitter().bounds, float)


def fit_batch(geometry, batch, starts, bounds=None, n_iter=300, chunk=256, log=None):
    """Fit every snapshot of ``batch`` from each start and keep the best (Levenberg--Marquardt, exact Jacobian).

    Parameters
    ----------
    geometry : FitGeometry
    batch : SnapshotBatch
    starts : sequence of ndarray (n, 8) or (8,)
        Starting coefficients (e.g. the stored fits and the model defaults); clipped inside the bounds.
    bounds : ndarray (8, 2), optional
        Defaults to the bounds of :class:`ArinyoFitter`.
    n_iter : int
        Levenberg--Marquardt iterations per start.
    chunk : int
        Snapshots per vectorized call (memory).

    Returns
    -------
    dict
        ``params`` (n, 8), ``chi2`` (n,), ``chi2_start`` (n, n_starts), ``chi2_per_start`` (n, n_starts),
        ``best_start`` (n,), ``at_bound`` (n, 8) fraction-of-range distance < 1e-3.
    """
    jax, jnp = _jnp()
    bounds = np.asarray(default_bounds() if bounds is None else bounds, float)
    lo, hi = jnp.asarray(bounds[:, 0]), jnp.asarray(bounds[:, 1])
    g = _as_dict(geometry, jnp)

    def to_params(u):
        return lo + (hi - lo) * jax.nn.sigmoid(u)

    def to_u(p):
        x = jnp.clip((p - lo) / (hi - lo), 1e-6, 1 - 1e-6)
        return jnp.log(x) - jnp.log1p(-x)

    def res(u, data):
        return residuals_one(g, to_params(u), *data, xp=jnp)

    def lm(u0, data):
        jac = jax.jacfwd(res)

        def step(_, state):
            u, lam, c = state
            r = res(u, data)
            J = jac(u, data)
            H = J.T @ J
            grad = J.T @ r
            delta = -jnp.linalg.solve(H + lam * (jnp.diag(jnp.diag(H)) + 1e-12 * jnp.eye(8)), grad)
            delta = jnp.where(jnp.all(jnp.isfinite(delta)), delta, 0.0)
            c_new = jnp.sum(res(u + delta, data) ** 2)
            ok = jnp.isfinite(c_new) & (c_new < c)
            return (jnp.where(ok, u + delta, u), jnp.where(ok, lam * 0.3, lam * 5.0), jnp.where(ok, c_new, c))

        c0 = jnp.sum(res(u0, data) ** 2)
        u, _, c = jax.lax.fori_loop(0, n_iter, step, (u0, jnp.asarray(1e-2), c0))
        return u, c, c0

    lm_batch = jax.jit(jax.vmap(lm))
    fields = ("linP3", "linP1", "fz", "p3d", "std3", "mask3", "p1d", "std1", "mask1")
    n = len(batch)
    starts = [np.broadcast_to(np.asarray(s, float), (n, 8)) for s in starts]
    best_u = np.zeros((n, 8))
    chi2 = np.full((n, len(starts)), np.inf)
    chi2_0 = np.full((n, len(starts)), np.inf)
    U = np.zeros((len(starts), n, 8))
    for a in range(0, n, chunk):
        sl = slice(a, min(a + chunk, n))
        data = tuple(jnp.asarray(getattr(batch, f)[sl]) for f in fields)
        for s, start in enumerate(starts):
            u, c, c0 = lm_batch(to_u(jnp.asarray(start[sl])), data)
            U[s, sl] = np.asarray(u)
            chi2[sl, s] = np.asarray(c)
            chi2_0[sl, s] = np.asarray(c0)
        if log is not None:
            log(f"fitted {sl.stop}/{n}")
    best = np.argmin(np.where(np.isfinite(chi2), chi2, np.inf), axis=1)
    best_u = U[best, np.arange(n)]
    params = np.asarray(to_params(jnp.asarray(best_u)))
    frac = (params - bounds[:, 0]) / (bounds[:, 1] - bounds[:, 0])
    return {"params": params, "chi2": chi2[np.arange(n), best], "chi2_per_start": chi2, "chi2_start": chi2_0,
            "best_start": best, "at_bound": (frac < 1e-3) | (frac > 1 - 1e-3), "names": list(ARINYO_PARAMETER_NAMES)}


def chi2_batch(geometry, batch, params):
    """``ArinyoFitter.chi2`` of every snapshot at ``params`` (n, 8), with JAX."""
    jax, jnp = _jnp()
    g = _as_dict(geometry, jnp)
    fields = ("linP3", "linP1", "fz", "p3d", "std3", "mask3", "p1d", "std1", "mask1")

    def one(p, *data):
        return jnp.sum(residuals_one(g, p, *data, xp=jnp) ** 2)

    data = tuple(jnp.asarray(getattr(batch, f)) for f in fields)
    return np.asarray(jax.jit(jax.vmap(one))(jnp.asarray(params), *data))


def predict_batch(geometry, batch, params):
    """Model P3D cells (n, n_cells) and P1D (n, n_k1d) at ``params`` (n, 8), with JAX."""
    jax, jnp = _jnp()
    g = _as_dict(geometry, jnp)

    def one(p, linP3, linP1, fz):
        return model_one(g, p, linP3, linP1, fz, xp=jnp)

    c, p1 = jax.jit(jax.vmap(one))(jnp.asarray(params), jnp.asarray(batch.linP3), jnp.asarray(batch.linP1),
                                   jnp.asarray(batch.fz))
    return np.asarray(c), np.asarray(p1)


# ---------------------------------------------------------------------------------------------------------------------
# Joint fit of all redshifts of one series (simulation, rescaling, phase, axis) with a smooth redshift evolution
# ---------------------------------------------------------------------------------------------------------------------

Z_PIVOT = 3.0


def series_index(batch):
    """Group the snapshots of ``batch`` by (simulation, rescaling, phase, axis): list of index arrays sorted by z."""
    groups = {}
    for i, (label, z, resc, phase, axis, _) in enumerate(batch.labels):
        groups.setdefault((label, resc, phase, axis), []).append(i)
    return [np.asarray(sorted(v, key=lambda i: batch.labels[i][1])) for v in groups.values()]


def _evolution_basis(z, degree):
    """Polynomial basis in x = ln[(1+z)/(1+Z_PIVOT)], shape (len(z), degree+1)."""
    x = np.log((1.0 + np.asarray(z, float)) / (1.0 + Z_PIVOT))
    return x[:, None] ** np.arange(degree + 1)


def fit_series(geometry, batch, start_params, degree=3, bounds=None, n_iter=300, chunk=32, log=None):
    """Fit every series of ``batch`` jointly over redshift with a smooth evolution of each Arinyo coefficient.

    Coefficient ``p_a(z) = lo_a + (hi_a - lo_a) sigmoid(sum_n c_{a,n} x^n)`` with ``x = ln[(1+z)/(1+Z_PIVOT)]``;
    ``degree`` is one int for all coefficients or one per coefficient (:data:`ARINYO_PARAMETER_NAMES` order; 0 means
    constant in z), giving ``sum_a (degree_a + 1)`` parameters per series, minimizing the sum over the series' snapshots of ``ArinyoFitter.chi2``
    (Levenberg--Marquardt, exact Jacobian). Started from a least-squares polynomial through ``start_params``
    (n, 8), e.g. the per-snapshot fits, in the unbounded coordinate.

    Returns
    -------
    dict
        ``params`` (n, 8) per snapshot from the evolution, ``chi2`` (n,) per snapshot, ``coefficients`` per series
        (n_series, 8, degree+1), ``series`` (list of index arrays), ``chi2_start`` (n,) at the starting polynomial.
    """
    jax, jnp = _jnp()
    bounds = np.asarray(default_bounds() if bounds is None else bounds, float)
    lo, hi = bounds[:, 0], bounds[:, 1]
    g = _as_dict(geometry, jnp)
    series = series_index(batch)
    n_max = max(len(s) for s in series)
    degrees = np.broadcast_to(np.asarray(degree, int), (8,)).copy()
    degree = int(degrees.max())
    # free coefficients: c_{a,n} with n <= degree_a, packed into a vector of length n_par
    free = np.array([[n <= degrees[a] for n in range(degree + 1)] for a in range(8)]).ravel()
    free_index = np.flatnonzero(free)
    n_par = len(free_index)
    fields = ("linP3", "linP1", "fz", "p3d", "std3", "mask3", "p1d", "std1", "mask1")
    z_all = np.array([l[1] for l in batch.labels])

    # padded per-series arrays (padding repeats the first snapshot with weight zero)
    pad = np.array([np.concatenate([s, np.full(n_max - len(s), s[0])]) for s in series])
    weight = np.array([np.r_[np.ones(len(s)), np.zeros(n_max - len(s))] for s in series])
    basis = np.stack([_evolution_basis(z_all[p], degree) for p in pad])  # (n_series, n_max, degree+1)

    # starting coefficients: least squares of the unbounded start values on the basis (padded rows excluded)
    x = np.clip((np.asarray(start_params, float) - lo) / (hi - lo), 1e-6, 1 - 1e-6)
    u_start = np.log(x) - np.log1p(-x)
    c0 = np.zeros((len(series), 8, degree + 1))
    for s, idx in enumerate(series):
        B = _evolution_basis(z_all[idx], degree)
        for a in range(8):
            c0[s, a, : degrees[a] + 1] = np.linalg.lstsq(B[:, : degrees[a] + 1], u_start[idx, a], rcond=None)[0]
    c0 = c0.reshape(len(series), -1)[:, free_index]
    lo_j, hi_j = jnp.asarray(lo), jnp.asarray(hi)

    def params_of(c, B):
        full = jnp.zeros(8 * (degree + 1)).at[free_index].set(c)
        return lo_j + (hi_j - lo_j) * jax.nn.sigmoid(B @ full.reshape(8, degree + 1).T)  # (n_max, 8)

    def res(c, B, w, data):
        P = params_of(c, B)
        r = jax.vmap(lambda p, *d: residuals_one(g, p, *d, xp=jnp))(P, *data)
        return (r * jnp.sqrt(w)[:, None]).ravel()

    def lm(c0_, B, w, data):
        jac = jax.jacfwd(res)

        def step(_, state):
            c, lam, cost = state
            r = res(c, B, w, data)
            J = jac(c, B, w, data)
            H = J.T @ J
            grad = J.T @ r
            delta = -jnp.linalg.solve(H + lam * (jnp.diag(jnp.diag(H)) + 1e-12 * jnp.eye(n_par)), grad)
            delta = jnp.where(jnp.all(jnp.isfinite(delta)), delta, 0.0)
            cost_new = jnp.sum(res(c + delta, B, w, data) ** 2)
            ok = jnp.isfinite(cost_new) & (cost_new < cost)
            return (jnp.where(ok, c + delta, c), jnp.where(ok, lam * 0.3, lam * 5.0), jnp.where(ok, cost_new, cost))

        cost0 = jnp.sum(res(c0_, B, w, data) ** 2)
        c, _, cost = jax.lax.fori_loop(0, n_iter, step, (c0_, jnp.asarray(1e-2), cost0))
        return c, cost, cost0

    def chi2_each(c, B, data):
        P = params_of(c, B)
        return P, jax.vmap(lambda p, *d: jnp.sum(residuals_one(g, p, *d, xp=jnp) ** 2))(P, *data)

    lm_v = jax.jit(jax.vmap(lm))
    chi2_v = jax.jit(jax.vmap(chi2_each))
    C = np.zeros((len(series), n_par))
    params = np.zeros((len(batch), 8))
    chi2 = np.zeros(len(batch))
    chi2_start = np.zeros(len(batch))
    for a in range(0, len(series), chunk):
        sl = slice(a, min(a + chunk, len(series)))
        data = tuple(jnp.asarray(getattr(batch, f)[pad[sl]]) for f in fields)
        B, w = jnp.asarray(basis[sl]), jnp.asarray(weight[sl])
        c, _, _ = lm_v(jnp.asarray(c0[sl]), B, w, data)
        C[sl] = np.asarray(c)
        P, ch = chi2_v(c, B, data)
        _, ch0 = chi2_v(jnp.asarray(c0[sl]), B, data)
        for k, s in enumerate(range(sl.start, sl.stop)):
            n = len(series[s])
            params[series[s]] = np.asarray(P[k, :n])
            chi2[series[s]] = np.asarray(ch[k, :n])
            chi2_start[series[s]] = np.asarray(ch0[k, :n])
        if log is not None:
            log(f"series fitted {sl.stop}/{len(series)}")
    full = np.zeros((len(series), 8 * (degree + 1)))
    full[:, free_index] = C
    return {"params": params, "chi2": chi2, "chi2_start": chi2_start, "series": series,
            "coefficients": full.reshape(len(series), 8, degree + 1), "degrees": degrees, "z_pivot": Z_PIVOT}


def hessian_errors(geometry, batch, params, bounds=None):
    """1-sigma errors of the Arinyo coefficients of each snapshot from the exact Hessian of its ``chi2`` at ``params``.

    The fit objective is a mean of squared normalized residuals, not a likelihood: the errors are relative measures
    of how well each coefficient is constrained (compare them between coefficients and with redshift jumps), with
    ``Delta chi2 = 1`` defining the scale. Returns (n, 8); NaN where the Hessian is not positive definite.
    """
    jax, jnp = _jnp()
    g = _as_dict(geometry, jnp)
    fields = ("linP3", "linP1", "fz", "p3d", "std3", "mask3", "p1d", "std1", "mask1")

    def chi2(p, *data):
        return jnp.sum(residuals_one(g, p, *data, xp=jnp) ** 2)

    hess = jax.jit(jax.vmap(jax.hessian(chi2)))
    out = np.full((len(batch), 8), np.nan)
    for a in range(0, len(batch), 128):
        sl = slice(a, min(a + 128, len(batch)))
        H = np.asarray(hess(jnp.asarray(params[sl]), *(jnp.asarray(getattr(batch, f)[sl]) for f in fields)))
        for k, h in enumerate(H):
            try:
                np.linalg.cholesky(h)
                out[sl.start + k] = np.sqrt(np.diag(np.linalg.inv(h / 2.0)))  # chi2 = -2 lnL -> F = H/2
            except np.linalg.LinAlgError:
                pass
    return out
