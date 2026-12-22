"""Arinyo emulator with one Gaussian process per output and a linear mean, trained in JAX.

For output ``a`` (transformed, standardized Arinyo coefficient) and standardized inputs ``x`` (6,):

    y_a(x) = beta_a . [1, x] + f_a(x),   f_a ~ GP(0, s_a^2 k(|x - x'| / l_a)),   noise n_a^2

with ``k`` a Matern-5/2 (default), Matern-3/2, Matern-1/2 or squared-exponential (``rbf``) kernel. The mean can
also be constant, quadratic, or ``"blinear"`` (constant GLS mean plus a Bayesian linear covariance term with one
learned variance per input; see :func:`_design`), and the leave-one-out objective accepts per-row weights. Each output has its own
amplitude ``s_a``, six length scales ``l_a`` and nugget ``n_a``; the linear-mean coefficients ``beta_a`` are the
generalized-least-squares solution at given hyperparameters (flat prior). Hyperparameters are found with L-BFGS-B on
exact JAX gradients of one of two objectives:

- ``"ml"``: the concentrated log marginal likelihood. For smooth targets it drives the nugget to its floor and
  interpolates, which generalizes poorly between simulations;
- ``"loo"``: the grouped leave-one-simulation-out squared prediction error, in closed form: for the rows ``g`` of
  one simulation, the residual when ``g`` is left out is ``[K^-1]_gg^-1 [K^-1 r]_g`` (``r = y - H beta`` with the
  full-data ``beta``). This selects hyperparameters for generalization, as the validation-MSE grid of
  ``forest_mpg_gp`` did, but continuously and per output.

Inputs and outputs use the same ForestFlow transform as ``forest_mpg_gp`` (``Transf_data``: log Delta2_p;
log(-bias), log kvav; standardization), so predictions are comparable one to one.

Prediction (posterior mean): ``m(x) = H(x) beta + k(x, X) K^-1 (y - H beta)``; :meth:`ArinyoGPJax.predict` works
with NumPy or JAX arrays (``xp``).
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

JITTER = 1e-8
KERNELS = ("matern52", "matern32", "matern12", "rbf")


def _jax():
    import jax

    jax.config.update("jax_enable_x64", True)
    import jax.numpy as jnp

    return jax, jnp


def kernel_matrix(x1, x2, length_scale, amplitude2, kernel="matern52", xp=np):
    """Stationary ARD kernel matrix (zero-distance safe for autodiff)."""
    d = (x1[:, None, :] - x2[None, :, :]) / length_scale
    r2 = xp.sum(d * d, axis=-1)
    if kernel == "rbf":
        return amplitude2 * xp.exp(-0.5 * r2)
    r = xp.sqrt(xp.where(r2 > 0, r2, 1.0))
    if kernel == "matern52":
        a = np.sqrt(5.0)
        return amplitude2 * xp.where(r2 > 0, (1.0 + a * r + 5.0 * r2 / 3.0) * xp.exp(-a * r), 1.0)
    if kernel == "matern32":
        a = np.sqrt(3.0)
        return amplitude2 * xp.where(r2 > 0, (1.0 + a * r) * xp.exp(-a * r), 1.0)
    if kernel == "matern12":
        return amplitude2 * xp.where(r2 > 0, xp.exp(-r), 1.0)
    raise ValueError(f"kernel must be one of {KERNELS}")


def matern52(x1, x2, length_scale, amplitude2, xp=np):
    """Matern-5/2 kernel matrix with ARD length scales."""
    return kernel_matrix(x1, x2, length_scale, amplitude2, "matern52", xp=xp)


MEANS = ("constant", "linear", "quadratic", "blinear")


def covariance(x1, x2, length_scale, amplitude2, kernel="matern52", linear_var=None, xp=np):
    """Stationary kernel plus, when ``linear_var`` (6,) is given, a Bayesian linear term ``sum_i v_i x_i x'_i``."""
    K = kernel_matrix(x1, x2, length_scale, amplitude2, kernel, xp=xp)
    if linear_var is not None:
        K = K + (x1 * linear_var) @ x2.T
    return K


def _design(x, xp=np, mean="linear"):
    """Mean-function basis: ``[1]``, ``[1, x]`` or ``[1, x, x^2]`` (no cross terms).

    ``"blinear"`` is a constant GLS mean plus a Bayesian linear covariance term (learned variance per input), so
    the data choose how much linear trend to keep in each direction instead of all (``linear``) or none.
    """
    one = xp.ones((x.shape[0], 1))
    if mean in ("constant", "blinear"):
        return one
    if mean == "linear":
        return xp.concatenate([one, x], axis=1)
    if mean == "quadratic":
        return xp.concatenate([one, x, x * x], axis=1)
    raise ValueError(f"mean must be one of {MEANS}")


def _unpack(log_theta, jnp, n_input):
    """[log s, log l (6), log n, (log v (6) for the Bayesian linear term)] -> s^2, l, n^2, v or None."""
    v = jnp.exp(log_theta[2 + n_input:]) if log_theta.shape[0] > 2 + n_input else None
    return jnp.exp(2 * log_theta[0]), jnp.exp(log_theta[1:1 + n_input]), jnp.exp(2 * log_theta[1 + n_input]), v


def _gls(K, x, y, jnp, mean="linear"):
    import jax.scipy.linalg as jsl

    L = jnp.linalg.cholesky(K)
    H = _design(x, jnp, mean)
    beta = jnp.linalg.solve(H.T @ jsl.cho_solve((L, True), H), H.T @ jsl.cho_solve((L, True), y))
    return L, y - H @ beta


def neg_log_marginal(log_theta, x, y, kernel="matern52", mean="linear"):
    """Concentrated negative log marginal likelihood of one output; ``log_theta`` = [log s, log l (6), log n]."""
    _, jnp = _jax()
    import jax.scipy.linalg as jsl

    s2, ell, n2, v = _unpack(log_theta, jnp, x.shape[1])
    K = covariance(x, x, ell, s2, kernel, v, xp=jnp) + (n2 + JITTER) * jnp.eye(x.shape[0])
    L, r = _gls(K, x, y, jnp, mean)
    return 0.5 * r @ jsl.cho_solve((L, True), r) + jnp.sum(jnp.log(jnp.diag(L))) + 0.5 * x.shape[0] * np.log(2 * np.pi)


def group_index(groups):
    """Padded row indices (n_groups, max_size) and mask of each group label (for :func:`loo_loss`)."""
    labels = list(dict.fromkeys(groups))
    rows = [np.flatnonzero(np.asarray(groups) == g) for g in labels]
    size = max(len(r) for r in rows)
    index = np.array([np.r_[r, np.full(size - len(r), r[0])] for r in rows])
    mask = np.array([np.r_[np.ones(len(r)), np.zeros(size - len(r))] for r in rows], bool)
    return index, mask


def loo_loss(log_theta, x, y, index, mask, kernel="matern52", mean="linear", weights=None):
    """Weighted mean squared grouped leave-one-out residual (closed form, full-data mean coefficients).

    ``weights`` (n,): per-row weight of the squared residual, e.g. the squared derivative of the snapshot's P1D
    with respect to this (transformed) coefficient, so that the objective measures the P1D error.
    """
    jax, jnp = _jax()
    import jax.scipy.linalg as jsl

    s2, ell, n2, v = _unpack(log_theta, jnp, x.shape[1])
    n = x.shape[0]
    w = jnp.ones(n) if weights is None else weights
    K = covariance(x, x, ell, s2, kernel, v, xp=jnp) + (n2 + JITTER) * jnp.eye(n)
    L, r = _gls(K, x, y, jnp, mean)
    Kinv = jsl.cho_solve((L, True), jnp.eye(n))
    alpha = Kinv @ r

    def one(idx, m):
        B = Kinv[idx][:, idx]
        mm = m[:, None] & m[None, :]
        B = jnp.where(mm, B, jnp.eye(len(idx)))
        e = jnp.linalg.solve(B, jnp.where(m, alpha[idx], 0.0))
        return jnp.sum(jnp.where(m, w[idx] * e**2, 0.0))

    return jnp.sum(jax.vmap(one)(index, mask)) / jnp.sum(jnp.where(mask, w[index], 0.0))


@dataclass
class OutputGP:
    """Frozen posterior of one output: hyperparameters, linear mean and the weights ``K^-1 (y - H beta)``."""

    amplitude2: float
    length_scale: np.ndarray
    noise2: float
    beta: np.ndarray
    weights: np.ndarray
    nlml: float
    kernel: str = "matern52"
    objective: str = "ml"
    mean: str = "linear"
    linear_var: np.ndarray | None = None


@dataclass
class ArinyoGPJax:
    """Per-output GP emulator in transformed ForestFlow space (``predict``) and physical units (``evaluate``)."""

    x_train: np.ndarray
    outputs: list
    input_labels: tuple
    output_labels: tuple
    transform: object = None
    metadata: dict = field(default_factory=dict)

    def predict(self, x, xp=np):
        """Posterior mean (n, n_out) at standardized transformed inputs ``x`` (n, 6)."""
        X = xp.asarray(self.x_train)
        cols = []
        for g in self.outputs:
            lv = None if g.linear_var is None else xp.asarray(g.linear_var)
            k = covariance(xp.asarray(x), X, xp.asarray(g.length_scale), g.amplitude2, g.kernel, lv, xp=xp)
            cols.append(_design(xp.asarray(x), xp, g.mean) @ xp.asarray(g.beta) + k @ xp.asarray(g.weights))
        return xp.stack(cols, axis=-1)

    def evaluate(self, emu_params):
        """Physical Arinyo coefficients from a mapping of physical input arrays (ForestFlow transform)."""
        columns = {name: np.atleast_1d(np.asarray(emu_params[name], float)) for name in self.input_labels}
        tx = self.transform.transf_stand(columns, type_stand="input", direct=True)
        x = np.column_stack([tx[name] for name in self.input_labels])
        y = self.predict(x)
        out = self.transform.transf_stand({n: y[:, i] for i, n in enumerate(self.output_labels)},
                                          type_stand="output", direct=False)
        return {n: np.asarray(out[n]) for n in self.output_labels}


def posterior(x, y, amplitude2, length_scale, noise2, mean="linear", kernel="matern52", linear_var=None):
    """Mean coefficients (GLS, flat prior) and posterior weights for fixed hyperparameters (NumPy, Cholesky).

    ``mean``: ``"constant"``, ``"linear"`` or ``"quadratic"`` (see :func:`_design`); prediction is ``H(x*) beta + k(x*, X) weights``.
    """
    from scipy.linalg import cho_factor, cho_solve

    K = covariance(x, x, length_scale, amplitude2, kernel, linear_var) + (noise2 + JITTER) * np.eye(len(x))
    c = cho_factor(K, lower=True)
    H = _design(x, np, mean)
    beta = np.linalg.solve(H.T @ cho_solve(c, H), H.T @ cho_solve(c, y))
    return beta, cho_solve(c, y - H @ beta)


def fit_output(x, y, n_restarts=2, seed=0, maxiter=300, noise_floor=1e-5, kernel="matern52", objective="ml",
               groups=None, mean="linear", weights=None, log=None):
    """Optimize the hyperparameters of one output (L-BFGS-B, exact JAX gradient).

    ``objective``: ``"ml"`` (marginal likelihood) or ``"loo"`` (grouped leave-one-out error; needs ``groups``, one
    label per row, e.g. the simulation). ``noise_floor``: lower bound of the nugget standard deviation
    (standardized target units).
    """
    jax, jnp = _jax()
    from scipy.optimize import minimize

    xj, yj = jnp.asarray(x), jnp.asarray(y)
    if objective == "ml":
        f = jax.jit(jax.value_and_grad(lambda t: neg_log_marginal(t, xj, yj, kernel, mean)))
    elif objective == "loo":
        index, mask = group_index(groups)
        ij, mj = jnp.asarray(index), jnp.asarray(mask)
        wj = None if weights is None else jnp.asarray(weights)
        f = jax.jit(jax.value_and_grad(lambda t: loo_loss(t, xj, yj, ij, mj, kernel, mean, wj)))
    else:
        raise ValueError("objective must be 'ml' or 'loo'")
    n_input = x.shape[1]
    rng = np.random.default_rng(seed)
    best = None
    starts = [np.r_[0.0, np.full(n_input, np.log(3.0)), np.log(max(1e-2, 2 * noise_floor))]]
    starts += [np.r_[rng.normal(0, 0.5), rng.normal(np.log(3.0), 0.7, n_input),
                     rng.uniform(np.log(max(1e-4, noise_floor)), np.log(max(1e-1, 2 * noise_floor)))]
               for _ in range(n_restarts)]
    blin = mean == "blinear"
    if blin:
        starts = [np.r_[s, np.full(n_input, np.log(0.1))] for s in starts]
    for s in starts:
        def fun(t):
            v, g = f(jnp.asarray(t))
            return float(v), np.asarray(g, float)

        bounds = [(-5, 5)] + [(np.log(0.05), np.log(1e3))] * n_input + [(np.log(noise_floor), np.log(1.0))]
        if blin:
            bounds += [(np.log(1e-6), np.log(1e2))] * n_input
        res = minimize(fun, s, jac=True, method="L-BFGS-B", bounds=bounds, options={"maxiter": maxiter})
        if log is not None:
            log(f"    start -> {objective} {res.fun:.5g} ({res.nit} it, {res.message})")
        if best is None or res.fun < best.fun:
            best = res
    t = best.x
    amplitude2, ell, noise2 = float(np.exp(2 * t[0])), np.exp(t[1:1 + n_input]), float(np.exp(2 * t[1 + n_input]))
    lv = np.exp(t[2 + n_input:]) if blin else None
    beta, w = posterior(x, y, amplitude2, ell, noise2, mean=mean, kernel=kernel, linear_var=lv)
    return OutputGP(amplitude2, ell, noise2, beta, w, float(best.fun), kernel, objective, mean, lv)


def train(x, y, input_labels, output_labels, transform=None, metadata=None, n_restarts=2, kernel="matern52",
          objective="ml", groups=None, noise_floor=1e-5, log=None):
    """Train one GP per column of ``y`` (n, n_out) on standardized transformed inputs ``x`` (n, 6)."""
    outputs = []
    for a, name in enumerate(output_labels):
        if log is not None:
            log(f"output {name}")
        outputs.append(fit_output(x, y[:, a], n_restarts=n_restarts, seed=a, kernel=kernel, objective=objective,
                                  groups=groups, noise_floor=noise_floor, log=log))
        g = outputs[-1]
        if log is not None:
            log(f"  {name}: amplitude {np.sqrt(g.amplitude2):.3g}, noise {np.sqrt(g.noise2):.2e}, "
                f"length scales {np.round(g.length_scale, 2)}, linear mean {np.round(g.beta, 3)}")
    return ArinyoGPJax(np.asarray(x), outputs, tuple(input_labels), tuple(output_labels), transform, metadata or {})
