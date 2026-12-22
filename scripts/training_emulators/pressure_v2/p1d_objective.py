"""Nonlinear Arinyo loss and its adjoint in transformed target coordinates."""
import jax
import jax.numpy as jnp
import numpy as np

from nested_pressure import OUT, arinyo_nonlinear_correction, arinyo_p3d_terms
from nested_pressure import P1DIntegratorKMu


def nonlinear_objective(data, rows, transformed, scale, balanced=True, batch_size=48):
    """Build the exact loss of predictions formed as truth minus GP residual."""
    k = data["k"]
    masks = [(k >= 0.1) & (k < 1), (k >= 1) & (k < 3),
             (k >= 3) & (k <= 5.5)] if balanced else [(k >= 1) & (k < 5.5)]
    weights = sum(mask / (len(masks) * mask.sum()) for mask in masks)
    selected = weights > 0
    kk, mu, quadrature = (data[key][selected] for key in ("kk", "mu", "weights"))
    linear = data["lin"][rows][:, selected]
    growth = data["growth"][rows]
    ref = np.log(data["reference"][rows][:, selected])
    weights = weights[selected] * 100**2 / len(rows)

    def spectrum(target, p, f):
        v = dict(zip(OUT, target))
        nonlinear = arinyo_nonlinear_correction(
            p, kk, mu, *(v[key] if key != "kvav" else jnp.exp(v[key])
                         for key in ("q1", "q2", "kvav", "av", "bv", "kp")), xp=jnp
        )
        p3d, *_ = arinyo_p3d_terms(
            p, f, mu, -jnp.exp(v["bias"]), v["bias_eta"], nonlinear)
        return P1DIntegratorKMu.integrate(p3d, kk, quadrature, xp=jnp)

    @jax.jit
    @jax.value_and_grad
    def batch_loss(residual, truth, p, f, log_ref):
        prediction = jax.vmap(spectrum)(truth - residual * scale, p, f)
        return jnp.sum(weights * (jnp.log(prediction) - log_ref)**2)

    def evaluate(residual):
        total = 0.0
        gradient = np.empty_like(residual)
        for start in range(0, len(rows), batch_size):
            sl = slice(start, start + batch_size)
            value, grad = batch_loss(residual[sl], transformed[sl], linear[sl],
                                     growth[sl], ref[sl])
            total += float(value)
            gradient[sl] = grad
        return total, gradient

    return evaluate
