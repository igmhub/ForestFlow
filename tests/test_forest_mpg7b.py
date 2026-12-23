"""forest_mpg7b: transforms, blend, NumPy/JAX agreement and the evaluate_numerical dispatch."""

import numpy as np
import pytest

from forestflow.emulator import arinyo_gp7b as B


def test_output_transforms_roundtrip():
    p = np.array([[-0.3, -0.25, 0.5, -0.1, 0.7, 0.4, 1.7, 15.0]])
    np.testing.assert_allclose(B.physical_outputs(B.transform_outputs(p)), p, rtol=1e-14)


def test_blend_limits_and_soft_min():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(50, 7))
    inside, far = X[:3] + 1e-3, X[:3] + 50.0
    w_in = B.blend_weight(inside, X, d0=1.0, width=0.1, h=0.01)
    w_far = B.blend_weight(far, X, d0=1.0, width=0.1, h=0.01)
    assert np.all(w_in > 0.9999) and np.all(w_far < 1e-10)
    d = np.sqrt(((far[:, None] - X[None]) ** 2).sum(-1)).min(1)
    assert np.all(np.abs(B.soft_min_distance(far, X, 0.01) - d) < 0.05)


def _toy(blend_d0=1.0):
    rng = np.random.default_rng(1)
    x = rng.normal(size=(40, 7))
    y = x @ rng.normal(size=(7, 8)) * 0.3 + 0.05 * np.sin(x[:, :1] * 3)
    hyper = {"length_scale": np.full(7, 2.0), "amplitude2": 0.1, "sim2": 1e-6, "noise2": 1e-6, "sigma_beta2": 25.0}
    sims = np.repeat(np.arange(10), 4).astype(str)
    return B.ArinyoGP7bEmulator.fit(x, y, sims, np.zeros(7), np.ones(7), np.zeros(8), np.ones(8), hyper,
                                    {"d0": blend_d0, "width": 0.1, "soft_h": 0.01}), x


def test_far_outside_follows_linear_mean():
    emu, x = _toy()
    st = emu.numerical_state()
    far = x[:2] + 30.0
    lin, res, w = st.parts(far)
    assert np.all(w < 1e-10)
    # the derivative far outside is the constant linear slope
    eps = 1e-4
    step = np.zeros(7); step[1] = eps
    a, _, _ = st.parts(far + step)
    b, _, _ = st.parts(far - step)
    np.testing.assert_allclose((a - b) / (2 * eps), np.broadcast_to(st.beta[2], (2, 8)), rtol=1e-6, atol=1e-9)


def test_numpy_jax_and_dispatch_agree():
    from forestflow.emulator.arinyo_gp_numerics import evaluate_numerical
    emu, x = _toy()
    phys = np.array([[0.35, -2.3, 0.66, 0.128, 1.51, 10.6, 15.0]])
    st = emu.numerical_state()
    np.testing.assert_allclose(evaluate_numerical(phys, st), st.evaluate(phys), rtol=1e-14)
    jax = pytest.importorskip("jax")
    jax.config.update("jax_enable_x64", True)
    import jax.numpy as jnp
    np.testing.assert_allclose(np.asarray(emu.predict_physical(jnp.asarray(phys), xp=jnp)), emu.predict_physical(phys),
                               rtol=1e-10)
    g = jax.grad(lambda p: emu.numerical_state(xp=jnp).evaluate(p, xp=jnp).sum())(jnp.asarray(phys))
    assert np.all(np.isfinite(np.asarray(g)))
