"""forest_mpg7: filtering-scale quadrature and the seven-input GP bundle."""

import numpy as np
import pytest

from forestflow.emulator import filtering as F


def test_constant_history_matches_closed_form():
    # constant sigT: k_F^-2 = factor sigT^2 (3/a) [u^2/2 - u^2.5/(2.5 sqrt a)] from a_r to a
    z = np.array([2.0, 2.7, 3.6, 4.2, 4.5])
    sig, om, H0 = 11.0, 0.31, 67.0
    a, ar = 1 / (1 + z), 1 / (1 + F.Z_REION)
    prim = lambda u: u**2 / 2 - u**2.5 / (2.5 * np.sqrt(a))
    expected = (F.cosmology_factor(om, H0) * sig**2 * 3 / a * (prim(a) - prim(ar))) ** -0.5
    got = F.filtering_wavenumber_from_history(z, lambda zz: np.full_like(zz, sig), om, H0)
    np.testing.assert_allclose(got, expected, rtol=1e-11)


def test_smooth_history_converged_with_default_nodes():
    sig = lambda zz: 13.0 - 2.0 * np.log(1 + np.minimum(zz, F.Z_HOLD)) + 0.8 * np.log(1 + np.minimum(zz, F.Z_HOLD)) ** 3
    z = np.linspace(2.2, 4.2, 6)
    ref = F.filtering_wavenumber_from_history(z, sig, 0.3, 68.0, n_nodes=64)
    np.testing.assert_allclose(F.filtering_wavenumber_from_history(z, sig, 0.3, 68.0), ref, rtol=1e-9)


def test_hold_above_z_hold_and_jax_agree():
    q = F.filtering_quadrature([2.5, 4.5])
    assert np.all(q.z_nodes <= F.Z_HOLD + 1e-12) and np.allclose(q.weights[1], 0.0)
    with pytest.raises(ValueError):
        F.filtering_quadrature([4.6])
    jax = pytest.importorskip("jax")
    jax.config.update("jax_enable_x64", True)
    import jax.numpy as jnp
    s2 = np.full(q.z_nodes.shape, 120.0)
    np.testing.assert_allclose(np.asarray(F.filtering_wavenumber(jnp.asarray(s2), 120.0, q, 1e-5, xp=jnp)),
                               F.filtering_wavenumber(s2, 120.0, q, 1e-5), rtol=1e-12)


def _bundle():
    from forestflow.emulator.loading import gp_emulator_path, load_emulator
    import os
    if not os.path.exists(gp_emulator_path("forest_mpg7")):
        pytest.skip("forest_mpg7 bundle not in data/gp_emulators")
    return load_emulator("forest_mpg7")


def test_bundle_numpy_jax_and_mapping_agree():
    emu = _bundle()
    x = {"Delta2_p": 0.35, "n_p": -2.30, "mF": 0.66, "sigT_Mpc": 0.128, "gamma": 1.51, "kF_Mpc": 10.6, "kF_filt_Mpc": 15.0}
    phys = np.array([[x[n] for n in emu.input_labels]])
    out = emu.evaluate(x)
    np.testing.assert_allclose([out[n] for n in emu.output_labels], np.asarray(emu.predict_physical(phys))[0], rtol=1e-13)
    assert out["bias"] < 0 and out["kvav"] > 0
    jax = pytest.importorskip("jax")
    jax.config.update("jax_enable_x64", True)
    import jax.numpy as jnp
    np.testing.assert_allclose(np.asarray(emu.predict_physical(jnp.asarray(phys), xp=jnp)), emu.predict_physical(phys), rtol=1e-8)


def test_bundle_reference_values():
    # mpg_central inputs at z = 3 with kF_filt = 14.5 /Mpc; reference from the bundle trained in December 2026
    # (scripts/training_emulators/train_forest_mpg7.py)
    emu = _bundle()
    x = {"Delta2_p": 0.3501252719027313, "n_p": -2.300047197725595, "mF": 0.6604100706377194,
         "sigT_Mpc": 0.12817463664956008, "gamma": 1.512170923999183, "kF_Mpc": 10.6348381789184, "kF_filt_Mpc": 14.5}
    expected = [-0.22660355635694968, -0.2996778998398286, 0.29388813504022426, 0.41562215567568545,
                0.5640764271969357, 0.38246410139193115, 1.7809891162101992, 14.255999380967335]
    out = emu.evaluate(x)
    np.testing.assert_allclose([out[n] for n in emu.output_labels], expected, rtol=1e-8)


@pytest.mark.parametrize("kernel, ratio", [("rbf", False), ("matern52", True)])
def test_kernel_intercept_and_ratio_match_their_formula(tmp_path, kernel, ratio):
    from forestflow.emulator.arinyo_gp7 import ArinyoGP7Emulator, matern52
    rng = np.random.default_rng(0)
    train, weights = rng.normal(size=(20, 7)), rng.normal(size=(20, 8))
    length, intercept = np.linspace(2, 5, 7), np.linspace(-1, 1, 8)
    emu = ArinyoGP7Emulator(np.zeros(7), np.ones(7), np.zeros(8), np.ones(8), train, weights, length, 1e-7, {},
                            kernel=kernel, intercept=intercept, ratio_to=[None] * 6 + [5 if ratio else None])
    emu.save(tmp_path / "bundle.npz")
    phys = np.abs(rng.normal(size=(4, 7))) + 0.5
    x = phys.copy()
    x[:, 6] = x[:, 6] / x[:, 5] if ratio else x[:, 6]
    x[:, [0, 6]] = np.log(x[:, [0, 6]])
    d2 = (((x[:, None] - train[None]) / length) ** 2).sum(-1)
    expected = intercept + (np.exp(-0.5 * d2) if kernel == "rbf" else matern52(x, train, length)) @ weights
    expected[:, 0], expected[:, 4] = -np.exp(expected[:, 0]), np.exp(expected[:, 4])
    np.testing.assert_allclose(ArinyoGP7Emulator.load(tmp_path / "bundle.npz").predict_physical(phys), expected, rtol=1e-12)


def test_forest_mpg_u0_is_an_npz_bundle():
    """The production emulator is a registered .npz bundle; if present, trained on the 30 boxes + mpg_central."""
    from pathlib import Path

    from forestflow.emulator.loading import GP_EMULATOR_LABELS, gp_emulator_path, load_emulator

    path = Path(gp_emulator_path("forest_mpg_u0"))
    assert "forest_mpg_u0" in GP_EMULATOR_LABELS and path.name == "forest_mpg_u0.npz"
    if path.is_file():
        emulator = load_emulator("forest_mpg_u0")
        assert len(emulator.metadata["groups"]) == 31 and "mpg_central" in emulator.metadata["groups"]
        assert emulator.input_labels[-1] == "u0_eV_per_mp" and len(emulator.X_train) == 31 * 55


def test_forest_mpg_kF_is_the_control_without_u0():
    """Registered .npz bundle with the six forest_mpg_gp inputs and the training boxes of forest_mpg_u0."""
    from pathlib import Path

    from forestflow.emulator.loading import GP_EMULATOR_LABELS, gp_emulator_path, load_emulator

    path = Path(gp_emulator_path("forest_mpg_kF"))
    assert "forest_mpg_kF" in GP_EMULATOR_LABELS and path.name == "forest_mpg_kF.npz"
    if path.is_file():
        emulator = load_emulator("forest_mpg_kF")
        assert len(emulator.metadata["groups"]) == 31 and "mpg_central" in emulator.metadata["groups"]
        assert tuple(emulator.input_labels) == ("Delta2_p", "n_p", "mF", "sigT_Mpc", "gamma", "kF_Mpc")
        assert len(emulator.X_train) == 31 * 55
