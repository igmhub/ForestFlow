"""Error budget of the emulators on synthetic boxes with known errors."""
import numpy as np
import pytest

from forestflow.emulator import error_terms as T

RNG = np.random.default_rng(0)
ZZ, K = np.linspace(2, 4.5, 11), np.linspace(0.1, 6, 64)
SHAPE = (len(ZZ), len(K))


def boxes(misfit, noise=0.01):
    """fit / sim - 1 of 30 boxes sharing their phase noise, and of a box with another."""
    common, other = noise * RNG.normal(size=(2,) + SHAPE)
    return misfit + common + 1e-3 * RNG.normal(size=(30,) + SHAPE), misfit + other


def test_shared_noise_is_not_scatter_nor_bias():
    fit_sim, seed = boxes(np.zeros(SHAPE))
    # neither the noise shared by the boxes (1e-2) nor the white noise of each one (1e-3) is an error of the form
    assert np.sqrt(np.diag(T.arinyo_scatter_term(fit_sim, ZZ, K))).max() < 7e-4
    assert np.sqrt(np.mean(T.arinyo_bias(fit_sim, seed, K) ** 2)) < 1e-3  # the noise is 1e-2


def test_scatter_is_smooth_and_keeps_its_size():
    """A misfit vanishing at k = 3 in every box, plus white noise: smooth positive error of the right size."""
    misfit = 0.01 * RNG.normal(size=(30, 1, 1)) * np.tile((K - 3) / 3, (len(ZZ), 1))
    cov = T.arinyo_scatter_term(misfit + 2e-3 * RNG.normal(size=misfit.shape), ZZ, K)
    assert np.linalg.eigvalsh(cov)[0] > -1e-12
    sigma = np.sqrt(np.diag(cov)).reshape(SHAPE)
    assert np.sqrt(np.mean(sigma ** 2)) == pytest.approx(np.sqrt(misfit.var(0, ddof=1).mean()), rel=0.2)
    assert sigma.min() > 1e-3
    assert np.abs(np.diff(np.log(sigma), 2, axis=1)).max() < 0.01  # no peaks


def test_common_misfit_is_recovered():
    misfit = 0.01 * np.tile(np.cos(K), (len(ZZ), 1))
    b = T.arinyo_bias(*boxes(misfit, noise=0.002), K)
    assert np.corrcoef(b.ravel(), misfit.ravel())[0, 1] > 0.98
    assert np.sqrt(np.mean(b ** 2)) == pytest.approx(np.sqrt(np.mean(misfit ** 2)), rel=0.15)


def test_bias_term_has_no_zero_crossings():
    misfit = 0.01 * np.tile(np.cos(2 * K), (len(ZZ), 1))
    fit_sim, seed = boxes(misfit, noise=0.001)
    cov = T.arinyo_bias_term(fit_sim, seed, ZZ, K)
    assert np.linalg.eigvalsh(cov)[0] > -1e-12
    sigma = np.sqrt(np.diag(cov))
    assert sigma.min() > 0.3 * sigma.max()
    b = T.arinyo_bias(fit_sim, seed, K)
    assert np.sqrt(np.mean(sigma ** 2)) == pytest.approx(np.sqrt(np.mean(b ** 2)), rel=0.2)


def test_total_is_the_sum_and_positive():
    fit_sim, seed = boxes(np.zeros(SHAPE))
    emu = 5e-3 * RNG.normal(size=(30,) + SHAPE)
    terms = T.build_error_terms(ZZ, K, emu, fit_sim, emu[0], seed)
    total = T.sum_terms(terms)
    np.testing.assert_allclose(total, sum(terms[name] for name in T.TERMS))
    assert np.linalg.eigvalsh(total)[0] > -1e-12
    np.testing.assert_array_equal(T.sum_terms(terms, ["emulator"]), terms["emulator"])
    for names in (["emulator", "emulator"], ["typo"], []):
        with pytest.raises(ValueError):
            T.sum_terms(terms, names)
