"""Error budget of a ForestFlow P1D emulator: one relative covariance per source of error.

Everything is a fractional error of the P1D on the grid (z, k_iMpc), flattened z first. The covariance is a
plain sum of terms; the baseline is

    C = emulator + arinyo_scatter + arinyo_bias

and cosmic_variance can be added to check its effect.

term              what it is                                          measured from
----------------  --------------------------------------------------  ------------------------------------------------
emulator          interpolation error of the GP                       leave-one-out emulator / Arinyo fit, 30 boxes
arinyo_scatter    misfit of the Arinyo form, changing from box to box  Arinyo fit / simulation, about its mean, smoothed
arinyo_bias       misfit of the Arinyo form common to all boxes        the part of that mean two independent seeds share
cosmic_variance   finite volume of the training boxes                  emulator / Arinyo fit in mpg_seed

Why cosmic variance is a term of its own: the 30 boxes and mpg_central share their random phases, so they are all
off in the same way, the emulator learns it, and leave-one-out cannot see it. Only mpg_seed has other phases.

The bias is never subtracted from the prediction: its size enters in quadrature, coherent over a length in z and k. The
mean of the leave-one-out error is not a term: :func:`emulator_bias_significance` measures it to be consistent with zero.
"""
import numpy as np

TERMS = ("emulator", "arinyo_scatter", "arinyo_bias", "cosmic_variance")
BASELINE_TERMS = ("emulator", "arinyo_scatter", "arinyo_bias")  # user, 2026-12-22
MISFIT_DEGREE = 5  # polynomial in k of the Arinyo misfit of a box
ENVELOPE_DEGREES = (2, 3)  # polynomial in (z, k) of the logarithm of its variance
# coherence of the common misfit in (z, k [1/Mpc]). k: its measured autocorrelation; z: the measured one (0.5 at 0.25-0.75)
# is lowered by the noise of each snapshot, so longer
BIAS_LENGTHS = (1.0, 0.6)
SMOOTHING_K = 0.5  # 1/Mpc: the misfit of a smooth model is smooth, the noise of the band powers is not
SHRINK_K = 1.0  # 1/Mpc: window over which signal and noise of the bias are compared


def _flat(error):
    return np.asarray(error, float).reshape(len(error), -1)


def _smooth(values, k, width):
    """Gaussian smoothing in k (last axis)."""
    w = np.exp(-0.5 * ((k[:, None] - k[None, :]) / width) ** 2)
    return values @ (w / w.sum(1, keepdims=True)).T


def emulator_term(emu_over_fit):
    """Covariance of the leave-one-out error; ``(n_box, n_z, n_k)`` of emulator / fit - 1."""
    return np.cov(_flat(emu_over_fit).T)


def emulator_bias_significance(emu_over_fit):
    """Rms over (z, k) of the mean leave-one-out error in units of its uncertainty (1: no bias)."""
    e = _flat(emu_over_fit)
    return float(np.sqrt(np.mean((e.mean(0) / (e.std(0, ddof=1) / np.sqrt(len(e)))) ** 2)))


def _legendre(x, degree):
    return np.polynomial.legendre.legvander(2 * (x - x[0]) / (x[-1] - x[0]) - 1, degree)


def smooth_misfit(fit_over_sim, k):
    """fit / simulation - 1 of each box and redshift about the mean over boxes, as a polynomial in k.

    What the polynomial leaves out is uncorrelated between k bins and shared by neighbouring redshifts (forest_mpg7a:
    -0.1 and 0.7): the band-power noise of the box modes, not an error of a smooth model.
    """
    residual = np.asarray(fit_over_sim, float)
    residual = residual - residual.mean(0)
    basis = _legendre(k, MISFIT_DEGREE)
    return residual @ (basis @ np.linalg.pinv(basis)).T


def variance_envelope(variance, zz, k, iterations=50):
    """Smooth positive variance: exp(polynomial in z and k), by a gamma-likelihood fit with a log link.

    The mean of variance / envelope is 1 (a fit to the logarithm would be too low); where the variance dips to zero the
    envelope stays above it, so the error there is conservative.
    """
    basis = np.einsum("za,kb->zkab", _legendre(zz, ENVELOPE_DEGREES[0]), _legendre(k, ENVELOPE_DEGREES[1]))
    basis = basis.reshape(variance.size, -1)
    inverse, v = np.linalg.pinv(basis), variance.ravel()
    log_fit = np.full(v.size, np.log(v.mean()))
    for _ in range(iterations):  # iteratively reweighted least squares: constant weights for gamma + log
        log_fit = basis @ (inverse @ (log_fit + np.clip(v * np.exp(-log_fit) - 1, -1, 1)))
    return np.exp(log_fit).reshape(variance.shape)


def arinyo_scatter_term(fit_over_sim, zz, k):
    """Covariance over boxes of :func:`smooth_misfit`, with its variance replaced by :func:`variance_envelope`.

    The correlations are the measured ones. The variance has to be smoothed on top of the misfit because the misfit of
    all the boxes changes sign at about the same k, where its scatter vanishes: an accident of the fits, not a k where
    the form is exact.
    """
    cov = np.cov(_flat(smooth_misfit(fit_over_sim, k)).T)
    variance = np.diag(cov)
    scale = np.sqrt(variance_envelope(variance.reshape(len(zz), len(k)), zz, k).ravel() / variance)
    return cov * np.outer(scale, scale)


def arinyo_bias(fit_over_sim, fit_over_sim_seed, k):
    """Misfit ``b(z, k)`` common to all boxes, kept only where it exceeds the noise.

    The mean over the boxes (one set of phases) and mpg_seed (another) share the misfit but not the phase noise:
    their half sum is misfit + noise, their half difference is noise alone. The half sum, smoothed in k, is multiplied
    by ``1 - noise^2 / (half sum)^2`` (not below 0), both averaged over z and a window in k.
    """
    mean = np.asarray(fit_over_sim, float).mean(0)
    both = _smooth(0.5 * (mean + fit_over_sim_seed), k, SMOOTHING_K)
    noise = _smooth(0.5 * (mean - fit_over_sim_seed), k, SMOOTHING_K)
    power = [_smooth(np.mean(v ** 2, axis=0), k, SHRINK_K) for v in (both, noise)]
    return both * np.clip(1 - power[1] / power[0], 0, None)


def arinyo_bias_term(fit_over_sim, fit_over_sim_seed, zz, k):
    """Covariance of a smooth misfit with the size of :func:`arinyo_bias`: ``e e' exp(-dk^2 / 2 Lk^2 - dz^2 / 2 Lz^2)``.

    ``e(z, k)`` is the :func:`variance_envelope` of ``b^2``. ``b b^T`` itself would vanish wherever ``b`` changes sign,
    which is an accident of the fits, and would trust the measured shape of ``b``, known from two sets of phases only.
    """
    e = np.sqrt(variance_envelope(arinyo_bias(fit_over_sim, fit_over_sim_seed, k) ** 2, zz, k))
    corr_z = np.exp(-0.5 * ((zz[:, None] - zz[None, :]) / BIAS_LENGTHS[0]) ** 2)
    corr_k = np.exp(-0.5 * ((k[:, None] - k[None, :]) / BIAS_LENGTHS[1]) ** 2)
    return np.kron(corr_z, corr_k) * np.outer(e, e)


def cosmic_variance_term(emu_over_fit_seed):
    """``d d^T / 2`` with ``d`` = emulator / fit - 1 in mpg_seed.

    ``d`` is the noise of the training phases minus the noise of the other phases: twice the variance of one set.
    One pair of seeds gives one direction (rank one): where ``d`` crosses zero the term is too small.
    """
    d = np.asarray(emu_over_fit_seed, float).ravel()
    return np.outer(d, d) / 2


def build_error_terms(zz, k_iMpc, emu_over_fit, fit_over_sim, emu_over_fit_seed, fit_over_sim_seed):
    """All the terms, ``{name: (n_z n_k, n_z n_k)}`` plus their grid ``zz_zk``, ``k_iMpc_zk``."""
    zz, k = np.asarray(zz, float), np.asarray(k_iMpc, float)
    return {
        "zz": zz, "k_iMpc": k,
        "zz_zk": np.repeat(zz, len(k)), "k_iMpc_zk": np.tile(k, len(zz)),
        "emulator": emulator_term(emu_over_fit),
        "arinyo_scatter": arinyo_scatter_term(fit_over_sim, zz, k),
        "arinyo_bias": arinyo_bias_term(fit_over_sim, fit_over_sim_seed, zz, k),
        "cosmic_variance": cosmic_variance_term(emu_over_fit_seed),
    }


def sum_terms(terms, names=TERMS):
    """Sum of the chosen terms."""
    unknown = set(names) - set(TERMS)
    if unknown or not len(names) or len(set(names)) != len(names):
        raise ValueError(f"error terms must be distinct names of {TERMS}, not {list(names)}")
    return sum(np.asarray(terms[name], float) for name in names)
