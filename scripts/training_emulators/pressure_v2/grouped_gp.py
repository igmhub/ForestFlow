"""Dense grouped GP deletion and covariance derivatives for the kernel study."""
import numpy as np
from scipy.linalg import cho_factor, get_lapack_funcs
from scipy.spatial.distance import cdist


def correlation(squared_distance, family):
    """Return correlation and its derivative with respect to squared distance."""
    if family == "rbf":
        value = np.exp(-squared_distance / 2)
        return value, -value / 2
    if family == "matern32":
        radius = np.sqrt(3 * squared_distance)
        exp = np.exp(-radius)
        return (1 + radius) * exp, -1.5 * exp
    if family == "matern52":
        radius = np.sqrt(5 * squared_distance)
        exp = np.exp(-radius)
        return (1 + radius + radius**2 / 3) * exp, -(5 / 6) * (1 + radius) * exp
    raise ValueError(family)


def kernel(x, other, log_lengths, family, weight=None):
    """Product mixture uses the last coordinate as the added pressure input."""
    left, right = x / np.exp(log_lengths), other / np.exp(log_lengths)
    if weight is None:
        return correlation(cdist(left, right, "sqeuclidean"), family)[0]
    base = correlation(cdist(left[:, :-1], right[:, :-1], "sqeuclidean"), family)[0]
    extra = correlation(cdist(left[:, -1:], right[:, -1:], "sqeuclidean"), family)[0]
    return base * (1 + weight * (extra - 1))


def precision_matrix(covariance):
    """Invert an SPD matrix from its Cholesky factor using LAPACK."""
    factor, lower = cho_factor(covariance, lower=True)
    inverse, info = get_lapack_funcs("potri", (factor,))(factor, lower=lower)
    if info != 0:
        raise np.linalg.LinAlgError(f"LAPACK potri returned {info}")
    return np.tril(inverse) + np.tril(inverse, -1).T


def grouped_loss(point, x, y, blocks, loss_from_residual, *, family="matern52",
                 fit_mean=True, tune_nugget=True, mixture=False):
    """Return the L1O loss and gradient for blocks of equal size.

    The blocks must partition the rows. The supplied loss returns a scalar and
    its derivative with respect to the residual (truth minus prediction).
    """
    dim = x.shape[1]
    lengths = point[:dim]
    nugget = np.exp(point[dim]) if tune_nugget else 1e-7
    weight = point[-1] if mixture else None
    scaled = x / np.exp(lengths)
    if mixture:
        base, dbase = correlation(cdist(scaled[:, :-1], scaled[:, :-1],
                                        "sqeuclidean"), family)
        extra, dextra = correlation(cdist(scaled[:, -1:], scaled[:, -1:],
                                          "sqeuclidean"), family)
        blend = 1 + weight * (extra - 1)
        covariance = base * blend
    else:
        covariance, derivative = correlation(cdist(scaled, scaled, "sqeuclidean"),
                                             family)
    n = len(x)
    covariance.flat[::n + 1] += nugget + 1e-8
    precision = precision_matrix(covariance)
    if fit_mean:
        q1 = precision.sum(axis=1)
        precision -= np.outer(q1, q1) / q1.sum()

    alpha = precision @ y
    diagonal_blocks = precision[blocks[:, :, None], blocks[:, None, :]]
    residual = np.empty_like(y)
    residual[blocks] = np.linalg.solve(diagonal_blocks, alpha[blocks])
    loss, grad_residual = loss_from_residual(residual)
    adjoint = np.linalg.solve(diagonal_blocks, grad_residual[blocks])
    flat_adjoint = np.empty_like(y)
    flat_adjoint[blocks] = adjoint
    block_columns = precision[:, blocks].transpose(1, 0, 2)
    projected_adjoint = (block_columns @ adjoint).transpose(1, 0, 2).reshape(n, -1)
    projected_residual = (block_columns @ residual[blocks]).transpose(1, 0, 2).reshape(n, -1)
    grad_covariance = projected_adjoint @ projected_residual.T - (precision @ flat_adjoint) @ alpha.T
    grad = np.empty_like(point)
    for j in range(dim):
        if mixture:
            derivative = dbase * blend if j < dim - 1 else base * weight * dextra
        distances = cdist(scaled[:, j:j + 1], scaled[:, j:j + 1], "sqeuclidean")
        grad[j] = -2 * np.sum(grad_covariance * derivative * distances)
    if tune_nugget:
        grad[dim] = nugget * np.trace(grad_covariance)
    if mixture:
        grad[-1] = np.sum(grad_covariance * base * (extra - 1))
    return loss, grad
