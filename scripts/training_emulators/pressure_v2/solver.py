"""Local optimizers and acceptance rule for one candidate (see README, "Optimizer").

An attempt records its ``root``: the designed start it descends from. Polishing, trust-region retries and restarts
inherit the root of the point they continue, so they never count as independent evidence for a minimum.
"""
import time

import numpy as np
from scipy.optimize import Bounds, minimize

GRADIENT = 1e-4  # projected gradient of log MSE, infinity norm
AGREEMENT = 1.001  # independent starts within 0.1% of the best loss
WALL = 25.0  # log MSE returned to the line search where the objective is undefined


def projected(point, gradient, low, high):
    return float(np.max(np.abs(point - np.clip(point - gradient, low, high))))


def noise_level(problem, point, draws=5):
    """Roundoff of log MSE: scatter under relative changes of 1e-10 in the hyperparameters."""
    rng = np.random.default_rng(7)
    values = [problem.evaluate(np.clip(point + 1e-10 * rng.normal(size=len(point)), problem.low, problem.high))[0]
              for _ in range(draws)]
    return float(np.std(values))


def record(problem, start, point, method, success, message, nfev, tick, **extra):
    value, gradient = problem.evaluate(point)
    finite = bool(np.isfinite(value))
    return dict(start=np.asarray(start).tolist(), point=np.asarray(point).tolist(), method=method,
                loss=float(np.exp(value)) if finite else None, success=bool(success and finite), message=str(message),
                nfev=int(nfev), projected=projected(point, gradient, problem.low, problem.high) if finite else None,
                seconds=time.monotonic() - tick, **extra)


def descend(problem, start, maxiter=500, restarts=3):
    """L-BFGS-B with fresh restarts while the projected gradient stays above the threshold."""
    tick = time.monotonic()
    start = np.clip(np.asarray(start, dtype=float), problem.low, problem.high)
    if not np.isfinite(problem.evaluate(start)[0]):
        return record(problem, start, start, "L-BFGS-B", False, "undefined objective at the start", 1, tick)

    def objective(point):
        value, gradient = problem.evaluate(point)
        return (value, gradient) if np.isfinite(value) else (WALL, gradient)

    point, nfev, last = start, 0, np.inf
    for _ in range(restarts + 1):
        fit = minimize(objective, point, jac=True, method="L-BFGS-B", bounds=Bounds(problem.low, problem.high),
                       options=dict(maxiter=maxiter, maxls=60, ftol=1e-12, gtol=1e-6))
        nfev += fit.nfev
        point = fit.x
        value, gradient = problem.evaluate(point)
        if projected(point, gradient, problem.low, problem.high) <= GRADIENT or value > last - 1e-6:
            break
        last = value
    return record(problem, start, point, "L-BFGS-B", fit.success, fit.message, nfev, tick)


def hessian(problem, point, free, step=3e-3):
    """Central differences of the analytic gradient over the free coordinates.

    Near a bound the step shrinks with the distance to it: mixture weights of order 1e-3 set their own scale.
    """
    columns, steps = [], []
    for j in np.flatnonzero(free):
        up, down = point.copy(), point.copy()
        room = max(min(point[j] - problem.low[j], problem.high[j] - point[j]), 1e-7)
        h = min(step, 0.1 * room)
        up[j], down[j] = min(point[j] + h, problem.high[j]), max(point[j] - h, problem.low[j])
        columns.append((problem.evaluate(up)[1] - problem.evaluate(down)[1])[free] / (up[j] - down[j]))
        steps.append(h)
    matrix, steps = np.array(columns), np.array(steps)
    # Average the two estimates of a cross term only for equal steps; otherwise keep the one with the smaller step.
    smaller = steps[:, None] < steps[None, :]
    return np.where(smaller, matrix, np.where(smaller.T, matrix.T, (matrix + matrix.T) / 2))


def newton(problem, start, maxiter=15):
    """Projected Newton iterations. Ends flat directions that L-BFGS-B leaves when roundoff stops its line search."""
    tick = time.monotonic()
    point = np.clip(np.asarray(start, dtype=float), problem.low, problem.high)
    # Snap coordinates that stopped within roundoff of a bound, so that they can be held there.
    point = np.where(point - problem.low < 1e-7, problem.low, np.where(problem.high - point < 1e-7, problem.high, point))
    value, gradient = problem.evaluate(point)
    if not np.isfinite(value):
        return record(problem, start, point, "newton", False, "undefined objective at the start", 1, tick)
    slack = max(1e-8, 10 * noise_level(problem, point))  # roundoff of the loss; the acceptance rule is in probe()
    norm = projected(point, gradient, problem.low, problem.high)
    message, nfev = "iteration limit", 6
    for _ in range(maxiter):
        if norm <= 1e-6:
            message = "projected gradient below 1e-6"
            break
        fixed = ((point <= problem.low + 1e-12) & (gradient > 0)) | ((point >= problem.high - 1e-12) & (gradient < 0))
        free = ~fixed
        values, vectors = np.linalg.eigh(hessian(problem, point, free))
        nfev += 2 * int(free.sum())
        step = np.zeros_like(point)
        step[free] = -vectors @ (vectors.T @ gradient[free] / np.maximum(np.abs(values), 1e-4))
        step *= min(1.0, 1.0 / max(np.max(np.abs(step)), 1e-300))
        for shrink in 0.5 ** np.arange(12):
            trial = np.clip(point + shrink * step, problem.low, problem.high)
            new, slope = problem.evaluate(trial)
            nfev += 1
            size = projected(trial, slope, problem.low, problem.high)
            # ``size`` saturates at the distance to a bound, so progress is judged on the free gradient itself.
            if new < value - slack or (new <= value + slack and (
                    size < 0.9 * norm or np.max(np.abs(slope[free])) < 0.5 * np.max(np.abs(gradient[free])))):
                point, value, gradient, norm = trial, new, slope, size
                break
        else:
            message = "no further decrease of the objective or its gradient"
            break
    return record(problem, start, point, "newton", norm <= GRADIENT, message, nfev, tick)


def trust_region(problem, start, maxiter=500):
    tick = time.monotonic()

    def objective(point):
        value, gradient = problem.evaluate(point)
        return (value, gradient) if np.isfinite(value) else (WALL, gradient)

    fit = minimize(objective, start, jac=True, method="trust-constr", bounds=Bounds(problem.low, problem.high),
                   options=dict(maxiter=maxiter, gtol=1e-6))
    return record(problem, start, np.clip(fit.x, problem.low, problem.high), "trust-constr", fit.success, fit.message,
                  fit.nfev, tick)


def evolve(problem, start, seed, evaluations=1500):
    """Bounded CMA-ES from an unused Sobol point (its own root), then L-BFGS-B."""
    import cma

    tick = time.monotonic()
    width = problem.high - problem.low
    initial = np.clip((np.asarray(start) - problem.low) / width, 1e-3, 1 - 1e-3)
    strategy = cma.CMAEvolutionStrategy(initial, 0.15, dict(bounds=[0, 1], seed=seed, maxfevals=evaluations,
                                                            verbose=-9))
    strategy.optimize(lambda u: min(problem.evaluate(problem.low + np.array(u) * width)[0], WALL))
    out = descend(problem, problem.low + strategy.result.xbest * width)
    return dict(out, start=np.asarray(start).tolist(), method=f"CMA-ES({seed})+L-BFGS-B",
                nfev=out["nfev"] + int(strategy.countevals), seconds=time.monotonic() - tick)


def probe(problem, point):
    """Look for a lower value around an optimum: coordinates (0.001, 0.01) and Hessian eigenvectors (0.03)."""
    point = np.asarray(point, dtype=float)
    base, gradient = problem.evaluate(point)
    noise = noise_level(problem, point)
    fixed = ((point <= problem.low + 1e-12) & (gradient > 0)) | ((point >= problem.high - 1e-12) & (gradient < 0))
    values, vectors = np.linalg.eigh(hessian(problem, point, ~fixed))
    directions = [step * e for step in (0.001, 0.01) for e in np.eye(len(point))]
    for column in vectors.T:
        full = np.zeros_like(point)
        full[~fixed] = 0.03 * column
        directions.append(full)
    best, where = base, None
    for direction in directions:
        for sign in (-1, 1):
            trial = np.clip(point + sign * direction, problem.low, problem.high)
            if np.any(trial != point):
                value = problem.evaluate(trial)[0]
                if value < best:
                    best, where = value, trial
    tolerance = max(1e-8, 5 * noise)
    return dict(base=float(base), best_probe=float(best), noise=noise, tolerance=tolerance,
                improved=bool(best < base - tolerance), better_point=None if where is None else where.tolist(),
                projected=projected(point, gradient, problem.low, problem.high), hessian_eigenvalues=values.tolist(),
                at_bound=[bool(v) for v in fixed])


def passing(records):
    """Attempts that satisfy the plan: success, projected gradient, and loss within 0.1% of the lowest known one."""
    finite = [r for r in records if r["loss"] is not None]
    if not finite:
        return None, []
    lowest = min(r["loss"] for r in finite)
    good = [r for r in finite if r["success"] and r["projected"] <= GRADIENT and r["loss"] <= lowest * AGREEMENT]
    return lowest, sorted(good, key=lambda r: r["loss"])
