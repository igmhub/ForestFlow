"""Numerical checks of the grouped objective: gradients, explicit deletions, spectra quadrature.

python verify_numerics.py CACHE JOB OUT with JOB in 0..14 (one kernel x stage or check per job).
"""
import json
import sys
from pathlib import Path

import numpy as np

from grouped_gp import kernel
from problem import Problem, Spec
from scipy.linalg import cho_factor, cho_solve

CASES = [Spec("mpg_14", "kF_kFfilt", s) for s in "ABCDE"] + [
    Spec("mpg_14", "kF_kFfilt", "E", "matern32"), Spec("mpg_14", "kF_u0", "E", "rbf"),
    Spec("mpg_14", "kF_kFfilt", "E", mixture=True), Spec("mpg_14", "kF_u0", "E", mixture=True),
    Spec("mpg_14", "kF_kFfilt", "E", ratio=True), Spec("mpg_14", "kF", "E"), Spec("mpg_14", "kF_u0", "E")]


def check_case(data, spec):
    problem = Problem(data, spec)
    out = dict(tag=spec.tag, gradient=[])
    rng = np.random.default_rng(3)
    for center in (3.0, 10.0):
        point = np.clip(problem.start(center, 1e-6, 0.4) + 0.3 * rng.normal(size=len(problem.low)),
                        problem.low + 0.05, problem.high - 0.05)
        value, gradient = problem.evaluate(point)
        for step in (1e-3, 1e-4, 1e-5, 1e-6):
            numeric = np.array([(problem.evaluate(point + step * e)[0] - problem.evaluate(point - step * e)[0])
                                / (2 * step) for e in np.eye(len(point))])
            out["gradient"].append(dict(length=center, step=step, max_error=float(np.abs(numeric - gradient).max()),
                                        max_gradient=float(np.abs(gradient).max())))
    # Explicit deletion of three inner boxes: refit without the box, outer-fold preprocessing held fixed.
    x, y = problem.x[problem.rows], problem.y
    weight = point[-1] if spec.mixture else None
    nugget = np.exp(point[problem.dim]) if problem.tune_nugget else 1e-7
    full = kernel(x, x, point[: problem.dim], spec.family, weight)
    full.flat[:: len(x) + 1] += nugget + 1e-8
    precision = cho_solve(cho_factor(full), np.eye(len(x)))
    if problem.fit_mean:
        q1 = precision.sum(1)
        precision -= np.outer(q1, q1) / q1.sum()
    worst = 0.0
    for block in problem.blocks[[0, 13, 28]]:
        rest = np.setdiff1d(np.arange(len(x)), block)
        factor = cho_factor(full[np.ix_(rest, rest)])
        mean = 0.0
        if problem.fit_mean:
            q = cho_solve(factor, np.ones(len(rest)))
            mean = q @ y[rest] / q.sum()
        explicit = mean + full[np.ix_(block, rest)] @ cho_solve(factor, y[rest] - mean)
        shortcut = y[block] - np.linalg.solve(precision[np.ix_(block, block)], (precision @ y)[block])
        rows = problem.rows[block]
        a, b = (problem.spectra(problem.mean + problem.scale * t, rows) for t in (explicit, shortcut))
        worst = max(worst, float(np.abs(a / b - 1).max()))
    out["explicit_deletion_max_fractional_P1D"] = worst
    return out


def check_quadrature(data):
    """Cached projection against ForestFlow's own P1D_Mpc of the stored Arinyo fits."""
    from compare_pressure_features import OUT
    from forestflow.archive.gadget_archive import GadgetArchive3D
    from forestflow.model.arinyo import ArinyoModel
    from lace.cosmo.cosmology import Cosmology

    archive = GadgetArchive3D()
    worst = {}
    for label in ("mpg_central", "mpg_reio"):
        rows = np.flatnonzero(data["group"] == label)
        record = archive.get_testing_data(label)[0]
        model = ArinyoModel(Cosmology(cosmo_params_dict=record["cosmo_params"]))
        linear = model.linear.get_linear_theory(np.unique(data["z"][rows]))
        errors = [np.abs(np.squeeze(model.P1D_Mpc(linear, data["z"][i], data["k"], dict(zip(OUT, data["y"][i]))))
                         / data["reference"][i] - 1).max() for i in rows]
        worst[label] = float(max(errors))
    return dict(tag="quadrature", max_fractional_difference=worst)


def main():
    cache, job, out = Path(sys.argv[1]), int(sys.argv[2]), Path(sys.argv[3])
    with np.load(cache) as archive:
        data = dict(archive)
    result = check_case(data, CASES[job]) if job < len(CASES) else check_quadrature(data)
    out.mkdir(parents=True, exist_ok=True)
    (out / f"{result['tag']}.json").write_text(json.dumps(result, indent=1))
    print(json.dumps(result))


if __name__ == "__main__":
    main()
