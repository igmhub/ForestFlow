"""Fit one outer fold using the grouped ForestFlow optimization objective."""
import argparse
import hashlib
import json
import os
import platform
from importlib.metadata import version
from pathlib import Path

import numpy as np
from scipy.linalg import cho_factor, cho_solve
from scipy.stats import qmc

from grouped_gp import grouped_loss, kernel
from nested_pressure import COMMON, INPUTS, SETS, projection, transform_target
from p1d_objective import nonlinear_objective
from solver import optimize

MODELS = ("kF", "kF_kFfilt", "kF_u0")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cache", type=Path)
    parser.add_argument("model", choices=MODELS)
    parser.add_argument("fold")
    parser.add_argument("--stage", choices=list("ABCDE"), default="E")
    parser.add_argument("--family", choices=["matern52", "matern32", "rbf"],
                        default="matern52")
    parser.add_argument("--mixture", action="store_true")
    parser.add_argument("--ratio", action="store_true")
    parser.add_argument("--starts", type=int, default=8, choices=range(1, 9))
    parser.add_argument("--maxiter", type=int, default=500)
    parser.add_argument("--fallback", action="store_true")
    parser.add_argument("--warm-start", type=Path, help="Prior fit directory for the same fold")
    args = parser.parse_args()
    if args.ratio and args.model != "kF_kFfilt":
        parser.error("--ratio requires kF_kFfilt")
    if args.mixture and args.model == "kF":
        parser.error("--mixture requires an added pressure feature")

    config = vars(args).copy()
    config["runtime"] = {
        "python": platform.python_version(),
        "packages": {name: version(name) for name in ("numpy", "scipy", "jax", "cma")},
        "threads": {key: os.environ.get(key) for key in
                    ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS")},
        "jax_platforms": os.environ.get("JAX_PLATFORMS"),
    }
    config["cache"] = hashlib.sha256(args.cache.read_bytes()).hexdigest()
    config["warm_start"] = None
    if args.warm_start:
        source = json.loads((args.warm_start / "manifest.json").read_text())
        for key in ("cache", "fold", "model", "ratio"):
            if source[key] != config[key]:
                parser.error(f"Warm start mismatch for {key}")
        config["warm_start"] = hashlib.sha256(
            (args.warm_start / "convergence.json").read_bytes()).hexdigest()
    for module in (Path(optimize.__code__.co_filename),Path(__file__), Path(grouped_loss.__code__.co_filename),
                   Path(nonlinear_objective.__code__.co_filename),
                   Path(projection.__code__.co_filename)):
        config[module.name] = hashlib.sha256(module.read_bytes()).hexdigest()
    metadata = json.dumps(config, sort_keys=True)
    folder = Path(__file__).parent / "fits" / hashlib.sha256(metadata.encode()).hexdigest()[:16]
    folder.mkdir(parents=True, exist_ok=True)
    temporary_manifest = folder / f"manifest.{os.getpid()}.tmp"
    temporary_manifest.write_text(metadata + "\n")
    temporary_manifest.replace(folder / "manifest.json")

    with np.load(args.cache) as archive:
        data = dict(archive)
    groups = data["group"]
    cube = np.arange(len(groups)) < data["n"]
    names, counts = np.unique(groups[cube], return_counts=True)
    if len(names) != 30 or not np.all(counts == 55):
        raise ValueError("Expected 30 boxes with 55 rows apiece")
    if args.fold != "full" and args.fold not in names:
        parser.error("Unknown outer fold")
    rows = np.flatnonzero(cube & (groups != args.fold))
    train_groups = groups[rows]
    blocks = np.stack([np.flatnonzero(train_groups == g)
                       for g in np.unique(train_groups)])
    held = np.flatnonzero(~cube if args.fold == "full" else groups == args.fold)

    labels = COMMON + SETS[args.model]
    x = data["raw"][:, [INPUTS.index(key) for key in labels]]
    x[:, 0] = np.log(x[:, 0])
    if args.model == "kF_kFfilt":
        x[:, -1] = np.log(x[:, -1] / x[:, -2] if args.ratio else x[:, -1])
    center, spread = x[rows].mean(0), x[rows].std(0)
    x = (x - center) / spread
    truth = transform_target(data["y"][rows])
    scale = truth.std(0)
    mean = truth.mean(0)
    y = (truth - mean) / scale
    jac = data["jac"][rows] * scale
    fit_mean = args.stage != "A"
    tune_nugget = args.stage in "DE"

    def linear_loss(residual):
        dp = 100 * np.einsum("nka,na->nk", jac, residual)
        return np.mean(dp**2), (200 / dp.size) * np.einsum("nka,nk->na", jac, dp)

    loss = (nonlinear_objective(data, rows, truth, scale, args.stage == "E")
            if args.stage in "CDE" else linear_loss)

    def evaluate(point):
        value, gradient = grouped_loss(
            point, x[rows], y, blocks, loss, family=args.family,
            fit_mean=fit_mean, tune_nugget=tune_nugget, mixture=args.mixture)
        return np.log(value), gradient / value

    dim = len(labels)
    bounds = [tuple(np.log([0.02, 1000]))] * dim
    if tune_nugget:
        bounds.append(tuple(np.log([1e-9, 1e-3])))
    if args.mixture:
        bounds.append((0, 1))
    low, high = np.array(bounds).T

    def start_at(length, nugget=1e-7, weight=0.5):
        return np.r_[np.broadcast_to(np.log(length), dim),
                     [np.log(nugget)] if tune_nugget else [],
                     [weight] if args.mixture else []]

    starts = [start_at(1), start_at(3), start_at([3] * (dim - 1) + [300])]
    unit = qmc.Sobol(len(bounds), scramble=True, seed=982).random_base2(3)[:5]
    sobol_low, sobol_high = low.copy(), high.copy()
    sobol_low[:dim], sobol_high[:dim] = np.log([0.3, 30])
    starts.extend(qmc.scale(unit, sobol_low, sobol_high))
    starts = starts[:args.starts]
    if args.warm_start:
        old = json.loads((args.warm_start / "convergence.json").read_text())["point"]
        warm = start_at(np.exp(old[:dim]))
        if tune_nugget and source["stage"] in "DE":
            warm[dim] = old[dim]
        if args.mixture and source["mixture"]:
            warm[-1] = old[-1]
        starts.insert(0, warm)
    best = optimize(evaluate, bounds, starts, folder, args.maxiter, args.fallback)
    point = best["point"]
    nugget = np.exp(point[dim]) if tune_nugget else 1e-7
    weight = point[-1] if args.mixture else None
    covariance = kernel(x[rows], x[rows], point[:dim], args.family, weight)
    covariance.flat[::len(rows) + 1] += nugget + 1e-8
    factor = cho_factor(covariance)
    if fit_mean:
        q1 = cho_solve(factor, np.ones(len(rows)))
        intercept = q1 @ y / q1.sum()
    else:
        intercept = np.zeros(y.shape[1])
    alpha = cho_solve(factor, y - intercept)
    prediction = mean + scale * (intercept + kernel(
        x[held], x[rows], point[:dim], args.family, weight) @ alpha)
    project, _ = projection(data["kk"], data["mu"], data["weights"])
    spectra = project(prediction, data["lin"][held], data["growth"][held])
    if not np.all(np.isfinite(spectra)) or np.any(spectra <= 0):
        raise ValueError("Invalid held-out spectra")
    temporary_prediction = folder / f"predictions.{os.getpid()}.tmp.npz"
    np.savez_compressed(temporary_prediction, rows=held, spectra=spectra,
                        target=prediction, k=data["k"], x_train=x[rows], alpha=alpha,
                        center=center, spread=spread, intercept=intercept,
                        mean=mean, scale=scale, point=point, labels=labels)
    temporary_prediction.replace(folder / "predictions.npz")
    print(f"FIT_DIRECTORY {folder.resolve()}", flush=True)


if __name__ == "__main__":
    main()
