"""Reoptimize the historical grouped linearized objective with logged multistart."""
import argparse
import hashlib
import json
from pathlib import Path
import time

import numpy as np
from scipy.optimize import minimize
from scipy.stats import qmc

from nested_pressure import COMMON, INPUTS, SETS, transform_target, value_grad

MODELS = ("kF", "kF_kFfilt", "kF_u0")
LOW, HIGH = np.log([0.02, 1000])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cache", type=Path)
    parser.add_argument("model", choices=MODELS)
    parser.add_argument("fold")
    args = parser.parse_args()
    digest = hashlib.sha256()
    for path in (args.cache, Path(__file__), Path(value_grad.__code__.co_filename)):
        digest.update(path.read_bytes())
    folder = Path(__file__).parent / digest.hexdigest()[:16]
    folder.mkdir(exist_ok=True)
    data = np.load(args.cache)
    n = int(data["n"])
    groups = data["group"][:n]
    names, counts = np.unique(groups, return_counts=True)
    if len(names) != 30 or not np.all(counts == 55):
        raise ValueError("Expected 30 boxes with 55 rows apiece")
    if args.fold != "full" and args.fold not in names:
        raise ValueError(args.fold)
    rows = np.argsort(groups, kind="stable")
    rows = rows[groups[rows] != args.fold]
    labels = COMMON + SETS[args.model]
    x = data["raw"][rows][:, [INPUTS.index(key) for key in labels]]
    x[:, 0] = np.log(x[:, 0])
    if "kF_filt_Mpc" in labels:
        index = labels.index("kF_filt_Mpc")
        x[:, index] = np.log(x[:, index])
    x = (x - x.mean(0)) / x.std(0)
    y = transform_target(data["y"][rows])
    scale = y.std(0)
    y = (y - y.mean(0)) / scale
    jac = data["jac"][rows] * scale
    dim = x.shape[1]

    def objective(point):
        loss, grad = value_grad(point, x, y, jac)
        return np.log(loss), grad / loss

    starts = [np.zeros(dim), np.full(dim, np.log(3))]
    almost_off = starts[-1].copy()
    almost_off[-1] = np.log(300) if args.model != "kF" else np.log(10)
    starts.append(almost_off)
    unit = qmc.Sobol(dim, scramble=True, seed=982).random_base2(3)[:5]
    starts.extend(qmc.scale(unit, [np.log(0.3)] * dim, [np.log(30)] * dim))
    stem = f"{args.model}.{args.fold}"
    for i, start in enumerate(starts):
        destination = folder / f"{stem}.{i}.json"
        if destination.exists():
            continue
        tick = time.monotonic()
        result = minimize(objective, start, jac=True, method="L-BFGS-B",
                          bounds=[(LOW, HIGH)] * dim, options=dict(
                              maxiter=500, maxls=60, ftol=1e-12, gtol=1e-6))
        val, grad = objective(result.x)
        projected = result.x - np.clip(result.x - grad, LOW, HIGH)
        record = dict(model=args.model, fold=args.fold, start=start.tolist(),
                      point=result.x.tolist(), loss=float(np.exp(val)),
                      success=bool(result.success), message=str(result.message),
                      projected_gradient=float(np.max(np.abs(projected))),
                      evaluations=result.nfev, seconds=time.monotonic()-tick)
        temp = destination.with_suffix(".tmp")
        temp.write_text(json.dumps(record, indent=2, allow_nan=False))
        temp.replace(destination)
        print(stem, i, record["loss"], record["projected_gradient"],
              record["seconds"], flush=True)


if __name__ == "__main__":
    main()
