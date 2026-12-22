"""Checkpointed optimization and verification of candidate minima."""
import json
import time

import numpy as np
from scipy.optimize import minimize, Bounds


def optimize(evaluate, bounds, starts, folder, maxiter, fallback, objective_floor=1e-16):
    low, high = np.asarray(bounds).T

    def objective(point):
        if (not np.all(np.isfinite(point)) or np.any(point < low - 1e-12)
                or np.any(point > high + 1e-12)):
            return np.inf, np.zeros_like(point)
        try:
            value, gradient = evaluate(point)
        except np.linalg.LinAlgError:
            return np.inf, np.zeros_like(point)
        if not np.isfinite(value) or not np.all(np.isfinite(gradient)):
            return np.inf, np.zeros_like(point)
        if value < np.log(objective_floor):
            return np.log(objective_floor), np.zeros_like(gradient)
        return value, gradient

    def attempt(label, start, method="L-BFGS-B"):
        path = folder / f"{label}.json"
        if path.exists():
            return json.loads(path.read_text())
        tick = time.monotonic()
        options = dict(maxiter=maxiter, gtol=1e-6)
        if method == "L-BFGS-B":
            options.update(maxls=60, ftol=1e-12)
        result = minimize(objective, start, jac=True, method=method,
                          bounds=Bounds(low, high), options=options)
        value, grad = objective(result.x)
        projected = result.x - np.clip(result.x - grad, low, high)
        finite = bool(np.isfinite(value) and np.all(np.isfinite(grad)))
        record = dict(point=result.x.tolist(), start=np.asarray(start).tolist(),
                      method=method, loss=float(np.exp(value)) if finite else None,
                      success=bool(result.success and finite),
                      message=str(result.message), nfev=result.nfev,
                      projected=float(np.max(np.abs(projected))) if finite else None,
                      seconds=time.monotonic() - tick)
        temp = path.with_suffix(".tmp")
        temp.write_text(json.dumps(record, allow_nan=False))
        temp.replace(path)
        print(label, record, flush=True)
        return record

    def diagnose(records):
        finite = [r for r in records if r["loss"] is not None]
        if not finite:
            raise RuntimeError("No finite optimization result")
        minimum = min(finite, key=lambda r: r["loss"])
        candidates = [r for r in finite if r["success"] and r["projected"] <= 1e-4
                      and r["loss"] <= minimum["loss"] * 1.001]
        # A trust-region retry from the same start cannot count twice.
        starts_found = {tuple(r["start"]) for r in candidates}
        return minimum, candidates, len(starts_found)

    records = [attempt(f"start_{i}", point) for i, point in enumerate(starts)]
    best, candidates, count = diagnose(records)
    if fallback and count < 2:
        records.append(attempt("trust_region", best["point"], "trust-constr"))
        best, candidates, count = diagnose(records)
    if fallback and count < 2:
        import cma
        for seed in (872, 981):
            initial = np.clip((np.asarray(best["point"]) - low) / (high - low),
                              1e-6, 1 - 1e-6)
            path = folder / f"cma_{seed}.json"
            if path.exists():
                point = json.loads(path.read_text())["point"]
            else:
                strategy = cma.CMAEvolutionStrategy(initial, 0.12, dict(
                    bounds=[0, 1], seed=seed, maxfevals=1500, verbose=-9))
                strategy.optimize(lambda u: objective(low + np.array(u) * (high-low))[0])
                point = (low + strategy.result.xbest * (high-low)).tolist()
                path.write_text(json.dumps(dict(point=point, evaluations=strategy.countevals)))
            records.append(attempt(f"polish_{seed}", point))
        best, candidates, count = diagnose(records)
    best = min(candidates, key=lambda r: r["loss"]) if candidates else best
    point = np.asarray(best["point"])
    base = objective(point)[0]
    best_probe = base
    if count >= 2:
        for step in (0.001, 0.01):
            for direction in np.eye(len(point)):
                for sign in (-1, 1):
                    trial = np.clip(point + sign * step * direction, low, high)
                    if np.any(trial != point):
                        best_probe = min(best_probe, objective(trial)[0])
    accepted = bool(count >= 2 and abs(base - np.log(best["loss"])) <= 1e-8
                    and best_probe >= base - 1e-8)
    report = dict(best, accepted=accepted, agreeing_starts=count,
                  best_probe=float(best_probe), attempts=len(records))
    (folder / "convergence.json").write_text(json.dumps(report, indent=2))
    return best
