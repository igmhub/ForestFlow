"""Select accepted architectures using exact inner L1O scores per outer fold."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.linalg import cho_factor, cho_solve

from grouped_gp import kernel
from nested_pressure import transform_target
from p1d_objective import nonlinear_objective
from summarize import MODELS


def inner_score(data, path, config):
    with np.load(path / "predictions.npz") as fit:
        if "inner" in fit and config["stage"] == "E":
            # Written by run_fold.py: loss E of every inner box and band at the accepted point.
            value = float(fit["inner"].mean())
            loss = json.loads((path / "convergence.json").read_text())["loss"]
            np.testing.assert_allclose(value, loss, rtol=2e-6, err_msg=str(path))
            return value, len(fit["point"])
        x, point = fit["x_train"], fit["point"]
        alpha, scale = fit["alpha"], fit["scale"]
    dim = x.shape[1]
    nugget = np.exp(point[dim]) if config["stage"] in "DE" else 1e-7
    weight = point[-1] if config["mixture"] else None
    covariance = kernel(x, x, point[:dim], config["family"], weight)
    covariance.flat[::len(x)+1] += nugget + 1e-8
    groups = data["group"]
    rows = np.flatnonzero((np.arange(len(groups)) < data["n"])
                          & (groups != config["fold"]))
    assert len(rows) == len(x)
    precision = cho_solve(cho_factor(covariance), np.eye(len(x)))
    if config["stage"] != "A":
        q1 = precision.sum(axis=1)
        precision -= np.outer(q1, q1) / q1.sum()
    blocks = np.stack([np.flatnonzero(groups[rows] == box)
                       for box in np.unique(groups[rows])])
    residual = np.empty_like(alpha)
    residual[blocks] = np.linalg.solve(
        precision[blocks[:, :, None], blocks[:, None, :]], alpha[blocks])
    loss = nonlinear_objective(data, rows, transform_target(data["y"][rows]), scale)
    value, _ = loss(residual)
    if not np.isfinite(value):
        raise ValueError(f"Nonfinite inner score in {path}")
    return value, len(point)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cache", type=Path)
    parser.add_argument("candidates", type=Path, help="One fit directory per line")
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    digest = hashlib.sha256(args.cache.read_bytes()).hexdigest()
    with np.load(args.cache) as archive:
        data = dict(archive)
    folds = set(data["group"][:data["n"]]) | {"full"}
    candidates = {}
    seen = set()
    for line in args.candidates.read_text().splitlines():
        if not line.strip():
            continue
        path = Path(line).resolve()
        if path in seen:
            continue
        seen.add(path)
        config = json.loads((path / "manifest.json").read_text())
        if config["cache"] != digest or config["fold"] not in folds:
            raise ValueError(f"Unexpected cache or fold in {path}")
        verdict = json.loads((path / "convergence.json").read_text())
        if not verdict["accepted"]:
            raise ValueError(f"Resolve unconverged candidate before selection in {path}")
        score, count = inner_score(data, path, config)
        reference = (config["family"] == "matern52" and
                     not config["mixture"] and not config["ratio"])
        key = (config["model"], config["fold"])
        candidates.setdefault(key, []).append(dict(path=str(path), loss=score,
                                                   parameters=count, reference=reference,
                                                   family=config["family"], stage=config["stage"],
                                                   boundary=False, source_model=config["model"]))
        print(*key, path.name, score, flush=True)

    def choose(options):
        best = min(c["loss"] for c in options)
        return min((c for c in options if c["loss"] <= best * 1.01),
                   key=lambda c: (c["parameters"], not c["reference"], c["path"]))

    expected = {(model, fold) for model in MODELS for fold in folds}
    if set(candidates) != expected:
        raise ValueError(f"Missing candidate groups {sorted(expected - set(candidates))}")
    # The control prediction is exactly the radial-kernel limit as the added
    # length tends to infinity, and the mixture limit at zero weight.
    for (model, fold), options in candidates.items():
        if model == "kF":
            continue
        policies = {(option["family"], option["stage"]) for option in options}
        for control in candidates["kF", fold]:
            if (control["family"], control["stage"]) in policies:
                options.append(dict(control, boundary=True))
    chosen = {key: choose(options) for key, options in candidates.items()}
    ranked = [dict(model=m, fold=f, candidates=options, chosen=chosen[m, f])
              for (m, f), options in sorted(candidates.items())]
    unrestricted = {fold: choose([c for (model, f), options in candidates.items()
                                  if f == fold for c in options])
                    for fold in sorted(folds)}
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "selected.txt").write_text(
        "".join(f"{key[0]}\t{result['path']}\n" for key, result in sorted(chosen.items())))
    (args.output / "selection.json").write_text(
        json.dumps(dict(per_model=ranked, unrestricted=unrestricted), indent=2))


if __name__ == "__main__":
    main()
