"""Reproduce the legacy filtering-pair objective and gradient in every fold."""
import argparse
import json
from pathlib import Path

import numpy as np

from grouped_gp import grouped_loss
from nested_pressure import COMMON, INPUTS, SETS, transform_target, value_grad


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cache", type=Path)
    parser.add_argument("legacy", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    model = "kF_kFfilt"
    with np.load(args.cache) as archive:
        data = dict(archive)
    groups = data["group"][:data["n"]]
    labels = COMMON + SETS[model]
    x = data["raw"][:data["n"], [INPUTS.index(key) for key in labels]]
    x[:, [0, -1]] = np.log(x[:, [0, -1]])
    truth = transform_target(data["y"][:data["n"]])
    results = {}
    for fold in ["full", *np.unique(groups)]:
        keep = groups != fold
        fold_groups = groups[keep]
        blocks = np.stack([np.flatnonzero(fold_groups == box)
                           for box in dict.fromkeys(fold_groups)])
        xc = (x[keep] - x[keep].mean(0)) / x[keep].std(0)
        scale = truth[keep].std(0)
        yc = (truth[keep] - truth[keep].mean(0)) / scale
        jac = data["jac"][:len(groups)][keep] * scale
        with np.load(args.legacy / f"{model}.{fold}.npz") as legacy:
            point = np.log(legacy["ell"])
            saved = float(legacy["objective"])

        def loss(residual):
            dp = 100 * np.einsum("nka,na->nk", jac, residual)
            return np.mean(dp**2), (200 / dp.size) * np.einsum("nka,nk->na", jac, dp)

        before, old_grad = value_grad(point, xc, yc, jac)
        after, new_grad = grouped_loss(point, xc, yc, blocks, loss,
                                       fit_mean=False, tune_nugget=False)
        np.testing.assert_allclose(before, saved, atol=1e-8, rtol=1e-6)
        np.testing.assert_allclose(after, before, atol=1e-8, rtol=1e-6)
        np.testing.assert_allclose(new_grad, old_grad, atol=2e-6, rtol=1e-4)
        results[str(fold)] = dict(saved=saved, legacy=before, new=after,
                                  maximum_gradient_difference=float(
                                      np.max(np.abs(new_grad - old_grad))))
        print(fold, saved, after, flush=True)
    args.output.write_text(json.dumps(results, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
